# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# pylint: disable=no-name-in-module, unexpected-keyword-arg, no-value-for-parameter, global-variable-not-assigned, global-statement, broad-exception-caught

import ast
import functools
import inspect
import itertools
import os
import textwrap
from typing import Union
from ._mlir.ir import (
    InsertionPoint,
    FlatSymbolRefAttr,
    Location,
    UnitAttr,
    StringAttr,
    FunctionType,
    MemRefType,
    IntegerAttr,
    Type,
)
from ._mlir.dialects import func as func_d, allo as allo_d, memref as memref_d, arith as arith_d
from ._mlir.passmanager import PassManager as mlir_pass_manager
from .customize import customize as _customize, Schedule
from .utils import parse_kernel_name, construct_kernel_name
from .ir.utils import (
    get_all_df_kernels,
    get_global_vars,
)
from .backend.simulator import LLVMOMPModule
from .passes import df_pipeline, analyze_arg_load_store
from .backend import AIE_MLIRModule

from ._mlir.exceptions import AlloError
# pylint: disable=unused-import
from .netlist import UnitSpec, netlist_of  # netlist_of is re-exported as df.netlist_of
from .ir.units import expand_region_units


def gather(pipes: list):
    """
    Collect all pipe objects from the given list (explicit list or slice) in their original order.
    """
    raise NotImplementedError("This function should be called in a kernel function.")


def scatter(buffer, pipes: list):
    """
    Distribute data to all pipe objects in the given list (explicit list or slice)
    in their original order.
    """
    raise NotImplementedError("This function should be called in a kernel function.")


def get_pid():
    raise NotImplementedError("This function should be called in a kernel function.")


# Wire and Channel arrived with the SystemC emitter and need MLIR bindings
# built at or after that merge. Without them the failure is an AttributeError
# on a dialect op, thrown from an import several frames deep, which reads as a
# bug in Allo rather than as a stale build -- so name it here instead.
if not hasattr(allo_d, "WireConstructOp"):
    raise ImportError(
        "allo._mlir is older than the Python it is being imported by: the "
        "dialect has no WireConstructOp. Wire and Channel came in with the "
        "SystemC emitter, so a build predating it cannot serve this tree. "
        "Rebuild this checkout's bindings -- examples/tinytpu/reproduce.sh "
        "configures and builds mlir/build -- or point the editable install at "
        "a checkout whose build is current."
    )

# Dataflow link ops -- Stream (FIFO), Wire (combinational), Channel (handshake)
# -- all get the same interface-lifting treatment. These tuples let the lifting
# logic below treat all three link kinds uniformly.
_LINK_CONSTRUCT_OPS = (
    allo_d.StreamConstructOp,
    allo_d.WireConstructOp,
    allo_d.ChannelConstructOp,
)
_LINK_GET_OPS = (
    allo_d.StreamGetOp,
    allo_d.StreamTryGetOp,
    allo_d.WireGetOp,
    allo_d.ChannelGetOp,
    allo_d.ChannelTryGetOp,
)
_LINK_PUT_OPS = (
    allo_d.StreamPutOp,
    allo_d.StreamTryPutOp,
    allo_d.WirePutOp,
    allo_d.ChannelPutOp,
    allo_d.ChannelTryPutOp,
)


def check_flush_consumer(op, stream_name, func_name):
    """README D-25: ``s.flush()`` is legal only in the channel's one consumer --
    a kernel that gets from the stream and never puts to it. Refused by name."""
    # every use clones the construct: gather the uses of all same-named
    # constructs in this kernel (the lifting merges them afterwards)
    uses = []
    for o in op.operation.block.operations:
        if isinstance(o, _LINK_CONSTRUCT_OPS) and "name" in o.attributes \
                and o.attributes["name"].value == stream_name:
            uses += [u.owner for u in o.result.uses]
    if not any(isinstance(u, allo_d.StreamFlushOp) for u in uses):
        return
    puts = any(isinstance(u, _LINK_PUT_OPS + (allo_d.StreamFullOp,)) for u in uses)
    gets = any(isinstance(u, _LINK_GET_OPS + (allo_d.StreamEmptyOp,)) for u in uses)
    if puts or not gets:
        role = "puts to it" if puts else "never gets from it"
        raise AlloError(
            f"{stream_name}.flush() in kernel {func_name}, which {role}: a "
            f"flushable stream is flushed only by its one consumer, the kernel "
            f"that gets from it (README D-25)"
        )


def _copy_dataflow_attributes(source, target):
    """Preserve dataflow identity while rebuilding a function interface."""
    for name in source.attributes:
        if name == "tag" or name.startswith("df."):
            target.attributes[name] = source.attributes[name]


# pylint: disable=eval-used, bad-builtin, too-many-branches, too-many-nested-blocks
def move_stream_to_interface(
    s: Schedule,
    with_stream_type: bool = False,
    with_extra_info: bool = False,
    unroll=True,
):
    stream_info = {}
    if with_extra_info:
        extra_stream_info = {}
    funcs = get_all_df_kernels(s)
    new_func_args = s.func_args.copy()
    if with_stream_type:
        stream_types_dict: dict[str, Type] = {}
    for func in funcs:
        func_name = func.attributes["sym_name"].value
        stream_ops = []
        stream_types = []
        stream_signed = ""
        stream_info[func_name] = []
        if with_extra_info:
            extra_stream_info[func_name] = {}
        in_types = func.attributes["function_type"].value.inputs
        out_types = func.attributes["function_type"].value.results
        s_type_str = "_" * len(in_types)
        new_args = new_func_args[func_name].copy()
        skip_new_args_flag = False
        prefix, ids = parse_kernel_name(func_name)
        if not unroll:
            assert s.func_instances is not None and prefix in s.func_instances
            assert ids in s.func_instances[prefix].keys()
            for ids_, predicate_tag in s.func_instances[prefix].items():
                func_name_ = construct_kernel_name(prefix, ids_)
                if (
                    func_name_ != func_name
                    and predicate_tag == s.func_instances[prefix][ids]
                ):
                    stream_info[func_name_] = []
                    if with_extra_info:
                        extra_stream_info[func_name_] = {}
                    new_func_args[func_name_] = new_func_args[func_name].copy()
        # Track stream names and first construct ops to deduplicate and erase duplicates
        first_stream_ops: dict[str, allo_d.StreamConstructOp] = (
            {}
        )  # stream_name -> first op
        duplicate_stream_ops = []  # Duplicate ops to erase after iteration
        for op in func.entry_block.operations:
            if isinstance(op, _LINK_CONSTRUCT_OPS):
                stream_name = op.attributes["name"].value
                if stream_name in first_stream_ops:
                    # Duplicate: replace uses with first stream's result and mark for erasure
                    first_op = first_stream_ops[stream_name]
                    op.result.replace_all_uses_with(first_op.result)
                    duplicate_stream_ops.append(op)
                    continue  # Skip duplicate stream constructs
                first_stream_ops[stream_name] = op
                stream_ops.append(op)
                stream_types.append(op.result.type)
                stream_signed += "u" if "unsigned" in op.attributes else "_"
                for use in op.result.uses:
                    # get use's parent operation
                    if isinstance(use.owner, _LINK_GET_OPS):
                        direction = "in"
                    elif isinstance(use.owner, _LINK_PUT_OPS):
                        direction = "out"
                    elif isinstance(use.owner, allo_d.StreamFlushOp):
                        direction = "in"  # README D-25: the consumer flushes
                    elif isinstance(
                        use.owner, (allo_d.StreamEmptyOp, allo_d.StreamFullOp)
                    ):
                        # These don't strictly define direction, but we need to choose one
                        # to avoid the error. Default to 'in' for empty (consumer) and 'out' for full (producer)
                        direction = (
                            "in"
                            if isinstance(use.owner, allo_d.StreamEmptyOp)
                            else "out"
                        )
                    elif (
                        isinstance(use.owner, func_d.CallOp)
                        and "stream_dirs" in use.owner.attributes
                    ):
                        # An IP call. The stream is passed as an ARGUMENT rather
                        # than read or written by a get/put op, so the direction
                        # comes from the IP's own declaration: stream_dirs holds
                        # one character per operand, in operand order.
                        dirs = use.owner.attributes["stream_dirs"].value
                        idx = next(
                            i
                            for i, o in enumerate(use.owner.operands)
                            if o == op.result
                        )
                        direction = "in" if dirs[idx] == "i" else "out"
                    else:
                        raise ValueError(f"Stream is not used correctly: {use.owner}")
                check_flush_consumer(op, stream_name, func_name)
                if with_stream_type and stream_name not in stream_types_dict:
                    stream_types_dict[stream_name] = op.result.type
                stream_info[func_name].append((stream_name, direction))
                s_type_str += direction[0]
                new_args.append(stream_name)
                if not unroll and "symbolic_slice" in op.attributes:
                    symbolic_name = op.attributes["symbolic_slice"].value
                    arg_idx = len(new_args) - 1
                    for ids_, predicate_tag in s.func_instances[prefix].items():
                        func_name_ = construct_kernel_name(prefix, ids_)
                        if func_name_ == func_name:
                            skip_new_args_flag = True
                        if predicate_tag == s.func_instances[prefix][ids]:
                            pid_map = {
                                f"p{idx}": value for idx, value in enumerate(ids_)
                            }
                            loops = []
                            if "iterators" in op.attributes:
                                for name_attr in op.attributes["iterators"]:
                                    rargs = []
                                    for val in name_attr.attr:
                                        rargs.append(val.value)
                                    loops.append((name_attr.name, range(*rargs)))

                            def eval_stream(
                                symbol_map_,
                                pid_map_,
                                symbolic_name_,
                                org_stream_name,
                                op_,
                                arg_idx_,
                                init_iter_map=None,
                            ):
                                iter_map = {}
                                if init_iter_map is not None:
                                    iter_map.update(init_iter_map)
                                for k, v in symbol_map_.items():
                                    if k not in pid_map_:
                                        iter_map[k] = v
                                slice_ = eval(symbolic_name_, symbol_map_)
                                if isinstance(slice_, int):
                                    slice_ = tuple([slice_])
                                parts = org_stream_name.rsplit("_", len(slice_))[
                                    : -len(slice_)
                                ]
                                stream_name_ = f"{"_".join(map(str, parts))}_{"_".join(map(str, slice_))}"
                                if (
                                    with_stream_type
                                    and stream_name_ not in stream_types_dict
                                ):
                                    stream_types_dict[stream_name_] = op_.result.type
                                if len(new_func_args[func_name_]) == arg_idx_:
                                    new_func_args[func_name_].append([])
                                stream_info[func_name_].append(
                                    (stream_name_, direction)
                                )
                                if with_extra_info:
                                    extra_stream_info[func_name_][
                                        stream_name_
                                    ] = iter_map
                                new_func_args[func_name_][-1].append(stream_name_)

                            if len(loops) == 0:
                                if "stream_list" in op.attributes:
                                    stream_list = op.attributes["stream_list"]
                                    stream_symbolic_slice_list = op.attributes[
                                        "stream_symbolic_slice_list"
                                    ]
                                    loop_name = op.attributes["loop_name"].value
                                    for idx, (name_, symbolic_name_) in enumerate(
                                        zip(stream_list, stream_symbolic_slice_list)
                                    ):
                                        eval_stream(
                                            pid_map,
                                            pid_map_=pid_map,
                                            symbolic_name_=symbolic_name_.value,
                                            org_stream_name=name_.value,
                                            op_=op,
                                            arg_idx_=arg_idx,
                                            init_iter_map={loop_name: idx},
                                        )
                                else:
                                    eval_stream(
                                        pid_map,
                                        pid_map_=pid_map,
                                        symbolic_name_=symbolic_name,
                                        org_stream_name=stream_name,
                                        op_=op,
                                        arg_idx_=arg_idx,
                                    )
                            else:
                                for combo in itertools.product(
                                    *[rng for _, rng in loops]
                                ):
                                    iter_symbol_map = pid_map.copy()
                                    for (name, _), val in zip(loops, combo):
                                        iter_symbol_map[name] = val
                                    eval_stream(
                                        iter_symbol_map,
                                        pid_map_=pid_map,
                                        symbolic_name_=symbolic_name,
                                        org_stream_name=stream_name,
                                        op_=op,
                                        arg_idx_=arg_idx,
                                    )

        # create new func to update arguments
        in_types += stream_types
        # skip_new_args_flag: updated with symbolic info, do not use `new_args`
        if not skip_new_args_flag:
            new_func_args[func_name] = new_args
        with s.module.context, Location.unknown():
            func_type = FunctionType.get(in_types, out_types)
            new_func = func_d.FuncOp(
                name=func.attributes["sym_name"].value,
                type=func_type,
                ip=InsertionPoint(func),
            )
            new_func.add_entry_block()
            final_op = func_d.ReturnOp([], ip=InsertionPoint(new_func.entry_block))
            # copy old attributes
            if "itypes" in func.attributes:
                new_func.attributes["itypes"] = StringAttr.get(
                    func.attributes["itypes"].value + stream_signed
                )
            if "otypes" in func.attributes:
                new_func.attributes["otypes"] = func.attributes["otypes"]
            # tag stream types
            new_func.attributes["stypes"] = StringAttr.get(s_type_str)
            _copy_dataflow_attributes(func, new_func)
            # move operations from old func to new func
            cnt_stream = 0
            for op in func.entry_block.operations:
                if op in stream_ops:
                    op.result.replace_all_uses_with(
                        new_func.arguments[len(in_types) - len(stream_ops) + cnt_stream]
                    )
                    cnt_stream += 1
                    op.operation.erase()
                    continue
                if op in duplicate_stream_ops:
                    op.operation.erase()
                    continue
                op.operation.move_before(final_op)
            final_op.erase()
            # update original arguments
            for i, arg in enumerate(func.arguments):
                arg.replace_all_uses_with(new_func.arguments[i])
            func.operation.erase()

    # Second pass: Process nested kernels' streams
    # These were skipped in the first pass but need their local streams moved to interface
    nested_funcs = []
    for func in list(s.module.body.operations):
        if (
            isinstance(func, func_d.FuncOp)
            and "df.kernel" in func.attributes
            and "df.nested_kernel" in func.attributes
        ):
            nested_funcs.append(func)

    for func in nested_funcs:
        func_name = func.attributes["sym_name"].value
        stream_ops = []
        stream_types = []
        stream_signed = ""
        stream_info[func_name] = []
        in_types = func.attributes["function_type"].value.inputs
        out_types = func.attributes["function_type"].value.results
        s_type_str = "_" * len(in_types)

        # Collect stream constructs in this nested kernel
        for op in func.entry_block.operations:
            if isinstance(op, _LINK_CONSTRUCT_OPS):
                stream_ops.append(op)
                stream_types.append(op.result.type)
                stream_signed += "u" if "unsigned" in op.attributes else "_"
                for use in op.result.uses:
                    if isinstance(use.owner, _LINK_GET_OPS):
                        direction = "in"
                    elif isinstance(use.owner, _LINK_PUT_OPS):
                        direction = "out"
                    elif isinstance(use.owner, allo_d.StreamFlushOp):
                        direction = "in"  # README D-25: the consumer flushes
                    elif isinstance(
                        use.owner, (allo_d.StreamEmptyOp, allo_d.StreamFullOp)
                    ):
                        direction = (
                            "in"
                            if isinstance(use.owner, allo_d.StreamEmptyOp)
                            else "out"
                        )
                    elif (
                        isinstance(use.owner, func_d.CallOp)
                        and "stream_dirs" in use.owner.attributes
                    ):
                        # An IP call. The stream is passed as an ARGUMENT rather
                        # than read or written by a get/put op, so the direction
                        # comes from the IP's own declaration: stream_dirs holds
                        # one character per operand, in operand order.
                        dirs = use.owner.attributes["stream_dirs"].value
                        idx = next(
                            i
                            for i, o in enumerate(use.owner.operands)
                            if o == op.result
                        )
                        direction = "in" if dirs[idx] == "i" else "out"
                    else:
                        raise ValueError(f"Stream is not used correctly: {use.owner}")
                stream_name = op.attributes["name"].value
                check_flush_consumer(op, stream_name, func_name)
                if with_stream_type and stream_name not in stream_types_dict:
                    stream_types_dict[stream_name] = op.result.type
                stream_info[func_name].append((stream_name, direction))
                s_type_str += direction[0]

        # Rebuild the function with streams as arguments
        # Force rebuild even if no streams to clean up potential structure issues
        in_types = list(in_types) + stream_types
        with s.module.context, Location.unknown():
            func_type = FunctionType.get(in_types, out_types)
            # Create new func with temporary name to avoid collision handling by MLIR
            # (which would rename it to func_name_0)
            temp_name = func_name + "_temp"
            new_func = func_d.FuncOp(
                name=temp_name,
                type=func_type,
                ip=InsertionPoint(func),
            )
            new_func.add_entry_block()
            final_op = func_d.ReturnOp([], ip=InsertionPoint(new_func.entry_block))
            # copy old attributes
            if "itypes" in func.attributes:
                new_func.attributes["itypes"] = StringAttr.get(
                    func.attributes["itypes"].value + stream_signed
                )
            if "otypes" in func.attributes:
                new_func.attributes["otypes"] = func.attributes["otypes"]
            # tag stream types
            new_func.attributes["stypes"] = StringAttr.get(s_type_str)
            _copy_dataflow_attributes(func, new_func)
            # move operations from old func to new func
            cnt_stream = 0
            for op in func.entry_block.operations:
                if op in stream_ops:
                    op.result.replace_all_uses_with(
                        new_func.arguments[len(in_types) - len(stream_ops) + cnt_stream]
                    )
                    cnt_stream += 1
                    op.operation.erase()
                    continue
                op.operation.move_before(final_op)
            final_op.erase()
            # update original arguments
            for i, arg in enumerate(func.arguments):
                arg.replace_all_uses_with(new_func.arguments[i])
            func.operation.erase()
            # Rename to _fixed to avoid any potential name collision/stale reference
            fixed_name = func_name + "_fixed"
            new_func.attributes["sym_name"] = StringAttr.get(fixed_name)

    # Third pass: Update calls to nested kernels to pass streams from parent
    # Find all functions that call nested kernels and update those calls
    # Collect into list first to avoid iterator invalidation
    all_funcs = list(s.module.body.operations)
    for func in all_funcs:
        if not isinstance(func, func_d.FuncOp):
            continue

        # Skip if this function has no body
        if len(func.body.blocks) == 0:
            continue

        # Collect stream constructs in this function (parent)
        parent_stream_map = {}  # stream name -> stream construct op
        for op in func.entry_block.operations:
            if isinstance(op, _LINK_CONSTRUCT_OPS):
                stream_name = op.attributes["name"].value
                parent_stream_map[stream_name] = op

        # Force processing even if no streams in parent, because we renamed nested kernels
        # and we MUST update calls to them regardless of streams

        # Find calls to nested kernels and update them
        calls_to_update = []
        for op in func.entry_block.operations:
            if isinstance(op, func_d.CallOp):
                callee_name = str(op.callee)[1:]  # Remove leading @
                # Check if callee is a nested kernel that we processed
                if callee_name in stream_info:
                    calls_to_update.append((op, callee_name))

        with s.module.context, Location.unknown():
            for old_call, callee_name in calls_to_update:
                # Get stream info for this callee
                callee_streams = stream_info[callee_name]

                # Build new operands list - need to properly extract values from operands
                new_operands = list(old_call.operands_)
                for stream_name, _ in callee_streams:
                    if stream_name in parent_stream_map:
                        new_operands.append(parent_stream_map[stream_name].result)

                # Create new call with updated operands and FIXED name
                fixed_callee_name = callee_name + "_fixed"
                new_call = func_d.CallOp(
                    [],
                    FlatSymbolRefAttr.get(fixed_callee_name),
                    new_operands,
                    ip=InsertionPoint(old_call),
                )
                # Copy attributes
                for attr_name in old_call.attributes:
                    if attr_name not in ("callee", "operandSegmentSizes"):
                        new_call.attributes[attr_name] = old_call.attributes[attr_name]
                old_call.operation.erase()

    s.func_args = new_func_args
    if with_stream_type:
        if with_extra_info:
            return stream_info, stream_types_dict, extra_stream_info
        return stream_info, stream_types_dict
    return stream_info


def remove_unused_func_ops(s, func_names):
    for func_op in s.module.body.operations:
        if not (
            isinstance(func_op, func_d.FuncOp)
            and func_op.attributes["sym_name"].value in func_names
        ):
            continue
        blocks = func_op.body.blocks
        if (
            len(blocks) == 1
            and len(blocks[0].operations) == 1
            and blocks[0].operations[0].name == "func.return"
        ):
            s.func_args.pop(func_op.attributes["sym_name"].value)
            func_op.erase()


def _walk_ops(op):
    """Every operation nested anywhere under ``op`` (an ``Operation``)."""
    for region in op.regions:
        for block in region.blocks:
            for inner in block.operations:
                yield inner
                yield from _walk_ops(inner.operation)


def check_stateful_sharing(s, shared_stateful=None):
    """One ``Stateful`` has one kernel (README D-11); refuse sharing at build.

    Two kernels that touch the same ``@ Stateful`` global are concurrent
    processes with no order between their accesses: the simulator ran them
    unordered and silently (``u2_regfile_2026-10-02.rst``, M2), and no HLS
    backend can express the sharing (each emitter refuses it on its own; those
    refusals stay as a second line). The check runs here, before any backend,
    so every target gives the same answer and the message can name the kernels.

    ``shared_stateful`` is the author's premise that the accesses *are*
    ordered -- by request/response or token streams, the ``shared_sync`` shape
    of that record, which ``examples/minitpu/microarch.py`` relies on. It maps
    each region-scope Stateful's name to the reason, and like
    ``deadlock_free_because`` nothing checks it: the simulator honours the
    premise, the HLS backends still refuse. A mapped kernel's PEs count as
    separate kernels: a region-scope Stateful touched by ``mapping=[2]`` is
    shared by ``k_0`` and ``k_1``. Kernel-local and unit-instance Statefuls
    get one global per instance, so they can never trip this.
    """
    allowed = dict(shared_stateful or {})
    globals_ = {
        op.attributes["sym_name"].value: op
        for op in s.module.body.operations
        if isinstance(op, memref_d.GlobalOp)
    }
    # region-scope source name <- global symbol (kernel-local ones are per kernel)
    source_name = {
        gname: name for name, (gname, _) in getattr(s, "stateful_var_map", {}).items()
    }
    unknown = [
        n for n in allowed if n not in source_name.values() and n not in globals_
    ]
    if unknown:
        raise RuntimeError(
            f"shared_stateful names {unknown}, which are not region-scope "
            f"Stateful variables of `{s.top_func_name}` "
            f"(it declares {sorted(source_name.values())})"
        )
    users = {}
    for func in s.module.body.operations:
        if not (isinstance(func, func_d.FuncOp) and "df.kernel" in func.attributes):
            continue
        kname = func.attributes["sym_name"].value
        for op in _walk_ops(func.operation):
            if op.operation.name != "memref.get_global":
                continue
            gname = op.attributes["name"].value
            g = globals_.get(gname)
            if (
                g is None
                or not gname.startswith("__stateful_")
                or "constant" in g.attributes
            ):
                continue
            kernels = users.setdefault(gname, [])
            if kname not in kernels:
                kernels.append(kname)
    for gname, kernels in users.items():
        if len(kernels) < 2:
            continue
        name = source_name.get(gname, gname)
        if name in allowed or gname in allowed:
            continue
        raise RuntimeError(
            f"Stateful `{name}` (`{gname}`) is used by {len(kernels)} kernels: "
            f"{', '.join(kernels)}. One Stateful has one kernel (README D-11): "
            "the kernels of a region run concurrently and nothing orders their "
            "accesses, and no HLS backend can express the sharing. Give each "
            "kernel its own `@ Stateful`, or pass the state between them over a "
            "Stream. If streams already order every access, state that premise: "
            f'`@df.region(shared_stateful={{"{name}": "<why>"}})` -- the '
            "simulator then honours it; the HLS backends still refuse."
        )


def _build_top(s, stream_info, enable_layout=False, shared_stateful=None):
    """
    s: top-level schedule
    stream_info: {func_name: [(stream_names, direction)]}
    shared_stateful: the region's ``shared_stateful`` premise (see
        :func:`check_stateful_sharing`)
    """
    # remove unused kernel
    passes = ["canonicalize"]
    pipeline = f'builtin.module(func.func({",".join(passes)}))'
    try:
        with s.module.context:
            mlir_pass_manager.parse(pipeline).run(s.module.operation)
    except Exception as e:
        print("Error: failed to run MLIR lower pipeline, printing module...")
        print(s.module)
        raise e
    remove_unused_func_ops(s, stream_info.keys())
    check_stateful_sharing(s, shared_stateful)

    # create argument mapping
    funcs = get_all_df_kernels(s)
    arg_mapping = {}
    top_args = {}
    input_types = []
    for idx, top_arg in enumerate(s.func_args[s.top_func_name]):
        input_types.append((top_arg.shape, top_arg.dtype))
        top_args[top_arg.name] = idx
    input_signed = ["?"] * len(input_types)
    for func in funcs:
        func_name = func.attributes["sym_name"].value
        arg_mapping[func_name] = []
        generalized_axes = []
        if "df.pid_generalized_axes" in func.attributes:
            generalized_axes = [
                int(value)
                for value in func.attributes["df.pid_generalized_axes"].value.split(",")
                if value
            ]
        nonlink_count = sum(
            not any(
                kind in str(arg.type)
                for kind in ("!allo.stream", "!allo.wire", "!allo.channel")
            )
            for arg in func.arguments
        )
        pid_arg_start = nonlink_count - len(generalized_axes)
        nonlink_index = 0
        for i, arg in enumerate(func.arguments):
            # Wire/Channel links are SystemC-flow links that, like `!allo.stream`,
            # are not region-level arguments; they must be excluded here too
            # (merged from choonsik1/SystemC-emitter, which added the two kinds
            # to an older `used_args` dedup this fork has since replaced with
            # the `top_args` ordering above).
            if not any(
                k in str(arg.type)
                for k in ("!allo.stream", "!allo.wire", "!allo.channel")
            ):
                if nonlink_index >= pid_arg_start and generalized_axes:
                    axis = generalized_axes[nonlink_index - pid_arg_start]
                    arg_mapping[func_name].append(("pid", axis, arg.type))
                    nonlink_index += 1
                    continue
                arg_name = s.func_args[func_name][i].top_name
                if "itypes" in func.attributes:
                    input_signed[top_args[arg_name]] = func.attributes["itypes"].value[
                        i
                    ]
                arg_mapping[func_name].append(("top", top_args[arg_name], None))
                nonlink_index += 1
    # update top function
    top_func = None
    for func in s.module.body.operations:
        if (
            isinstance(func, func_d.FuncOp)
            and func.attributes["sym_name"].value == s.top_func_name
        ):
            top_func = func
            break
    assert top_func is not None, "Top function not found"
    with s.module.context, Location.unknown():
        # create new func
        func_type = FunctionType.get(
            [MemRefType.get(shape, dtype.build()) for shape, dtype in input_types], []
        )
        new_top = func_d.FuncOp(
            name=s.top_func_name, type=func_type, ip=InsertionPoint(top_func)
        )
        new_top.attributes["itypes"] = StringAttr.get("".join(input_signed))
        new_top.add_entry_block()
        return_op = func_d.ReturnOp([], ip=InsertionPoint(new_top.entry_block))
        for op in top_func.entry_block.operations:
            if isinstance(op, func_d.ReturnOp):
                break
            op.operation.move_before(return_op)
        top_func.operation.erase()
        # get all global streams
        stream_map = {}
        for op in new_top.entry_block.operations:
            if isinstance(op, _LINK_CONSTRUCT_OPS):
                stream_name = op.attributes["name"].value
                stream_map[stream_name] = op
        # add call functions
        for i, func in enumerate(funcs):
            func_name = func.attributes["sym_name"].value
            pid_text = (
                func.attributes["df.pid"].value if "df.pid" in func.attributes else ""
            )
            pid = [int(value) for value in pid_text.split(",") if value]
            arg_lst = []
            for kind, value, arg_type in arg_mapping[func_name]:
                if kind == "top":
                    arg_lst.append(new_top.arguments[value])
                else:
                    arg_lst.append(
                        arith_d.ConstantOp(
                            arg_type,
                            IntegerAttr.get(arg_type, pid[value]),
                            ip=InsertionPoint.at_block_terminator(new_top.entry_block),
                        ).result
                    )
            stream_lst = [
                stream_map[stream_name] for stream_name, _ in stream_info[func_name]
            ]
            # FIXME: this `call_op` is required for current 'simulator' backend, but is incompatible with sharding
            if not enable_layout:
                call_op = func_d.CallOp(
                    [],
                    FlatSymbolRefAttr.get(func_name),
                    arg_lst + stream_lst,
                    ip=InsertionPoint.at_block_terminator(new_top.entry_block),
                )
                if i == len(funcs) - 1:
                    call_op.attributes["last"] = UnitAttr.get()
        new_top.attributes["dataflow"] = UnitAttr.get()
    s.top_func = new_top
    return s


# record kernel mapping in the current region context
_current_region_context = None


# pylint: disable=unused-argument
def kernel(mapping=None, args=None):

    def actual_decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # *args and **kwargs are the actual arguments that are passed into the kernel function
            func.mapping = mapping
            hls_mod = build(funcs=[func])
            return hls_mod(*args, **kwargs)

        wrapper.mapping = mapping
        global _current_region_context
        if _current_region_context is not None:
            _current_region_context[func.__name__] = mapping
        return wrapper

    return actual_decorator


def check_region_wiring(func):
    """Refuse an illegal netlist at the ``@df.region()`` that wrote it.

    The same check runs again when the region is customized, on the tree that
    is actually built. Running it here as well is what makes a wiring mistake
    a definition-time error rather than a build-time one; a region that
    instantiates no unit is untouched, and a region whose source or names
    cannot be resolved this early is simply left to the build.
    """
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(func))).body[0]
        global_vars = get_global_vars(func)
    except Exception:  # pylint: disable=broad-exception-caught
        return
    expand_region_units(tree, global_vars)


def unit(mapping=None):
    """Mark the decorated module-level function as a dataflow unit.

    A unit declares its stream ports in its own signature::

        @df.unit()
        def relay(src: Stream[int32, 4], dst: Stream[int32, 4]):
            for i in range(N):
                dst.put(src.get() + 1)

    and a region instantiates it against streams of its own choosing::

        @df.region()
        def top():
            a: Stream[int32, 4]
            b: Stream[int32, 4]
            c: Stream[int32, 4]
            first = relay(src=a, dst=b)
            second = relay(src=b, dst=c)

    so the unit and the region need not agree on a name, and one unit can be
    instantiated any number of times against different streams. A
    ``@df.kernel`` nested in a region reaches its streams by lexical name
    instead, and still does; this is an addition to that, not a replacement.

    The interface is checked here, at the ``@df.unit``: a port is legal if and
    only if the body uses it at least once and in one direction only. The
    wiring is checked at the region -- see :mod:`allo.netlist` for the rules
    and for the one property that is an obligation rather than a rule.
    """

    def actual_decorator(func):
        func.__allo_unit__ = UnitSpec(func, mapping)
        return func

    return actual_decorator


def region(deadlock_free_because: str = None, shared_stateful: dict = None):
    """Mark the decorated function as a dataflow region.

    A region is a top-level dataflow function whose body declares
    streams, optional region-scope ``Stateful`` buffers, and a set of
    ``@kernel`` functions. All kernels inside the region run
    concurrently on each invocation of the compiled module. A
    ``Stateful`` keeps its value from one call of the built module to the
    next, on every backend (README D-11), and **one Stateful has one
    kernel**: a region-scope ``Stateful`` is a persistent buffer that may be
    owned by exactly one kernel (a ``Stateful`` declared at kernel body scope
    is private to that kernel by construction). Two kernels touching the same
    one are refused at build, by :func:`check_stateful_sharing`.

    ``deadlock_free_because`` is the author's premise for why the feedback
    loops in a netlist of ``@df.unit`` instances drain. Nothing checks it, and
    a region whose netlist carries feedback without one warns
    (``allo.netlist.UndeclaredPremise``): deadlock-freedom needs per-unit
    rates, which a netlist does not carry, so it is an obligation and not a
    rule. A region with no feedback needs no premise.

    ``shared_stateful`` is the matching premise for a region-scope
    ``Stateful`` that several kernels touch *in an order the streams between
    them already fix* (request/response or token streams -- a memory with
    several ports, modelled before the memory-port proposal lands). It maps
    the Stateful's name to the reason, e.g. ``{"vregs": "every access
    follows a pc_req/wp_req token the sequencer issues in program order"}``.
    Nothing checks it either: the simulator honours it, and the HLS backends
    refuse the sharing regardless.
    """

    def actual_decorator(func):
        check_region_wiring(func)
        func.shared_stateful = shared_stateful
        # TODO: ideally this context information should be recorded in the builder
        global _current_region_context
        _current_region_context = {}
        # The function call is only to collect the kernel mapping info, use try except to avoid any exception
        try:
            func()
        except Exception as _:
            pass
        func.mappings = _current_region_context
        _current_region_context = None

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # *args and **kwargs are the actual arguments that are passed into the kernel function
            hls_mod = build(funcs=[func])
            return hls_mod(*args, **kwargs)

        wrapper.mappings = func.mappings
        wrapper.shared_stateful = shared_stateful
        return wrapper

    return actual_decorator


def _build_manifest_top_arguments(
    source_arguments, realized_names, realized_directions, direction_map
):
    """The top interface as the compiler realized it, for the ASIC manifest.

    A region's arguments are not necessarily emitted in the order they were
    declared (``docs/source/developer/pitfalls.rst``), and the direction of
    each one is a fact about the body, not the declaration -- so the manifest
    records the *realized* order and the *analyzed* direction, and finds each
    argument's shape and dtype by name rather than by position. Getting this
    wrong is silent: the flow's testbench generator checks the frozen
    workload's ``call_signature`` against this order and would bind vectors to
    the wrong ports.
    """
    by_name = {}
    for argument in source_arguments:
        by_name.setdefault(getattr(argument, "top_name", None), argument)
        by_name.setdefault(getattr(argument, "name", None), argument)
    arguments = []
    for ordinal, (name, direction) in enumerate(
        zip(realized_names, realized_directions)
    ):
        argument = by_name.get(name)
        if argument is None:
            raise RuntimeError(f"realized top argument {name!r} has no declaration")
        arguments.append(
            {
                "ordinal": ordinal,
                "name": getattr(argument, "name", name),
                "shape": list(getattr(argument, "shape", ()) or ()),
                "type": str(getattr(argument, "dtype", "")),
                "direction": direction_map.get(direction, direction),
            }
        )
    return arguments


def _emit_asic_manifest(func, s, project, target, configs):
    """Write the ``pre_hls`` manifest when ``configs`` asks for one.

    The flow's compilation node passes ``configs["asic_manifest"]`` into
    ``build()`` and then expects the manifest beside the project. It is written
    here, from the schedule that is about to be handed to the backend, so what
    the flow plans against and what HLS compiles are the same architecture.
    """
    from .backend import asic_manifest  # noqa: PLC0415  -- one direction

    requested = asic_manifest.options(configs)
    if requested is None:
        return None
    backend = {
        "vitis_hls": "vitis",
        "catapult": "catapult",
        "systemc": "systemc",
    }.get(target)
    if backend is None:
        raise RuntimeError(
            f"asic_manifest is not defined for target {target!r}; "
            "supported: vitis_hls, catapult, systemc"
        )
    directions = analyze_arg_load_store(s.module)[s.top_func_name]
    source_arguments = s.func_args[s.top_func_name]
    realized_names = [
        getattr(argument, "top_name", getattr(argument, "name", None))
        for argument in source_arguments
    ]
    frequency = (configs or {}).get("frequency")
    manifest = asic_manifest.collect(
        s.module,
        s.top_func_name,
        top_arguments=_build_manifest_top_arguments(
            source_arguments,
            realized_names,
            directions,
            asic_manifest.DIRECTION_MAP,
        ),
        mappings=getattr(func, "mappings", None),
        backend=backend,
        clock_period_ns=(1000.0 / frequency) if frequency else None,
    )
    asic_manifest.write(
        manifest,
        project,
        requested["path"],
        debug_dir=requested["debug_dir"] if requested["debug_artifacts"] else None,
        module=s.module,
    )
    return manifest


def df_primitive_default(s):
    df_pipeline(s.module, rewind=True)


def customize(
    func,
    enable_tensor=False,
    opt_default=False,
    capture_dataflow_audit=False,
    pid_generalization_policy=None,
):
    global_vars = get_global_vars(func)
    s = _customize(
        func,
        global_vars=global_vars,
        enable_tensor=enable_tensor,
        capture_dataflow_audit=capture_dataflow_audit,
        pid_generalization_policy=pid_generalization_policy,
    )
    stream_info = move_stream_to_interface(s)
    s = _build_top(
        s, stream_info, shared_stateful=getattr(func, "shared_stateful", None)
    )

    if opt_default:
        df_primitive_default(s)

    return s


# pylint: disable=too-many-arguments
def build(
    func,
    target="vitis_hls",
    mode="csim",
    project="top.prj",
    configs=None,
    wrap_io=True,
    enable_tensor=False,
    mapping_primitives: list[tuple[str, list]] = None,
    profile=False,
    warmup=20,
    num_iters=100,
    trace: list[tuple[str, tuple[int, ...]]] = None,
    trace_size: int = 4096,
    device_type: Union[str, None] = None,
):
    project = os.path.abspath(os.path.expanduser(project))
    assert not profile or target == "aie", "Profiling is only supported for AIE target"
    assert (
        trace is None or target == "aie"
    ), "Trace profiling is only supported for AIE target"

    if target == "aie":
        global_vars = get_global_vars(func)
        # [NOTE]: set unroll = False to improve compilation efficiency
        s: Schedule = _customize(
            func,
            global_vars=global_vars,
            enable_tensor=False,
            unroll=False,
            typing_rule_set="cpp-style",
        )
        from .backend.rtl import RTLModule

        for lib in s.ext_libs:
            if isinstance(lib, RTLModule):
                lib.validate_target(target)
        stream_info, stream_types_dict, extra_stream_info = move_stream_to_interface(
            s, with_stream_type=True, with_extra_info=True, unroll=False
        )
        s = _build_top(s, stream_info, True, getattr(func, "shared_stateful", None))
        aie_mod = AIE_MLIRModule(
            s.module,
            s.top_func_name,
            s.func_args,
            project,
            stream_info,
            stream_types_dict,
            s.ext_libs,
            s.func_instances,
            extra_stream_info=extra_stream_info,
        )
        if device_type is None:
            if os.getenv("NPU2") == "1":
                device_type = "npu2"
            else:
                device_type = "npu1_4col"
        aie_mod.build(
            device_type=device_type,
            mapping_primitives=mapping_primitives,
            profile=profile,
            warmup=warmup,
            num_iters=num_iters,
            trace=trace,
            trace_size=trace_size,
        )
        return aie_mod

    if target == "simulator":
        s = customize(func)
        # Wire and Channel are SystemC-flow links (docs/source/backends/systemc.rst);
        # the simulator has no lowering for them and failed inside the
        # ExecutionEngine with an opaque "missing LLVMTranslationDialectInterface".
        # A `comb` port (README D-13) is a Wire, so it is refused here too: the
        # simulator is untimed and could only run it as an ordinary value.
        mod_str = str(s.module)
        for kind in ("!allo.wire", "!allo.channel"):
            if kind in mod_str:
                raise NotImplementedError(
                    f"{kind} links are only supported by the SystemC backend "
                    '(target="systemc"); the simulator has no wire/channel '
                    "semantics. Use Stream links on the simulator."
                )
        return LLVMOMPModule(s.module, s.top_func_name, s.ext_libs)
    # FPGA backend (vitis_hls, vivado_hls, tapa, ihls)
    from .backend import asic_manifest  # noqa: PLC0415

    build_configs = configs or {}
    pid_generalization_policy = None
    if build_configs.get("generalize_pid_specializations", False):
        pid_generalization_policy = build_configs.get(
            "pid_generalization_policy", "identity_only"
        )
    s = customize(
        func,
        enable_tensor=enable_tensor,
        capture_dataflow_audit=asic_manifest.options(configs) is not None,
        pid_generalization_policy=pid_generalization_policy,
    )
    # Before the backend runs: the architecture this build is about to compile,
    # for `allo/backend/asic`'s AAAH nodes. No-op unless `configs` asks.
    _emit_asic_manifest(func, s, project, target, configs)
    hls_mod = s.build(
        target=target,
        mode=mode,
        project=project,
        configs=configs,
        wrap_io=wrap_io,
    )
    return hls_mod
