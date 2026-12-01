# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cycle-count TinyTPU-isa on ONE fixed hardware build, sweeping the workload.

`tinytpu_isa` is synthesized once. Each shape is a different instruction stream
run on that same RTL, which is what makes the numbers comparable to Gemmini's:
`allo_cmp.c` runs every shape on one elaboration too, with `A[MAXDIM][MAXDIM]`
and MAXDIM as the stride.

Vitis `cosim_design` runs one testbench per invocation, so the sweep works by
emitting one `tb_<shape>.cpp` per shape into the *same* project and re-running
`cosim_design` -- `csynth_design` runs once, so the hardware really is built
once and the RTL under test is identical for every shape.

Why cosim rather than the synthesis report: the loop bounds are now runtime
data (that is what makes the design workload-independent), so csynth can only
report a worst-case bound. See docs/source/designs/tinytpu_isa.rst.

TWO TESTBENCH MODES -- which one you ran decides what a PASS means:

  * `TPU_TB` unset (the DEFAULT, and the only mode the published cycle counts
    175 / 265 / 421 / 482 / 674 come from): one GEMM call per shape, operands
    in [-4, 4] from seed 0 -- the distribution Gemmini's `allo_cmp.c` fills,
    kept so the comparison is like for like -- `C` zeroed, and only the
    `M x N` region compared. It is a PERFORMANCE testbench. It cannot see a
    narrowed accumulator (a T-deep partial sum of [-4, 4] fits in 9 bits), a
    wrong clip boundary, a unit ignoring a field GEMM never varies, a design
    that relies on `C` arriving zeroed, or state left by an earlier call.
  * `TPU_TB=stress`: a CORRECTNESS testbench on the same RTL. Per shape it
    calls the kernel several times in one simulation -- corner operands
    ({-128, -127, -1, 0, 1, 126, 127}), uniform full-range int8, a directed
    case whose results sit exactly on the clip and ReLU boundaries, a mid
    range, `isa_dsl.vector_program`, and `isa_dsl.ar_distance_program` at
    the accumulator's distance contract (a case only RTL can fail: every
    simulator ignores the dependence pragma) -- each with `C` prefilled with random
    bytes and the WHOLE of `C` compared against `isa_ref`/numpy, so the
    region must be exact and everything outside it untouched. The calls share
    one RTL instance, so each sees the `spad`/`vr`/`ar` the previous left.
    Its cycle column is the minimum over those calls; it is not the headline.
    Each per-case line appears twice: cosim runs the testbench once in C, then
    again against the RTL; the summary line is the RTL's.

The functional equivalent of `TPU_TB=stress` is `stress_isa.py` (seconds, on
Allo's simulator); run that first. This mode is for what only RTL can show.

Three toolchain fixes are needed and are applied here:
  * a real C++ testbench -- `df.build(mode=...)` handles only csim/csyn and the
    emitted `host.cpp` is an OpenCL/XRT host;
  * `-B/usr/bin` -- Vitis 2023.2's binutils 2.37 cannot read this system's
    glibc (`unknown type [0x13] section '.relr.dyn'`), so both links fail;
  * explicit `m_axi` depths, which cosim requires and Allo does not emit.
"""

import os
import re
import signal
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                "..", "..")))
from allo import hostenv  # noqa: E402
from allo.dataflow import customize  # noqa: E402
from examples.tinytpu.microarch_isa import (  # noqa: E402
    tinytpu_isa, assemble, schedule, MAXDIM, T, IMEM_SIZE,
)
from examples.tinytpu.isa_dsl import gemm_program  # noqa: E402

# Vitis HLS's settings script: host key XILINX_VITIS_HLS (allo/hostenv.py;
# ~/.config/allo/host.env, else $XILINX_HLS, else /opt/xilinx/Vitis_HLS/<2023.2>).
VITIS = os.path.join(hostenv.get("XILINX_VITIS_HLS", ""), "settings64.sh")


def _ld_version(ld):
    """`(major, minor)` of a GNU ld, or None."""
    try:
        head = subprocess.run([ld, "--version"], capture_output=True,
                              text=True, check=False).stdout.split("\n")[0]
        m = re.search(r"(\d+)\.(\d+)", head)
        return (int(m.group(1)), int(m.group(2))) if m else None
    except OSError:
        return None


def linker_dir():
    """The directory `cosim_design -ldflags "-B..."` takes its linker from.

    Vitis 2023.2's own binutils 2.37 cannot read a newer glibc (the
    `.relr.dyn` failure above), so the link is pointed at the host's
    `/usr/bin` -- a 2.42 ld on ace-01. On zhang-21 `/usr/bin/ld` is 2.30 and
    cannot read the compressed `.debug_info` Vitis's gcc emits (`unable to
    initialize decompress status for section .debug_info`), so there the
    `allo` conda env's binutils (2.44, `x86_64-conda-linux-gnu-ld`) is linked
    as `ld` into a scratch directory and `-B` points at that. The rule: the
    system linker when it is at least 2.37 (what Vitis itself bundles),
    else the env's; `TPU_LD_DIR` names a directory with an `ld` and
    overrides both. `dev/toolchains.rst`.
    """
    chosen = os.environ.get("TPU_LD_DIR")
    if chosen:
        return chosen
    system = _ld_version("/usr/bin/ld")
    if system is not None and system >= (2, 37):
        return "/usr/bin"
    conda_ld = os.path.join(os.environ.get("CONDA_PREFIX", ""), "bin",
                            "x86_64-conda-linux-gnu-ld")
    if not os.path.exists(conda_ld):
        return "/usr/bin"
    d = os.path.join(tempfile.gettempdir(), f"tinytpu_ld_{os.getuid()}")
    os.makedirs(d, exist_ok=True)
    link = os.path.join(d, "ld")
    if os.path.islink(link) and os.readlink(link) != conda_ld:
        os.remove(link)
    if not os.path.exists(link):
        os.symlink(conda_ld, link)
    return d


LDFLAGS = "-B" + linker_dir()
from examples.tinytpu.shapes import SHAPES as _ALL  # noqa: E402
# Only shapes the built array can express: every dimension must be a multiple
# of T, since one vmatpush-equivalent is a whole packed word of T lanes.
SHAPES = [s for s in _ALL if all(d % T == 0 for d in s)]
if os.environ.get("TPU_SHAPES"):        # e.g. TPU_SHAPES=4x4x4,16x16x16
    # Any shape the build can express, not only the five scored ones.
    SHAPES = [tuple(int(x) for x in t.split("x"))
              for t in os.environ["TPU_SHAPES"].split(",")]
    for _s in SHAPES:
        assert all(d % T == 0 and d <= MAXDIM for d in _s), (
            f"TPU_SHAPES: {_s} is not a multiple of T={T} within MAXDIM={MAXDIM}")

TB_MODE = os.environ.get("TPU_TB", "default")   # "default" or "stress"; see top
assert TB_MODE in ("default", "stress"), f"TPU_TB={TB_MODE!r}"
# Where the Vitis project goes. Default: next to this file, whatever the cwd.
PRJ = os.path.abspath(os.environ.get(
    "TPU_PRJ", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "isa_sweep.prj")))

# Memory-model knobs, for asking how much of the result is an ideal AXI slave.
# `-m_axi_latency` is the read latency HLS schedules against (DEFAULT 0, i.e. a
# memory that answers immediately); `-random_stall` makes cosim stall the
# top-level interfaces at random instead of never.
AXI_LATENCY = os.environ.get("TPU_AXI_LATENCY", "")
RANDOM_STALL = os.environ.get("TPU_RANDOM_STALL", "") == "1"


def vectors(M, K, N, relu=False, seed=0, prog=None):
    rng = np.random.default_rng(seed)
    A = rng.integers(-4, 5, (MAXDIM, MAXDIM)).astype(np.int8)
    B = rng.integers(-4, 5, (MAXDIM, MAXDIM)).astype(np.int8)
    words = assemble(gemm_program(M, K, N, relu) if prog is None else prog)
    imem = np.zeros(IMEM_SIZE, np.uint64)
    imem[: len(words)] = np.array(words, np.uint64)
    gold = A[:M, :K].astype(np.int64) @ B[:K, :N].astype(np.int64)
    if relu:
        gold = np.maximum(gold, 0)
    return imem, A, B, np.clip(gold, -128, 127).astype(np.int8), len(words)


def carr(name, vals, ctype):
    # `alignas(64)` is not cosmetic: the kernel is emitted with
    # `align_value(64)` on its pointers, which is a PROMISE to Vitis. On real
    # hardware XRT buffers are 4 KB aligned so it holds for free; in cosim the
    # testbench is the host, so it has to keep the promise itself.
    return f"static alignas(64) {ctype} {name}[{len(vals)}] = {{" + \
           ", ".join(str(int(v)) for v in vals) + "};\n"


def testbench(M, K, N, relu=False, prog=None):
    imem, A, B, gold, _ = vectors(M, K, N, relu, prog=prog)
    body = f"""
int main() {{
  for (int i = 0; i < {MAXDIM * MAXDIM}; i++) C[i] = 0;
  tinytpu_isa(imem, A, B, C);
  int bad = 0;
  for (int i = 0; i < {M}; i++)
    for (int j = 0; j < {N}; j++)
      if (C[i * {MAXDIM} + j] != gold[i * {N} + j]) bad++;
  printf("TB {M}x{K}x{N} mismatches = %d / {M * N}\\n", bad);
  return bad == 0 ? 0 : 1;
}}
"""
    src = ["#include <cstdio>\n#include <cstdint>\n",
           'extern "C" void tinytpu_isa(uint64_t *, int8_t *, int8_t *, int8_t *);\n',
           carr("imem", imem, "uint64_t"),
           carr("A", A.reshape(-1), "int8_t"),
           carr("B", B.reshape(-1), "int8_t"),
           carr("gold", gold.reshape(-1), "int8_t"),
           f"static alignas(64) int8_t C[{MAXDIM * MAXDIM}];\n",
           body]
    return "".join(src)


def stress_testbench(M, K, N):
    """`TPU_TB=stress`: several calls on one RTL instance, whole `C` checked.
    The cases are the ones `stress_isa.py` runs for the scored shapes."""
    from examples.tinytpu import isa_ref
    from examples.tinytpu.isa_dsl import (
        vector_program, ar_distance_program)
    from examples.tinytpu.microarch_isa import AR_RAW_DIST
    from examples.tinytpu.stress_isa import (
        operands, boundary_operands, gemm_gold)
    crng = np.random.default_rng(4321 + M * 10000 + K * 100 + N)
    cases = []
    for i, (dist, relu) in enumerate((("corner", False), ("full", True),
                                      ("boundary", False), ("mid", True))):
        seed = 900 + i
        A, B = (boundary_operands(M, K, N, seed) if dist == "boundary"
                else operands(dist, seed))
        C0 = crng.integers(-128, 128, MAXDIM * MAXDIM).astype(np.int8)
        prog = gemm_program(M, K, N, relu)
        gold = gemm_gold(A, B, M, K, N, relu, C0)
        assert (isa_ref.run(prog, A, B, C0) == gold).all()
        cases.append((f"gemm{'.relu' if relu else ''} {dist}", prog, A, B, C0, gold))
    A, B = operands("full", 950)
    C0 = crng.integers(-128, 128, MAXDIM * MAXDIM).astype(np.int8)
    prog = vector_program(8)
    cases.append(("vector_program(8) full", prog, A, B, C0,
                  isa_ref.run(prog, A, B, C0)))
    # The accumulator's dependence claim, at the edge of the contract that
    # makes it true: every `ar` read exactly AR_RAW_DIST iterations after its
    # write. Only the RTL can fail this; every simulator ignores the pragma.
    A, B = operands("full", 951)
    C0 = crng.integers(-128, 128, MAXDIM * MAXDIM).astype(np.int8)
    prog = ar_distance_program(AR_RAW_DIST)
    cases.append((f"ar_distance({AR_RAW_DIST}) full", prog, A, B, C0,
                  isa_ref.run(prog, A, B, C0)))

    src = ["#include <cstdio>\n#include <cstdint>\n",
           'extern "C" void tinytpu_isa(uint64_t *, int8_t *, int8_t *, int8_t *);\n',
           f"static alignas(64) int8_t C[{MAXDIM * MAXDIM}];\n"]
    calls = []
    for i, (name, prog, A, B, C0, gold) in enumerate(cases):
        words = assemble(prog)
        imem = np.zeros(IMEM_SIZE, np.uint64)
        imem[: len(words)] = np.array(words, np.uint64)
        src += [carr(f"imem{i}", imem, "uint64_t"),
                carr(f"A{i}", A.reshape(-1), "int8_t"),
                carr(f"B{i}", B.reshape(-1), "int8_t"),
                carr(f"C0_{i}", C0, "int8_t"),
                carr(f"gold{i}", gold, "int8_t")]
        calls.append(f"""
  for (int i = 0; i < {MAXDIM * MAXDIM}; i++) C[i] = C0_{i}[i];
  tinytpu_isa(imem{i}, A{i}, B{i}, C);
  n_in = n_out = 0;
  for (int i = 0; i < {MAXDIM}; i++)
    for (int j = 0; j < {MAXDIM}; j++)
      if (C[i * {MAXDIM} + j] != gold{i}[i * {MAXDIM} + j]) {{
        if ({'i < %d && j < %d' % (M, N) if name.startswith('gemm') else '1'}) n_in++; else n_out++;
      }}
  printf("TB {M}x{K}x{N} case {i} {name:24s} wrong = %d, clobbered outside = %d\\n", n_in, n_out);
  bad += n_in + n_out;""")
    src.append("int main() {\n  int bad = 0, n_in, n_out;" + "".join(calls) + f"""
  printf("TB {M}x{K}x{N} stress mismatches = %d over {len(cases)} calls\\n", bad);
  return bad == 0 ? 0 : 1;
}}
""")
    return "".join(src)


def patch_axi_depths(prj):
    """Cosim needs to know how much memory sits behind each m_axi port."""
    depths = [IMEM_SIZE, MAXDIM * MAXDIM, MAXDIM * MAXDIM, MAXDIM * MAXDIM]
    path = os.path.join(prj, "kernel.cpp")
    src = open(path).read()
    # Allo's vitis.py emits `depth=<static element count>` itself since PR #48;
    # replace it rather than append a second `depth=` (same values here).
    def sub(m):
        i = int(m.group(2))
        return f"{m.group(1)} depth={depths[i]}" if i < len(depths) else m.group(0)
    out, n = re.subn(
        r"(#pragma HLS interface m_axi port=\w+ offset=slave bundle=gmem(\d+))"
        r"(?: depth=\d+)?",
        sub, src)
    assert n == len(depths), f"patched {n} m_axi pragmas, expected {len(depths)}"
    open(path, "w").write(out)


_LAT = f"config_interface -m_axi_latency {AXI_LATENCY}" if AXI_LATENCY else ""
TCL_SYN = """open_project out.prj -reset
open_solution -reset solution1 -flow_target vivado
set_top tinytpu_isa
add_files kernel.cpp
add_files -tb tb.cpp -cflags "-std=gnu++0x"
set_part {xcu280-fsvh2892-2L-e}
create_clock -period 3.33
config_interface -m_axi_max_widen_bitwidth 512
%s
csynth_design
exit
""" % _LAT

TCL_COSIM = """open_project out.prj
open_solution solution1
set_top tinytpu_isa
cosim_design -trace_level none -rtl verilog -ldflags "%s"%s
exit
""" % (LDFLAGS, " -random_stall" if RANDOM_STALL else "")


# A cosim that does not complete (limitations item 24) otherwise runs until
# somebody notices: one burned 29 hours for 28 seconds of CPU. 0 is the
# default, so nothing already published changes; set it when measuring a shape
# that might hang. `vitis_hls` is started in its OWN SESSION and killed as a
# PROCESS GROUP, because killing `vitis_hls` alone leaves `xsimk` holding a
# core -- one survived its parent by 32 minutes
# (tests/limits/item24_cosim_small_programs_complete.py). The name is shared
# with act/measure.py deliberately: one variable bounds every cosim here.
COSIM_TIMEOUT = int(os.environ.get("ACT_COSIM_TIMEOUT", 0))


def vitis(prj, tcl, log, bound=None):
    open(os.path.join(prj, "run.tcl"), "w").write(tcl)
    with open(os.path.join(prj, log), "w") as f:
        p = subprocess.Popen(
            ["bash", "-lc",
             f"source {VITIS} && cd {prj} && vitis_hls -f run.tcl"],
            stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            p.communicate(timeout=(bound or None))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except OSError:
                pass
            p.wait()
    if p.returncode is not None and p.returncode < 0:
        open(os.path.join(prj, log), "a").write(
            f"\n*** KILLED by cosim.py after {bound}s "
            f"(ACT_COSIM_TIMEOUT) -- did NOT complete ***\n")
    return open(os.path.join(prj, log), errors="replace").read()


def cycles(prj):
    rpt = os.path.join(prj, "out.prj/solution1/sim/report/tinytpu_isa_cosim.rpt")
    if not os.path.exists(rpt):
        return None
    for line in open(rpt):
        if "Verilog" in line and "Pass" in line:
            n = re.findall(r"\d+", line)
            if n:
                return int(n[0])
    return None


def main():
    prj = PRJ
    tb = stress_testbench if TB_MODE == "stress" else testbench
    print(f"TinyTPU-isa: ONE build -- {T}x{T} array, MAXDIM={MAXDIM}; "
          f"sweeping {len(SHAPES)} shapes as data; testbench={TB_MODE}"
          + ("" if TB_MODE == "default" else
             " (correctness mode: cycles are NOT the published numbers)"))

    s = customize(tinytpu_isa)
    schedule(s)
    # `wrap_io=False` is the build: the units address `m_axi` themselves, so
    # each bursts exactly what its program names. `wrap_io=True` hoists every
    # argument into a local buffer first and is slower at all five shapes.
    # MEASURED NEGATIVE: the one measurement that made this look like a trade
    # was an artefact of an access pattern the design no longer has -- entry 3
    # of dev/records/tinytpu/measured_negatives.rst, with both sets of figures.
    # `TPU_WRAP=1` still builds the hoisted variant for comparison.
    s.build(target="vitis_hls", mode="csyn", project=prj,
            wrap_io=(os.environ.get("TPU_WRAP", "0") == "1"),
            configs={"align_value": 64})
    patch_axi_depths(prj)
    open(os.path.join(prj, "tb.cpp"), "w").write(tb(*SHAPES[0]))
    print("  synthesizing once ...", flush=True)
    vitis(prj, TCL_SYN, "csynth.log")

    results, ok = {}, True
    for (M, K, N) in SHAPES:
        open(os.path.join(prj, "tb.cpp"), "w").write(tb(M, K, N))
        # A stale report from the previous shape must not be read as this one's.
        rpt = os.path.join(prj, "out.prj/solution1/sim/report/tinytpu_isa_cosim.rpt")
        if os.path.exists(rpt):
            os.remove(rpt)
        text = vitis(prj, TCL_COSIM, f"cosim_{M}x{K}x{N}.log",
                     bound=COSIM_TIMEOUT)
        mm = [l.strip() for l in text.splitlines() if "mismatches" in l]
        n = cycles(prj)
        results[(M, K, N)] = n
        good = (n is not None and bool(mm)
                and re.search(r"mismatches = 0\b", mm[-1]) is not None)
        ok &= good
        if TB_MODE == "stress":
            for l in text.splitlines():
                if l.startswith("TB ") and " case " in l:
                    print("    " + l.strip())
        tag = mm[-1] if mm else "no TB line"
        print(f"  {M:2d}x{K:2d}x{N:2d}  cycles={n}   {tag}"
              + ("" if good else "   <-- FAIL"), flush=True)
    print("\n  shape      cycles" + ("   (min over the stress calls)"
                                    if TB_MODE == "stress" else ""))
    for k, v in results.items():
        print(f"  {k[0]:2d}x{k[1]:2d}x{k[2]:2d}   {v}")
    print("  COSIM " + ("OK" if ok else "FAILED")
          + f" (testbench={TB_MODE})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
