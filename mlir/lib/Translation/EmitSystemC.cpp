/*
 * Copyright Allo authors. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * SystemC / Catapult-HLS backend. Based on EmitCatapultHLS.cpp; subclasses the Vivado
 * emitter so loop/arith/memref emission is reused. Only the module/thread structure and
 * the MatchLib Connections links are SystemC-specific.
 *
 *   Stream[T,depth] -> Connections::Fifo (AlloFifoC) ; put/get -> Push/Pop
 *   Channel / Wire  -> Connections::Combinational / sc_signal
 *   @df.kernel      -> SC_MODULE + SC_THREAD(run)
 *   @df.region/top  -> wiring SC_MODULE (channel members + kernel instances + port binds)
 */

#include "allo/Translation/EmitSystemC.h"
#include "allo/Dialect/AlloDialect.h"
#include "allo/Dialect/AlloOps.h"
#include "allo/Dialect/Visitor.h"
#include "allo/Translation/EmitVivadoHLS.h" // reuse the Vhls emitter base
#include "allo/Translation/EmitCatapultHLS.h" // reuse Catapult's ac_int type map
#include "allo/Translation/Utils.h"
#include "allo/Support/Utils.h" // getLayoutMap, isFullyPartitioned
#include "llvm/ADT/SetVector.h"  // SmallSetVector: dedupe external IP headers
#include "llvm/ADT/StringSet.h"  // statefulKernels: csim state persistence
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Tools/mlir-translate/Translation.h"
#include "llvm/Support/raw_ostream.h"
#include <set>
#include <cstdlib> // std::atoi (wideIntWidth)

using namespace mlir;
using namespace allo;

// TODO: REVISIT — audit comments against the code before trusting them. Several
// "not supported / not yet / errored" claims here were STALE (as of 2026-08: empty()/full()
// "not synthesizable", the wide-word ">64 accidentally worked", and memory-port store
// "'o'/'b' not yet" were all false). When you touch a path, update its comment.

//===----------------------------------------------------------------------===//
// Helper functions (file-local): type names, signedness, channel protocol, reset,
// memory-port sizing.
//===----------------------------------------------------------------------===//

// C++ type name for an SC interface (port / channel). Mirrors the Vhls emitter's
// getTypeName so port types match the reused body: i8/16/32/64 -> (u)intN_t, other
// widths -> ap_(u)int<N> (aliased to ac_int in the header), f16 -> half, f32 -> float,
// fixed -> ap_(u)fixed.
static SmallString<32> getSCTypeName(Type valType) {
  // For integers WIDER than 64 bits, use the ap_int shim (an ac_int subclass,
  // defined in the preamble) rather than a plain ac_int: ac_int omits the
  // implicit >64-bit narrowing to a native int (e.g. `int x = <ac_int<66>>`),
  // which the shim provides via operator long long(). (<=64-bit and non-integer
  // types get Catapult-native ac_int/ac_fixed/ac_ieee_float from the shared map.
  // Under __SYNTHESIS__ the shim is a plain ac_int alias, so RTL is unaffected.)
  Type scalar = valType;
  if (auto st = llvm::dyn_cast<ShapedType>(scalar))
    scalar = st.getElementType();
  if (auto it = llvm::dyn_cast<IntegerType>(scalar)) {
    if (it.getWidth() > 64) {
      bool uns =
          it.getSignedness() == IntegerType::SignednessSemantics::Unsigned;
      return SmallString<32>((uns ? "ap_uint<" : "ap_int<") +
                             std::to_string(it.getWidth()) + ">");
    }
  }
  // Delegate to the shared Catapult type mapping so the SystemC flow emits
  // Catapult-native ac_int/ac_fixed/ac_ieee_float<binary32>.
  return SmallString<32>(allo::getCatapultTypeName(valType).str());
}

// A stream/channel/wire/memory link's element UNSIGNEDNESS is not in its MLIR base
// type -- allo builds that signless (i22), and carries the sign as an `unsigned`
// attr instead: on the *construct* op (top level, builder.py sets it for UInt) and
// on every put/get/load/store *user* op (kernel level). Locals recover it via
// fixUnsignedType(hasAttr("unsigned")); a link payload type has no such op inline,
// so recover it here from the defining construct or any user. (Without this every
// UInt payload emits as ac_int<W,true> -> signed, breaking csim of UInt designs.)
static bool linkPayloadUnsigned(Value linkVal) {
  // A function argument (a kernel's port, a region's boundary array) has no
  // defining op, and its users need not be tagged: stores carry no `unsigned`
  // attr, and a region's arguments are only passed on to calls. Its sign is in
  // the function's `itypes` string, as the HLS emitters read it. Without this
  // a UInt kernel's write port and every UInt top-level port emitted signed,
  // so In<ac_int<16,false>> was bound to In<ac_int<16,true>> and g++ failed.
  if (auto barg = llvm::dyn_cast<BlockArgument>(linkVal))
    if (auto f = llvm::dyn_cast_or_null<func::FuncOp>(
            barg.getOwner()->getParentOp()))
      if (barg.getOwner() == &f.getBody().front())
        if (auto it = f->getAttrOfType<StringAttr>("itypes")) {
          StringRef s = it.getValue();
          if (barg.getArgNumber() < s.size() && s[barg.getArgNumber()] == 'u')
            return true;
        }
  if (Operation *def = linkVal.getDefiningOp())
    if (def->hasAttr("unsigned"))
      return true;
  for (Operation *user : linkVal.getUsers())
    if (user->hasAttr("unsigned"))
      return true;
  return false;
}

// Payload type for a Connections stream/channel/wire (or a memory port). These go
// through the marshaller (Wrapped<T> needs T::width + T::Marshall), which ships
// specializations only for SOME native integers -- `short`/`int`/`long` have them
// but `signed char` (int8_t) does NOT, so an int8 payload fails to synthesize
// (marshaller.h:203, CRD-276). ac_int<W> always carries the marshaller interface, so
// emit EVERY <=64 bit integer payload as ac_int<W> (uniform, a no-op for cosim
// bit-width). `isUnsigned` comes from linkPayloadUnsigned (the base type is signless,
// so its own signedness can't be trusted). Wider ints keep the ap_int/ap_uint shim
// (an ac_int subclass, marshaller-compatible); non-integers marshal as-is.
static SmallString<32> getStreamPayloadTypeName(Type valType, bool isUnsigned) {
  Type scalar = valType;
  if (auto st = llvm::dyn_cast<ShapedType>(scalar))
    scalar = st.getElementType();
  if (auto it = llvm::dyn_cast<IntegerType>(scalar)) {
    bool uns = isUnsigned ||
               it.getSignedness() == IntegerType::SignednessSemantics::Unsigned;
    if (it.getWidth() <= 64)
      return SmallString<32>("ac_int<" + std::to_string(it.getWidth()) + ", " +
                             (uns ? "false" : "true") + ">");
    return SmallString<32>((uns ? "ap_uint<" : "ap_int<") +
                           std::to_string(it.getWidth()) + ">");
  }
  return getSCTypeName(valType);
}

// A float element type as the testbench spells it. The tb's data files carry
// floats as raw IEEE bits (allo/backend/systemc.py writes and reads them).
static bool isFloatCType(const std::string &t) {
  return t == "half" || t == "double" || t == "ac::bfloat16" ||
         t.find("ieee_float") != std::string::npos;
}

// How the tb moves an element type through its data files:
//   'a' an ac_int / ap_int / ap_uint of ANY width: decimal text by digit
//       arithmetic on the ac_int itself (_rdwide/_wrwide). `long long` is wrong
//       for these twice over: a plain ac_int above 64 bits has no conversion to
//       it under __SYNTHESIS__ (Catapult CRD-413, S7), and `>> long long` of a
//       64-bit value >= 2^63 overflows, stores LLONG_MAX and sets failbit, which
//       sticks: every later value of that file was lost (S8).
//   'u' a native unsigned (uintN_t / bool): unsigned long long;
//   's' a native signed: long long;  'f' a float (raw bits, see _fbits).
static char tbIntKind(const std::string &t) {
  if (isFloatCType(t))
    return 'f';
  size_t lt = t.find('<');
  if (lt != std::string::npos) {
    std::string head = t.substr(0, lt);
    if (head == "ap_int" || head == "ap_uint" || head == "ac_int")
      return 'a';
  }
  if (t.rfind("uint", 0) == 0 || t.rfind("unsigned", 0) == 0 || t == "bool")
    return 'u';
  return 's';
}
// After `_f >> _v` / _rdwide: a value the tb could not read is an error, never
// a silent LLONG_MAX (S8).
static const char *TB_READ_CHECK =
    "if (_f.fail()) { std::cerr << \"TB: unreadable value in \" << _fn << \" at \" << f << std::endl; std::abort(); } ";

// A Channel's PROTOCOL picks genuinely different hardware, not a cosmetic label:
//   valid_ready -> Connections::Combinational<T>              (full handshake, back-pressure)
//   valid_only  -> raw sc_signal<T> _dat + sc_signal<bool> _vld  (no ready line)
// valid_only never refuses the producer (one-cycle valid pulse); if the consumer is not
// looking that cycle the datum is dropped -- by design, the cheaper link (no ready path or
// transactor, which a DSE cost model may prefer). So it is correct ONLY for lock-step or
// drop-tolerant consumers; it sits between valid_ready (safe at any timing) and Wire (no
// sync at all) -- a race SKIPS a datum rather than reading garbage.
static bool isValidOnlyChannel(Value v) {
  auto ct = llvm::dyn_cast<ChannelType>(v.getType());
  if (!ct)
    return false;
  return ct.getProtocol() == ChannelProtocol::ValidOnly;
}

// Reset style. Default = async (async_reset_signal_is), matching prior behavior.
// ALLO_SYNC_RESET set -> synchronous reset (reset_signal_is): lets the tool use
// plain / sync-reset flops on datapath registers instead of forcing an async-reset
// flop (DFFR) on every register + an async reset tree -- smaller area and cleaner
// DFT/timing on the ASIC path. Reset is held for several cycles by the tb, so the
// one-edge-later semantics of a sync reset are safe. Applies to emitted SC_THREADs
// and (via a string swap at emit) the device_header module templates.
static const char *alloResetFn() {
  static const bool sync = std::getenv("ALLO_SYNC_RESET") != nullptr;
  return sync ? "reset_signal_is" : "async_reset_signal_is";
}

// Address width for a memory of `total` elements: ceil(log2(total)), min 1.
static unsigned scAddrW(int64_t total) {
  unsigned w = 1;
  while ((int64_t(1) << w) < total) // 2^w
    w++;
  return w;
}

// Data width (bits) of a memory element type — used to size the packed request.
static unsigned scDataW(Type elt) {
  if (auto it = llvm::dyn_cast<IntegerType>(elt))
    return it.getWidth() < 1 ? 1 : it.getWidth();
  if (llvm::isa<BFloat16Type>(elt))
    return 16;
  if (llvm::isa<Float16Type>(elt))
    return 16;
  if (llvm::isa<Float64Type>(elt))
    return 64;
  return 32; // f32 / index / default
}

//===----------------------------------------------------------------------===//
// Hierarchy flattening (pre-pass).
// A @df.kernel body may invoke a `dataflow` SUB-REGION (or a delegating kernel
// that does). C++/HLS keeps such nesting as nested dataflow functions, but a
// SystemC kernel is an SC_THREAD and cannot structurally instantiate a
// sub-region. So before emitting we INLINE every call to a non-leaf callee into
// the top, transitively, until the top is a FLAT set of stream constructs +
// leaf-kernel calls (which emitTopModule already handles). A flat design has no
// non-leaf calls -> this is a no-op.
//===----------------------------------------------------------------------===//

// A leaf compute kernel: a df.kernel whose body calls no other kernel/sub-region
// (only compute + stream get/put, and possibly pure helper functions).
static bool callsKernelOrRegion(func::FuncOp f, ModuleOp m) {
  bool found = false;
  f.walk([&](func::CallOp c) {
    if (auto callee = m.lookupSymbol<func::FuncOp>(c.getCallee()))
      if (callee->hasAttr("df.kernel") || callee->hasAttr("dataflow"))
        found = true;
  });
  return found;
}
static bool isLeafKernel(func::FuncOp f, ModuleOp m) {
  return f->hasAttr("df.kernel") && !callsKernelOrRegion(f, m);
}

static void flattenHierarchy(ModuleOp module) {
  func::FuncOp top;
  for (auto f : module.getOps<func::FuncOp>())
    if (f->hasAttr("top"))
      top = f;
  if (!top)
    return;
  // Repeatedly inline every top-body call to a non-leaf callee, substituting the
  // callee's block args with the actual operands (clone carries the mapping to
  // cloned results, so inner stream/kernel operands are remapped correctly).
  bool changed = true;
  while (changed) {
    changed = false;
    SmallVector<func::CallOp> toInline;
    top.walk([&](func::CallOp call) {
      auto callee = module.lookupSymbol<func::FuncOp>(call.getCallee());
      if (callee && callee.getBlocks().size() == 1 &&
          !isLeafKernel(callee, module))
        toInline.push_back(call);
    });
    for (auto call : toInline) {
      auto callee = module.lookupSymbol<func::FuncOp>(call.getCallee());
      IRMapping map;
      for (auto pair : llvm::zip(callee.getArguments(), call.getOperands()))
        map.map(std::get<0>(pair), std::get<1>(pair));
      OpBuilder builder(call);
      for (auto &op : callee.front().without_terminator())
        builder.clone(op, map);
      call.erase();
      changed = true;
    }
  }
  // Erase the now-dead inlined funcs (delegating kernels + sub-regions); leaf
  // kernels + helpers stay (still referenced by the flattened top).
  bool erased = true;
  while (erased) {
    erased = false;
    for (auto f : llvm::make_early_inc_range(module.getOps<func::FuncOp>()))
      if (!f->hasAttr("top") && SymbolTable::symbolKnownUseEmpty(f, module)) {
        f.erase();
        erased = true;
      }
  }
}

//===----------------------------------------------------------------------===//
// External IP promotion (pre-pass).
// The frontend wraps an IP call in a @df.kernel, so the TOP calls the wrapper
// and the IP call sits one level down:
//     @top    { call @cpu_0(%s1, %s0) }
//     @cpu_0  { call @hl5(%arg1, %arg0) {sc_ports=...} ; return }
// But a kernel whose entire body is one IP call is not a kernel -- it is a
// placeholder for the instance. Rewrite the top to call the IP directly, so
// emitTopModule sees an IP call and INSTANTIATES it (see isIPCall) instead of
// emitting a thread that calls it as a function. A kernel that does anything
// else besides the call is left alone: it genuinely needs its thread.
//
// Runs BEFORE flattenHierarchy so that pass's dead-func sweep erases the
// orphaned wrapper. flattenHierarchy will not touch the IP itself: it only
// inlines callees with exactly one block, and an external func has none.
//===----------------------------------------------------------------------===//
static void promoteIPKernels(ModuleOp module) {
  func::FuncOp top;
  for (auto f : module.getOps<func::FuncOp>())
    if (f->hasAttr("top"))
      top = f;
  if (!top)
    return;
  SmallVector<func::CallOp> deadCalls;
  for (auto &op : top.front()) {
    auto call = llvm::dyn_cast<func::CallOp>(&op);
    if (!call)
      continue;
    auto callee = module.lookupSymbol<func::FuncOp>(call.getCallee());
    if (!callee || callee.isExternal() || !callee->hasAttr("df.kernel"))
      continue;
    // The body must be EXACTLY one call to an external IP, plus the terminator.
    func::CallOp inner;
    unsigned nOps = 0;
    for (auto &b : callee.front().without_terminator()) {
      nOps++;
      inner = llvm::dyn_cast<func::CallOp>(&b);
    }
    if (nOps != 1 || !inner || !inner->hasAttr("sc_ports"))
      continue;
    auto ipFn = module.lookupSymbol<func::FuncOp>(inner.getCallee());
    if (!ipFn || !ipFn.isExternal())
      continue;
    // Map each IP operand back through the wrapper's block args to the value the
    // TOP passed, so the IP binds the top's own channels. The two argument
    // orders differ -- the wrapper's follow the call site, the IP's follow its
    // own declaration -- so this remap is what keeps ports on the right streams.
    SmallVector<Value> args;
    bool ok = true;
    for (Value v : inner.getOperands()) {
      auto ba = llvm::dyn_cast<BlockArgument>(v);
      if (!ba || ba.getOwner() != &callee.front()) {
        ok = false;
        break;
      }
      args.push_back(call.getOperand(ba.getArgNumber()));
    }
    if (!ok)
      continue;
    OpBuilder builder(call);
    auto promoted = builder.create<func::CallOp>(
        call.getLoc(), TypeRange{}, inner.getCalleeAttr(), args);
    for (auto na : inner->getAttrs())
      if (na.getName() != "callee")
        promoted->setAttr(na.getName(), na.getValue());
    deadCalls.push_back(call);
  }
  for (auto c : deadCalls)
    c.erase();
}

//===----------------------------------------------------------------------===//
// SystemC emitter — subclass of CatapultModuleEmitter (reuses Vhls body emission).
//===----------------------------------------------------------------------===//

namespace {

// Re-parented onto CatapultModuleEmitter (instead of VhlsModuleEmitter) so the
// SystemC flow reuses Catapult-native codegen: ac_int/ac_fixed types AND the
// Catapult loop/design pragmas (#pragma hls_pipeline_init_interval / hls_unroll
// / hls_design) via the inherited emitLoopDirectives -- the base Vivado emitter
// would otherwise emit Xilinx "#pragma HLS ..." which Catapult ignores. This
// emitter's own overrides (SC_MODULE structure, Connections/sc_signal links,
// Pop/Push get-put, affine load/store) still win.
class SystemCModuleEmitter : public allo::CatapultModuleEmitter {
public:
  explicit SystemCModuleEmitter(AlloEmitterState &state)
      : allo::CatapultModuleEmitter(state) {
    // SystemC/Catapult-native flow: f16 constants -> explicit half(...) ctor.
    state.acFloatConstCtor = true;
    state.scfWhileWait = true; // clocked SC_THREADs: wait() per while iteration
  }

  void emitModule(ModuleOp module) override;

private:
  void emitKernelModule(func::FuncOp func); // @df.kernel -> SC_MODULE + SC_THREAD
  void emitTopModule(func::FuncOp func);    // @df.region/top -> wiring SC_MODULE

  // Connections: get/put emit .Pop()/.Push() instead of the base .read()/.write().
  void emitStreamGet(allo::StreamGetOp op) override;
  void emitStreamPut(allo::StreamPutOp op) override;
  void emitChannelGet(allo::ChannelGetOp op) override;
  void emitChannelPut(allo::ChannelPutOp op) override;
  void emitWireGet(allo::WireGetOp op) override;
  void emitWirePut(allo::WirePutOp op) override;
  void emitAffineYield(affine::AffineYieldOp op) override;

  // README D-12 / U4 D-6 (core-fixes-5): in a kernel that is NOT Wire-only (a
  // Stream, channel or array port), Catapult may spread one iteration's I/O over
  // several c-steps of the pipelined loop -- each `sc_out` write goes where its
  // handshake read went -- so the Wire outputs of ONE iteration reached their
  // readers on DIFFERENT edges (track D's `src`: `v1`-`v3.Pop()` in c-step 0,
  // `v0`, `v4`-`v7` in c-step 1; the IRAM's writer then ran one row ahead of its
  // reader, which looked like a write-first memory). Such a kernel's Wire puts
  // assign a shadow, and every shadow is written to its port once, at the end of
  // the iteration (the loop's yield), after the iteration's last handshake.
  struct WireDefer {
    Operation *loop = nullptr;       // the kernel's iteration loop (entry block)
    SmallVector<Value, 4> wires;     // the Wire out args it publishes
  };
  WireDefer wdefer;
  void planWireDefer(func::FuncOp func);
  bool wireDeferred(Value w) const {
    return wdefer.loop && llvm::is_contained(wdefer.wires, w) &&
           (combMode == CombMode::Normal || combMode == CombMode::Thread);
  }
  std::string wireShadow(Value w) { return "__wput_" + std::string(getName(w).str()); }

  // README D-13: a kernel's declared combinational outputs (`Wire[T, comb]`).
  // Each such port's cone becomes an SC_METHOD over SIGNAL storage; the clocked
  // thread keeps the stores, the other ports and its wait(). The plan is built
  // by planComb (which refuses what the method cannot be: a stream read, a store
  // of the same iteration, anything clocked) and consumed by emitKernelModule and
  // the load/store overrides through `combMode`.
  struct CombPlan {
    SmallVector<Value, 4> outPorts;         // comb sc_out args, in arg order
    SmallVector<Operation *, 32> coneOps;   // every op the SC_METHOD emits, in program order
    llvm::DenseSet<Operation *> coneSet;
    llvm::DenseSet<Operation *> threadDead; // cone ops the thread no longer needs (the puts + DCE)
    SmallVector<Value, 4> sensInputs;       // wire input args the cones read
    SmallVector<Value, 4> storageAllocs;    // kernel-local arrays read by a cone -> sc_signal members
    llvm::SmallVector<std::string, 4> storageGlobals; // @ Stateful globals read by a cone
    Block *body = nullptr;                  // the iteration block the cones live in
  };
  CombPlan comb;
  // README D-14: storage declared `@ Stateful(reset=False)` (`allo.unreset` on the
  // global). It is signal storage like comb storage, but its stores leave the
  // thread for a clock-edge SC_METHOD (`wr`) with no reset action -- the only
  // writer Catapult leaves unreset (u2_comb_wire_impl_2026-10-02.rst, F3 form f).
  struct UnresetPlan {
    llvm::SmallVector<std::string, 2> globals; // unreset globals this kernel touches
    llvm::DenseSet<Operation *> wrSet;         // ops the `wr` method emits
    Block *body = nullptr;                     // the iteration block holding the stores
    // README D-14, lowering extended (2026-10-08, U4 C2): in a kernel that is
    // not Wire-only (a Stream, channel or array port), one iteration is not one
    // clock edge, so the clock-edge `wr` method does not apply; the storage is
    // a plain module member the thread writes, with no reset action.
    bool member = false;
  };
  UnresetPlan unrst;
  enum class CombMode { Normal, Thread, Method, WriteMethod } combMode = CombMode::Normal;
  bool planComb(func::FuncOp func);
  bool planUnreset(func::FuncOp func);
  void unresetThreadDead();
  bool isCombStorage(Value memref);
  bool isCombStorageGlobal(memref::GlobalOp g);
  bool isUnresetGlobal(memref::GlobalOp g) {
    return llvm::is_contained(unrst.globals, g.getSymName().str());
  }
  // Unreset storage lowered as signal storage written by `wr` (Wire-only kernels).
  bool isUnresetSignalGlobal(memref::GlobalOp g) {
    return !unrst.member && isUnresetGlobal(g);
  }
  bool skipOp(Operation *op) override;
  void emitCombStorageLoad(Value result, bool isUnsigned, Value memref,
                           llvm::function_ref<void()> emitIdx);
  void emitCombStorageStore(Value memref, Value value,
                            llvm::function_ref<void()> emitIdx);
  // Non-blocking: try_get/try_put -> Connections .PopNB()/.PushNB() (fire-on-valid).
  // empty()/full() read a synchronous sideband signal, NOT In::Empty()/Out::Full() (which
  // track the port handshake, not the FIFO's logical occupancy) -- see emitStreamEmpty.
  void emitStreamTryGet(allo::StreamTryGetOp op) override;
  void emitStreamTryPut(allo::StreamTryPutOp op) override;
  void emitChannelTryGet(allo::ChannelTryGetOp op) override;
  void emitChannelTryPut(allo::ChannelTryPutOp op) override;
  void emitStreamEmpty(allo::StreamEmptyOp op) override;
  void emitStreamFlush(allo::StreamFlushOp op) override;
  // README D-25: per kernel, the flushable-stream ports it clears (`<port>_clr`
  // toggle outputs, `<port>_tog` thread registers), reset in the reset action.
  SmallVector<std::string, 2> flushPorts;
  void emitStreamFull(allo::StreamFullOp op) override;
  // Narrow a >64-bit ac_int to a native int/index with an explicit
  // .to_int64()/.to_uint64() (no implicit conversion under __SYNTHESIS__).
  void emitNarrowCastSuffix(Value src, Value dst) override;
  // float <-> float / int conversions through the _f* helpers in the header.
  bool emitCastExpr(Operation *op, Value src, Value dst) override;
  // max/min with both operands cast to the result type (a float literal mixed
  // with an ac_ieee_float operand otherwise fails template deduction).
  void emitMaxMin(Operation *op, const char *syntax) override;

  // Slice assignment (`A[pid, :] = v`) lowers to memref.subview + memref.copy. The base
  // emits the subview as a POINTER into the array (`T *v2 = &v0[0][0];`) -- but a
  // memory-port array is PINS, there is no array to point into. So record the subview's
  // flat offset instead and let the copy address the memory through _rd/_wr.
  void emitSubView(memref::SubViewOp op) override;
  void emitCopy(memref::CopyOp op) override;
  // subview result -> (memory-port base, flat offset expression)
  llvm::DenseMap<Value, std::pair<Value, std::string>> memPortSubviews;

  // Stateful globals (`x: T @ Stateful`). The base emits them as function-scope
  // `static`s -- correct for a C function that is CALLED REPEATEDLY, wrong for an
  // SC_THREAD (see the reset-action block in emitKernelModule).
  void emitGlobalStorageQualifier(memref::GlobalOp op) override;
  // getTypeName isn't virtual, so the declaration would otherwise print Xilinx
  // ap_int/ap_fixed while the body's uses print Catapult-native types.
  void emitStatefulGlobalElementType(Type type) override;
  static bool isStatefulGlobal(memref::GlobalOp g);
  // A baked-in constant array (a memref.global with data that is not a
  // written Stateful), emitted as `static const T name[...] = {...}` -- in a
  // kernel's thread before its body, or once at file scope when a helper
  // function reads it (A2: helpers are plain C++ functions with no other
  // place to declare it). fileScopeConsts names the latter; a kernel that
  // reads one of them uses the file-scope copy.
  static bool isBakedConstGlobal(memref::GlobalOp g);
  void emitStaticConstGlobal(memref::GlobalOp g);
  llvm::StringSet<> fileScopeConsts;
  // A4: a helper's array parameter that the helper only reads (loads, or
  // passes on to a helper parameter that is itself read-only) is emitted
  // `const`, so a kernel's `static const` table can be passed to it.
  bool isConstArrayParam(func::FuncOp func, unsigned argIdx) override;
  bool readOnlyArrayArg(func::FuncOp func, unsigned argIdx,
                        std::set<std::pair<Operation *, unsigned>> &visiting);
  // One element of a dense initializer, as a C++ literal. Mirrors the base emitGlobal's
  // per-element formatting, which is only reachable there inside a full `= {...}` brace
  // list -- a reset action needs the values one at a time.
  void emitDenseElementLiteral(Attribute element, Type type, bool isUnsigned);

  // csim-only `@ Stateful` persistence across calls of the built module (README
  // D-11): a kernel that owns stateful members gets __allo_state_save/_load/_resume
  // (emitStatefulStateIO) and is recorded in statefulKernels; the top records its
  // (instance, callee) pairs in kernelInsts so sc_main can save every stateful
  // instance at exit.
  void emitStatefulStateIO(llvm::ArrayRef<memref::GlobalOp> statefulGlobals);
  llvm::StringSet<> statefulKernels;
  SmallVector<std::pair<std::string, std::string>, 4> kernelInsts;

  // Loop-shape transform: the kernel's outermost `for t` becomes a free-running while(1)
  // under __SYNTHESIS__ so Catapult pipelines the body (see emitAffineFor).
  bool isSteadyStateLoop(affine::AffineForOp op);
  void emitAffineFor(affine::AffineForOp op) override;
  // A constant-trip loop nested in a Wire kernel's steady-state loop gets
  // `#pragma hls_unroll` unless the schedule already says unroll/parallel.
  void emitLoopDirectivesPreheader(Operation *op) override;

  // Sequential-stream body transform: a boundary memref arg becomes a Connections
  // stream port, so load a[i] -> port.Pop(), store b[i]=v -> port.Push(v).
  void emitAffineLoad(affine::AffineLoadOp op) override;
  void emitAffineStore(affine::AffineStoreOp op) override;

  // The base emitValue uses EmitVivadoHLS's file-local getTypeName (ap_int/
  // ap_fixed). Override so scalar SSA decls in kernel bodies get Catapult-native
  // types (ac_int/ac_fixed) via getSCTypeName, matching the port/signal decls.
  void emitValue(Value val, unsigned rank = 0, bool isPtr = false,
                 std::string name = "") override;
  // The base emits a `union{ from; to; }` bit-converter for a bitcast; that has
  // a deleted ctor when a member is non-trivial (ac_ieee_float<binary16>). Emit
  // a std::memcpy bit-reinterpret instead (both operands are equal-width POD).
  void emitBitcast(arith::BitcastOp op) override;

  // Bit ops: the base emits the Vitis `ap_int` proxy forms (`x(hi,lo)`, `x[i]`)
  // via the ap_int-subclass shim, which does not interoperate with ac_int
  // (`ap_rng` won't assign to ac_int). Emit the NATIVE ac_int API instead:
  //   get slice -> num.slc<W>(lo)      set slice -> res=num; res.set_slc(lo,val)
  //   get bit   -> num[idx]            set bit   -> res=num; res[idx]=val
  void emitGetBit(allo::GetIntBitOp op) override;
  void emitSetBit(allo::SetIntBitOp op) override;
  void emitGetSlice(allo::GetIntSliceOp op) override;
  void emitSetSlice(allo::SetIntSliceOp op) override;

  // Random-access accesses to a memory-port arg via the memref dialect (dynamic
  // / 2-D indices) -- mirror the affine load/store rewrites (_rd/_wr accessors);
  // non-mem-port memrefs (local %alloc arrays) fall back to the base emitter.
  void emitLoad(memref::LoadOp op) override;
  void emitStore(memref::StoreOp op) override;
  // If `v` is a df.kernel memref arg turned into a stream, its dir ('i'/'o'); else 0.
  char streamArgDir(Value v);
  // If `v` is a df.kernel memref arg that is directional but NOT sequentially
  // streamable (random/strided/2-D), it becomes a random-access MEMORY PORT.
  // Returns its dir ('i' load, 'o' store, 'b' read+modify+write), else 0.
  char memPortArgDir(Value v);
  // Row-major flatten of direct (memref-dialect) index Values -> one C++ expr.
  void emitFlatIndexMemref(ValueRange indices, ArrayRef<int64_t> shape);
  // Shared memory-port transaction emitters (flat index supplied by callback,
  // so the affine and memref call sites reuse the same req/rsp lowering).
  void emitMemPortLoad(Value memref, Value result, bool isUnsigned,
                       llvm::function_ref<void()> emitIdx);
  void emitMemPortStore(Value memref, Value value,
                        llvm::function_ref<void()> emitIdx);
  // Streamable = 1-D array accessed strictly in order (a[i] by the loop index) -> a FIFO;
  // anything else (2-D / strided / random / reused) needs a random-access memory port.
  bool isSeqStreamable(Value v);

  // Emit a single affine expr (dims/symbols resolved via `operands`, split at
  // `numDims`) as a C++ index expression — a local reimplementation of the
  // base's file-local AffineExprEmitter (not reachable from this file).
  void emitAffineExprSC(AffineExpr e, ValueRange operands, unsigned numDims);
  // Emit the row-major FLAT element index (memory-port address) of an affine
  // load or store: Σ result[k] * stride[k].
  void emitFlatIndexCore(AffineMap map, ArrayRef<int64_t> shape,
                         ValueRange operands);
  void emitFlatIndex(affine::AffineLoadOp op);
  void emitFlatIndex(affine::AffineStoreOp op);
  // For a region boundary arg, the memory-port dir of the kernel arg it feeds.
  char regArgMemPort(func::FuncOp top, Value regArg);

  // direction of stream arg `i` from the func's "stypes" attr: 'i','o', or 0.
  char streamDir(func::FuncOp func, unsigned i);
  // direction of memref arg `i` from the func's "arg_dirs" attr: 'i','o','b', or 0.
  char argDir(func::FuncOp func, unsigned i);

  // Region boundary arrays -> top-level Connections stream ports; the sc_main
  // testbench drives inputs and reads outputs (direction from arg_dirs).
  struct IOArray {
    std::string member; // top-level stream port name (e.g. "v11")
    std::string ctype;  // element C type (for the tb Combinational channel)
    int64_t total;      // flattened element count
    char dir;           // 'i' input (Push), 'o' output (Pop)
    int fileIdx;        // input<fileIdx>.data / output<fileIdx>.data
  };
  SmallVector<IOArray> ioArrays;

  // Region boundary array routed to an internal memory (random-access port):
  //   dir 'i' -> AlloMem  (LOAD, req+rsp), preloaded from input<inIdx>.data
  //   dir 'o' -> write-only RAM pins, read out to output<outIdx>.data
  //   dir 'b' -> AlloMem  (LOAD+STORE, req+rsp): preloaded AND read out (in-place)
  struct MemArray {
    std::string base;   // region arg name (kernel binds base_radr/_re/_q, _wadr/_d/_we)
    std::string ctype;  // element C type
    int64_t total;      // element count (memory depth)
    unsigned addrw, dataw;
    char dir;           // 'i' read-only, 'o' write-only, 'b' read+write
    int inIdx;          // input<inIdx>.data  (preload; -1 if none)
    int outIdx;         // output<outIdx>.data (read-out; -1 if none)
  };
  SmallVector<MemArray> memArrays;

  // One PHYSICAL memory per (kernel instance, memory-port arg). A boundary array
  // shared by several grid replicas is REPLICATED: each client gets its own
  // memory + channels. Reads preload every replica from the same input file;
  // writes (disjoint pid-indexed elements) are summed across replicas at readout.
  // TODO: REVISIT — the write-merge SUMS elements across replicas and ASSUMES each replica
  // writes disjoint pid-indexed elements (rest zero); nothing enforces it, so two replicas
  // writing the same element would silently corrupt the readout. Add a check/assert.
  struct MemInst {
    std::string chan;   // unique base name (mp<call>_<arg>) for channels + memory
    std::string inst;   // kernel instance name (u<call>)
    std::string port;   // kernel port name (callee arg)
    std::string ctype;
    int64_t total;
    unsigned addrw, dataw;
    char dir;           // 'i' read / 'o' write / 'b' read+write
    int inIdx, outIdx;  // the region array's input/output file indices (-1 = none)
    std::string base;   // REGION array this replicates -- the grouping key. Several
                        // MemInsts share a base exactly when the array is replicated
                        // across clients, which decides whether it can be exposed as
                        // a top-level port (see the port-emission comment).
    bool exposed;       // true -> lives in the tb, reachable through top ports;
                        // false -> stays an internal memory (multi-client replica)
  };
  SmallVector<MemInst> memInsts;

  // A stream used by exactly ONE kernel (a self-FIFO: one kernel does put+get+empty+full)
  // can't map to a directional Connections port pair, so it is realized as a bounded MatchLib
  // AlloFifo wired as a self-loop at the top (the kernel gets both an Out enq end and an In
  // deq end), with a synchronous _cnt counter for correct empty()/full().
  llvm::DenseSet<Value> localStreamArgs;       // the kernel block-arg Values
  llvm::DenseSet<Value> localStreamConstructs; // the top-level construct results
  bool isLocalStream(Value v) { return localStreamArgs.count(v) > 0; }

  // A boundary memref array used as a seq-streamable directional arg by MORE THAN
  // ONE kernel call (fan-in output: N producers; fan-out input: N consumers) can't
  // map to a single Connections::Combinational (exactly one writer + one reader; a
  // 2nd bind aborts MatchLib's ConManager). These callee block-args are forced to
  // the random-access memory-port path (per-PE AlloMem[W] replica) instead.
  llvm::DenseSet<Value> forceMemPortArgs;
  bool forceMemPort(Value v) { return forceMemPortArgs.count(v) > 0; }

  // When ONE kernel call passes the SAME stream/channel to MULTIPLE arg positions
  // (e.g. a drain PE that merges two sources with two put-sites into one output
  // stream), the callee has several block-args aliasing one channel. Emitting a
  // port per arg would bind >1 sc_out to one signal (SystemC E115). Map each such
  // duplicate block-arg -> the FIRST (primary) block-arg so they share one port.
  llvm::DenseMap<Value, Value> streamArgAlias;
  Value aliasOf(Value v) { return streamArgAlias.lookup(v); }

  // Number of df.kernel MODULE INSTANCES in the top (calls.size()). The single-
  // shot testbench advances the clock until this many kernels have finished one
  // pass (each bumps the csim-only __allo_done counter) before reading memory.
  int numKernelInsts = 0;
};

} // namespace

// stypes is a string with one char per arg: '_' = not a stream, 'i' = in, 'o' = out.
char SystemCModuleEmitter::streamDir(func::FuncOp func, unsigned i) {  // new (SystemC-only)
  auto attr = func->getAttrOfType<StringAttr>("stypes");
  if (!attr)
    return 0;
  StringRef s = attr.getValue();
  if (i >= s.size())
    return 0;
  char c = s[i];
  return (c == 'i' || c == 'o') ? c : 0;
}

//===----------------------------------------------------------------------===//
// External SystemC IP calls.
//
// An IP is a BODYLESS `func.func private` whose call carries `sc_ports` -- the
// comma-separated port names the IP itself declares, in operand order, put there
// by builder.py from parse_sc_module. It is INSTANTIATED and bound BY NAME, not
// called: an SC_MODULE's ports are members, so there is no positional signature
// to match, and the emitter's generated names would bind nothing.
//===----------------------------------------------------------------------===//

// The IP's declared port names, or empty if this call is not an IP call.
static SmallVector<StringRef, 4> ipPortNames(func::CallOp call) {
  SmallVector<StringRef, 4> names;
  auto attr = call->getAttrOfType<StringAttr>("sc_ports");
  if (!attr)
    return names;
  attr.getValue().split(names, ',', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  return names;
}

// Type spellings differ harmlessly by whitespace -- `ac_int<26, false>` from an
// IP header versus `ac_int<26,false>` as emitted -- so compare without it.
static std::string normalizeType(StringRef t) {
  std::string out;
  for (char c : t)
    if (!isspace((unsigned char)c))
      out.push_back(c);
  return out;
}

// One non-stream port of an IP: name, "in"/"out", C++ type, and (inputs only)
// the constant to tie it to. Encoded by builder.py as `name|dir|type|const`
// records joined by ';'.
struct IPScalar { StringRef name, dir, type, cst; };
static SmallVector<IPScalar, 8> ipScalars(func::CallOp call) {
  SmallVector<IPScalar, 8> out;
  auto attr = call->getAttrOfType<StringAttr>("sc_scalars");
  if (!attr)
    return out;
  SmallVector<StringRef, 8> recs;
  attr.getValue().split(recs, ';', -1, /*KeepEmpty=*/false);
  for (StringRef r : recs) {
    SmallVector<StringRef, 4> f;
    r.split(f, '|', -1, /*KeepEmpty=*/true);
    if (f.size() == 4)
      out.push_back({f[0], f[1], f[2], f[3]});
  }
  return out;
}

// Is this call an instantiation of an external IP rather than a generated kernel?
static bool isIPCall(func::CallOp call, ModuleOp parent) {
  if (!call->hasAttr("sc_ports"))
    return false;
  auto callee = parent.lookupSymbol<func::FuncOp>(call.getCallee());
  return callee && callee.isExternal();
}

// arg_dirs is a string with one char per arg: 'i'=in, 'o'=out, 'b'=both, else '_'.
char SystemCModuleEmitter::argDir(func::FuncOp func, unsigned i) {  // new (SystemC-only)
  auto attr = func->getAttrOfType<StringAttr>("arg_dirs");
  if (!attr)
    return 0;
  StringRef s = attr.getValue();
  if (i >= s.size())
    return 0;
  char c = s[i];
  return (c == 'i' || c == 'o' || c == 'b') ? c : 0;
}

// Subview of a memory-port array. The base emits `T *p = &arr[i][j];`, which needs an
// actual array; with RAM pins there is none. Emit nothing and remember where the slice
// starts, so the memref.copy that consumes it can drive the pins directly.
void SystemCModuleEmitter::emitSubView(memref::SubViewOp op) {  // override (base emitter)
  Value src = op.getSource();
  if (!memPortArgDir(src)) {
    CatapultModuleEmitter::emitSubView(op);
    return;
  }
  auto srcType = llvm::cast<MemRefType>(src.getType());
  auto shape = srcType.getShape();
  unsigned n = shape.size();
  if (!srcType.hasStaticShape()) {
    emitError(op, "memref.subview of a memory port requires a static shape.");
    return;
  }
  // The offset arithmetic below collapses the slice to `base + flat_offset`, i.e. it
  // assumes a CONTIGUOUS run. The base emitter validates exactly this before taking a
  // pointer, and dropping the checks here would not fail -- it would silently address
  // the wrong elements. So refuse what cannot be linearised, rather than miscompute it.
  for (auto s : op.getMixedStrides()) {
    auto attr = llvm::dyn_cast_or_null<Attribute>(s);
    if (!attr || llvm::cast<IntegerAttr>(attr).getInt() != 1) {
      emitError(op, "only unit-stride memref.subview is supported on a memory port.");
      return;
    }
  }
  auto sizes = op.getMixedSizes();
  for (unsigned k = 1; k < sizes.size() && k < n; ++k) {
    auto attr = llvm::dyn_cast_or_null<Attribute>(sizes[k]);
    if (!attr || llvm::cast<IntegerAttr>(attr).getInt() != shape[k]) {
      emitError(op, "only a contiguous memref.subview is supported on a memory port.");
      return;
    }
  }
  SmallVector<int64_t> stride(n);
  int64_t acc = 1;
  for (int k = (int)n - 1; k >= 0; --k) { stride[k] = acc; acc *= shape[k]; }
  std::string off;
  auto offsets = op.getMixedOffsets();
  for (unsigned k = 0; k < offsets.size() && k < n; ++k) {
    std::string term;
    if (auto attr = llvm::dyn_cast_or_null<Attribute>(offsets[k])) {
      int64_t v = llvm::cast<IntegerAttr>(attr).getInt();
      if (v == 0)
        continue;
      term = std::to_string(v);
    } else {
      term = std::string(getName(llvm::cast<Value>(offsets[k])).str());
    }
    if (stride[k] != 1)
      term = "(" + term + ") * " + std::to_string(stride[k]);
    off = off.empty() ? term : off + " + " + term;
  }
  if (off.empty())
    off = "0";
  memPortSubviews[op.getResult()] = {src, off};
  indent();
  os << "// slice of memory-port array " << getName(src) << " at flat offset " << off;
  emitInfoAndNewLine(op);
}

// Whole-array copy. If either side is a memory port (directly, or through the subview
// recorded above) the element access has to go through the _rd/_wr accessors instead of
// array indexing.
void SystemCModuleEmitter::emitCopy(memref::CopyOp op) {  // override (base emitter)
  Value src = op.getSource(), dst = op.getTarget();
  auto resolve = [&](Value v, Value &base, std::string &off) -> bool {
    auto it = memPortSubviews.find(v);
    if (it != memPortSubviews.end()) {
      base = it->second.first;
      off = it->second.second;
      return true;
    }
    if (memPortArgDir(v)) {
      base = v;
      off = "0";
      return true;
    }
    return false;
  };
  Value sBase, dBase;
  std::string sOff, dOff;
  bool sMem = resolve(src, sBase, sOff);
  bool dMem = resolve(dst, dBase, dOff);
  if (!sMem && !dMem) {
    CatapultModuleEmitter::emitCopy(op);
    return;
  }
  auto cpType = llvm::dyn_cast<MemRefType>(sMem ? dst.getType() : src.getType());
  if (!cpType || !cpType.hasStaticShape()) {
    emitError(op, "memref.copy on a memory port requires a statically shaped operand.");
    return;
  }
  auto shape = cpType.getShape();
  unsigned n = shape.size();
  // Flat index over the copied region, used for whichever side is a memory port.
  SmallVector<int64_t> stride(n);
  int64_t acc = 1;
  for (int k = (int)n - 1; k >= 0; --k) { stride[k] = acc; acc *= shape[k]; }
  auto flat = [&](const std::string &off) {
    std::string e = off;
    for (unsigned k = 0; k < n; ++k) {
      std::string t = "_cp" + std::to_string(k);
      if (stride[k] != 1)
        t = "(" + t + ") * " + std::to_string(stride[k]);
      e += " + " + t;
    }
    return e;
  };
  indent(); os << "{\n";
  addIndent();
  for (unsigned k = 0; k < n; ++k) {
    indent();
    os << "for (int _cp" << k << " = 0; _cp" << k << " < " << shape[k] << "; ++_cp" << k
       << ") {\n";
    addIndent();
  }
  indent();
  if (dMem) {
    os << getName(dBase) << "_wr((ac_int<"
       << scAddrW(llvm::cast<MemRefType>(dBase.getType()).getNumElements())
       << ", false>)(" << flat(dOff) << "), ";
    if (sMem)
      os << getName(sBase) << "_rd((ac_int<"
         << scAddrW(llvm::cast<MemRefType>(sBase.getType()).getNumElements())
         << ", false>)(" << flat(sOff) << "))";
    else {
      emitValue(src);
      for (unsigned k = 0; k < n; ++k)
        os << "[_cp" << k << "]";
    }
    os << ");\n";
  } else { // source is the memory port, destination a plain array
    emitValue(dst);
    for (unsigned k = 0; k < n; ++k)
      os << "[_cp" << k << "]";
    os << " = " << getName(sBase) << "_rd((ac_int<"
       << scAddrW(llvm::cast<MemRefType>(sBase.getType()).getNumElements())
       << ", false>)(" << flat(sOff) << "));\n";
  }
  for (unsigned k = 0; k < n; ++k) { reduceIndent(); indent(); os << "}\n"; }
  reduceIndent();
  indent(); os << "}";
  emitInfoAndNewLine(op);
}

// A `x: T @ Stateful` variable. The frontend lowers it to a private memref.global
// carrying an initial value, tagged BOTH with a `static` attr and a `__stateful_` name
// prefix (allo/ir/builder.py:1965, the only site that sets either).
//
// Keyed on the NAME ALONE, deliberately, even though the base emitter accepts either.
// `static` on its own means "give this static storage duration", which is a different
// request: a global carrying it but NOT stateful would be handed a per-instance member
// and a reset, silently changing its lifetime. Matching the name keeps this to variables
// the frontend actually created from `@ Stateful`.
bool SystemCModuleEmitter::isStatefulGlobal(memref::GlobalOp g) {  // new (SystemC-only)
  return g.getSymName().str().find("__stateful_") != std::string::npos;
}

// Storage class. The base maps stateful -> `static`, which is right for a C function
// called repeatedly but WRONG here on two counts: a function-scope static in run() has
// static storage duration (shared by every instance of the SC_MODULE, not per-instance),
// and it is initialised once at program start, so an RTL reset would NOT clear it and
// csim would silently diverge from cosim. We emit no storage class at all and declare
// the variable in the reset action instead (emitKernelModule), which gives per-instance
// state that the reset re-initialises -- matching the RTL.
void SystemCModuleEmitter::emitGlobalStorageQualifier(memref::GlobalOp op) {  // override (base emitter)
  if (isStatefulGlobal(op) && !op->hasAttr("constant"))
    return;
  CatapultModuleEmitter::emitGlobalStorageQualifier(op);
}

// Element type of a global's declaration. getTypeName is not virtual, so without this
// the declaration prints Xilinx ap_int/ap_fixed while every use of it in the body prints
// the Catapult-native type -- they interoperate only through the ap_int shim.
void SystemCModuleEmitter::emitStatefulGlobalElementType(Type type) {  // override (base emitter)
  os << getSCTypeName(type);
}

// One dense-initializer element as a standalone C++ literal. The base emits these only
// inside a brace list; resetting a member needs them individually.
void SystemCModuleEmitter::emitDenseElementLiteral(Attribute element, Type type,
                                                   bool isUnsigned) {  // new (SystemC-only)
  if (llvm::isa<FloatType>(type)) {
    // f16 needs an explicit half(...) ctor (state.acFloatConstCtor); reuse the base's
    // float formatter so INFINITY / precision handling stays in one place.
    auto fa = llvm::cast<FloatAttr>(element);
    if (type.isF64()) {
      double v = fa.getValue().convertToDouble();
      if (std::isfinite(v))
        os << v;
      else
        os << (v > 0 ? "INFINITY" : "-INFINITY");
    } else {
      emitFloatArrayElement(fa.getValue().convertToFloat());
    }
    return;
  }
  if (type.isInteger(1)) {
    os << (llvm::cast<BoolAttr>(element).getValue() ? "true" : "false");
    return;
  }
  if (type.isIntOrIndex()) {
    auto it = llvm::dyn_cast<IntegerType>(type);
    if (isUnsigned) {
      os << llvm::cast<IntegerAttr>(element).getValue().getZExtValue();
      if (it && it.getWidth() > 64)
        os << "ULL";
    } else {
      os << llvm::cast<IntegerAttr>(element).getValue();
      if (it && it.getWidth() > 64)
        os << "LL";
    }
    return;
  }
  emitError(nullptr, "stateful variable has an unsupported element type.");
}

// Safe-to-stream check: sequential single-pass access only. The stream transform
// ignores the load/store index, so it is correct ONLY if the array is 1-D and
// every access is an identity a[iv] (each element once, in order). Anything else
// (2-D, strided, reversed, gathered, re-read, or a non-load/store use) is NOT
// sequential and must use a memory port instead.
bool SystemCModuleEmitter::isSeqStreamable(Value v) {  // new (SystemC-only)
  auto mt = llvm::dyn_cast<MemRefType>(v.getType());
  if (!mt || mt.getRank() != 1)
    return false;
  // A stream moves each element exactly once, one way: at most ONE load site
  // and ONE store site, never both. An array written and then read back
  // (`c[i] = ...; c[i] = c[i] * k`) or read twice has no stream form -- it was
  // classified 'both' AND streamable, so it fell between the stream path
  // (pure in/out only) and the memory path (non-streamable only), and the
  // kernel used a port that was never declared ("'v1' was not declared").
  unsigned loads = 0, stores = 0;
  for (Operation *u : v.getUsers()) {
    if (llvm::isa<affine::AffineLoadOp>(u))
      ++loads;
    else if (llvm::isa<affine::AffineStoreOp>(u))
      ++stores;
  }
  if (loads > 1 || stores > 1 || (loads && stores))
    return false;
  for (auto &use : v.getUses()) {
    Operation *op = use.getOwner();
    if (auto ld = llvm::dyn_cast<affine::AffineLoadOp>(op)) {
      if (!ld.getAffineMap().isIdentity())
        return false;
    } else if (auto st = llvm::dyn_cast<affine::AffineStoreOp>(op)) {
      if (!st.getAffineMap().isIdentity())
        return false;
    } else {
      return false; // any other use -> not a clean sequential scan
    }
    // Reject re-reads/re-writes: an identity a[iv] under an OUTER loop touches
    // each element more than once, which a stream (one element per handshake)
    // cannot reproduce. A 1-D single-pass scan sits inside exactly ONE loop.
    // And it sits DIRECTLY in that loop: an access under an `if` (or any other
    // region op) runs on some iterations only, so its Pop()/Push() would skip
    // elements and the stream would fall out of step with the loop -- silently
    // wrong values. Such an array takes the memory-port path instead.
    unsigned loops = 0;
    for (Operation *p = op->getParentOp();
         p && !llvm::isa<func::FuncOp>(p); p = p->getParentOp()) {
      if (llvm::isa<affine::AffineForOp>(p))
        loops++;
      else
        return false; // conditional (scf.if/affine.if) or a non-affine loop
    }
    if (loops != 1)
      return false;
  }
  return true;
}

// A df.kernel memref arg with a pure in/out direction is stream-ified into a
// Connections port; return that direction ('i'/'o'), else 0 (emit normally).
char SystemCModuleEmitter::streamArgDir(Value v) {  // new (SystemC-only)
  auto barg = llvm::dyn_cast<BlockArgument>(v);
  if (!barg || !llvm::isa<MemRefType>(v.getType()))
    return 0;
  auto func = llvm::dyn_cast<func::FuncOp>(barg.getOwner()->getParentOp());
  if (!func || !func->hasAttr("df.kernel"))
    return 0;
  char d = argDir(func, barg.getArgNumber());
  // stream only pure in/out AND sequentially-safe args ('both' / random stay memref)
  // AND single-driver (multi-producer/consumer is forced to the memory-port path).
  return ((d == 'i' || d == 'o') && isSeqStreamable(v) && !forceMemPort(v)) ? d : 0;
}

// A df.kernel memref arg that is directional but NOT sequentially streamable is a
// random-access memory port. Returns its dir: 'i' load (AlloMem req+rsp), 'o' store
// (write pins only), 'b' read+modify+write (both pin bundles); else 0.
char SystemCModuleEmitter::memPortArgDir(Value v) {  // new (SystemC-only)
  auto barg = llvm::dyn_cast<BlockArgument>(v);
  if (!barg || !llvm::isa<MemRefType>(v.getType()))
    return 0;
  auto func = llvm::dyn_cast<func::FuncOp>(barg.getOwner()->getParentOp());
  if (!func || !func->hasAttr("df.kernel"))
    return 0;
  char d = argDir(func, barg.getArgNumber());
  if (d != 'i' && d != 'o' && d != 'b')
    return 0;
  if (forceMemPort(v))
    return d; // multi-driver boundary: forced off the stream path onto memory
  if (!isSeqStreamable(v))
    return d;
  // streamable -> the stream path, which takes only pure in/out. A read+write
  // array that still looks streamable would get NO port at all: refuse it
  // rather than emit C++ that names an undeclared port (README D-1).
  if (d == 'b')
    emitError(barg.getOwner()->getParentOp(),
              "SystemC: kernel array argument is both read and written but "
              "classified as a sequential stream; it has no port form.");
  return 0;
}

// A dataflow kernel's sole, terminal bounded loop can be its steady-state loop:
// `for t in range(NUM_IT)` runs one router/crossbar step per iteration. Emitted as a
// finite loop followed by the terminal `while(1) wait();`, Catapult classifies
// EVERYTHING before that while as RESET ACTION -- it never pipelines the body and the
// real steady-state loop is a 1-cycle empty spin. Measured: whvcrouter 5
// c-steps/iteration, arbxbar 17, against MatchLib's II=1 `while(1){wait(); body;}`.
// Emitting a loop that satisfies the conservative checks below AS `while(1)` under
// __SYNTHESIS__ gives Catapult MatchLib's shape.
//
// State declarations already sit ABOVE this loop, so nothing moves. (An earlier attempt
// wrapped while(1) around the declarations too -- that made every pass a cold restart
// and cost `buf` its resource path: "Unknown path '/router_0/run/buf:rsc'".)
bool SystemCModuleEmitter::isSteadyStateLoop(affine::AffineForOp op) {  // new (SystemC-only)
  auto func = op->getParentOfType<func::FuncOp>();
  // A KERNEL carries df.kernel; "dataflow" is on the region top (see line ~2314).
  if (!func || (!func->hasAttr("df.kernel") && !func->hasAttr("dataflow")))
    return false;
  // Outermost loop of the kernel body.
  if (op->getParentOp() != func.getOperation())
    return false;
  // Induction variable must be DEAD -- a body that reads `t` would change meaning.
  if (!op.getInductionVar().use_empty())
    return false;
  // Constant trip count only; anything else keeps the ordinary path.
  if (!op.hasConstantBounds())
    return false;
  // This transform makes the loop infinite, so it is only safe when the loop is the
  // kernel's sole top-level processing phase and nothing executable follows it.
  unsigned topLevelLoopCount = 0;
  bool seenCandidate = false;
  bool executableAfterCandidate = false;
  for (Operation &bodyOp : func.getBody().front()) {
    if (isa<affine::AffineForOp>(bodyOp))
      ++topLevelLoopCount;
    if (&bodyOp == op.getOperation()) {
      seenCandidate = true;
      continue;
    }
    if (seenCandidate && !isa<func::ReturnOp>(bodyOp))
      executableAfterCandidate = true;
  }
  if (topLevelLoopCount != 1 || executableAfterCandidate)
    return false;

  // A kernel storing to a random-access MEMORY PORT must run ONCE: a free-running
  // body would re-accumulate `C[i] += ...` on every pass. Only PORT arrays count --
  // they arrive as function arguments (region boundary arrays routed to AlloMem).
  // Stores to kernel-LOCAL arrays are the design's own state (buf/occ/cred/...); those
  // are registers and are SUPPOSED to persist across steps, exactly as MatchLib's are.
  // (Checking for any store at all disables the transform on every stateful kernel.)
  bool storesToPort = false;
  func.walk([&](Operation *o) {
    Value target;
    if (auto st = dyn_cast<memref::StoreOp>(o))
      target = st.getMemRef();
    else if (auto st = dyn_cast<affine::AffineStoreOp>(o))
      target = st.getMemRef();
    else
      return;
    // Chase through view-like ops to the root definition.
    while (auto *def = target.getDefiningOp()) {
      if (def->getNumOperands() == 0)
        break;
      if (!isa<memref::SubViewOp, memref::CastOp, memref::ReinterpretCastOp>(def))
        break;
      target = def->getOperand(0);
    }
    if (isa<BlockArgument>(target))
      storesToPort = true;   // a func argument == a memory port
  });
  if (storesToPort)
    return false;

  // A kernel that LOADS from a memory port INSIDE the loop is streaming FINITE data out
  // of that array. Its termination lives in a local cursor over the port, not in the
  // loop counter, so a dead induction variable proves nothing about it being
  // free-running.
  //
  // Measured on EVA: rdrv_w/e/n/s walk `sp[r]` through `rdin_w[r, sp[r]]` and never
  // mention `t`, so they passed every other guard. Made free-running they keep injecting
  // neutral packets after the data is exhausted and the design never completes -- the
  // reported "stuck in the while loop". A sibling kernel `drv_w` escaped only by
  // accident, because it happens to write `t >= sp[r]`.
  //
  // Scoped to the loop BODY deliberately, not the whole function: `node` reads its
  // config `pcfg[0,0]` in the PROLOGUE, before the loop, and must KEEP the transform --
  // it is the kernel the pipelining win was measured on (23 -> 4 cycles/iteration).
  // Checking the whole function would disable the transform there and undo that.
  bool loadsFromPortInLoop = false;
  op.walk([&](Operation *o) {
    Value src;
    if (auto ld = dyn_cast<memref::LoadOp>(o))
      src = ld.getMemRef();
    else if (auto ld = dyn_cast<affine::AffineLoadOp>(o))
      src = ld.getMemRef();
    else
      return;
    while (auto *def = src.getDefiningOp()) {
      if (def->getNumOperands() == 0)
        break;
      if (!isa<memref::SubViewOp, memref::CastOp, memref::ReinterpretCastOp>(def))
        break;
      src = def->getOperand(0);
    }
    if (isa<BlockArgument>(src))
      loadsFromPortInLoop = true;
  });
  return !loadsFromPortInLoop;
}

void SystemCModuleEmitter::emitAffineFor(affine::AffineForOp op) {  // override (base emitter)
  if (wdefer.loop == op.getOperation() &&
      (combMode == CombMode::Normal || combMode == CombMode::Thread))
    for (Value w : wdefer.wires) {  // each deferred Wire's value, from its reset value
      auto wt = llvm::cast<WireType>(w.getType());
      indent();
      os << getStreamPayloadTypeName(wt.getBaseType(), linkPayloadUnsigned(w)) << " "
         << wireShadow(w) << " = 0;  // Wire " << getName(w)
         << ": written at the iteration's end (D-6)\n";
    }
  if (!isSteadyStateLoop(op)) {
    CatapultModuleEmitter::emitAffineFor(op);
    return;
  }
  // Header twice, body ONCE: both branches open exactly one brace.
  //
  // The preheader directives must be emitted INSIDE each branch, immediately above that
  // branch's loop header -- NOT once before the `#ifdef`. A Catapult pragma binds to the
  // NEXT construct, so with the `#ifdef` line (and the `done.write` below) in between it
  // binds to nothing and is dropped SILENTLY: no CIN-203 acknowledgement, and therefore
  // no CIN-319 "cannot bind pragma" either. That made `s.pipeline()` a no-op on every
  // steady-state kernel -- measured on EVA: only the 8 collector loops (which have no
  // `#ifdef` between pragma and header) were pipelined, while the PE node and all 8
  // drivers were skipped. Placing it correctly lets the elastic PE schedule at II=4:
  // 23 -> 4 cycles/iteration, -5.3 % area, and it meets 2.0 ns where unscheduled misses.
  os << "#ifdef __SYNTHESIS__\n";
  // This loop never exits, so the `done.write(true)` that emitFunction places AFTER the
  // body is UNREACHABLE in RTL -- and the region's _agg_done ANDs every kernel's done,
  // so one steady-state kernel keeps the whole region's `done` low forever. A
  // free-running kernel has no "finished"; the honest RTL signal is "running", so raise
  // it on entry. csim takes the #else branch and still completes normally.
  if (auto pf = op->getParentOfType<func::FuncOp>())
    if (pf->hasAttr("df.kernel")) {
      indent();
      os << "done.write(true);  // steady-state: no completion, so assert on entry "
            "(the post-body write is unreachable here)\n";
    }
  emitLoopDirectivesPreheader(op); // must sit directly above the header (see above)
  indent();
  os << "while (1) {  // steady-state loop (was `for t`): 1 iteration = 1 step\n";
  os << "#else\n";
  emitLoopDirectivesPreheader(op); // and again for the csim header
  indent();
  os << "l_steady: for (";   // emitValue emits the type on first use
  emitValue(op.getInductionVar(), 0, false, "t");
  os << " = " << op.getConstantLowerBound() << "; ";
  emitValue(op.getInductionVar(), 0, false, "t");
  os << " < " << op.getConstantUpperBound() << "; ";
  emitValue(op.getInductionVar(), 0, false, "t");
  os << " += " << op.getStep() << ") {\n";
  os << "#endif\n";
  addIndent();
  emitLoopDirectives(op);
  emitBlock(*op.getBody());
  // csim only: an SC_THREAD does not yield on its own, so a body issuing non-blocking
  // stream ops needs a per-iteration wait() or peer threads never run. Under synthesis
  // the PushNB/PopNB handshake supplies the cycle boundary -- but only where there is
  // one. A body whose links are all `Wire`s (plain sc_signal read/write) has no
  // stream or channel op (valid_only channel helpers wait() themselves), so the
  // synthesized `while (1)` had no wait() and Catapult refused it (CIN-123 "Loop
  // 'while' in thread 'run' must have a wait"). Such a body gets its wait() under
  // synthesis too.
  bool hasHandshake = false;
  op.walk([&](Operation *o) {
    if (isa<allo::StreamPutOp, allo::StreamGetOp, allo::StreamTryPutOp,
            allo::StreamTryGetOp, allo::ChannelPutOp, allo::ChannelGetOp,
            allo::ChannelTryPutOp, allo::ChannelTryGetOp>(o))
      hasHandshake = true;
  });
  if (hasHandshake)
    os << "#ifndef __SYNTHESIS__\n";
  indent();
  os << "wait();" << (hasHandshake ? "" : "  // no handshake in the body: the cycle "
                                          "boundary, in csim and synthesis")
     << "\n";
  if (hasHandshake)
    os << "#endif\n";
  reduceIndent();
  indent();
  os << "}\n";
}

// A Wire kernel's steady-state loop IS the clock: one iteration, one sampled
// step. A constant-trip loop inside it (a shift-register pipe, `for k in
// range(1, 3): p[3-k] = p[2-k]`) emitted rolled is MERGED by Catapult into the
// pipelined loop -- "Prescheduled LOOP '/wa_0/run/while' (2 c-steps) (SCHD-7)",
// after "Loop '/wa_0/run/l_S_k_0_k' is left rolled. (LOOP-4)" -- so the unit
// samples its Wire inputs every second cycle while reporting II=1 (u2_word_array
// C-W1: 19,502/67,717; `s.unroll` on the loop made the RTL cycle-exact). Unroll
// such a loop here unless the schedule already has unroll/parallel on it; a
// Connections kernel is left alone (its merged loop is caught by the latency
// manifest, which a Wire kernel's measured step is not).
void SystemCModuleEmitter::emitLoopDirectivesPreheader(Operation *op) {
  CatapultModuleEmitter::emitLoopDirectivesPreheader(op);
  auto forOp = llvm::dyn_cast<affine::AffineForOp>(op);
  if (!forOp || !forOp.hasConstantBounds())
    return;
  if (allo::getLoopDirective(op, "unroll") ||
      allo::getLoopDirective(op, "parallel"))
    return;
  bool underSteady = false;
  for (Operation *p = op->getParentOp(); p && !underSteady; p = p->getParentOp())
    if (auto anc = llvm::dyn_cast<affine::AffineForOp>(p))
      underSteady = isSteadyStateLoop(anc);
  if (!underSteady)
    return;
  auto func = op->getParentOfType<func::FuncOp>();
  bool wireKernel = false;
  func.walk([&](Operation *o) {
    if (isa<allo::WireGetOp, allo::WirePutOp>(o))
      wireKernel = true;
  });
  if (!wireKernel)
    return;
  indent();
  os << "#pragma hls_unroll  // constant-trip loop in a Wire kernel's step: "
        "rolled, Catapult merges it into the pipelined loop (SCHD-7) and one "
        "step takes several cycles\n";
}

// Local reimplementation of the base's file-local affine-expr emitter: walk the
// expr, resolving dim/symbol positions to their operand SSA names via emitValue.
void SystemCModuleEmitter::emitAffineExprSC(AffineExpr e, ValueRange operands,
                                            unsigned numDims) {  // new (SystemC-only)
  switch (e.getKind()) {
  case AffineExprKind::Constant:
    os << llvm::cast<AffineConstantExpr>(e).getValue();
    return;
  case AffineExprKind::DimId:
    emitValue(operands[llvm::cast<AffineDimExpr>(e).getPosition()]);
    return;
  case AffineExprKind::SymbolId:
    emitValue(operands[numDims + llvm::cast<AffineSymbolExpr>(e).getPosition()]);
    return;
  default:
    break;
  }
  auto bin = llvm::cast<AffineBinaryOpExpr>(e);
  if (e.getKind() == AffineExprKind::CeilDiv) {
    os << "((";
    emitAffineExprSC(bin.getLHS(), operands, numDims);
    os << " + ";
    emitAffineExprSC(bin.getRHS(), operands, numDims);
    os << " - 1) / ";
    emitAffineExprSC(bin.getRHS(), operands, numDims);
    os << ")";
    return;
  }
  const char *opstr = " + ";
  switch (e.getKind()) {
  case AffineExprKind::Add: opstr = " + "; break;
  case AffineExprKind::Mul: opstr = " * "; break;
  case AffineExprKind::Mod: opstr = " % "; break;
  case AffineExprKind::FloorDiv: opstr = " / "; break;
  default: assert(false && "unexpected affine expr kind"); break;
  }
  os << "(";
  emitAffineExprSC(bin.getLHS(), operands, numDims);
  os << opstr;
  emitAffineExprSC(bin.getRHS(), operands, numDims);
  os << ")";
}

// Row-major flatten of a (multi-dim) affine index -> one C++ expression.
void SystemCModuleEmitter::emitFlatIndexCore(AffineMap map,
                                             ArrayRef<int64_t> shape,
                                             ValueRange operands) {  // new (SystemC-only)
  unsigned n = map.getNumResults();
  SmallVector<int64_t> stride(n);
  int64_t s = 1;
  for (int k = (int)n - 1; k >= 0; --k) {
    stride[k] = s;
    s *= shape[k];
  }
  os << "(";
  for (unsigned k = 0; k < n; ++k) {
    if (k)
      os << " + ";
    os << "(";
    emitAffineExprSC(map.getResult(k), operands, map.getNumDims());
    os << ")";
    if (stride[k] != 1)
      os << " * " << stride[k];
  }
  os << ")";
}
void SystemCModuleEmitter::emitFlatIndex(affine::AffineLoadOp op) {  // new (SystemC-only)
  auto mt = llvm::cast<MemRefType>(op.getMemRef().getType());
  SmallVector<Value> operands(op.getMapOperands().begin(),
                              op.getMapOperands().end());
  emitFlatIndexCore(op.getAffineMap(), mt.getShape(), operands);
}
void SystemCModuleEmitter::emitFlatIndex(affine::AffineStoreOp op) {  // new (SystemC-only)
  auto mt = llvm::cast<MemRefType>(op.getMemRef().getType());
  SmallVector<Value> operands(op.getMapOperands().begin(),
                              op.getMapOperands().end());
  emitFlatIndexCore(op.getAffineMap(), mt.getShape(), operands);
}

// Row-major flatten of direct index Values (memref dialect): Σ idx[k]*stride[k].
// TODO: REVISIT — near-exact duplicate of emitFlatIndexCore (only the per-term emission
// differs: raw getName here vs emitAffineExprSC there). Fold both into one stride+sum helper
// with a per-term callback, as emitMemPortLoad/Store already do for the index.
void SystemCModuleEmitter::emitFlatIndexMemref(ValueRange indices,
                                               ArrayRef<int64_t> shape) {  // new (SystemC-only)
  unsigned n = indices.size();
  SmallVector<int64_t> stride(n);
  int64_t s = 1;
  for (int k = (int)n - 1; k >= 0; --k) {
    stride[k] = s;
    s *= shape[k];
  }
  os << "(";
  for (unsigned k = 0; k < n; ++k) {
    if (k)
      os << " + ";
    os << "(" << std::string(getName(indices[k]).str()) << ")";
    if (stride[k] != 1)
      os << " * " << stride[k];
  }
  os << ")";
}

// LOAD from a random-access memory port -> the RAM-pin accessor:
//   result = <arr>_rd(addr);      (flat index emitted by `emitIdx`)
// The accessor itself is generated per array in emitKernelModule and carries
// `#pragma design modulario`; see there for why the read waits twice.
void SystemCModuleEmitter::emitMemPortLoad(Value memref, Value result,
                                           bool isUnsigned,
                                           llvm::function_ref<void()> emitIdx) {  // new (SystemC-only)
  fixUnsignedType(result, isUnsigned);
  auto mt = llvm::cast<MemRefType>(memref.getType());
  int64_t total = 1;
  for (auto d : mt.getShape())
    total *= d;
  std::string aT = "ac_int<" + std::to_string(scAddrW(total)) + ", false>";
  auto nm = getName(memref);
  indent();
  emitValue(result);
  os << ";\n";
  // One call to the generated accessor; the pin sequence and its two clock edges live
  // in <arr>_rd() (emitKernelModule), which carries `#pragma design modulario`.
  indent();
  emitValue(result);
  os << " = " << nm << "_rd((" << aT << ")(";
  emitIdx();
  os << "));";
}

// STORE to a random-access memory port -> the RAM-pin accessor:
//   <arr>_wr(addr, value);        (flat index emitted by `emitIdx`)
void SystemCModuleEmitter::emitMemPortStore(Value memref, Value value,
                                            llvm::function_ref<void()> emitIdx) {  // new (SystemC-only)
  auto mt = llvm::cast<MemRefType>(memref.getType());
  int64_t total = 1;
  for (auto d : mt.getShape())
    total *= d;
  std::string aT = "ac_int<" + std::to_string(scAddrW(total)) + ", false>";
  auto nm = getName(memref);
  // One call to the generated accessor; the pin sequence lives in <arr>_wr().
  //
  // The value rides its own data pin at its natural type, so the float `_fbits()`
  // round-trip that the packed request used to need is gone -- there is no longer an
  // ac_int to squeeze a half/ac_ieee_float into.
  indent(); os << nm << "_wr((" << aT << ")(";
  emitIdx();
  os << "), ";
  emitValue(value);
  os << ");";
}

// memref.load: mem-port arg -> req/rsp; local %alloc array -> base emitter.
void SystemCModuleEmitter::emitLoad(memref::LoadOp op) {  // override (base emitter)
  if (isCombStorage(op.getMemRef())) {
    auto mt = llvm::cast<MemRefType>(op.getMemRef().getType());
    emitCombStorageLoad(op.getResult(), op->hasAttr("unsigned"), op.getMemRef(),
                        [&]() { emitFlatIndexMemref(op.getIndices(), mt.getShape()); });
    emitInfoAndNewLine(op);
    return;
  }
  if (char d = memPortArgDir(op.getMemRef()); d == 'i' || d == 'b') {
    auto mt = llvm::cast<MemRefType>(op.getMemRef().getType());
    emitMemPortLoad(op.getMemRef(), op.getResult(), op->hasAttr("unsigned"),
                    [&]() { emitFlatIndexMemref(op.getIndices(), mt.getShape()); });
    emitInfoAndNewLine(op);
    return;
  }
  VhlsModuleEmitter::emitLoad(op); // normal local-array load
}

// memref.store: mem-port arg -> req; local %alloc array -> base emitter.
void SystemCModuleEmitter::emitStore(memref::StoreOp op) {  // override (base emitter)
  if (isCombStorage(op.getMemRef())) {
    auto mt = llvm::cast<MemRefType>(op.getMemRef().getType());
    emitCombStorageStore(op.getMemRef(), op.getValueToStore(),
                         [&]() { emitFlatIndexMemref(op.getIndices(), mt.getShape()); });
    emitInfoAndNewLine(op);
    return;
  }
  if (char d = memPortArgDir(op.getMemRef()); d == 'o' || d == 'b') {
    auto mt = llvm::cast<MemRefType>(op.getMemRef().getType());
    emitMemPortStore(op.getMemRef(), op.getValueToStore(),
                     [&]() { emitFlatIndexMemref(op.getIndices(), mt.getShape()); });
    emitInfoAndNewLine(op);
    return;
  }
  VhlsModuleEmitter::emitStore(op); // normal local-array store
}

// For a region boundary arg, look up the kernel arg it feeds and return that
// kernel arg's memory-port direction (0 if it is a normal stream boundary).
char SystemCModuleEmitter::regArgMemPort(func::FuncOp top, Value regArg) {  // new (SystemC-only)
  auto parent = top->getParentOfType<ModuleOp>();
  for (auto &op : top.front())
    if (auto call = llvm::dyn_cast<func::CallOp>(&op))
      for (auto opnd : llvm::enumerate(call.getOperands()))
        if (opnd.value() == regArg) {
          auto callee = parent.lookupSymbol<func::FuncOp>(call.getCallee());
          // An external IP has NO block arguments -- getArgument would assert.
          if (callee && !callee.isExternal())
            if (char d = memPortArgDir(callee.getArgument(opnd.index())))
              return d;
        }
  return 0;
}

// NEAR-COPY of VhlsModuleEmitter::emitValue (the Vivado base): identical structure, the
// ONLY change is routing the type name through getSCTypeName (-> Catapult ac_int/ac_fixed)
// instead of the base's file-local getTypeName (-> Xilinx ap_int/ap_fixed). Overridden
// (not extended) only because getTypeName isn't virtual, so the one line can't be swapped
// in place -- the same copy-to-swap-one-string pattern as Catapult vs Vivado getTypeName.
void SystemCModuleEmitter::emitValue(Value val, unsigned rank, bool isPtr,
                                     std::string name) {  // override (base emitter)
  assert(!(rank && isPtr) && "should be either an array or a pointer.");

  // Value has been declared before or is a constant number.
  if (isDeclared(val)) {
    os << getName(val);
    // Generalized PID coordinates are scalar df.kernel input ports.
    if ((llvm::isa<IntegerType, IndexType>(val.getType())) &&
        llvm::isa<BlockArgument>(val)) {
      auto func = llvm::dyn_cast<func::FuncOp>(val.getParentBlock()->getParentOp());
      if (func && func->hasAttr("df.kernel"))
        os << ".read()";
    }
    for (unsigned i = 0; i < rank; ++i)
      os << "[iv" << i << "]";
    return;
  }

  os << getSCTypeName(val.getType()) << " ";

  if (name == "") {
    os << addName(val, isPtr);
    for (unsigned i = 0; i < rank; ++i)
      os << "[iv" << i << "]";
  } else {
    os << addName(val, isPtr, name);
  }
}

// bitcast (e.g. fp16 <-> uint16 packing). A std::memcpy over a non-trivial IEEE
// float -- ac_ieee_float<binaryNN>, e.g. 'half' -- takes its address as a void*,
// which Catapult's synthesis front end rejects (CIN-71: "Invalid pointer cast from
// 'half *' to 'void *'"), aborting `go compile`. g++ csim accepts it, so it only
// surfaces at synthesis. When a fp16/fp32 is involved we therefore reinterpret via
// the float type's own bit accessors -- data_ac_int()/set_data() -- which synthesize
// (the same idiom the _fbits helper uses). The generic
// int<->int (and double) path keeps the memcpy, which is fine for trivial PODs.
void SystemCModuleEmitter::emitBitcast(arith::BitcastOp op) {  // override (base emitter)
  Value result = op.getResult();
  fixUnsignedType(result, op->hasAttr("unsigned"));
  Value operand = op.getOperand();
  fixUnsignedType(operand, op->hasAttr("unsigned"));
  Type resTy = result.getType(), opTy = operand.getType();
  // operand was emitted earlier, so its name is stable now; the RESULT name is only
  // assigned during emitValue(result) below, so capture `rn` AFTER that call.
  std::string on = std::string(getName(operand).str());

  // fp16/fp32 bit width (0 for double / non-float: not handled by the accessors).
  auto floatBits = [](Type t) -> unsigned {
    // bf16 -> ac::bfloat16, which has the same data_ac_int()/set_data(ac_int)
    // pair these two branches rely on (ac_std_float.h).
    if (llvm::isa<BFloat16Type>(t))
      return 16;
    if (llvm::isa<Float16Type>(t))
      return 16;
    if (llvm::isa<Float32Type>(t))
      return 32;
    return 0;
  };
  unsigned resFB = floatBits(resTy), opFB = floatBits(opTy);

  // raw int bits -> fp16/fp32: set_data() loads the bit pattern (a value-cast would
  // reinterpret the number). ac_int<W,true>(operand) accepts a native or ac_int src.
  if (resFB && !llvm::isa<FloatType>(opTy)) {
    indent();
    emitValue(result);
    std::string rn = std::string(getName(result).str());
    os << "; " << rn << ".set_data(ac_int<" << resFB << ", true>(" << on << "));";
    emitInfoAndNewLine(op);
    return;
  }
  // fp16/fp32 -> raw int bits: _fbits() reads data_ac_int().to_uint() (synthesis-safe),
  // then narrow to the destination integer type.
  if (opFB && !llvm::isa<FloatType>(resTy)) {
    indent();
    emitValue(result);
    os << " = (" << getSCTypeName(resTy) << ")_fbits(" << on << ");";
    emitInfoAndNewLine(op);
    return;
  }

  // int<->int (or anything involving double): same-width memcpy over trivial PODs.
  // TODO: REVISIT -- a double (Float64) bitcast falls here and keeps the memcpy, which
  // would hit the same CIN-71 void*-cast rejection at synthesis that the fp16/fp32
  // branches avoid. Latent only: no current design bitcasts a double.
  indent();
  emitValue(result);
  std::string rn = std::string(getName(result).str());
  os << ";\n";
  indent();
  os << getSCTypeName(opTy) << " _bc_" << rn << " = " << on << ";\n";
  indent();
  os << "std::memcpy(&" << rn << ", &_bc_" << rn << ", sizeof(" << rn << "));";
  emitInfoAndNewLine(op);
}

// --- native ac_int bit ops (replace the Vitis ap_int proxy forms) ---

void SystemCModuleEmitter::emitGetBit(allo::GetIntBitOp op) {  // override (base emitter)
  Value result = op.getResult();
  fixUnsignedType(result, op->hasAttr("unsigned"));
  Value num = op.getNum();
  unsigned nw = num.getType().getIntOrFloatBitWidth();
  indent();
  emitValue(result); // declares "<T> <res>"
  os << ";\n";
  std::string rn = std::string(getName(result).str());
  // num may be a native C int (int32_t) with no bit-index op -> copy into an
  // ac_int temp first, which always supports [i]/.slc/.set_slc.
  indent();
  os << "ac_int<" << nw << ", true> _bs_" << rn << " = ";
  emitValue(num);
  os << ";\n";
  indent();
  os << rn << " = _bs_" << rn << "[";
  emitValue(op.getIndex());
  os << "];";
  emitInfoAndNewLine(op);
}

void SystemCModuleEmitter::emitSetBit(allo::SetIntBitOp op) {  // override (base emitter)
  Value result = op.getResult();
  Value num = op.getNum();
  unsigned nw = num.getType().getIntOrFloatBitWidth();
  indent();
  emitValue(result); // "<T> <res>"
  os << ";\n";
  std::string rn = std::string(getName(result).str());
  indent();
  os << "ac_int<" << nw << ", true> _bs_" << rn << " = ";
  emitValue(num);
  os << ";\n";
  indent();
  os << "_bs_" << rn << "[";
  emitValue(op.getIndex());
  os << "] = ";
  emitValue(op.getVal());
  os << ";\n";
  indent();
  os << rn << " = _bs_" << rn << ";";
  emitInfoAndNewLine(op);
}

void SystemCModuleEmitter::emitGetSlice(allo::GetIntSliceOp op) {  // override (base emitter)
  Value result = op.getResult();
  fixUnsignedType(result, op->hasAttr("unsigned"));
  Value num = op.getNum();
  unsigned nw = num.getType().getIntOrFloatBitWidth();
  unsigned w = result.getType().getIntOrFloatBitWidth();
  // ac_int::slc<w>(lo) is a member fn; the emitted num may be a plain C int with
  // no .slc -> wrap it in an ac_int temp (mirror of emitSetSlice's set_slc case).
  indent();
  emitValue(result); // "<T> <res>"
  os << ";\n";
  std::string rn = std::string(getName(result).str());
  indent();
  os << "ac_int<" << nw << ", true> _bs_" << rn << " = ";
  emitValue(num);
  os << ";\n";
  indent();
  // A slice narrower than its result is zero-extended, as the LLVM lowering
  // does; the temp is signed, so the slice is taken as unsigned first (E2).
  if (unsigned sw = getSliceNarrowWidth(op)) {
    os << rn << " = ac_int<" << sw << ", false>(_bs_" << rn << ".slc<" << sw
       << ">(";
    emitValue(op.getLo());
    os << "));";
  } else {
    os << rn << " = _bs_" << rn << ".slc<" << w << ">(";
    emitValue(op.getLo());
    os << ");";
  }
  emitInfoAndNewLine(op);
}

void SystemCModuleEmitter::emitSetSlice(allo::SetIntSliceOp op) {  // override (base emitter)
  Value result = op.getResult();
  Value num = op.getNum();
  unsigned nw = num.getType().getIntOrFloatBitWidth();
  // ac_int::set_slc(lo, val) requires an ac_int val (its width = #bits set);
  // the emitted val may be a plain C int -> wrap it in an ac_int of the
  // slice's width (setSliceValueWidth, E2) so the right number of bits is
  // written. The dst likewise needs an ac_int temp (a native int32_t has no
  // .set_slc).
  unsigned vw = setSliceValueWidth(op);
  indent();
  emitValue(result); // "<T> <res>"
  os << ";\n";
  std::string rn = std::string(getName(result).str());
  indent();
  os << "ac_int<" << nw << ", true> _bs_" << rn << " = ";
  emitValue(num);
  os << ";\n";
  indent();
  os << "_bs_" << rn << ".set_slc(";
  emitValue(op.getLo());
  os << ", ac_int<" << vw << ", false>(";
  emitValue(op.getVal());
  os << "));\n";
  indent();
  os << rn << " = _bs_" << rn << ";";
  emitInfoAndNewLine(op);
}

// Sequential-stream read:  <result> = <port>.Pop();   (index ignored — in order)
void SystemCModuleEmitter::emitAffineLoad(affine::AffineLoadOp op) {  // override (base emitter)
  if (isCombStorage(op.getMemRef())) {
    emitCombStorageLoad(op.getResult(), op->hasAttr("unsigned"), op.getMemRef(),
                        [&]() { emitFlatIndex(op); });
    emitInfoAndNewLine(op);
    return;
  }
  // Random-access INPUT ('i') or read+write ('b') memory port: LOAD via the read pins.
  if (char d = memPortArgDir(op.getMemRef()); d == 'i' || d == 'b') {
    emitMemPortLoad(op.getMemRef(), op.getResult(), op->hasAttr("unsigned"),
                    [&]() { emitFlatIndex(op); });
    emitInfoAndNewLine(op);
    return;
  }
  if (streamArgDir(op.getMemRef()) != 'i') {
    VhlsModuleEmitter::emitAffineLoad(op); // normal array load
    return;
  }
  indent();
  Value result = op.getResult();
  fixUnsignedType(result, op->hasAttr("unsigned"));
  emitValue(result);
  os << " = ";
  emitValue(op.getMemRef(), 0, false);
  os << ".Pop();";
  emitInfoAndNewLine(op);
}

// Sequential-stream write:  <port>.Push(<value>);   (index ignored — in order)
void SystemCModuleEmitter::emitAffineStore(affine::AffineStoreOp op) {  // override (base emitter)
  if (isCombStorage(op.getMemRef())) {
    emitCombStorageStore(op.getMemRef(), op.getValueToStore(),
                         [&]() { emitFlatIndex(op); });
    emitInfoAndNewLine(op);
    return;
  }
  // Random-access OUTPUT ('o') or read+write ('b') memory port: STORE via the write
  // pins (no response; the memory applies it).
  if (char d = memPortArgDir(op.getMemRef()); d == 'o' || d == 'b') {
    emitMemPortStore(op.getMemRef(), op.getValueToStore(),
                     [&]() { emitFlatIndex(op); });
    emitInfoAndNewLine(op);
    return;
  }
  if (streamArgDir(op.getMemRef()) != 'o') {
    VhlsModuleEmitter::emitAffineStore(op); // normal array store
    return;
  }
  indent();
  emitValue(op.getMemRef(), 0, false);
  os << ".Push(";
  emitValue(op.getValueToStore());
  os << ");";
  emitInfoAndNewLine(op);
}

//===----------------------------------------------------------------------===//
// emitFunction split: kernel module vs top wiring module
//===----------------------------------------------------------------------===//

// fwd decl (defined near emitStreamEmpty): does func query empty()/full() on arg?
static bool streamArgQueried(func::FuncOp func, unsigned argIdx, bool wantEmpty);
static bool streamArgFlushed(func::FuncOp func, unsigned argIdx);

//===----------------------------------------------------------------------===//
// Declared combinational outputs (README D-13, `Wire[T, comb]`)
//
// Measured first by hand (dev/records/minitpu/u2_comb_read_2026-10-02.rst, form
// e): Catapult builds a clockless read block from an SC_METHOD that is sensitive
// to the kernel's wire inputs and to an array of sc_signal, beside the clocked
// thread that writes that array. The shape has three parts, generalised here:
//
//  1. STORAGE a cone reads becomes `sc_signal<T> name[N]` (a module member),
//     written in the reset action (Catapult CIN-233 refuses a signal the reset
//     action does not set; CIN-197 refuses a plain member array feeding a
//     combinational process). Loads become .read(), stores .write().
//  2. ONE SC_METHOD per kernel (`comb`) holds every comb port's cone -- the
//     put, and backwards from its value: wire_get of an input, loads of
//     storage, loads of iteration temporaries (`a: int32 = ...`) together with
//     the store that reaches them, and pure arithmetic. The thread drops the
//     puts and whatever only they needed.
//  3. THE RULE: the cone may read storage only before any store to it in the
//     iteration (program order), and may contain no stream or channel op, no
//     control flow, nothing defined outside the iteration (loop-carried or
//     induction-variable state), no memory port. Anything else is refused,
//     naming the port: a form that silently fell back to the thread would move
//     the port's latency, which D-1 forbids.
//
// The storage reset is the recorded deviation of this backend (F3 of the
// record, and of u2_comb_wire_impl_2026-10-02.rst): MiniTPU's register file is
// never reset; Catapult will not synthesise unreset signal storage written by
// a thread.
//===----------------------------------------------------------------------===//

bool SystemCModuleEmitter::isCombStorageGlobal(memref::GlobalOp g) {  // new (SystemC-only)
  return llvm::is_contained(comb.storageGlobals, g.getSymName().str());
}

bool SystemCModuleEmitter::isCombStorage(Value memref) {  // new (SystemC-only)
  // Unreset storage (D-14) is signal storage too, comb ports or not -- unless
  // the kernel is not Wire-only, where it is a plain member (unrst.member).
  if (auto gg = memref.getDefiningOp<memref::GetGlobalOp>())
    if (!unrst.member && llvm::is_contained(unrst.globals, gg.getName().str()))
      return true;
  if (comb.outPorts.empty())
    return false;
  if (llvm::is_contained(comb.storageAllocs, memref))
    return true;
  if (auto gg = memref.getDefiningOp<memref::GetGlobalOp>())
    return llvm::is_contained(comb.storageGlobals, gg.getName().str());
  return false;
}

bool SystemCModuleEmitter::skipOp(Operation *op) {  // override (base emitter)
  switch (combMode) {
  case CombMode::Normal:
    return false;
  case CombMode::Thread:
    return comb.threadDead.count(op) > 0;
  case CombMode::Method:
    return comb.coneSet.count(op) == 0;
  case CombMode::WriteMethod:
    return unrst.wrSet.count(op) == 0;
  }
  return false;
}

// <result> = <storage>[<flat index>].read();
void SystemCModuleEmitter::emitCombStorageLoad(Value result, bool isUnsigned, Value memref,
                                               llvm::function_ref<void()> emitIdx) {  // new (SystemC-only)
  fixUnsignedType(result, isUnsigned);
  indent();
  emitValue(result);
  os << " = " << getName(memref) << "[";
  if (llvm::cast<MemRefType>(memref.getType()).getRank() == 0)
    os << "0"; // a scalar: one-element signal array
  else
    emitIdx();
  os << "].read();";
}

// <storage>[<flat index>].write(<value>);
void SystemCModuleEmitter::emitCombStorageStore(Value memref, Value value,
                                                llvm::function_ref<void()> emitIdx) {  // new (SystemC-only)
  indent();
  os << getName(memref) << "[";
  if (llvm::cast<MemRefType>(memref.getType()).getRank() == 0)
    os << "0";
  else
    emitIdx();
  os << "].write(";
  emitValue(value);
  os << ");";
}

static Value combStoreTarget(Operation *o) {
  if (auto st = llvm::dyn_cast<memref::StoreOp>(o))
    return st.getMemRef();
  if (auto st = llvm::dyn_cast<affine::AffineStoreOp>(o))
    return st.getMemRef();
  return Value();
}
static Value combLoadTarget(Operation *o) {
  if (auto ld = llvm::dyn_cast<memref::LoadOp>(o))
    return ld.getMemRef();
  if (auto ld = llvm::dyn_cast<affine::AffineLoadOp>(o))
    return ld.getMemRef();
  return Value();
}
// The user-facing name of an array (its `name` attr or global symbol).
static std::string combArrayName(Value m) {
  if (auto *d = m.getDefiningOp()) {
    if (auto n = d->getAttrOfType<StringAttr>("name"))
      return n.getValue().str();
    if (auto gg = llvm::dyn_cast<memref::GetGlobalOp>(d))
      return gg.getName().str();
  }
  return "an array";
}
// The user-facing name of a wire/stream port: its construct's `name` at the
// region, found through the call that binds it; else the argument position.
static std::string combPortName(func::FuncOp func, Value v) {
  auto ba = llvm::dyn_cast<BlockArgument>(v);
  if (!ba)
    return "a value";
  auto mod = func->getParentOfType<ModuleOp>();
  std::string found;
  mod.walk([&](func::CallOp call) {
    if (!found.empty() || call.getCallee() != func.getName() ||
        ba.getArgNumber() >= call.getNumOperands())
      return;
    if (auto *d = call.getOperand(ba.getArgNumber()).getDefiningOp())
      if (auto n = d->getAttrOfType<StringAttr>("name"))
        found = n.getValue().str();
  });
  if (!found.empty())
    return "`" + found + "`";
  return "argument " + std::to_string(ba.getArgNumber());
}

// Build `comb` for this kernel. Returns false (after emitting the error, which
// names the port) when a comb port's cone cannot be a combinational process.
bool SystemCModuleEmitter::planComb(func::FuncOp func) {  // new (SystemC-only)
  comb = CombPlan();
  for (auto arg : llvm::enumerate(func.getArguments())) {
    auto wt = llvm::dyn_cast<WireType>(arg.value().getType());
    if (wt && wt.getComb() && streamDir(func, arg.index()) == 'o')
      comb.outPorts.push_back(arg.value());
  }
  if (comb.outPorts.empty())
    return true;
  Block &entry = func.front();
  // Is `b` the iteration block: the entry block, or the body of a kernel-level loop?
  auto isIterationBlock = [&](Block *b) {
    if (b == &entry)
      return true;
    auto fo = llvm::dyn_cast_or_null<affine::AffineForOp>(b->getParentOp());
    return fo && fo->getBlock() == &entry;
  };
  // The first store to `m` before `pos` among the top-level ops of `b`, nested
  // regions included; null if none.
  auto storedBefore = [&](Value m, Operation *pos, Block *b) -> Operation * {
    Operation *hit = nullptr;
    for (auto &o : *b) {
      if (&o == pos)
        break;
      o.walk([&](Operation *w) {
        if (!hit && combStoreTarget(w) == m)
          hit = w;
      });
      if (hit)
        break;
    }
    return hit;
  };
  auto refuse = [&](Operation *at, const std::string &pn, const std::string &why) {
    at->emitError("comb port ") << pn << " (" << func.getName() << "): " << why;
    return false;
  };

  for (Value port : comb.outPorts) {
    std::string pn = combPortName(func, port);
    // Exactly one put, at the top level of the iteration block.
    SmallVector<WirePutOp, 2> puts;
    func.walk([&](WirePutOp p) {
      if (p->getOperand(0) == port)
        puts.push_back(p);
    });
    if (puts.size() != 1)
      return refuse(func, pn, "a combinational output needs exactly one put per "
                    "iteration, found " + std::to_string(puts.size()));
    WirePutOp put = puts.front();
    Block *b = put->getBlock();
    if (!isIterationBlock(b))
      return refuse(put, pn, "the put is under control flow (a condition or an inner "
                    "loop); a combinational output must be driven unconditionally "
                    "every iteration");
    if (comb.body && comb.body != b)
      return refuse(put, pn, "its put is in a different loop from another comb port's");
    comb.body = b;
    // Backward cone of the put's value.
    SmallVector<Value, 16> work;
    comb.coneSet.insert(put);
    work.push_back(put->getOperand(1));
    while (!work.empty()) {
      Value v = work.pop_back_val();
      if (auto ba = llvm::dyn_cast<BlockArgument>(v)) {
        if (ba.getOwner() != &entry)
          return refuse(put, pn, "its value depends on the loop induction variable, "
                        "which is clocked state");
        auto wt = llvm::dyn_cast<WireType>(ba.getType());
        if (!wt || streamDir(func, ba.getArgNumber()) != 'i')
          return refuse(put, pn, "its value reads " + combPortName(func, ba) +
                        ", which is a stream, channel or memory port; a combinational "
                        "output may read only Wire inputs and storage");
        if (!llvm::is_contained(comb.sensInputs, ba))
          comb.sensInputs.push_back(ba);
        continue;
      }
      Operation *d = v.getDefiningOp();
      if (llvm::isa<arith::ConstantOp>(d))
        continue; // printed as a literal by getName; nothing to emit
      if (comb.coneSet.count(d))
        continue;
      if (d->getBlock() != b)
        return refuse(put, pn, "its value reads something computed outside the "
                      "iteration (loop-carried or clocked state), which a combinational "
                      "output cannot see");
      if (llvm::isa<StreamGetOp, StreamTryGetOp, ChannelGetOp, ChannelTryGetOp,
                    StreamPutOp, StreamTryPutOp, ChannelPutOp, ChannelTryPutOp>(d))
        return refuse(put, pn, "its value reads a stream or channel; a combinational "
                      "output may read only Wire inputs and storage");
      if (d->getNumRegions() != 0)
        return refuse(put, pn, "its value comes out of control flow (an if or a loop); "
                      "the cone must be straight-line");
      if (auto wg = llvm::dyn_cast<WireGetOp>(d)) {
        comb.coneSet.insert(d);
        work.push_back(wg->getOperand(0));
        continue;
      }
      if (Value m = combLoadTarget(d)) {
        if (llvm::isa<BlockArgument>(m))
          return refuse(put, pn, "its value reads memory port " + combPortName(func, m) +
                        "; a combinational output may read only Wire inputs and storage");
        Operation *dm = m.getDefiningOp();
        auto alloc = llvm::dyn_cast<memref::AllocOp>(dm);
        auto gg = llvm::dyn_cast<memref::GetGlobalOp>(dm);
        if (alloc && alloc->getBlock() == b) {
          // An iteration temporary: the reaching store joins the cone.
          if (llvm::cast<MemRefType>(m.getType()).getRank() != 0)
            return refuse(put, pn, "its value reads " + combArrayName(m) + ", an array "
                          "written inside the iteration; only scalar temporaries are "
                          "followed through");
          Operation *reaching = nullptr;
          bool conditional = false;
          for (auto &o : *b) {
            if (&o == d)
              break;
            if (combStoreTarget(&o) == m)
              reaching = &o;
            else if (o.getNumRegions())
              o.walk([&](Operation *w) {
                if (combStoreTarget(w) == m)
                  conditional = true;
              });
          }
          if (conditional)
            return refuse(put, pn, "its value reads temporary " + combArrayName(m) +
                          ", which is written under a condition in the iteration");
          if (!reaching)
            return refuse(put, pn, "its value reads temporary " + combArrayName(m) +
                          " before it is written in the iteration");
          comb.coneSet.insert(d);
          comb.coneSet.insert(reaching);
          comb.coneSet.insert(alloc);
          if (auto st = llvm::dyn_cast<memref::StoreOp>(reaching))
            work.push_back(st.getValueToStore());
          else
            work.push_back(llvm::cast<affine::AffineStoreOp>(reaching).getValueToStore());
          continue;
        }
        if (gg) {
          auto g = gg->getParentOfType<ModuleOp>().lookupSymbol<memref::GlobalOp>(gg.getName());
          if (!g || !isStatefulGlobal(g) || g->hasAttr("constant"))
            return refuse(put, pn, "its value reads constant array " + combArrayName(m) +
                          "; a comb cone reads Wire inputs, kernel-local storage and "
                          "@ Stateful storage");
        } else if (!alloc) {
          return refuse(put, pn, "its value reads " + combArrayName(m) + " through a view; "
                        "only a whole kernel-local or @ Stateful array can be comb storage");
        }
        // Storage: readable only before any store to it in the iteration.
        if (storedBefore(m, d, b))
          return refuse(put, pn, "its value reads " + combArrayName(m) + " after a store "
                        "to it in the same iteration; a combinational output sees only "
                        "the state loaded before the iteration's stores (README D-13). "
                        "Read first, then store");
        if (gg) {
          if (!llvm::is_contained(comb.storageGlobals, gg.getName().str()))
            comb.storageGlobals.push_back(gg.getName().str());
        } else if (!llvm::is_contained(comb.storageAllocs, m)) {
          comb.storageAllocs.push_back(m);
        }
        comb.coneSet.insert(d);
        for (auto idx : d->getOperands())
          if (idx != m)
            work.push_back(idx);
        continue;
      }
      if (combStoreTarget(d) || llvm::isa<memref::AllocOp, memref::GetGlobalOp>(d))
        return refuse(put, pn, "its value depends on a memory operation the cone cannot "
                      "follow");
      // Pure computation (arith, casts, bit ops, affine.apply, select, ...).
      comb.coneSet.insert(d);
      for (auto o : d->getOperands())
        work.push_back(o);
    }
  }
  // The thread's own reads of comb storage must come before its stores as well:
  // a signal written this iteration still reads the old value until the next
  // delta, so a read-after-write body would silently see stale data.
  {
    bool bad = false;
    Operation *badAt = nullptr;
    Value badMem;
    llvm::SmallPtrSet<Value, 4> written;
    comb.body->walk<WalkOrder::PreOrder>([&](Operation *w) {
      if (bad)
        return;
      if (Value m = combLoadTarget(w)) {
        if (isCombStorage(m) && written.count(m)) {
          bad = true, badAt = w, badMem = m;
        }
      } else if (Value m = combStoreTarget(w)) {
        if (isCombStorage(m))
          written.insert(m);
      }
    });
    if (bad) {
      badAt->emitError("comb storage ") << combArrayName(badMem) << " (" << func.getName()
          << ") is read after a store to it in the same iteration; signal storage "
             "returns the old value until the next cycle. Read first, then store";
      return false;
    }
  }
  // Program order of the cone.
  for (auto &o : *comb.body)
    if (comb.coneSet.count(&o))
      comb.coneOps.push_back(&o);
  // Thread-side dead code: the puts leave, then whatever only they consumed.
  for (Operation *o : comb.coneOps)
    if (llvm::isa<WirePutOp>(o))
      comb.threadDead.insert(o);
  auto allUsersDead = [&](Value v) {
    for (auto *u : v.getUsers())
      if (!comb.threadDead.count(u))
        return false;
    return true;
  };
  bool changed = true;
  while (changed) {
    changed = false;
    for (auto it = comb.coneOps.rbegin(); it != comb.coneOps.rend(); ++it) {
      Operation *o = *it;
      if (comb.threadDead.count(o))
        continue;
      bool dead = true;
      if (Value m = combStoreTarget(o)) {
        // dead when no live load of the temporary remains
        for (auto *u : m.getUsers())
          if (combLoadTarget(u) == m && !comb.threadDead.count(u))
            dead = false;
      } else {
        for (auto r : o->getResults())
          if (!allUsersDead(r))
            dead = false;
      }
      if (dead) {
        comb.threadDead.insert(o);
        changed = true;
      }
    }
  }
  return true;
}

//===----------------------------------------------------------------------===//
// Unreset storage (README D-14, `@ Stateful(reset=False)`)
//
// Measured by hand first (u2_comb_wire_impl_2026-10-02.rst, F3): Catapult
// refuses a signal an SC_THREAD writes unless its reset action sets it (CIN-233;
// no directive exempts it, forms b/e), and a thread cannot be reset-less
// (CIN-194). A signal written by a clock-edge SC_METHOD has no reset action to
// satisfy, and under `-RESET_CLEARS_ALL_REGS no` its flops come out plain (form
// f: MiniTPU's area to the um^2). So, for a kernel that stores to unreset
// storage:
//
//  1. The storage is `sc_signal<T> name[N]` (as comb storage), never written in
//     the reset action.
//  2. Every store to it, with its cone (address, data, and the conditions of
//     the ifs it sits under), is re-emitted in `void wr()`, registered as
//     `SC_METHOD(wr); sensitive << clk.pos();`. The thread drops the stores and
//     whatever only they needed.
//  3. THE RULE (refused at build, naming the storage). `wr` runs at EVERY clock
//     edge -- under reset, before the kernel's first iteration and after its
//     last -- so it may compute only what is a function of this cycle's inputs:
//       - the kernel is Wire-only: every argument a Wire, no stream, channel or
//         memory-port op (only then is one iteration one clock cycle);
//       - each store sits in the iteration block (the kernel-level loop body),
//         under nothing but ifs: no inner loop;
//       - its address, data and conditions read only Wire inputs, constants,
//         pure arithmetic and scalar iteration temporaries written unconditionally
//         earlier in the iteration -- no storage load (of this or any array), no
//         induction variable, nothing loop-carried;
//       - the thread reads the storage only before the iteration's stores (a
//         signal reads the old value until the next edge).
//  The thread keeps everything else; reset storage and every other kernel are
//  emitted as before. run.tcl gets `-RESET_CLEARS_ALL_REGS no` (hls.py, from
//  the `// allo unreset storage:` / `// allo unreset process:` markers this
//  emitter writes), scoped to the writing process.
//
// A kernel that is NOT Wire-only (a Stream, channel or array port; README
// D-14's lowering extended, U4 track C C2) iterates once per token, not per
// edge, so the rule cannot hold and is not applied: the storage is a plain
// module member that the thread reads and writes as any `@ Stateful` member,
// minus the reset action, and the directive is scoped to the thread (`run`).
// Only a comb cone reading it is refused there (signal storage written by a
// thread must be reset, CIN-233).
//===----------------------------------------------------------------------===//

bool SystemCModuleEmitter::planUnreset(func::FuncOp func) {  // new (SystemC-only)
  unrst = UnresetPlan();
  auto mod = func->getParentOfType<ModuleOp>();
  SmallVector<Operation *, 4> stores;
  func.walk([&](memref::GetGlobalOp gg) {
    auto g = mod.lookupSymbol<memref::GlobalOp>(gg.getName());
    if (!g || !g->hasAttr("allo.unreset") || !isStatefulGlobal(g) || g->hasAttr("constant"))
      return;
    if (!llvm::is_contained(unrst.globals, gg.getName().str()))
      unrst.globals.push_back(gg.getName().str());
    for (auto *u : gg.getResult().getUsers())
      if (combStoreTarget(u) == gg.getResult())
        stores.push_back(u);
  });
  // Wire-only kernel: one iteration is one clock edge, and the stores move to
  // the clock-edge `wr` method under THE RULE below. Any other kernel (a
  // Stream, channel or array port: an iteration per token, not per edge) keeps
  // the stores in its thread and the storage as a plain member with no reset
  // action (README D-14, lowering extended; U4 track C, C2).
  bool wireOnly = llvm::all_of(func.getArguments(), [](BlockArgument a) {
    return llvm::isa<WireType>(a.getType());
  });
  if (wireOnly)
    func.walk([&](Operation *o) {
      if (llvm::isa<StreamGetOp, StreamTryGetOp, ChannelGetOp, ChannelTryGetOp,
                    StreamPutOp, StreamTryPutOp, ChannelPutOp, ChannelTryPutOp>(o))
        wireOnly = false;
    });
  if (!unrst.globals.empty() && !wireOnly) {
    unrst.member = true;
    return true;
  }
  if (unrst.globals.empty() || stores.empty())
    return true;
  // The user's name for the storage: the `from`/`to` of any access to it.
  auto varName = [&](Value m) {
    for (auto *u : m.getUsers())
      for (const char *k : {"to", "from"})
        if (auto n = u->getAttrOfType<StringAttr>(k))
          return n.getValue().str();
    return combArrayName(m);
  };
  auto userName = [&](Operation *st) { return varName(combStoreTarget(st)); };
  auto refuse = [&](Operation *at, const std::string &nm, const std::string &why) {
    at->emitError("unreset storage `") << nm << "` (" << func.getName() << "): " << why
        << " (README D-14: its write is a clock-edge process with no reset action)";
    return false;
  };
  Block &entry = func.front();
  auto isIterationBlock = [&](Block *b) {
    if (b == &entry)
      return true;
    auto fo = llvm::dyn_cast_or_null<affine::AffineForOp>(b->getParentOp());
    return fo && fo->getBlock() == &entry;
  };
  for (Operation *st : stores) {
    std::string nm = userName(st);
    // The iteration block, reached through ifs only.
    SmallVector<Operation *, 4> ifs;
    Operation *top = st;
    while (top && !isIterationBlock(top->getBlock())) {
      Operation *p = top->getParentOp();
      if (!p || p == func.getOperation())
        break;
      if (!llvm::isa<scf::IfOp, affine::AffineIfOp>(p))
        return refuse(st, nm, "a store to it is inside a loop within the iteration; "
                      "the clock-edge write holds one iteration's stores, under ifs only");
      ifs.push_back(p);
      top = p;
    }
    if (!top || !isIterationBlock(top->getBlock()))
      return refuse(st, nm, "a store to it is not in the kernel's iteration block");
    Block *b = top->getBlock();
    if (unrst.body && unrst.body != b)
      return refuse(st, nm, "its stores are in different loops");
    unrst.body = b;
    unrst.wrSet.insert(st);
    for (Operation *f : ifs) {
      unrst.wrSet.insert(f);
      for (Region &r : f->getRegions())
        for (Block &blk : r)
          if (!blk.empty())
            unrst.wrSet.insert(blk.getTerminator());
    }
    // Backward cone of the address, the data and the conditions.
    SmallVector<Value, 16> work;
    for (Value o : st->getOperands())
      if (o != combStoreTarget(st))
        work.push_back(o);
    for (Operation *f : ifs)
      for (Value o : f->getOperands())
        work.push_back(o);
    while (!work.empty()) {
      Value v = work.pop_back_val();
      if (auto ba = llvm::dyn_cast<BlockArgument>(v)) {
        if (ba.getOwner() != &entry)
          return refuse(st, nm, "its write depends on the loop induction variable, "
                        "which a clock-edge process cannot see");
        if (streamDir(func, ba.getArgNumber()) != 'i')
          return refuse(st, nm, "its write reads " + combPortName(func, ba) +
                        ", which is not a Wire input");
        continue;
      }
      Operation *d = v.getDefiningOp();
      if (llvm::isa<arith::ConstantOp>(d))
        continue;
      if (unrst.wrSet.count(d))
        continue;
      Operation *dTop = b->findAncestorOpInBlock(*d);
      if (!dTop)
        return refuse(st, nm, "its write reads something computed outside the iteration "
                      "(loop-carried or clocked state)");
      if (d->getNumRegions() != 0)
        return refuse(st, nm, "its write reads a value that comes out of control flow");
      if (auto wg = llvm::dyn_cast<WireGetOp>(d)) {
        unrst.wrSet.insert(d);
        work.push_back(wg->getOperand(0));
        continue;
      }
      if (Value m = combLoadTarget(d)) {
        auto alloc = m.getDefiningOp<memref::AllocOp>();
        if (!alloc || alloc->getBlock() != b ||
            llvm::cast<MemRefType>(m.getType()).getRank() != 0)
          return refuse(st, nm, "its write reads " + combArrayName(m) +
                        "; the address, data and enable of a clock-edge write may read "
                        "only Wire inputs, constants and scalar iteration temporaries, "
                        "not storage");
        Operation *reaching = nullptr;
        bool conditional = false;
        for (auto &o : *b) {
          if (&o == dTop)
            break;
          if (combStoreTarget(&o) == m)
            reaching = &o;
          else if (o.getNumRegions())
            o.walk([&](Operation *w) {
              if (combStoreTarget(w) == m)
                conditional = true;
            });
        }
        if (conditional)
          return refuse(st, nm, "its write reads temporary " + combArrayName(m) +
                        ", which is written under a condition in the iteration");
        if (!reaching)
          return refuse(st, nm, "its write reads temporary " + combArrayName(m) +
                        " before it is written in the iteration");
        unrst.wrSet.insert(d);
        unrst.wrSet.insert(reaching);
        unrst.wrSet.insert(alloc);
        work.push_back(reaching->getOperand(0)); // the value stored
        continue;
      }
      if (combStoreTarget(d) || llvm::isa<memref::AllocOp, memref::GetGlobalOp>(d))
        return refuse(st, nm, "its write depends on a memory operation the clock-edge "
                      "process cannot follow");
      unrst.wrSet.insert(d);
      for (auto o : d->getOperands())
        work.push_back(o);
    }
  }
  // The thread's (and the cones') reads of the storage come before its stores.
  {
    llvm::SmallPtrSet<Value, 4> written;
    Operation *badAt = nullptr;
    Value badMem;
    unrst.body->walk<WalkOrder::PreOrder>([&](Operation *w) {
      if (badAt)
        return;
      if (Value m = combLoadTarget(w)) {
        if (written.count(m))
          badAt = w, badMem = m;
      } else if (Value m = combStoreTarget(w)) {
        if (auto gg = m.getDefiningOp<memref::GetGlobalOp>())
          if (llvm::is_contained(unrst.globals, gg.getName().str()))
            written.insert(m);
      }
    });
    if (badAt)
      return refuse(badAt, varName(badMem),
                    "it is read after a store to it in the same iteration; signal storage "
                    "returns the old value until the next edge. Read first, then store");
  }
  return true;
}

// Thread-side dead code for the moved stores (D-14), run after planComb: the
// stores to unreset storage leave the thread, then whatever only they needed
// (the ifs they emptied, their temporaries, their wire reads).
void SystemCModuleEmitter::unresetThreadDead() {  // new (SystemC-only)
  if (unrst.wrSet.empty())
    return;
  SmallVector<Operation *, 32> cand; // pre-order over the iteration block
  unrst.body->walk<WalkOrder::PreOrder>([&](Operation *o) {
    if (unrst.wrSet.count(o) || comb.coneSet.count(o))
      cand.push_back(o);
  });
  for (Operation *o : cand)
    if (Value m = combStoreTarget(o))
      if (auto gg = m.getDefiningOp<memref::GetGlobalOp>())
        if (llvm::is_contained(unrst.globals, gg.getName().str()))
          comb.threadDead.insert(o);
  bool changed = true;
  while (changed) {
    changed = false;
    for (auto it = cand.rbegin(); it != cand.rend(); ++it) {
      Operation *o = *it;
      if (comb.threadDead.count(o))
        continue;
      bool dead = true;
      if (o->hasTrait<OpTrait::IsTerminator>()) {
        dead = comb.threadDead.count(o->getParentOp()) > 0;
      } else if (o->getNumRegions()) {
        for (Region &r : o->getRegions())
          for (Block &blk : r)
            for (Operation &in : blk)
              if (!in.hasTrait<OpTrait::IsTerminator>() && !comb.threadDead.count(&in))
                dead = false;
        for (auto r : o->getResults())
          if (!r.use_empty())
            dead = false;
      } else if (Value m = combStoreTarget(o)) {
        for (auto *u : m.getUsers())
          if (combLoadTarget(u) == m && !comb.threadDead.count(u))
            dead = false;
      } else {
        for (auto r : o->getResults())
          for (auto *u : r.getUsers())
            if (!comb.threadDead.count(u))
              dead = false;
      }
      if (dead) {
        comb.threadDead.insert(o);
        changed = true;
      }
    }
  }
}

// csim only: `@ Stateful` persists across calls of the built module (README D-11).
// Each call of the module is one process (compile + run of this testbench), so
// the state crosses calls through a file: sc_main saves every stateful instance's
// members to allo_state_<instance>.data at exit, and the thread reloads them
// right after its reset action when the runner (allo/backend/hls.py) sets
// ALLO_STATE_RESUME -- which it does on every call after the first; `mod.reset()`
// clears the files. Values cross exactly like the input/output data files
// (tbIntKind): an ac_int of any width as decimal text (_wrwide/_rdwide), a
// native unsigned as `unsigned long long`, a native signed as `long long`, a
// float as its raw bits -- so a value round-trips bit-exact (a uint64 >= 2^63 or
// an ac_int wider than 64 bits through `long long` would not; S7/S8).
// Under __SYNTHESIS__ none of this exists: the RTL's contract is "between resets".
void SystemCModuleEmitter::emitStatefulStateIO(
    llvm::ArrayRef<memref::GlobalOp> statefulGlobals) {  // new (SystemC-only)
  // Signal storage (comb storage, D-13; unreset storage, D-14) is a flat
  // `sc_signal<T> name[N]`, so it is reached as `name[_s].read()/.write()`.
  // Which process may write it matters (sc_signal's one-writer rule): comb
  // storage belongs to the thread, which reloads it after its reset action like
  // any member; unreset storage belongs to the clock-edge `wr` method, which has
  // no reset action, so it is reloaded before simulation starts
  // (start_of_simulation, no writer yet) -- consistent with D-14, since unreset
  // storage keeps its contents across a reset in the RTL too.
  bool anyUnreset = false;
  // `body` is called with the indexed element (`name[_s0][_s1]`, or `name[_s]`
  // for signal storage), the element C type, isFloat, isSignal and isUnreset,
  // inside one loop nest per global.
  auto forEachElement = [&](llvm::function_ref<void(const std::string &,
                                                    const std::string &, bool,
                                                    bool, bool)>
                                body) {
    for (auto g : statefulGlobals) {
      auto at = llvm::cast<ShapedType>(g.getType());
      bool unr = isUnresetSignalGlobal(g);
      bool sig = unr || isCombStorageGlobal(g);
      anyUnreset |= unr;
      std::string ctype =
          sig ? std::string(getStreamPayloadTypeName(at.getElementType(),
                                                     g->hasAttr("unsigned")).str())
              : std::string(getSCTypeName(at.getElementType()).str());
      std::string lv = g.getSymName().str();
      if (sig) {
        int64_t total = 1;
        for (auto s : at.getShape())
          total *= s;
        indent();
        os << "for (int _s = 0; _s < " << total << "; ++_s) ";
        lv += "[_s]";
      } else {
        unsigned rank = at.getRank();
        for (unsigned d = 0; d < rank; ++d) {
          indent();
          os << "for (int _s" << d << " = 0; _s" << d << " < " << at.getShape()[d]
             << "; ++_s" << d << ") ";
        }
        for (unsigned d = 0; d < rank; ++d)
          lv += "[_s" + std::to_string(d) + "]";
        if (rank == 0)
          indent();
      }
      body(lv, ctype, isFloatCType(ctype), sig, unr);
    }
  };
  os << "#ifndef __SYNTHESIS__\n";
  indent(); os << "// csim only: `@ Stateful` across calls of the built module (README D-11)\n";
  indent(); os << "void __allo_state_save(std::ostream &_o) {\n";
  addIndent();
  forEachElement([&](const std::string &lv0, const std::string &ctype, bool isF,
                     bool sig, bool) {
    std::string lv = sig ? lv0 + ".read()" : lv0;
    char kind = tbIntKind(ctype);
    if (isF)
      os << "_o << _fbits(" << lv << ") << \"\\n\";\n";
    else if (kind == 'a')
      // One statement: it is the body of the brace-less `for` nest above.
      os << "{ _wrwide(_o, " << lv << "); _o << \"\\n\"; }\n";
    else
      os << "_o << (" << (kind == 'u' ? "unsigned long long" : "long long")
         << ")(" << lv << ") << \"\\n\";\n";
  });
  reduceIndent();
  indent(); os << "}\n";
  // _unrst selects which storage this pass assigns (the other is read and
  // dropped, keeping the file's order): false from the thread, true from
  // start_of_simulation for the `wr` method's unreset storage.
  indent(); os << "void __allo_state_load(std::istream &_i, bool _unrst) {\n";
  addIndent();
  forEachElement([&](const std::string &lv, const std::string &ctype, bool isF,
                     bool sig, bool unr) {
    std::string guard = unr ? "if (_unrst) " : "if (!_unrst) ";
    auto assign = [&](const std::string &v) {
      return guard + (sig ? lv + ".write(" + v + ");" : lv + " = " + v + ";");
    };
    if (isF)
      os << "{ unsigned long long _v; _i >> _v; "
         << assign("_ffrombits< " + ctype + " >(_v)") << " }\n";
    else if (tbIntKind(ctype) == 'a')
      os << "{ " << ctype << " _v; _rdwide(_i, _v); " << assign("_v") << " }\n";
    else
      os << "{ " << (tbIntKind(ctype) == 'u' ? "unsigned long long" : "long long")
         << " _v; _i >> _v; " << assign("(" + ctype + ")_v") << " }\n";
  });
  reduceIndent();
  indent(); os << "}\n";
  indent(); os << "void __allo_state_resume(bool _unrst = false) {\n";
  addIndent();
  indent(); os << "if (!std::getenv(\"ALLO_STATE_RESUME\")) return;\n";
  indent(); os << "std::ifstream _f(std::string(\"allo_state_\") + basename() + \".data\");\n";
  indent(); os << "if (_f) __allo_state_load(_f, _unrst);\n";
  reduceIndent();
  indent(); os << "}\n";
  if (anyUnreset) {
    indent();
    os << "void start_of_simulation() { __allo_state_resume(true); }  "
          "// unreset storage (D-14): before `wr` first runs\n";
  }
  os << "#endif\n";
}

void SystemCModuleEmitter::emitKernelModule(func::FuncOp func) {  // new (SystemC-only)
  auto name = func.getName();
  // README D-13: classify the declared combinational outputs first; a refused
  // cone stops emission here rather than producing a registered port.
  // README D-14: unreset storage's stores move to a clock-edge method; refused
  // here (naming the storage) when they cannot be separated from the thread.
  if (!planUnreset(func) || !planComb(func)) {
    state.encounteredError = true;
    return;
  }
  planWireDefer(func);  // after planComb: comb outputs are not deferred
  // Member unreset storage (C2) is written by the thread; a comb cone (D-13)
  // can read only signal storage, and Catapult resets every signal a thread
  // writes (CIN-233). That combination genuinely cannot be unreset.
  if (unrst.member)
    for (auto &gname : unrst.globals)
      if (llvm::is_contained(comb.storageGlobals, gname)) {
        std::string user = gname;
        if (auto g = func->getParentOfType<ModuleOp>().lookupSymbol<memref::GlobalOp>(gname))
          if (auto n = g->getAttrOfType<StringAttr>("allo.unreset"))
            user = n.getValue().str();
        func.emitError("unreset storage `")
            << user << "` (" << func.getName()
            << "): a comb output reads it in a kernel that is not Wire-only; comb "
               "storage is a signal the thread writes, and Catapult resets every "
               "signal a thread writes (CIN-233) (README D-14)";
        state.encounteredError = true;
        return;
      }
  unresetThreadDead();
  flushPorts.clear();
  os << "SC_MODULE(" << name << ") {\n";
  addIndent();

  // Clock + reset (required for synthesizable clocked threads).
  indent(); os << "sc_in_clk clk;\n";
  indent(); os << "sc_in<bool> rst;\n";
  // Hardware completion flag: raised (synthesized logic, RTL-observable) after the
  // kernel's single pass. The top ANDs all kernels' `done` into a top-level output
  // port the tb polls -- a real done signal that works in RTL cosim, unlike the
  // C-side __allo_done counter (which the synthesized DUT can't increment, forcing
  // the tb to burn a huge fixed completion cap every cosim).
  indent(); os << "sc_out<bool> done;\n";

  // Ports + members from arguments.
  SmallVector<std::string, 4> streamPorts;
  SmallVector<std::string, 2> scalarPorts;
  // sc_out wire ports needing a reset-action write (Catapult CIN-233), each paired
  // with the ZERO EXPRESSION for its type. A plain `0` is wrong for a float payload:
  // sc_out<ac_ieee_float<binary32>>::write takes const T& and there is no implicit
  // int->T conversion, so `.write(0)` fails to compile. (The deleted AlloMemW used
  // _mem_decode<T>(0) for exactly this reason.)
  SmallVector<std::pair<std::string, std::string>, 4> wireOutPorts;
  // Zero literal for a payload type: floats need an explicit construction.
  auto zeroOf = [&](Type et, const std::string &tn) -> std::string {
    return llvm::isa<FloatType>(et) ? (tn + "(0.0f)") : std::string("0");
  };
  // valid_only channel ports: (portName, payloadType, dir). Each gets a pair of
  // modulario-annotated accessor methods, mirroring how Connections implements
  // Push/PushNB/Pop/PopNB -- see emitValidOnlyAccessors.
  SmallVector<std::tuple<std::string, std::string, char>, 4> vonlyPorts;
  // Memory-pin arrays: {port name, address type, data type, dir}. Drives the generated
  // _rd/_wr accessors below -- the RAM pin sequence must live in a METHOD so it can
  // carry `#pragma design modulario`, which is what makes Catapult treat it as a
  // cycle-accurate interface instead of signal writes it may schedule freely.
  SmallVector<std::tuple<std::string, std::string, std::string, char>, 4> memPins;
  // Self-FIFO base name + depth: this kernel maintains a synchronous occupancy
  // counter per self-FIFO so empty()/full() read the LOGICAL fill (put -> ++,
  // get -> --) instead of the clocked AlloFifo's handshake, which lags by a cycle
  // and made empty()/full() read stale in RTL cosim (off vs the functional sim).
  SmallVector<std::pair<std::string, int64_t>, 4> localFifos;
  for (auto arg : llvm::enumerate(func.getArguments())) {
    unsigned i = arg.index();
    Value v = arg.value();
    // Duplicate stream/channel arg: reuse the primary arg's port (already named,
    // since it sits at a lower index). No new port, no reset, no binding.
    if (Value primary = aliasOf(v)) {
      state.nameTable[v] = getName(primary);
      continue;
    }
    indent();
    if (llvm::isa<IntegerType, IndexType>(v.getType())) {
      // Generalized PID coordinates remain ports so replicas share one module.
      std::string pn = std::string(addName(v, /*isPtr=*/false).str());
      scalarPorts.push_back(pn);
      os << "sc_in< " << getSCTypeName(v.getType()) << " > " << pn << ";\n";
    } else if (auto st = llvm::dyn_cast<StreamType>(v.getType())) {
      std::string pn = std::string(addName(v, /*isPtr=*/false).str());
      if (isLocalStream(v)) {
        // self-FIFO (one kernel both produces AND queries it): realized as a
        // bounded MatchLib AlloFifo wired as a self-loop at the top. This one
        // kernel therefore needs BOTH ends -- an Out (enq: put/try_put/full) and
        // an In (deq: get/try_get/empty). A bounded FIFO makes Full()/Empty()
        // correct, unlike an unbounded ac_channel.
        std::string T = std::string(getStreamPayloadTypeName(st.getBaseType(), linkPayloadUnsigned(v)).str());
        std::string en = pn + "_enq", dq = pn + "_deq";
        streamPorts.push_back(en);
        streamPorts.push_back(dq);
        localFifos.push_back({pn, st.getDepth()});
        os << "Connections::Out< " << T << " > " << en << ";\n";
        indent();
        os << "Connections::In< " << T << " > " << dq << ";\n";
      } else {
        // stream arg -> Connections::In/Out<T> port (direction from stypes)
        char d = streamDir(func, i);
        streamPorts.push_back(pn);
        os << (d == 'o' ? "Connections::Out< " : "Connections::In< ");
        os << getStreamPayloadTypeName(st.getBaseType(), linkPayloadUnsigned(v)) << " > " << pn << ";\n";
        // Occupancy sideband inputs: added ONLY where this kernel actually queries
        // empty()/full() (gate on usage, not direction -- a producer may query
        // full() on its Out-stream), and only for buffered streams (depth>=1) that
        // have an AlloFifo to source them. sc_in<bool> needs no Reset().
        // README D-25: the consumer of a flushable stream drives the FIFO's
        // clear as a toggle (one flip per flush, no deassert to schedule).
        if (d != 'o' && streamArgFlushed(func, i)) {
          indent();
          os << "sc_out<bool> " << pn << "_clr;  // flush toggle (D-25)\n";
          indent();
          os << "bool " << pn << "_tog;\n";
          flushPorts.push_back(pn);
        }
        if (st.getDepth() != 0) {
          if (streamArgQueried(func, i, /*wantEmpty=*/true)) {
            indent();
            os << "sc_in<bool> " << pn << "_empty;\n";
          }
          if (streamArgQueried(func, i, /*wantEmpty=*/false)) {
            indent();
            os << "sc_in<bool> " << pn << "_full;\n";
          }
        }
      }
    } else if (auto ct = llvm::dyn_cast<ChannelType>(v.getType())) {
      char d = streamDir(func, i);
      std::string pn = std::string(addName(v, /*isPtr=*/false).str());
      std::string T = std::string(
          getStreamPayloadTypeName(ct.getBaseType(), linkPayloadUnsigned(v)).str());
      if (isValidOnlyChannel(v)) {
        // valid_only -> raw data + valid ports, NO ready and NO Connections
        // transactor. Not added to streamPorts: sc_in/sc_out have no .Reset().
        // A driven sc_out must still be written in the reset action (CIN-233), so
        // an OUT bundle's two ports are tracked in wireOutPorts like a Wire's.
        if (d == 'o') {
          // A float-payload valid_only channel hits the same int->T problem.
          std::string vzero = zeroOf(ct.getBaseType(), T);
          wireOutPorts.push_back({pn + "_dat", vzero});
          wireOutPorts.push_back({pn + "_vld", "0"});
        }
        os << (d == 'o' ? "sc_out< " : "sc_in< ") << T << " > " << pn << "_dat;\n";
        indent();
        os << (d == 'o' ? "sc_out<bool> " : "sc_in<bool> ") << pn << "_vld;\n";
        vonlyPorts.push_back({pn, T, d});
      } else {
        // valid_ready -> Connections::In/Out<T> port (combinational, no buffer)
        streamPorts.push_back(pn);
        os << (d == 'o' ? "Connections::Out< " : "Connections::In< ");
        os << T << " > " << pn << ";\n";
      }
    } else if (auto wt = llvm::dyn_cast<WireType>(v.getType())) {
      // wire arg -> raw sc_in/sc_out<T> port (combinational, no handshake).
      // NOT added to streamPorts: sc ports have no Connections .Reset(). A driven
      // sc_out must still be set in the reset action (Catapult CIN-233), so an
      // OUT wire is tracked separately in wireOutPorts.
      char d = streamDir(func, i);
      std::string pn = std::string(addName(v, /*isPtr=*/false).str());
      // A comb output (D-13) is driven by the SC_METHOD alone: a second driver in
      // the thread's reset action would be a multiply-driven signal.
      if (d == 'o' && !llvm::is_contained(comb.outPorts, v))
        wireOutPorts.push_back({pn, "0"});
      os << (d == 'o' ? "sc_out< " : "sc_in< ");
      os << getStreamPayloadTypeName(wt.getBaseType(), linkPayloadUnsigned(v)) << " > " << pn;
      os << ";" << (llvm::is_contained(comb.outPorts, v) ? "  // comb (D-13): driven by SC_METHOD comb" : "") << "\n";
    } else if (auto mt = llvm::dyn_cast<MemRefType>(v.getType())) {
      char d = argDir(func, i);
      if ((d == 'i' || d == 'o') && isSeqStreamable(v) && !forceMemPort(v)) {
        // sequential-stream: boundary array arg -> Connections stream port
        // (body's a[i]/b[i]=v become .Pop()/.Push() via the affine overrides)
        std::string pn = std::string(addName(v, /*isPtr=*/false).str());
        streamPorts.push_back(pn);
        os << (d == 'o' ? "Connections::Out< " : "Connections::In< ");
        os << getStreamPayloadTypeName(mt.getElementType(), linkPayloadUnsigned(v)) << " > " << pn << ";\n";
      } else if (d == 'i' || d == 'b') {
        // random-access INPUT ('i') or read+write ('b') array -> RAM pins. 'i' gets
        // the read bundle; 'b' additionally gets the write bundle below, because it
        // both loads and stores through the same boundary array.
        std::string pn = std::string(addName(v, /*isPtr=*/false).str());
        int64_t total = 1;
        for (auto s : mt.getShape())
          total *= s;
        // RAM PINS, not a Connections req/rsp pair: address+enable out, data in.
        // Matches Catapult's ccs_ramifc_w_handshake_r and the Vitis path's
        // _rsc_radr/_re/_q, so the boundary is a memory an integrator recognises.
        // These are raw sc_ports: no .Reset(), so the driven ones are registered in
        // wireOutPorts, which writes them in the reset action (Catapult CIN-233).
        std::string aT = "ac_int<" + std::to_string(scAddrW(total)) + ", false>";
        std::string dT = std::string(getStreamPayloadTypeName(
            mt.getElementType(), linkPayloadUnsigned(v)).str());
        wireOutPorts.push_back({pn + "_radr", "0"});
        wireOutPorts.push_back({pn + "_re", "0"});
        os << "sc_out< " << aT << " > " << pn << "_radr;\n";
        indent(); os << "sc_out<bool> " << pn << "_re;\n";
        indent(); os << "sc_in< " << dT << " > " << pn << "_q;\n";
        // _rrdy: the memory's "I can serve you" line. INPUT, so it is not in
        // wireOutPorts (which exists to drive sc_outs in the reset action).
        indent(); os << "sc_in<bool> " << pn << "_rrdy;\n";
        if (d == 'b') { // read+write: add the write side of the same memory
          std::string dzero = zeroOf(mt.getElementType(), dT);
          wireOutPorts.push_back({pn + "_wadr", "0"});
          wireOutPorts.push_back({pn + "_d", dzero});
          wireOutPorts.push_back({pn + "_we", "0"});
          indent(); os << "sc_out< " << aT << " > " << pn << "_wadr;\n";
          indent(); os << "sc_out< " << dT << " > " << pn << "_d;\n";
          indent(); os << "sc_out<bool> " << pn << "_we;\n";
          indent(); os << "sc_in<bool> " << pn << "_wrdy;\n";
        }
        memPins.push_back({pn, aT, dT, d});
      } else if (d == 'o') {
        // random-access OUTPUT array -> write-only RAM pins. Body stores become
        // <arr>_wr(addr, val) via the affine store override.
        std::string pn = std::string(addName(v, /*isPtr=*/false).str());
        int64_t total = 1;
        for (auto s : mt.getShape())
          total *= s;
        // RAM PINS (write side), mirroring ccs_ramifc_w_handshake_w: address, data
        // and enable all OUT. No data comes back, so there is no `q` here -- the
        // write-only case is genuinely 3 pins, not a truncated read port.
        std::string aT = "ac_int<" + std::to_string(scAddrW(total)) + ", false>";
        std::string dT = std::string(getStreamPayloadTypeName(
            mt.getElementType(), linkPayloadUnsigned(v)).str());
        std::string dzero = zeroOf(mt.getElementType(), dT);
        wireOutPorts.push_back({pn + "_wadr", "0"});
        wireOutPorts.push_back({pn + "_d", dzero});
        wireOutPorts.push_back({pn + "_we", "0"});
        os << "sc_out< " << aT << " > " << pn << "_wadr;\n";
        indent(); os << "sc_out< " << dT << " > " << pn << "_d;\n";
        indent(); os << "sc_out<bool> " << pn << "_we;\n";
        indent(); os << "sc_in<bool> " << pn << "_wrdy;\n";
        memPins.push_back({pn, aT, dT, d});
      } else {
        // non-directional memref -> internal array member (fallback)
        os << getSCTypeName(mt.getElementType()) << " " << addName(v, /*isPtr=*/false);
        for (auto s : mt.getShape())
          os << "[" << s << "]";
        os << ";\n";
      }
    }
  }

  // Stateful variables (`x: T @ Stateful`) as MODULE MEMBERS, initialised in the reset
  // action below. Not locals in run(): an SC_THREAD body runs on a coroutine stack of
  // only ~64KB, and a large stateful array would overflow it and segfault at run time
  // with no useful message (the same trap the const-array block documents -- test_mlp's
  // 128KB weight array). Members also can't be `static`, which would share the state
  // across every instance of this module and skip the reset. This is the shape MatchLib
  // uses for its own state, and Catapult registers it identically.
  llvm::SmallVector<memref::GlobalOp, 4> statefulGlobals;
  func.walk([&](memref::GetGlobalOp gg) {
    auto g = gg->getParentOfType<ModuleOp>()
                 .lookupSymbol<memref::GlobalOp>(gg.getName());
    if (!g || !isStatefulGlobal(g) || g->hasAttr("constant"))
      return;
    for (auto &e : statefulGlobals)
      if (e.getSymName() == g.getSymName())
        return;
    statefulGlobals.push_back(g);
  });
  for (auto &g : statefulGlobals) {
    // The sign first: fixUnsignedType retypes the global (i16 -> ui16), so a
    // type read before it declared a `UInt` member signed (int16_t).
    fixUnsignedType(g, g->hasAttr("unsigned"));
    auto at = llvm::cast<ShapedType>(g.getType());
    // `s.partition(.., Complete)` on the Stateful: registers, spelled for
    // Catapult as hls_resource [Register] before the member (the pragma
    // emitArrayDirectivesPreheader writes for a partitioned local array).
    if (auto mt = llvm::dyn_cast<MemRefType>(g.getType()))
      if (allo::getLayoutMap(mt)) {
        bool full = true;
        for (int64_t dim = 0; dim < mt.getRank(); ++dim)
          if (!allo::isFullyPartitioned(mt, dim))
            full = false;
        if (full) {
          indent();
          os << "#pragma hls_resource " << g.getSymName().str()
             << "_rsc variables=\"" << g.getSymName().str()
             << "\" map_to_module=\"[Register]\"\n";
        }
      }
    indent();
    if (isCombStorageGlobal(g) || isUnresetSignalGlobal(g)) {
      // Read by a comb cone (D-13): signal storage, flattened, shared by the
      // thread (writes) and the SC_METHOD (reads). Catapult CIN-197 refuses a
      // plain member here. Unreset storage (D-14) is the same signal storage,
      // written by the clock-edge `wr` method and never by the reset action.
      int64_t total = 1;
      for (auto &s : at.getShape())
        total *= s;
      os << "sc_signal< "
         << getStreamPayloadTypeName(at.getElementType(), g->hasAttr("unsigned"))
         << " > " << g.getSymName() << "[" << total << "];  // "
         << (isUnresetSignalGlobal(g) ? "@ Stateful(reset=False), unreset signal storage (D-14)"
                                      : "@ Stateful, comb storage")
         << "\n";
      continue;
    }
    emitStatefulGlobalElementType(at.getElementType());
    os << " " << g.getSymName();
    for (auto &s : at.getShape())
      os << "[" << s << "]";
    os << (isUnresetGlobal(g) ? ";  // @ Stateful(reset=False), unreset member (D-14)\n"
                              : ";  // @ Stateful\n");
  }
  // Kernel-local arrays read by a comb cone (D-13): the same signal storage,
  // declared here instead of in the thread, zeroed in the reset action.
  for (Value m : comb.storageAllocs) {
    auto *alloc = m.getDefiningOp();
    auto mt = llvm::cast<MemRefType>(m.getType());
    std::string nm;
    if (auto n = alloc->getAttrOfType<StringAttr>("name"))
      nm = n.getValue().str();
    Value mv = m;
    fixUnsignedType(mv, alloc->hasAttr("unsigned"));
    std::string sig = std::string(addName(mv, /*isPtr=*/false, nm).str());
    int64_t total = 1;
    for (auto s : mt.getShape())
      total *= s;
    indent();
    os << "sc_signal< "
       << getStreamPayloadTypeName(mt.getElementType(), alloc->hasAttr("unsigned"))
       << " > " << sig << "[" << total << "];  // comb storage (D-13)\n";
  }
  if (!statefulGlobals.empty()) {
    statefulKernels.insert(func.getName());
    emitStatefulStateIO(statefulGlobals);
  }

  // Constructor: name the ports + register a clocked, reset-aware thread.
  indent(); os << "SC_HAS_PROCESS(" << name << ");\n";
  indent(); os << name << "(sc_module_name n) : sc_module(n), done(\"done\")";
  for (auto &pn : scalarPorts)
    os << ", " << pn << "(\"" << pn << "\")";
  for (auto &pn : streamPorts)
    os << ", " << pn << "(\"" << pn << "\")";
  os << " {\n";
  addIndent();
  indent(); os << "SC_THREAD(run);\n";
  indent(); os << "sensitive << clk.pos();\n";
  indent(); os << alloResetFn() << "(rst, false);\n";
  if (!comb.outPorts.empty()) {
    // The combinational process (D-13): sensitive to the Wire inputs its cones
    // read and to every element of the storage they read.
    reserveName("comb");
    indent(); os << "SC_METHOD(comb);\n";
    if (!comb.sensInputs.empty()) {
      indent(); os << "sensitive";
      for (Value in : comb.sensInputs)
        os << " << " << getName(in);
      os << ";\n";
    }
    auto sensArray = [&](const std::string &nm, int64_t total) {
      indent();
      os << "for (int _ci = 0; _ci < " << total << "; ++_ci) sensitive << " << nm
         << "[_ci];\n";
    };
    for (Value m : comb.storageAllocs) {
      int64_t total = 1;
      for (auto s : llvm::cast<MemRefType>(m.getType()).getShape())
        total *= s;
      sensArray(std::string(getName(m).str()), total);
    }
    for (auto &g : statefulGlobals)
      if (isCombStorageGlobal(g)) {
        int64_t total = 1;
        for (auto s : llvm::cast<ShapedType>(g.getType()).getShape())
          total *= s;
        sensArray(g.getSymName().str(), total);
      }
    // Read by the latency manifest (allo/backend/catapult.py): these ports are
    // `comb`, not a latency number.
    indent(); os << "// allo comb ports:";
    for (Value p : comb.outPorts)
      os << " " << getName(p);
    os << "\n";
  }
  if (!unrst.wrSet.empty()) {
    // The unreset storage's writer (D-14): a clock-edge method with no reset
    // action (Catapult CIN-233 binds only a thread's). dont_initialize keeps
    // csim from running it once at time 0, which the RTL flop never does.
    reserveName("wr");
    indent(); os << "SC_METHOD(wr);\n";
    indent(); os << "sensitive << clk.pos();\n";
    os << "#ifndef __SYNTHESIS__\n";
    indent(); os << "dont_initialize();\n";
    os << "#endif\n";
  }
  if (!unrst.globals.empty()) {
    // Read by run.tcl generation (-RESET_CLEARS_ALL_REGS no) and the latency
    // manifest (allo/backend/catapult.py).
    indent(); os << "// allo unreset storage:";
    for (auto &gname : unrst.globals)
      os << " " << gname;
    os << "\n";
    // The process that writes it, which run.tcl scopes -RESET_CLEARS_ALL_REGS
    // to: the clock-edge method, or the thread for member storage (C2).
    indent(); os << "// allo unreset process: " << (unrst.member ? "run" : "wr") << "\n";
  }
  reduceIndent();
  indent(); os << "}\n";

  // valid_only accessors. These MIRROR the Connections reference implementation
  // (connections-guide.pdf Listing 3, and the 106 `modular IO` sites in
  // connections.h) with the ready line deleted:
  //
  //   Connections Push : do { val=1; msg=m; wait(); } while (!rdy);  val=0;
  //   valid_only put   :      vld=1; dat=m; wait();                  vld=0;
  //   Connections Pop  : do { rdy=1; wait(); } while (!val); rdy=0; return msg;
  //   valid_only get   : do {        wait(); } while (!vld);         return dat;
  //
  // Two details are load-bearing and were WRONG in a first attempt:
  //  * the wait() comes BEFORE the valid test, and the payload is sampled AFTER
  //    the edge at which valid was seen true -- that edge IS the transaction
  //    ("a transaction is valid when at the clock edge both valid and ready are
  //    true"; with no ready, valid alone decides). Testing before waiting and
  //    adding a trailing wait samples a cycle early and costs an extra state.
  //  * `#pragma design modulario` is what makes Catapult treat these as a
  //    cycle-accurate LI interface instead of ordinary signal accesses it may
  //    schedule freely. Every Connections port method carries it; ours must too.
  // RAM-pin accessors. Same reasoning as the valid_only ones above: the sequence has
  // to be a METHOD carrying `#pragma design modulario`, or Catapult is free to move the
  // signal writes around and the fixed read latency stops holding.
  for (auto &mp : memPins) {
    const std::string &pn = std::get<0>(mp);
    const std::string &aT = std::get<1>(mp);
    const std::string &dT = std::get<2>(mp);
    char d = std::get<3>(mp);
    if (d == 'i' || d == 'b') {
      indent(); os << "#pragma design modulario <in>\n";
      indent(); os << dT << " " << pn << "_rd(" << aT << " addr) {\n";
      indent(); os << "  " << pn << "_radr.write(addr); " << pn << "_re.write(true);\n";
      // FIXED two-edge access. A stall loop here (`do { wait(); } while (!_rrdy)`) was
      // tried and does NOT synthesize: a modulario method is a fixed-protocol C-CORE, and
      // a data-dependent loop inside it fails with ASM-2 / BASIC-25. See EmitSystemC.md.
      indent(); os << "  wait();                    // edge N: address captured\n";
      indent(); os << "  " << pn << "_re.write(false);\n";
      indent(); os << "  wait();                    // data valid on this edge\n";
      indent(); os << "  return " << pn << "_q.read();\n";
      indent(); os << "}\n";
    }
    if (d == 'o' || d == 'b') {
      indent(); os << "#pragma design modulario <out>\n";
      indent(); os << "void " << pn << "_wr(" << aT << " addr, " << dT << " val) {\n";
      indent(); os << "  " << pn << "_wadr.write(addr); " << pn << "_d.write(val);\n";
      indent(); os << "  " << pn << "_we.write(true);\n";
      // FIXED single edge, for the same reason as the read above.
      indent(); os << "  wait();\n";
      indent(); os << "  " << pn << "_we.write(false);\n";
      indent(); os << "}\n";
    }
  }
  for (auto &vp : vonlyPorts) {
    const std::string &pn = std::get<0>(vp);
    const std::string &T = std::get<1>(vp);
    char d = std::get<2>(vp);
    if (d == 'o') {
      indent(); os << "#pragma design modulario <out>\n";
      indent(); os << "void " << pn << "_put(const " << T << " &m) {\n";
      indent(); os << "  " << pn << "_vld.write(true); " << pn << "_dat.write(m);\n";
      indent(); os << "  wait();\n";
      indent(); os << "  " << pn << "_vld.write(false);\n";
      indent(); os << "}\n";
      // A valid_only put can never be refused (no ready line), so the
      // non-blocking form is the blocking form that always reports success.
      indent(); os << "#pragma design modulario <out>\n";
      indent(); os << "bool " << pn << "_try_put(const " << T << " &m) {\n";
      indent(); os << "  " << pn << "_put(m); return true;\n";
      indent(); os << "}\n";
    } else {
      indent(); os << "#pragma design modulario <in>\n";
      indent(); os << T << " " << pn << "_get() {\n";
      indent(); os << "  do { wait(); } while (" << pn << "_vld.read() != true);\n";
      indent(); os << "  return " << pn << "_dat.read();\n";
      indent(); os << "}\n";
      // Mirrors PopNB: one edge is consumed whether or not a datum was there.
      // TODO: REVISIT -- m is written before the vld check, so a caller that
      // ignores the returned bool reads a stale datum. This matches PopNB's "val
      // is undefined when ok is false" contract, but is a silent trap; consider
      // leaving m untouched on a miss once callers are audited.
      indent(); os << "#pragma design modulario <in>\n";
      indent(); os << "bool " << pn << "_try_get(" << T << " &m) {\n";
      indent(); os << "  wait();\n";
      indent(); os << "  m = " << pn << "_dat.read();\n";
      indent(); os << "  return " << pn << "_vld.read();\n";
      indent(); os << "}\n";
    }
  }

  // run(): reset ports, wait, then free-running loop over the REUSED body.
  indent(); os << "void run() {\n";
  addIndent();
  for (auto &pn : streamPorts) {
    indent(); os << pn << ".Reset();\n";
  }
  // Self-FIFO occupancy counters (see localFifos): synchronous fill tracked by
  // this kernel so empty()/full() match the functional simulator in RTL cosim.
  for (auto &lf : localFifos) {
    indent(); os << "int " << lf.first << "_cnt = 0;\n";
  }
  // Stateful variables: INITIALISE the members declared above. This is the reset
  // action, so the RTL reset re-establishes the initial value exactly as csim does --
  // the property that makes cosim meaningful. Uses need no rewriting: the base
  // emitGetGlobal binds the GetGlobalOp's SSA result to the global's SYMBOL NAME, so
  // loads and stores in the body already name this member.
  for (auto &g : statefulGlobals) {
    // Without an initial value there is nothing to reset to, and the body would run on
    // an undefined register. emitGlobal used to swallow this case silently.
    auto init = g.getInitialValue();
    if (!init.has_value()) {
      g.emitError("stateful variable `")
          << g.getSymName()
          << "` has no initial value, so its register cannot be reset; the kernel body "
             "would read undefined state";
      state.encounteredError = true;
      return;
    }
    auto dense = llvm::dyn_cast<DenseElementsAttr>(init.value());
    if (!dense) {
      g.emitError("stateful variable `")
          << g.getSymName() << "` has a non-dense initial value, which is unsupported";
      state.encounteredError = true;
      return;
    }
    fixUnsignedType(g, g->hasAttr("unsigned"));
    auto at = llvm::cast<ShapedType>(g.getType());
    // The frontend only allows a single scalar initialiser (`x: T[N] @ Stateful = 0`),
    // so the attribute is a splat and one loop nest resets the whole array. Emitting an
    // assignment per element instead would put thousands of statements in the reset
    // action of any sizeable buffer.
    if (isUnresetGlobal(g)) {
      // Unreset storage (D-14): no reset action; its contents survive reset.
      indent();
      os << "// " << g.getSymName() << ": @ Stateful(reset=False), not reset (D-14)\n";
    } else if (isCombStorageGlobal(g)) {
      // Signal storage (D-13): flattened, written in the reset action (CIN-233).
      int64_t total = 1;
      for (auto &s : at.getShape())
        total *= s;
      if (!dense.isSplat()) {
        g.emitError("comb storage `") << g.getSymName()
            << "` needs a single (splat) initial value";
        state.encounteredError = true;
        return;
      }
      indent();
      os << "for (int _sr = 0; _sr < " << total << "; ++_sr) " << g.getSymName()
         << "[_sr].write(";
      emitDenseElementLiteral(dense.getSplatValue<Attribute>(), at.getElementType(),
                              g->hasAttr("unsigned"));
      os << ");  // comb storage reset (Catapult CIN-233)\n";
    } else if (dense.isSplat()) {
      unsigned rank = at.getRank();
      for (unsigned d = 0; d < rank; ++d) {
        indent();
        os << "for (int _sr" << d << " = 0; _sr" << d << " < " << at.getShape()[d]
           << "; ++_sr" << d << ") {\n";
        addIndent();
      }
      indent();
      os << g.getSymName();
      for (unsigned d = 0; d < rank; ++d)
        os << "[_sr" << d << "]";
      os << " = ";
      emitDenseElementLiteral(dense.getSplatValue<Attribute>(), at.getElementType(),
                              g->hasAttr("unsigned"));
      os << ";\n";
      for (unsigned d = 0; d < rank; ++d) {
        reduceIndent();
        indent();
        os << "}\n";
      }
    } else {
      // Not reachable from the current frontend; kept correct rather than silently wrong.
      SmallVector<int64_t> idx(at.getRank(), 0);
      for (auto element : dense.getValues<Attribute>()) {
        indent();
        os << g.getSymName();
        for (int64_t i : idx)
          os << "[" << i << "]";
        os << " = ";
        emitDenseElementLiteral(element, at.getElementType(), g->hasAttr("unsigned"));
        os << ";\n";
        for (int d = (int)at.getRank() - 1; d >= 0; --d) {
          if (++idx[d] < at.getShape()[d])
            break;
          idx[d] = 0;
        }
      }
    }
  }
  // Raw sc_out wire ports must be driven in the reset action (Catapult CIN-233).
  for (auto &wp : wireOutPorts) {
    indent(); os << wp.first << ".write(" << wp.second << ");\n";
  }
  for (auto &fp : flushPorts) {  // README D-25: the flush toggle starts at 0
    indent(); os << fp << "_tog = false;\n";
    indent(); os << fp << "_clr.write(false);\n";
  }
  // Kernel-local comb storage (D-13) is zeroed here: Catapult requires every
  // signal a thread writes to be set in the reset action (CIN-233). The
  // recorded deviation: MiniTPU's register file is never reset.
  for (Value m : comb.storageAllocs) {
    auto mt = llvm::cast<MemRefType>(m.getType());
    int64_t total = 1;
    for (auto s : mt.getShape())
      total *= s;
    std::string tn = std::string(getStreamPayloadTypeName(
        mt.getElementType(), m.getDefiningOp()->hasAttr("unsigned")).str());
    indent();
    os << "for (int _sr = 0; _sr < " << total << "; ++_sr) " << getName(m) << "[_sr].write("
       << zeroOf(mt.getElementType(), tn) << ");  // comb storage reset (Catapult CIN-233)\n";
  }
  indent(); os << "done.write(false);  // completion flag low until the pass finishes\n";
  indent(); os << "wait();\n";
  // After the reset action's wait(), so a reload cannot race the reset that
  // re-initialises the members (the thread is out of reset once wait() returns).
  if (!statefulGlobals.empty()) {
    os << "#ifndef __SYNTHESIS__\n";
    indent(); os << "__allo_state_resume();  // csim: continue from the previous call's state\n";
    os << "#endif\n";
  }
  // Baked-in constant arrays (e.g. `W: T[M,N] = np_W` weights) referenced by this
  // kernel: a memref.global holds the data and a GetGlobalOp aliases it, but the
  // SystemC path (unlike Vhls emitFunction) never emitted the global itself, so the
  // body's reads of `W` were undefined at synthesis. Emit each such const array as
  // a local `[static] const T W[...] = {...}` before the body reads it. Stateful
  // (__stateful_) globals are WRITTEN, so they are declared in the reset action above
  // instead -- `static const` here would be both shared and unwritable.
  {
    llvm::SmallVector<memref::GlobalOp, 4> constGlobals;
    func.walk([&](memref::GetGlobalOp gg) {
      auto g = gg->getParentOfType<ModuleOp>()
                   .lookupSymbol<memref::GlobalOp>(gg.getName());
      // Stateful globals: handled by the reset-action block above.
      if (!g || !isBakedConstGlobal(g))
        return;
      // Already declared at file scope for a helper (A2).
      if (fileScopeConsts.contains(g.getSymName()))
        return;
      for (auto &e : constGlobals)
        if (e.getSymName() == g.getSymName())
          return;
      constGlobals.push_back(g);
    });
    for (auto &g : constGlobals)
      emitStaticConstGlobal(g);
  }
  // Single-shot: run the body EXACTLY ONCE, then idle. Free-running (while(1)
  // around the body) is safe for stream kernels (they re-block on an empty input
  // after one pass) but WRONG for a read-modify-write `both` memory accumulator
  // (C[i]+=... re-accumulates every pass). Running once is correct for both, and
  // lets the tb read memory outputs after a real completion instead of guessing a
  // settle time. The idle `while(1) wait()` keeps the clocked thread alive.
  combMode = (comb.outPorts.empty() && unrst.wrSet.empty()) ? CombMode::Normal
                                                             : CombMode::Thread;
  emitBlock(func.front()); // put/get now emit .Push()/.Pop()
  combMode = CombMode::Normal;
  indent(); os << "done.write(true);  // RTL-observable completion (see the done port)\n";
  os << "#ifndef __SYNTHESIS__\n";
  indent(); os << "__allo_done++; // csim: this kernel finished its single pass\n";
  os << "#endif\n";
  indent(); os << "while (1) { wait(); }\n";
  reduceIndent();
  indent(); os << "}\n";

  if (!comb.outPorts.empty()) {
    // The combinational process (D-13): every comb port's cone, re-emitted from
    // the Wire inputs and the storage signals. Values the thread also computes
    // are declared again here (another function, another scope): their names
    // are taken off the table for this emission and put back after.
    auto savedNames = state.nameTable;
    for (Operation *o : comb.coneOps)
      for (auto r : o->getResults())
        state.nameTable.erase(r);
    indent(); os << "void comb() {  // combinational (D-13): same-cycle outputs";
    for (Value p : comb.outPorts)
      os << " " << getName(p);
    os << "\n";
    addIndent();
    combMode = CombMode::Method;
    emitBlock(*comb.body);
    combMode = CombMode::Normal;
    reduceIndent();
    indent(); os << "}\n";
    state.nameTable = savedNames;
  }

  if (!unrst.wrSet.empty()) {
    // The unreset storage's writer (D-14): the iteration's stores to it and
    // their cones, at every clock edge, with no reset action.
    auto savedNames = state.nameTable;
    for (Operation *o : unrst.wrSet)
      for (auto r : o->getResults())
        state.nameTable.erase(r);
    indent(); os << "void wr() {  // clock-edge write, no reset action (D-14):";
    for (auto &gname : unrst.globals)
      os << " " << gname;
    os << "\n";
    addIndent();
    combMode = CombMode::WriteMethod;
    emitBlock(*unrst.body);
    combMode = CombMode::Normal;
    reduceIndent();
    indent(); os << "}\n";
    state.nameTable = savedNames;
  }

  reduceIndent();
  os << "};\n\n";
}

// Wire get: <result> = <wire>.read();  (raw combinational, no handshake)
void SystemCModuleEmitter::emitWireGet(WireGetOp op) {  // override (base emitter)
  Value result = op.getResult();
  fixUnsignedType(result, op->hasAttr("unsigned"));
  indent();
  emitValue(result);
  os << " = ";
  emitValue(op->getOperand(0), 0, false);
  os << ".read();";
  emitInfoAndNewLine(op);
}

// Wire put: <wire>.write(<value>);  (raw combinational, no handshake)
void SystemCModuleEmitter::emitWirePut(WirePutOp op) {  // override (base emitter)
  if (wireDeferred(op->getOperand(0))) {  // published at the iteration's end (D-6)
    indent();
    os << wireShadow(op->getOperand(0)) << " = ";
    emitValue(op->getOperand(1));
    os << ";";
    emitInfoAndNewLine(op);
    return;
  }
  indent();
  emitValue(op->getOperand(0), 0, false);
  os << ".write(";
  emitValue(op->getOperand(1));
  os << ");";
  emitInfoAndNewLine(op);
}

// The end of the iteration of a kernel whose Wire puts are deferred (D-6): every
// Wire it publishes is written here, together, after the iteration's handshakes.
void SystemCModuleEmitter::emitAffineYield(affine::AffineYieldOp op) {  // override
  if (wdefer.loop && op->getParentOp() == wdefer.loop &&
      (combMode == CombMode::Normal || combMode == CombMode::Thread))
    for (Value w : wdefer.wires) {
      indent();
      os << getName(w) << ".write(" << wireShadow(w)
         << ");  // the iteration's Wire outputs, published together (D-6)\n";
    }
  CatapultModuleEmitter::emitAffineYield(op);
}

void SystemCModuleEmitter::planWireDefer(func::FuncOp func) {  // new (SystemC-only)
  wdefer = WireDefer();
  bool wireOnly = llvm::all_of(func.getArguments(), [](BlockArgument a) {
    return llvm::isa<WireType>(a.getType());
  });
  func.walk([&](Operation *o) {
    if (llvm::isa<StreamGetOp, StreamTryGetOp, ChannelGetOp, ChannelTryGetOp,
                  StreamPutOp, StreamTryPutOp, ChannelPutOp, ChannelTryPutOp>(o))
      wireOnly = false;
  });
  if (wireOnly)
    return;  // one iteration is one clock edge already
  Block &entry = func.front();
  Operation *loop = nullptr;
  SmallVector<Value, 4> wires;
  bool ok = true;
  func.walk([&](WirePutOp p) {
    Value w = p->getOperand(0);
    if (llvm::is_contained(comb.outPorts, w))
      return;  // a comb output (D-13) is the SC_METHOD's, not the thread's
    Operation *top = entry.findAncestorOpInBlock(*p);
    if (!llvm::isa_and_nonnull<affine::AffineForOp>(top) || (loop && loop != top) ||
        !llvm::isa<BlockArgument>(w)) {
      ok = false;  // no single iteration loop to publish at: left as written
      return;
    }
    loop = top;
    if (!llvm::is_contained(wires, w))
      wires.push_back(w);
  });
  if (!ok || !loop)
    return;
  wdefer.loop = loop;
  wdefer.wires = wires;
}

// Connections channel get: <result> = <channel>.Pop();  (scalar handshake link)
void SystemCModuleEmitter::emitChannelGet(ChannelGetOp op) {  // override (base emitter)
  Value result = op.getResult();
  fixUnsignedType(result, op->hasAttr("unsigned"));
  if (isValidOnlyChannel(op->getOperand(0))) {
    // valid_only blocking get: there is no ready line to assert, so "blocking"
    // means spin until the producer's one-cycle valid pulse is visible, then
    // sample the data wire. The wait() is what makes the spin advance time.
    std::string pn = std::string(getName(op->getOperand(0)).str());
    indent();
    emitValue(result);
    os << " = " << pn << "_get();";
    emitInfoAndNewLine(op);
    return;
  }
  indent();
  emitValue(result);
  os << " = ";
  emitValue(op->getOperand(0), 0, false);
  os << ".Pop();";
  emitInfoAndNewLine(op);
}

// Connections channel put: <channel>.Push(<value>);  (scalar handshake link)
void SystemCModuleEmitter::emitChannelPut(ChannelPutOp op) {  // override (base emitter)
  if (isValidOnlyChannel(op->getOperand(0))) {
    // valid_only put: drive the data, pulse valid for exactly ONE cycle, then
    // drop it. No ready line exists, so the put can never be refused and never
    // blocks -- it costs one cycle unconditionally. Dropping valid after the
    // cycle is what keeps two consecutive puts distinguishable; leaving it high
    // would make one datum look like many.
    std::string pn = std::string(getName(op->getOperand(0)).str());
    indent();
    os << pn << "_put(";
    emitValue(op->getOperand(1));
    os << ");";
    emitInfoAndNewLine(op);
    return;
  }
  indent();
  emitValue(op->getOperand(0), 0, false);
  os << ".Push(";
  emitValue(op->getOperand(1));
  os << ");";
  emitInfoAndNewLine(op);
}

// Non-blocking channel get: <result>; <success> = <channel>.PopNB(<result>);
// Same Connections NB primitive the Stream try_get uses -- a channel lowers to a
// Connections::Combinational just as a stream does, so PopNB applies unchanged.
// (A Wire has no non-blocking form and never reaches here: the frontend rejects
// wire.try_get(), since a wire is always its current value.)
void SystemCModuleEmitter::emitChannelTryGet(ChannelTryGetOp op) {  // override (base emitter)
  Value result = op.getResult(0);
  Value success = op.getResult(1);
  fixUnsignedType(result, op->hasAttr("unsigned"));
  auto channel = op->getOperand(0);
  if (isValidOnlyChannel(channel)) {
    // valid_only try_get: sample this cycle's wires. `success` is simply whether
    // the producer's valid happens to be asserted right now -- there is no ready
    // to assert back, so looking costs nothing and consumes nothing.
    std::string pn = std::string(getName(channel).str());
    indent();
    emitValue(result);
    os << ";\n";
    indent();
    emitValue(success);
    os << " = " << pn << "_try_get(";
    emitValue(result);
    os << ");";
    emitInfoAndNewLine(op);
    return;
  }
  // PopNB takes Message& (a NON-const reference), so its argument must be EXACTLY the
  // port's payload type. At NATIVE widths (1/8/16/32/64) emitValue declares the result as
  // a plain C type (bool, uint32_t, ...), which will not bind to Combinational<ac_int<W>>:
  //     error: cannot bind non-const lvalue reference of type 'ac_int<32,false>&'
  //            to an rvalue of type 'ac_int<32,false>'
  // Non-native widths happened to work because they already print as ac_int, which is why
  // this went unnoticed -- and why designs were forced onto odd flit widths (a 26-bit flit
  // instead of 32) to dodge it. Same bug and same fix as emitStreamTryGet (CRD-304): pop
  // into a payload-typed temp, then convert to the result. PushNB takes const Message&,
  // so try_put needs no such temp.
  std::string payloadT = std::string(
      getStreamPayloadTypeName(
          llvm::cast<ChannelType>(channel.getType()).getBaseType(),
          linkPayloadUnsigned(channel))
          .str());
  indent();
  emitValue(result); // assigns the result's name; take it AFTER for the temp
  os << ";\n";
  std::string nb = std::string(getName(result).str()) + "_nb";
  indent();
  os << payloadT << " " << nb << ";\n";
  indent();
  emitValue(success);
  os << " = ";
  emitValue(channel, 0, false);
  if (llvm::isa<ShapedType>(channel.getType())) {
    auto idx = op->getAttrOfType<DenseI64ArrayAttr>("indices");
    if (idx)
      for (int64_t v : idx.asArrayRef())
        os << "[" << v << "]";
  }
  os << ".PopNB(" << nb << "); ";
  emitValue(result);
  os << " = " << nb << ";";
  emitInfoAndNewLine(op);
}

// Non-blocking channel put: <success> = <channel>.PushNB(<value>);
void SystemCModuleEmitter::emitChannelTryPut(ChannelTryPutOp op) {  // override (base emitter)
  Value success = op.getResult();
  auto channel = op->getOperand(0);
  auto value = op->getOperand(1);
  if (isValidOnlyChannel(channel)) {
    // valid_only try_put: ALWAYS succeeds. Without a ready line the consumer has
    // no way to refuse, so a non-blocking put is indistinguishable from a blocking
    // one -- both drive data + a one-cycle valid pulse. `success` is a constant
    // true, which is the honest answer: the producer genuinely cannot be stalled.
    // (Whether anyone RECEIVED the datum is a different question this protocol
    // cannot answer -- that is exactly what the missing ready line buys you.)
    std::string pn = std::string(getName(channel).str());
    indent();
    emitValue(success);
    os << " = " << pn << "_try_put(";
    emitValue(value);
    os << ");";
    emitInfoAndNewLine(op);
    return;
  }
  indent();
  emitValue(success);
  os << " = ";
  emitValue(channel, 0, false);
  if (llvm::isa<ShapedType>(channel.getType())) {
    auto idx = op->getAttrOfType<DenseI64ArrayAttr>("indices");
    if (idx)
      for (int64_t v : idx.asArrayRef())
        os << "[" << v << "]";
  }
  os << ".PushNB(";
  emitValue(value);
  os << ");";
  emitInfoAndNewLine(op);
}

// Connections get: <result> = <stream>[indices].Pop();
// (Base scalar path, with .read() -> .Pop(); block-streams deferred.)
void SystemCModuleEmitter::emitStreamGet(StreamGetOp op) {  // override (base emitter)
  if (isLocalStream(op->getOperand(0))) {
    // self-FIFO consumer end: <result> = <stream>_deq.Pop(); occupancy--.
    Value result = op.getResult();
    fixUnsignedType(result, op->hasAttr("unsigned"));
    std::string sn = std::string(getName(op->getOperand(0)).str());
    indent();
    emitValue(result);
    os << " = " << sn << "_deq.Pop(); " << sn << "_cnt--;";
    emitInfoAndNewLine(op);
    return;
  }
  Value result = op.getResult();
  fixUnsignedType(result, op->hasAttr("unsigned"));
  auto stream = op->getOperand(0);
  int rank = 0;
  if (llvm::isa<StreamType>(stream.getType())) {
    unsigned dimIdx = 0;
    auto sst = llvm::dyn_cast<StreamType>(stream.getType());
    if (auto shapedType = llvm::dyn_cast<ShapedType>(sst.getBaseType())) {
      indent(); emitArrayDecl(result, false); os << ";\n";
      for (auto &shape : shapedType.getShape()) {
        indent();
        os << "for (int iv" << dimIdx << " = 0; iv" << dimIdx << " < " << shape
           << "; ++iv" << dimIdx++ << ") {\n";
        addIndent();
      }
      rank = dimIdx;
    }
  }
  indent();
  emitValue(result, rank);
  os << " = ";
  emitValue(stream, 0, false);
  if (llvm::isa<ShapedType>(stream.getType())) {
    auto idx = op->getAttrOfType<DenseI64ArrayAttr>("indices");
    for (int64_t v : idx.asArrayRef())
      os << "[" << v << "]";
  }
  os << ".Pop();";
  if (rank > 0) {
    os << "\n";
    for (int i = 0; i < rank; ++i) { reduceIndent(); indent(); os << "}\n"; }
  }
  emitInfoAndNewLine(op);
}

// Connections put: <stream>[indices].Push(<value>);
// (Base scalar path, with .write(v) -> .Push(v); block-streams deferred.)
void SystemCModuleEmitter::emitStreamPut(StreamPutOp op) {  // override (base emitter)
  if (isLocalStream(op->getOperand(0))) {
    // self-FIFO producer end: <stream>_enq.Push(<value>); occupancy++.
    std::string sn = std::string(getName(op->getOperand(0)).str());
    indent();
    os << sn << "_enq.Push(";
    emitValue(op->getOperand(1));
    os << "); " << sn << "_cnt++;";
    emitInfoAndNewLine(op);
    return;
  }
  auto stream = op->getOperand(0);
  auto data = op->getOperand(1);
  int rank = 0;
  if (llvm::isa<StreamType>(stream.getType())) {
    unsigned dimIdx = 0;
    auto sst = llvm::dyn_cast<StreamType>(stream.getType());
    if (auto shapedType = llvm::dyn_cast<ShapedType>(sst.getBaseType())) {
      for (auto &shape : shapedType.getShape()) {
        indent();
        os << "for (int iv" << dimIdx << " = 0; iv" << dimIdx << " < " << shape
           << "; ++iv" << dimIdx++ << ") {\n";
        addIndent();
      }
      rank = dimIdx;

      // Whole-block put of a random-access memory-port arg (`put(argA)`): the
      // data's name is a req/rsp pair, not an indexable local array. Read each
      // element via the mem-port protocol (mirrors emitMemPortLoad) and Push it,
      // rather than emitting an invalid `<arg>[iv0][iv1]`.
      if (char d = memPortArgDir(data); d == 'i' || d == 'b') {
        auto mt = llvm::cast<MemRefType>(data.getType());
        int64_t total = 1;
        for (auto dim : mt.getShape())
          total *= dim;
        std::string aT = "ac_int<" + std::to_string(scAddrW(total)) + ", false>";
        auto dn = getName(data);
        SmallVector<int64_t> stride(rank);
        int64_t s = 1;
        for (int k = rank - 1; k >= 0; --k) {
          stride[k] = s;
          s *= mt.getShape()[k];
        }
        // Whole-block put of a memory-port array: read each element through the same
        // RAM-pin accessor the ordinary loads use, then push it onto the stream.
        indent();
        emitValue(stream, 0, false);
        os << ".Push( " << dn << "_rd((" << aT << ")(";
        for (int k = 0; k < rank; ++k) {
          if (k)
            os << " + ";
          os << "(iv" << k << ")";
          if (stride[k] != 1)
            os << " * " << stride[k];
        }
        os << ")) );\n";
        for (int i = 0; i < rank; ++i) {
          reduceIndent();
          indent();
          os << "}\n";
        }
        emitInfoAndNewLine(op);
        return;
      }
    }
    indent();
    emitValue(stream, 0, false);
  } else {
    indent();
    emitValue(stream, 0, false);
    auto idx = op->getAttrOfType<DenseI64ArrayAttr>("indices");
    for (int64_t v : idx.asArrayRef())
      os << "[" << v << "]";
  }
  os << ".Push(";
  emitValue(op->getOperand(1), rank);
  os << ");";
  if (rank > 0) {
    os << "\n";
    for (int i = 0; i < rank; ++i) { reduceIndent(); indent(); os << "}\n"; }
  }
  emitInfoAndNewLine(op);
}

// Non-blocking get: <result>; <success> = <stream>[idx].PopNB(<result>);
// (Base try_get path, with .read_nb -> .PopNB.)
void SystemCModuleEmitter::emitStreamTryGet(StreamTryGetOp op) {  // override (base emitter)
  if (isLocalStream(op->getOperand(0))) {
    // self-FIFO consumer end: <result>; <success> = <stream>_deq.PopNB(<result>);
    // occupancy -= success so empty()/full() track the logical fill.
    Value r = op.getResult(0), s = op.getResult(1);
    fixUnsignedType(r, op->hasAttr("unsigned"));
    std::string sn = std::string(getName(op->getOperand(0)).str());
    // PopNB needs a payload-typed temp (non-const ref; see the cross-kernel path).
    std::string payloadT = std::string(
        getStreamPayloadTypeName(
            llvm::cast<StreamType>(op->getOperand(0).getType()).getBaseType(),
            linkPayloadUnsigned(op->getOperand(0)))
            .str());
    indent();
    emitValue(r); // assigns r's name; take it AFTER for the temp
    os << ";\n";
    std::string nb = std::string(getName(r).str()) + "_nb";
    indent();
    os << payloadT << " " << nb << ";\n";
    indent();
    emitValue(s);
    os << " = " << sn << "_deq.PopNB(" << nb << "); ";
    emitValue(r);
    os << " = " << nb << "; " << sn << "_cnt -= ";
    emitValue(s);
    os << ";";
    emitInfoAndNewLine(op);
    return;
  }
  Value result = op.getResult(0);
  Value success = op.getResult(1);
  fixUnsignedType(result, op->hasAttr("unsigned"));
  auto stream = op->getOperand(0);
  // PopNB takes Message& (a NON-const reference), so its argument must be EXACTLY
  // the port's payload type (ac_int<W>, see getStreamPayloadTypeName) -- a native
  // int32_t result won't bind to In<ac_int<32>> (CRD-304). Pop into a payload-typed
  // temp, then convert to the result. (PushNB takes const Message&, so try_put needs
  // no such temp.)
  std::string payloadT = std::string(
      getStreamPayloadTypeName(llvm::cast<StreamType>(stream.getType()).getBaseType(),
                               linkPayloadUnsigned(stream))
          .str());
  indent();
  emitValue(result); // assigns the result's name; take it AFTER for the temp
  os << ";\n";
  std::string nb = std::string(getName(result).str()) + "_nb";
  indent();
  os << payloadT << " " << nb << ";\n";
  indent();
  emitValue(success);
  os << " = ";
  emitValue(stream, 0, false);
  if (llvm::isa<ShapedType>(stream.getType())) {
    auto idx = op->getAttrOfType<DenseI64ArrayAttr>("indices");
    if (idx)
      for (int64_t v : idx.asArrayRef())
        os << "[" << v << "]";
  }
  os << ".PopNB(" << nb << "); ";
  emitValue(result);
  os << " = " << nb << ";";
  emitInfoAndNewLine(op);
}

// Non-blocking put: <success> = <stream>[idx].PushNB(<value>);
void SystemCModuleEmitter::emitStreamTryPut(StreamTryPutOp op) {  // override (base emitter)
  if (isLocalStream(op->getOperand(0))) {
    // self-FIFO producer end: <success> = <stream>_enq.PushNB(<value>);
    // occupancy += success (bool -> 0/1) so empty()/full() track the logical fill.
    // Gated by the synchronous counter: the enq Combinational holds one value
    // in flight beyond the AlloFifo's depth, so a bare PushNB still SUCCEEDS at
    // full() and the counter ran to depth + 1 -- full() was then never true
    // again (u2_fifo S9: six try_puts into Stream[int32, 4] gave full
    // [0,0,0,1,0,0] for the simulator's [0,0,0,1,1,1]). try_put is refused
    // exactly when full(), as in the simulator.
    Value s = op.getResult();
    std::string sn = std::string(getName(op->getOperand(0)).str());
    int64_t depth = llvm::cast<StreamType>(op->getOperand(0).getType()).getDepth();
    indent();
    emitValue(s);
    os << " = (" << sn << "_cnt < " << depth << ") && " << sn << "_enq.PushNB(";
    emitValue(op->getOperand(1));
    os << "); " << sn << "_cnt += ";
    emitValue(s);
    os << ";";
    emitInfoAndNewLine(op);
    return;
  }
  Value success = op.getResult();
  auto stream = op->getOperand(0);
  auto value = op->getOperand(1);
  indent();
  emitValue(success);
  os << " = ";
  emitValue(stream, 0, false);
  if (llvm::isa<ShapedType>(stream.getType())) {
    auto idx = op->getAttrOfType<DenseI64ArrayAttr>("indices");
    if (idx)
      for (int64_t v : idx.asArrayRef())
        os << "[" << v << "]";
  }
  os << ".PushNB(";
  emitValue(value);
  os << ");";
  emitInfoAndNewLine(op);
}

// Does `func` call Stream.empty() (wantEmpty) or .full() on stream arg `argIdx`?
// Used to add the occupancy sideband port only where it is actually queried, so
// unqueried streams keep their old interface. Cross-kernel stream args are scalar
// StreamType BlockArguments (region-level Stream[T,d][P,Q] is distributed to
// per-instance scalar ports via mapping), so the operand is the arg directly.
static bool streamArgQueried(func::FuncOp func, unsigned argIdx, bool wantEmpty) {
  bool found = false;
  func.walk([&](Operation *op) {
    bool isE = llvm::isa<allo::StreamEmptyOp>(op);
    bool isF = llvm::isa<allo::StreamFullOp>(op);
    if ((wantEmpty && !isE) || (!wantEmpty && !isF))
      return;
    if (auto ba = llvm::dyn_cast<BlockArgument>(op->getOperand(0)))
      if (ba.getArgNumber() == argIdx &&
          ba.getOwner()->getParentOp() == func.getOperation())
        found = true;
  });
  return found;
}

// Does ANY kernel that receives this cross-kernel stream call empty()/full() on
// it? If not, the buffered stream needs no occupancy sideband -- it can use a
// plain Connections::Fifo instead of AlloFifoC (saves the status method + ports).
// README D-25: does `func` call s.flush() on stream arg `argIdx`?
static bool streamArgFlushed(func::FuncOp func, unsigned argIdx) {
  bool found = false;
  func.walk([&](allo::StreamFlushOp op) {
    if (auto ba = llvm::dyn_cast<BlockArgument>(op->getOperand(0)))
      if (ba.getArgNumber() == argIdx &&
          ba.getOwner()->getParentOp() == func.getOperation())
        found = true;
  });
  return found;
}

// README D-25: is this cross-kernel stream flushed by any kernel it reaches?
static bool streamValueFlushed(Value sv) {
  for (OpOperand &use : sv.getUses()) {
    auto call = llvm::dyn_cast<func::CallOp>(use.getOwner());
    if (!call)
      continue;
    auto mod = call->getParentOfType<ModuleOp>();
    auto callee = mod ? mod.lookupSymbol<func::FuncOp>(call.getCallee()) : nullptr;
    unsigned idx = use.getOperandNumber();
    if (callee && idx < callee.getNumArguments() && streamArgFlushed(callee, idx))
      return true;
  }
  return false;
}

static bool streamValueQueried(Value sv) {
  for (OpOperand &use : sv.getUses()) {
    auto call = llvm::dyn_cast<func::CallOp>(use.getOwner());
    if (!call)
      continue; // only kernel-call uses map a stream to a consumer arg
    auto mod = call->getParentOfType<ModuleOp>();
    auto callee = mod ? mod.lookupSymbol<func::FuncOp>(call.getCallee()) : nullptr;
    if (!callee)
      continue;
    unsigned idx = use.getOperandNumber(); // call operand i == callee arg i
    if (idx < callee.getNumArguments() &&
        (streamArgQueried(callee, idx, /*wantEmpty=*/true) ||
         streamArgQueried(callee, idx, /*wantEmpty=*/false)))
      return true;
  }
  return false;
}

// empty()/full() on a CROSS-kernel buffered stream read the AlloFifo occupancy
// SIDEBAND (<stream>_empty / _full sc_in wires), NOT In<T>.Empty()/Out<T>.Full():
// on a regular Connections In/Out port those return a sim-only latched-data flag
// our channel never sets, so they never reflect FIFO state (data never moves). A
// LOCAL self-FIFO instead reads its synchronous <stream>_cnt (see below).
// README D-25: s.flush() flips the consumer's clear toggle; the stream's
// AlloFifoClr sees the flip during this cycle and, at the edge that ends it,
// discards every buffered token and the put of the same cycle. A get after the
// flush in the same iteration waits (the FIFO gates its head while clearing).
void SystemCModuleEmitter::emitStreamFlush(StreamFlushOp op) {  // override (base emitter)
  Value stream = op->getOperand(0);
  if (isLocalStream(stream) || !llvm::isa<BlockArgument>(stream)) {
    op.emitError("flushable stream: s.flush() is legal only in the channel's one "
                 "consumer, on a stream another kernel puts (README D-25)");
    state.encounteredError = true;
    return;
  }
  std::string pn = std::string(getName(stream).str());
  auto st = llvm::cast<StreamType>(stream.getType());
  indent();
  os << pn << "_tog = !" << pn << "_tog; " << pn << "_clr.write(" << pn
     << "_tog);  // flush (D-25)";
  emitInfoAndNewLine(op);
  // csim only: under CONNECTIONS_ACCURATE_SIM an In port is itself a one-token
  // buffer (it latches a valid message before the thread pops it); that token
  // left the FIFO before the flush, so it is discarded too. Zero-time in csim;
  // the RTL port holds nothing (data moves only on the thread's Pop).
  os << "#ifndef __SYNTHESIS__\n";
  indent();
  os << "{ " << getStreamPayloadTypeName(st.getBaseType(), linkPayloadUnsigned(stream))
     << " _fl; " << pn << ".PopNB(_fl); }\n";
  os << "#endif\n";
}

void SystemCModuleEmitter::emitStreamEmpty(StreamEmptyOp op) {  // override (base emitter)
  if (isLocalStream(op->getOperand(0))) {
    // self-FIFO empty(): read the synchronous occupancy counter, not the clocked
    // AlloFifo handshake (which lags a cycle and reads stale in RTL cosim).
    Value result = op.getResult();
    fixUnsignedType(result, op->hasAttr("unsigned"));
    indent();
    emitValue(result);
    os << " = (" << std::string(getName(op->getOperand(0)).str())
       << "_cnt == 0);";
    emitInfoAndNewLine(op);
    return;
  }
  Value result = op.getResult();
  fixUnsignedType(result, op->hasAttr("unsigned"));
  auto stream = op->getOperand(0);
  indent();
  emitValue(result);
  os << " = ";
  emitValue(stream, 0, false);
  os << "_empty";
  if (llvm::isa<ShapedType>(stream.getType()))
    if (auto idx = op->getAttrOfType<DenseI64ArrayAttr>("indices"))
      for (int64_t v : idx.asArrayRef())
        os << "[" << v << "]";
  os << ".read();";
  emitInfoAndNewLine(op);
}
void SystemCModuleEmitter::emitStreamFull(StreamFullOp op) {  // override (base emitter)
  if (isLocalStream(op->getOperand(0))) {
    // self-FIFO full(): counter == depth (synchronous; see emitStreamEmpty).
    Value result = op.getResult();
    fixUnsignedType(result, op->hasAttr("unsigned"));
    int64_t depth = llvm::cast<StreamType>(op->getOperand(0).getType()).getDepth();
    indent();
    emitValue(result);
    os << " = (" << std::string(getName(op->getOperand(0)).str())
       << "_cnt == " << depth << ");";
    emitInfoAndNewLine(op);
    return;
  }
  Value result = op.getResult();
  fixUnsignedType(result, op->hasAttr("unsigned"));
  auto stream = op->getOperand(0);
  indent();
  emitValue(result);
  os << " = ";
  emitValue(stream, 0, false);
  os << "_full";
  if (llvm::isa<ShapedType>(stream.getType()))
    if (auto idx = op->getAttrOfType<DenseI64ArrayAttr>("indices"))
      for (int64_t v : idx.asArrayRef())
        os << "[" << v << "]";
  os << ".read();";
  emitInfoAndNewLine(op);
}

// Narrowing a >64-bit ac_int to a native int/index needs an EXPLICIT
// .to_int64()/.to_uint64(). The ap_int shim's implicit narrowing is csim-only (a
// plain ac_int under __SYNTHESIS__ lacks it -> Catapult CRD-413); the explicit
// call compiles in both csim and synthesis. `index` (emitted as `int`) is a
// native signed 64-bit type -- e.g. a bit-slice range endpoint computed wide
// (ap_int<66>) then cast to index would otherwise fail to convert.
// A cast with a float on either side. ac floats have explicit constructors only,
// so the base's `T v = x;` copy-initialization failed g++ for every such pair
// except a few that happen to have an implicit path (and those truncated): the
// ac::bfloat16 constructors hard-code AC_TRN_ZERO, while arith.truncf/sitofp
// round to nearest even. Every pair goes through the header's helpers instead,
// which convert via ac_std_float (AC_RND_CONV) -- one rounding, to nearest even:
//   float -> float   _fto< D >(_fstd(x))
//   int   -> float   _ito< D >(ac_int<W, S>(x))   S from sitofp/uitofp
//   float -> int     _fstd(x).convert_to_ac_int<W, S>()   (toward zero, as fptosi)
bool SystemCModuleEmitter::emitCastExpr(Operation *op, Value src, Value dst) {  // override (base emitter)
  Type st = src.getType(), dt = dst.getType();
  bool sF = llvm::isa<FloatType>(st), dF = llvm::isa<FloatType>(dt);
  if (!sF && !dF)
    return false;
  if (st == dt)
    return false;
  std::string D = std::string(getSCTypeName(dt).str());
  if (sF && dF) {
    os << "_fto< " << D << " >(_fstd(";
    emitValue(src);
    os << "))";
    return true;
  }
  if (dF) { // int -> float
    auto it = llvm::dyn_cast<IntegerType>(st);
    unsigned w = it ? it.getWidth() : 64; // index -> 64-bit signed
    bool uns = isa<arith::UIToFPOp>(op);
    os << "_ito< " << D << " >(ac_int<" << w << ", " << (uns ? "false" : "true")
       << ">(";
    emitValue(src);
    os << "))";
    return true;
  }
  // float -> int
  auto it = llvm::dyn_cast<IntegerType>(dt);
  unsigned w = it ? it.getWidth() : 64;
  bool uns = isa<arith::FPToUIOp>(op) ||
             (it && it.getSignedness() == IntegerType::SignednessSemantics::Unsigned);
  os << "(" << D << ")(_fstd(";
  emitValue(src);
  os << ").template convert_to_ac_int<" << w << ", " << (uns ? "false" : "true")
     << ">()";
  if (w <= 64)
    os << (uns ? ".to_uint64()" : ".to_int64()");
  os << ")";
  return true;
}

void SystemCModuleEmitter::emitNarrowCastSuffix(Value src, Value dst) {  // override (base emitter)
  auto si = llvm::dyn_cast<IntegerType>(src.getType());
  if (!si || si.getWidth() <= 64)
    return;
  Type dt = dst.getType();
  if (auto di = llvm::dyn_cast<IntegerType>(dt)) {
    if (di.getWidth() <= 64)
      os << (di.getSignedness() == IntegerType::SignednessSemantics::Unsigned
                 ? ".to_uint64()"
                 : ".to_int64()");
  } else if (llvm::isa<IndexType>(dt)) {
    os << ".to_int64()";
  }
}

// max/min are std::max<T>(const T&, const T&) -- both args must be the SAME type.
// A ReLU `max(x, 0.0)` emits max(<ac_ieee_float>, 0.0f), and the float literal
// vs ac_ieee_float mismatch fails template deduction (Catapult CRD-304). Cast
// both operands to the result type so deduction succeeds; the cast is a no-op for
// an operand already of that type and invokes the element ctor for a literal.
void SystemCModuleEmitter::emitMaxMin(Operation *op, const char *syntax) {  // override (base emitter)
  auto rank = emitNestedLoopHead(op->getResult(0));
  indent();
  Value result = op->getResult(0);
  fixUnsignedType(result, op->hasAttr("unsigned"));
  emitValue(result, rank);
  std::string T = std::string(getSCTypeName(result.getType()).str());
  os << " = " << syntax << "((" << T << ")";
  emitValue(op->getOperand(0), rank);
  os << ", (" << T << ")";
  emitValue(op->getOperand(1), rank);
  os << ");";
  emitInfoAndNewLine(op);
  emitNestedLoopTail(rank);
}

void SystemCModuleEmitter::emitTopModule(func::FuncOp func) {  // new (SystemC-only)
  auto parent = func->getParentOfType<ModuleOp>();
  os << "SC_MODULE(" << func.getName() << ") {\n";
  addIndent();

  // Clock + reset (fanned out to every submodule).
  indent(); os << "sc_in_clk clk;\n";
  indent(); os << "sc_in<bool> rst;\n";
  // Top-level completion port = AND of every kernel's `done` (see below). The tb
  // polls this to stop exactly when the design finishes -- valid in RTL cosim,
  // unlike the C-side __allo_done counter.
  indent(); os << "sc_out<bool> done;\n";

  // Region boundary arrays -> top-level Connections stream ports (In=input,
  // Out=output; direction from arg_dirs). A random-access array is routed to an
  // internal AlloMem instead (memArrays). Input/output file indices are global
  // over ALL 'i'/'o' args in arg order, matching hls.py's input/output split.
  int inCount = 0, outCount = 0;
  for (auto arg : llvm::enumerate(func.getArguments())) {
    auto mt = llvm::dyn_cast<MemRefType>(arg.value().getType());
    if (!mt)
      continue;
    std::string nm = std::string(addName(arg.value(), /*isPtr=*/false).str());
    std::string ct = std::string(getStreamPayloadTypeName(mt.getElementType(), linkPayloadUnsigned(arg.value())).str());
    int64_t total = 1;
    for (auto s : mt.getShape())
      total *= s;
    // Random-access array -> internal memory (no top-level port): INPUT preloads
    // from input<k>.data, OUTPUT reads out to output<k>.data, BOTH does both.
    char mp = regArgMemPort(func, arg.value());
    if (mp == 'i' || mp == 'o' || mp == 'b') {
      unsigned aw = scAddrW(total), dw = scDataW(mt.getElementType());
      int ii = (mp == 'i' || mp == 'b') ? inCount++ : -1;
      int oo = (mp == 'o' || mp == 'b') ? outCount++ : -1;
      memArrays.push_back({nm, ct, total, aw, dw, mp, ii, oo});
      continue;
    }
    char d = argDir(func, arg.index());
    int fidx = (d == 'o') ? outCount++ : inCount++;
    indent();
    os << (d == 'o' ? "Connections::Out< " : "Connections::In< ") << ct
       << " > " << nm << ";\n";
    ioArrays.push_back({nm, ct, total, d, fidx});
  }

  // The top body is stream_construct(s) + call(s). Collect them.
  SmallVector<StreamConstructOp, 4> channels;
  SmallVector<ChannelConstructOp, 4> chanOps; // handshake channels (combinational)
  SmallVector<WireConstructOp, 4> wireOps;    // raw combinational wires (sc_signal)
  SmallVector<func::CallOp, 4> calls;
  for (auto &op : func.front()) {
    if (auto sc = llvm::dyn_cast<StreamConstructOp>(&op))
      channels.push_back(sc);
    else if (auto cc = llvm::dyn_cast<ChannelConstructOp>(&op))
      chanOps.push_back(cc);
    else if (auto wc = llvm::dyn_cast<WireConstructOp>(&op))
      wireOps.push_back(wc);
    else if (auto call = llvm::dyn_cast<func::CallOp>(&op))
      calls.push_back(call);
  }
  // single-shot tb waits for this many completions. External IPs are excluded:
  // a third-party SC_MODULE has no `done` port and never signals retirement, so
  // counting it would leave the testbench waiting forever.
  numKernelInsts = 0;
  for (auto call : calls)
    if (!isIPCall(call, parent))
      numKernelInsts++;

  // A stream bound to an external IP port must be declared with the IP's OWN
  // payload type, not the one derived from the Allo stream type. Allo's int32
  // becomes ac_int<32,true>; an IP port may be sc_uint<32> or a struct like
  // imem_out_t, and Connections::Bind is exact -- same width is not enough.
  // The IP is third-party, so its type is the one that cannot be changed.
  llvm::DenseMap<Value, std::string> ipChanType;
  for (auto call : calls) {
    if (!isIPCall(call, parent))
      continue;
    auto pts = call->getAttrOfType<StringAttr>("sc_ptypes");
    if (!pts)
      continue;
    SmallVector<StringRef, 4> tys;
    pts.getValue().split(tys, ';', -1, /*KeepEmpty=*/false);
    unsigned si = 0;
    for (Value ov : call.getOperands()) {
      if (!llvm::isa<StreamType>(ov.getType()))
        continue;
      if (si < tys.size())
        ipChanType[ov] = tys[si].str();
      si++;
    }
  }

  // Channel members. A Stream's depth (from its type) picks the flavor:
  //   depth 0  -> a bare Connections::Combinational (combinational wire)
  //   depth>=1 -> an AlloFifo<T,depth> between two _in/_out wires (buffered)
  for (auto sc : channels) {
    // Skip a DANGLING stream (declared but no PE puts/gets it -- e.g. an unused
    // cell of a Stream[T,d][P0,P1] systolic grid). Emitting its Combinational +
    // AlloFifo leaves the channel's producer/consumer end unbound and unreset, which
    // aborts RTL cosim (Connections CONNECTIONS-101 "wasn't reset" -> CONNECTIONS-125
    // "unable to resolve clock"). No PE binds it, so dropping it changes nothing.
    // MUST match the skip in the ctor-init and self-wiring loops below.
    if (sc.getResult().use_empty())
      continue;
    // A self-FIFO (one kernel produces+queries) is a NORMAL buffered stream here:
    // its _in/_out Combinational wires + AlloFifo are declared just like any other
    // depth>=1 stream; the one kernel simply binds BOTH ends (see the bind loop).
    auto st = llvm::dyn_cast<StreamType>(sc.getResult().getType());
    std::string T = std::string(getStreamPayloadTypeName(st.getBaseType(), linkPayloadUnsigned(sc.getResult())).str());
    auto ipT = ipChanType.find(sc.getResult());
    if (ipT != ipChanType.end()) {
      // Sharing a channel with a generated kernel is FINE as long as the types
      // agree -- an IP written against this design's packet type is exactly the
      // intended case. Only complain when they actually differ, since then the
      // kernel's port keeps the Allo-derived type and Bind fails with a
      // template error that says nothing about the cause.
      if (normalizeType(ipT->second) != normalizeType(T)) {
        for (auto &use : sc.getResult().getUses()) {
          auto uc = llvm::dyn_cast<func::CallOp>(use.getOwner());
          if (uc && !isIPCall(uc, parent)) {
            llvm::errs() << "error: stream '" << getName(sc.getResult())
                         << "' is shared between an external IP (payload "
                         << ipT->second << ") and kernel '" << uc.getCallee()
                         << "' (payload " << T
                         << "). Give the IP's port the design's payload type, "
                            "or keep the channel private to the IP.\n";
            break;
          }
        }
      }
      T = ipT->second;
    }
    std::string nm = std::string(addName(sc.getResult(), /*isPtr=*/false).str());
    if (sc->hasAttr("flush") && streamValueFlushed(sc.getResult())) {
      // README D-25: a flushable stream is the fork's cleared FIFO.
      std::string why;
      if (st.getDepth() == 0)
        why = "a depth-0 stream has no buffer to clear";
      else if (streamValueQueried(sc.getResult()))
        why = "empty()/full() on a flushable stream is not lowered yet";
      if (!why.empty()) {
        sc.emitError("flushable stream `") << getName(sc.getResult()) << "`: " << why
                                            << " (README D-25)";
        state.encounteredError = true;
        continue;
      }
      indent();
      os << "Connections::Combinational< " << T << " > " << nm << "_in;\n";
      indent();
      os << "Connections::Combinational< " << T << " > " << nm << "_out;\n";
      indent();
      os << "AlloFifoClr< " << T << ", " << st.getDepth() << " > " << nm
         << "_fifo;  // flushable (D-25)\n";
      indent();
      os << "sc_signal<bool> " << nm << "_clr;\n";
    } else if (st.getDepth() == 0) {
      indent();
      os << "Connections::Combinational< " << T << " > " << nm << ";\n";
    } else {
      indent();
      os << "Connections::Combinational< " << T << " > " << nm << "_in;\n";
      indent();
      os << "Connections::Combinational< " << T << " > " << nm << "_out;\n";
      indent();
      if (streamValueQueried(sc.getResult())) {
        // some consumer polls empty()/full(): AlloFifoC exposes the sideband.
        os << "AlloFifoC< " << T << ", " << st.getDepth() << " > " << nm
           << "_fifo;\n";
        indent();
        os << "sc_signal<bool> " << nm << "_empty_sig;\n";
        indent();
        os << "sc_signal<bool> " << nm << "_full_sig;\n";
      } else {
        // nobody queries occupancy: plain vendor FIFO, no status ports/wires.
        os << "Connections::Fifo< " << T << ", " << st.getDepth() << " > " << nm
           << "_fifo;\n";
      }
    }
  }
  // Channel members: a Channel is always a combinational link, but its PROTOCOL
  // picks the realization -- valid_ready gets a Connections transactor, valid_only
  // gets a bare data+valid signal pair with no ready path at all.
  for (auto cc : chanOps) {
    auto ct = llvm::dyn_cast<ChannelType>(cc.getResult().getType());
    std::string T = std::string(getStreamPayloadTypeName(ct.getBaseType(), linkPayloadUnsigned(cc.getResult())).str());
    std::string nm = std::string(addName(cc.getResult(), /*isPtr=*/false).str());
    indent();
    if (isValidOnlyChannel(cc.getResult()))
      os << "sc_signal< " << T << " > " << nm << "_dat;\n"
         << "  sc_signal<bool> " << nm << "_vld;\n";
    else
      os << "Connections::Combinational< " << T << " > " << nm << ";\n";
  }
  // Wire members: a raw combinational wire is an sc_signal<T>.
  for (auto wc : wireOps) {
    auto wt = llvm::dyn_cast<WireType>(wc.getResult().getType());
    std::string T = std::string(getStreamPayloadTypeName(wt.getBaseType(), linkPayloadUnsigned(wc.getResult())).str());
    std::string nm = std::string(addName(wc.getResult(), /*isPtr=*/false).str());
    indent();
    os << "sc_signal< " << T << " > " << nm << ";\n";
  }
  // Submodule instance members: <callee> uN;
  SmallVector<std::string, 4> instNames;
  kernelInsts.clear();
  for (auto it : llvm::enumerate(calls)) {
    std::string inst = "u" + std::to_string(it.index());
    instNames.push_back(inst);
    if (!isIPCall(it.value(), parent))
      kernelInsts.push_back({inst, std::string(it.value().getCallee())});
    indent();
    os << it.value().getCallee() << " " << inst << ";\n";
    // One signal per non-stream IP port. Every port must be bound or SystemC
    // aborts elaboration (E109), and outputs need somewhere to go even when
    // nothing reads them.
    for (auto &sc : ipScalars(it.value())) {
      indent();
      os << "sc_signal< " << sc.type << " > " << inst << "_" << sc.name
         << ";\n";
    }
  }
  // Per-kernel completion signals; an SC_METHOD ANDs them into the top `done` port.
  // An external IP has no `done` port -- it is a third-party SC_MODULE that never
  // agreed to Allo's completion protocol -- so it gets no signal and is not
  // bound below. It also never retires, which is why it is excluded from
  // numKernelInsts: a testbench waiting on it would wait forever.
  // doneInstNames = the instances that actually have a completion flag, i.e.
  // every generated kernel but no external IP. The `done` aggregator below must
  // iterate THIS list, not instNames, or it would read a signal that was never
  // declared.
  SmallVector<std::string, 4> doneInstNames;
  for (auto it : llvm::enumerate(calls)) {
    if (isIPCall(it.value(), parent))
      continue;
    doneInstNames.push_back(instNames[it.index()]);
    indent(); os << "sc_signal<bool> " << instNames[it.index()] << "_done;\n";
  }
  // Constant configuration signals keep generalized PID coordinates as ports
  // on the reusable kernel module rather than specializing one module per PE.
  for (auto it : llvm::enumerate(calls)) {
    if (isIPCall(it.value(), parent))
      continue;
    for (auto opnd : llvm::enumerate(it.value().getOperands())) {
      if (!llvm::isa<IntegerType, IndexType>(opnd.value().getType()))
        continue;
      indent();
      os << "sc_signal< " << getSCTypeName(opnd.value().getType()) << " > "
         << instNames[it.index()] << "_cfg" << opnd.index() << ";\n";
    }
  }
  // Discover one physical memory per (call, memory-port arg). A grid replica
  // that uses a shared boundary array gets its OWN memory (replication), keyed
  // uniquely by mp<call>_<arg>; its file index comes from the region array.
  for (auto it : llvm::enumerate(calls)) {
    auto callee = parent.lookupSymbol<func::FuncOp>(it.value().getCallee());
    if (!callee || callee.isExternal())
      continue; // external IP: no block args to inspect
    for (auto opnd : llvm::enumerate(it.value().getOperands())) {
      Value ov = opnd.value();
      if (!llvm::isa<MemRefType>(ov.getType()))
        continue;
      Value carg = callee.getArgument(opnd.index());
      char mp = memPortArgDir(carg);
      if (!mp)
        continue;
      auto mt = llvm::cast<MemRefType>(carg.getType());
      int64_t total = 1;
      for (auto s : mt.getShape())
        total *= s;
      int ii = -1, oo = -1;
      for (auto &m : memArrays)
        if (m.base == std::string(getName(ov).str())) {
          ii = m.inIdx;
          oo = m.outIdx;
        }
      memInsts.push_back(
          {"mp" + std::to_string(it.index()) + "_" +
               std::to_string(opnd.index()),
           instNames[it.index()], std::string(getName(carg).str()),
           std::string(getStreamPayloadTypeName(mt.getElementType(), linkPayloadUnsigned(carg)).str()), total,
           scAddrW(total), scDataW(mt.getElementType()), mp, ii, oo,
           std::string(getName(ov).str()), /*exposed=*/false});
    }
  }
  // Decide which memories can become TOP-LEVEL PORTS.
  //
  // A boundary array touched by N kernels is REPLICATED into N memories (see the MemInst
  // comment). Inside the design that is a private trick the testbench compensates for:
  // reads preload every replica from the same file, writes are summed across replicas at
  // readout. At the BOUNDARY it stops being private and becomes the interface contract --
  // an array shared by 15 kernels would present 15 request ports carrying identical reads,
  // and a shared output would present 10 write ports whose values the integrator is
  // somehow expected to sum. Measured on the current suite: test_hierachical replicates 4
  // input arrays into 60 memories and 2 outputs into 20. That is not an interface anyone
  // can wire.
  //
  // So only a SINGLE-CLIENT array is exposed. A replicated one keeps the old behaviour --
  // memory inside the design -- which is still wrong for area but at least honest and
  // wireable, and keeps the existing designs passing. Exposing those properly needs one
  // memory with an arbiter behind a single port pair (the AlloMemShared component), which
  // is separate work.
  {
    llvm::StringMap<unsigned> clients;
    for (auto &mi : memInsts)
      clients[mi.base]++;
    for (auto &mi : memInsts)
      mi.exposed = (clients[mi.base] == 1);

    // A replicated array whose clients disagree about DIRECTION cannot work. Each
    // client gets a private copy, so one kernel's writes are invisible to another
    // kernel's reads. Measured: a writer kernel storing 100..107 and a reader kernel
    // reading the same array emitted, compiled, synthesized and RAN -- and returned
    // all zeros, with no diagnostic anywhere. That is the worst failure mode we have.
    //
    // Reject ONLY the mixed read/write case. Replication itself is not the bug and is
    // relied upon: several clients that all WRITE are the disjoint-element pattern the
    // testbench merges at readout (test_hierachical replicates 2 outputs into 20
    // memories), and several clients that all READ share an identically preloaded copy.
    // Both stay legal.
    // PURE reader / PURE writer only. A client that both reads and writes ('b') is
    // self-contained: it reads back what it wrote into its own replica, plus the
    // preloaded values it never touched. test_hierachical does exactly that with 16
    // clients on one array and is correct -- an earlier, broader version of this check
    // flagged it and turned a passing test into an error.
    llvm::StringMap<bool> anyPureRead, anyPureWrite;
    for (auto &mi : memInsts) {
      if (clients[mi.base] < 2)
        continue;
      if (mi.dir == 'i')
        anyPureRead[mi.base] = true;
      if (mi.dir == 'o')
        anyPureWrite[mi.base] = true;
    }
    llvm::StringMap<bool> reported;   // StringMap, not StringSet: no StringSet.h here
    for (auto &mi : memInsts) {
      if (clients[mi.base] < 2 || !anyPureRead.lookup(mi.base) ||
          !anyPureWrite.lookup(mi.base) || !reported.insert({mi.base, true}).second)
        continue;
      emitError(func, "array '" + mi.base + "' is accessed at arbitrary indices by " +
                          std::to_string(clients[mi.base]) +
                          " kernels, and at least one WRITES it while another READS "
                          "it. Such an array is replicated per client, so the writes "
                          "would be invisible to the reader and the result silently "
                          "wrong. Pass the values through a stream instead, or keep "
                          "the array private to one kernel.");
    }
  }
  // Memory-port arrays -> TOP-LEVEL PORTS, not internal storage.
  //
  // These used to be an internal Connections::Combinational + AlloMem instance, so the
  // array's storage lived INSIDE the synthesized design: a region whose boundary arrays
  // are all random-access produced `module top(clk, rst, done)` with every workload
  // array turned into registers/RAM in the DUT. That silently inflates every area
  // number and is not a shape anyone can integrate -- the Vitis/Catapult backend
  // exposes the same arrays as memory interfaces (`_rsc_radr/_re/_q`, `_rsc_d/_we`).
  //
  // So the DUT now only carries the ACCESS PORTS and the memory moves to the testbench
  // (see the tb, which instantiates AlloMemPins and binds it). The request
  // encoding, the kernel-side client ports and AlloMem itself are all unchanged -- only
  // where the memory is instantiated moves. Latency-insensitive Connections rather than
  // raw RAM pins keeps the existing handshake and imposes no memory-timing assumption.
  // Ports are named after the ARRAY (`A_req`), not the internal replica key
  // (`mp0_1_req`) -- an integrator reading the port list should recognise the design's
  // own names. Safe because only single-client arrays get here, so the name is unique.
  for (auto &mi : memInsts) {
    if (!mi.exposed)
      continue;
    std::string aT = "ac_int<" + std::to_string(mi.addrw) + ", false>";
    if (mi.dir != 'o') { // read side
      indent(); os << "sc_out< " << aT << " > " << mi.base << "_radr;\n";
      indent(); os << "sc_out<bool> " << mi.base << "_re;\n";
      indent(); os << "sc_in< " << mi.ctype << " > " << mi.base << "_q;\n";
      indent(); os << "sc_in<bool> " << mi.base << "_rrdy;\n";
    }
    if (mi.dir != 'i') { // write side
      indent(); os << "sc_out< " << aT << " > " << mi.base << "_wadr;\n";
      indent(); os << "sc_out< " << mi.ctype << " > " << mi.base << "_d;\n";
      indent(); os << "sc_out<bool> " << mi.base << "_we;\n";
      indent(); os << "sc_in<bool> " << mi.base << "_wrdy;\n";
    }
  }
  // Replicated (multi-client) arrays keep their memory INSIDE the design.
  for (auto &mi : memInsts) {
    if (mi.exposed)
      continue;
    // Same AlloMemPins the testbench uses for exposed arrays -- only the location
    // differs. sc_signals stand in for what the Connections channel used to be.
    std::string aT = "ac_int<" + std::to_string(mi.addrw) + ", false>";
    indent(); os << "sc_signal< " << aT << " > " << mi.chan << "_radr, " << mi.chan
                 << "_wadr;\n";
    indent(); os << "sc_signal<bool> " << mi.chan << "_re, " << mi.chan << "_we, "
                 << mi.chan << "_rrdy, " << mi.chan << "_wrdy;\n";
    indent(); os << "sc_signal< " << mi.ctype << " > " << mi.chan << "_q, " << mi.chan
                 << "_d;\n";
    indent();
    os << "AlloMemPins< " << mi.ctype << ", " << mi.total << ", " << mi.addrw
       << " > " << mi.chan << "_mem;  // replicated across clients: cannot be a port\n";
  }

  // Constructor: init list (channel names + instance names) + bindings.
  indent();
  os << "SC_CTOR(" << func.getName() << ")";
  std::string sep = " : ";
  for (auto &a : ioArrays) {
    os << sep << a.member << "(\"" << a.member << "\")";
    sep = ", ";
  }
  for (auto sc : channels) {
    if (sc.getResult().use_empty()) // dangling stream: skipped above, no member to init
      continue;
    auto st = llvm::dyn_cast<StreamType>(sc.getResult().getType());
    std::string nm = std::string(getName(sc.getResult()).str());
    if (st.getDepth() == 0) {
      os << sep << nm << "(\"" << nm << "\")";
    } else {
      os << sep << nm << "_in(\"" << nm << "_in\")";
      os << ", " << nm << "_out(\"" << nm << "_out\")";
      os << ", " << nm << "_fifo(\"" << nm << "_fifo\")";
    }
    sep = ", ";
  }
  for (auto cc : chanOps) {
    std::string nm = std::string(getName(cc.getResult()).str());
    if (isValidOnlyChannel(cc.getResult()))
      os << sep << nm << "_dat(\"" << nm << "_dat\"), " << nm << "_vld(\"" << nm
         << "_vld\")";
    else
      os << sep << nm << "(\"" << nm << "\")";
    sep = ", ";
  }
  for (auto wc : wireOps) {
    std::string nm = std::string(getName(wc.getResult()).str());
    os << sep << nm << "(\"" << nm << "\")";
    sep = ", ";
  }
  for (auto it : llvm::enumerate(calls)) {
    os << sep << instNames[it.index()] << "(\"" << instNames[it.index()]
       << "\")";
    sep = ", ";
  }
  for (auto &mi : memInsts) {
    if (mi.exposed) {
      // raw sc_in/sc_out: no name argument, nothing to add to the init list
      continue;
    } else {
      os << sep << mi.chan << "_mem(\"" << mi.chan << "_mem\")";
    }
    sep = ", ";
  }
  os << " {\n";
  addIndent();
  // Fan clk/rst into each instance; bind each STREAM operand to its channel;
  // record each MEMREF operand as a top-level I/O array for the testbench.
  for (auto it : llvm::enumerate(calls)) {
    auto call = it.value();
    auto callee = parent.lookupSymbol<func::FuncOp>(call.getCallee());
    // ---- External SystemC IP: bind BY NAME and skip Allo's own protocol ----
    // The instance member `<callee> uN;` above is already correct -- the callee
    // symbol IS the SC_MODULE's name. What differs is everything bound to it:
    // the IP declares its own port names, has no `done`, and may not have a
    // reset the parser could identify.
    if (isIPCall(call, parent)) {
      std::string inst = instNames[it.index()];
      if (auto clk = call->getAttrOfType<StringAttr>("sc_clk")) {
        indent(); os << inst << "." << clk.getValue() << "(clk);\n";
      }
      // rst is absent when the IP has several sc_in<bool> and parse_sc_module
      // refused to guess (hl5 has rst and fetch_en). Leaving it unbound is a
      // SystemC elaboration error, so say so rather than bind the wrong port.
      if (auto rst = call->getAttrOfType<StringAttr>("sc_rst")) {
        indent(); os << inst << "." << rst.getValue() << "(rst);\n";
      } else {
        indent();
        os << "// NOTE: reset port not identified for IP '" << call.getCallee()
           << "'; bind it by hand.\n";
      }
      // Non-stream ports: bind the signal, and drive inputs with their
      // constant. write() during construction is an elaboration-time
      // initialisation, which is what a tie-off is.
      for (auto &sc : ipScalars(call)) {
        indent();
        os << inst << "." << sc.name << "(" << inst << "_" << sc.name << ");\n";
        if (sc.dir == "in") {
          indent();
          os << inst << "_" << sc.name << ".write(" << sc.cst << ");\n";
        }
      }
      auto names = ipPortNames(call);
      StringRef dirs;
      if (auto d = call->getAttrOfType<StringAttr>("stream_dirs"))
        dirs = d.getValue();
      // sc_ports lists the IP's Connections ports in declaration order, which
      // matches the STREAM operands in order -- so count streams, do not use the
      // raw operand index (a non-stream arg would desynchronise them).
      unsigned sidx = 0;
      for (auto opnd : llvm::enumerate(call.getOperands())) {
        auto sty = llvm::dyn_cast<StreamType>(opnd.value().getType());
        if (!sty)
          continue;
        if (sidx >= names.size())
          break; // fewer names than streams: malformed sc_ports, bind no further
        std::string chan = std::string(getName(opnd.value()).str());
        if (sty.getDepth() != 0) {
          char d = (opnd.index() < dirs.size()) ? dirs[opnd.index()] : 'i';
          chan += (d == 'o') ? "_in" : "_out";
        }
        indent();
        os << inst << "." << names[sidx] << "(" << chan << ");\n";
        sidx++;
      }
      continue;
    }
    indent(); os << instNames[it.index()] << ".clk(clk);\n";
    indent(); os << instNames[it.index()] << ".rst(rst);\n";
    indent(); os << instNames[it.index()] << ".done(" << instNames[it.index()]
                 << "_done);\n";
    // Bind each operand to the port THIS callee actually emitted for it. A grid
    // shares one boundary array across all replicas, but only the replica that
    // uses it (feeder/body/drain) has a port; unused args are internal members
    // and must NOT be bound. Decide per-(call,arg) from the callee's OWN arg.
    for (auto opnd : llvm::enumerate(call.getOperands())) {
      Value ov = opnd.value();
      Value carg = callee.getArgument(opnd.index());
      // Duplicate stream/channel arg: the primary already bound the shared port,
      // and getName(carg) now resolves to it -- binding again would double-bind.
      if (aliasOf(carg))
        continue;
      if (auto sty = llvm::dyn_cast<StreamType>(ov.getType())) {
        if (localStreamConstructs.count(ov)) {
          // self-FIFO: this ONE kernel is both producer and consumer. Bind its
          // enq (Out) to the fifo input wire and its deq (In) to the output wire
          // (depth 0 -> both bind the bare Combinational).
          std::string base = std::string(getName(ov).str());
          std::string cin = base, cout = base;
          if (sty.getDepth() != 0) {
            cin += "_in";
            cout += "_out";
          }
          std::string cargn = std::string(getName(carg).str());
          indent();
          os << instNames[it.index()] << "." << cargn << "_enq(" << cin << ");\n";
          indent();
          os << instNames[it.index()] << "." << cargn << "_deq(" << cout
             << ");\n";
          continue;
        }
        // stream operand -> stream channel. For a buffered stream (depth>=1) the
        // producer (Out) binds the FIFO's input wire, the consumer (In) its
        // output wire; a depth-0 stream is the bare Combinational.
        std::string chan = std::string(getName(ov).str());
        if (sty.getDepth() != 0)
          chan += (streamDir(callee, opnd.index()) == 'o') ? "_in" : "_out";
        indent();
        os << instNames[it.index()] << "." << getName(carg) << "(" << chan
           << ");\n";
        // Bind the occupancy sidebands the callee declared (usage-gated, mirrors
        // the port-decl condition), to this stream's top-level status signals.
        if (streamDir(callee, opnd.index()) != 'o' &&
            streamArgFlushed(callee, opnd.index())) {
          indent();
          os << instNames[it.index()] << "." << getName(carg) << "_clr("
             << std::string(getName(ov).str()) << "_clr);\n";
        }
        if (sty.getDepth() != 0) {
          std::string sbase = std::string(getName(ov).str());
          if (streamArgQueried(callee, opnd.index(), /*wantEmpty=*/true)) {
            indent();
            os << instNames[it.index()] << "." << getName(carg) << "_empty("
               << sbase << "_empty_sig);\n";
          }
          if (streamArgQueried(callee, opnd.index(), /*wantEmpty=*/false)) {
            indent();
            os << instNames[it.index()] << "." << getName(carg) << "_full("
               << sbase << "_full_sig);\n";
          }
        }
      } else if (llvm::isa<ChannelType>(ov.getType())) {
        std::string chan = std::string(getName(ov).str());
        indent();
        if (isValidOnlyChannel(ov)) {
          // valid_only: two raw signals to bind instead of one transactor.
          os << instNames[it.index()] << "." << getName(carg) << "_dat(" << chan
             << "_dat);\n";
          indent();
          os << instNames[it.index()] << "." << getName(carg) << "_vld(" << chan
             << "_vld);\n";
        } else {
          // valid_ready: bare Combinational (combinational, no _in/_out)
          os << instNames[it.index()] << "." << getName(carg) << "(" << chan
             << ");\n";
        }
      } else if (llvm::isa<WireType>(ov.getType())) {
        // wire operand -> sc_signal (raw combinational)
        std::string sig = std::string(getName(ov).str());
        indent();
        os << instNames[it.index()] << "." << getName(carg) << "(" << sig
           << ");\n";
      } else if (llvm::isa<MemRefType>(ov.getType())) {
        char mp = memPortArgDir(carg);
        std::string ca = std::string(getName(carg).str());
        std::string rb = std::string(getName(ov).str());
        if (mp) {
          // random-access memory port: bind req (+ rsp) straight through to THIS
          // client's TOP-LEVEL port (mp<call>_<arg>). The memory itself is outside
          // the design now, so there is no internal channel to land on -- the kernel
          // port and the top port are the same wire.
          std::string chan = "mp" + std::to_string(it.index()) + "_" +
                             std::to_string(opnd.index());
          // Exposed (single-client) -> bind straight to the top port named after the
          // array. Replicated -> bind to this replica's internal channel, as before.
          std::string base;
          for (auto &mi : memInsts)
            if (mi.chan == chan && mi.exposed)
              base = mi.base;
          std::string inst = instNames[it.index()];
          if (!base.empty()) {
            // EXPOSED: the kernel's pins are the top's pins, wired straight through.
            if (mp != 'o')
              for (const char *sfx : {"_radr", "_re", "_q", "_rrdy"}) {
                indent(); os << inst << "." << ca << sfx << "(" << base << sfx << ");\n";
              }
            if (mp != 'i')
              for (const char *sfx : {"_wadr", "_d", "_we", "_wrdy"}) {
                indent(); os << inst << "." << ca << sfx << "(" << base << sfx << ");\n";
              }
          } else {
            // REPLICATED: same pins, bound to this replica's internal signals rather
            // than to a top-level port.
            if (mp != 'o')
              for (const char *sfx : {"_radr", "_re", "_q", "_rrdy"}) {
                indent(); os << inst << "." << ca << sfx << "(" << chan << sfx << ");\n";
              }
            if (mp != 'i')
              for (const char *sfx : {"_wadr", "_d", "_we", "_wrdy"}) {
                indent(); os << inst << "." << ca << sfx << "(" << chan << sfx << ");\n";
              }
          }
        } else if (streamArgDir(carg)) {
          // sequential-scan boundary -> single stream port
          indent();
          os << instNames[it.index()] << "." << ca << "(" << rb << ");\n";
        }
        // else: unused arg -> internal array member, nothing to bind.
      } else if (llvm::isa<IntegerType, IndexType>(ov.getType())) {
        auto constant = ov.getDefiningOp<arith::ConstantOp>();
        auto value = constant ? llvm::dyn_cast<IntegerAttr>(constant.getValue())
                              : IntegerAttr();
        if (!value) {
          call.emitError(
              "SystemC scalar kernel arguments must be compile-time integer "
              "constants (generalized PID coordinates satisfy this contract)");
          state.encounteredError = true;
          return;
        }
        std::string signal = instNames[it.index()] + "_cfg" +
                             std::to_string(opnd.index());
        indent();
        os << instNames[it.index()] << "." << getName(carg) << "(" << signal
           << ");\n";
        indent();
        os << signal << ".write(";
        if (ov.getType().isInteger(1))
          os << (value.getValue().isZero() ? "false" : "true");
        else
          os << value.getValue();
        os << ");\n";
      }
    }
  }
  // Wire each buffered-stream FIFO: clk/rst + its _in/_out wires.
  for (auto sc : channels) {
    if (sc.getResult().use_empty()) // dangling stream: no member emitted, nothing to wire
      continue;
    auto st = llvm::dyn_cast<StreamType>(sc.getResult().getType());
    if (st.getDepth() == 0)
      continue;
    std::string nm = std::string(getName(sc.getResult()).str());
    indent(); os << nm << "_fifo.clk(clk);\n";
    indent(); os << nm << "_fifo.rst(rst);\n";
    // AlloFifoC = Connections::Fifo subclass: producer wire -> enq (In),
    // consumer wire -> deq (Out). (AlloFifo's legacy ports were in/out.)
    indent(); os << nm << "_fifo.enq(" << nm << "_in);\n";
    indent(); os << nm << "_fifo.deq(" << nm << "_out);\n";
    if (sc->hasAttr("flush") && streamValueFlushed(sc.getResult())) {
      indent(); os << nm << "_fifo.clr(" << nm << "_clr);\n";
    }
    // Only AlloFifoC (queried streams) has the occupancy ports to bind.
    else if (streamValueQueried(sc.getResult())) {
      indent(); os << nm << "_fifo.empty_o(" << nm << "_empty_sig);\n";
      indent(); os << nm << "_fifo.full_o(" << nm << "_full_sig);\n";
    }
  }
  // Exposed memories are wired in the TESTBENCH (they are outside the design now).
  // Replicated ones stay here and are wired as before.
  for (auto &mi : memInsts) {
    if (mi.exposed)
      continue;
    indent(); os << mi.chan << "_mem.clk(clk);\n";
    indent(); os << mi.chan << "_mem.rst(rst);\n";
    // AlloMemPins has all six pins regardless of direction; an unused side is simply
    // tied to a signal nobody drives, which is cheaper than a second component.
    for (const char *sfx : {"_radr", "_re", "_q", "_rrdy", "_wadr", "_d", "_we", "_wrdy"}) {
      indent();
      os << mi.chan << "_mem." << (sfx + 1) << "(" << mi.chan << sfx << ");\n";
    }
  }
  // Combinational aggregator: drive the top `done` port from all kernel dones.
  indent(); os << "SC_METHOD(_agg_done); sensitive";
  for (auto &inst : doneInstNames)
    os << " << " << inst << "_done";
  os << ";\n";
  reduceIndent();
  indent();
  os << "}\n";

  // done = AND of every kernel's completion flag (all kernels finished their pass).
  indent(); os << "void _agg_done() { done.write(";
  // An all-IP top has no completion flags at all; `done` is then trivially true,
  // which is the honest answer -- nothing here knows when a third-party IP is
  // finished.
  if (doneInstNames.empty()) {
    os << "true";
  } else {
    std::string sep2;
    for (auto &inst : doneInstNames) {
      os << sep2 << inst << "_done.read()";
      sep2 = " && ";
    }
  }
  os << "); }\n";

  reduceIndent();
  os << "};\n\n";
}

//===----------------------------------------------------------------------===//
// emitModule — header + dispatch each func to kernel/top emission.
//===----------------------------------------------------------------------===//

bool SystemCModuleEmitter::isConstArrayParam(func::FuncOp func,
                                             unsigned argIdx) {
  if (func->hasAttr("top") || func->hasAttr("df.kernel") ||
      func->hasAttr("dataflow"))
    return false;
  std::set<std::pair<Operation *, unsigned>> visiting;
  return readOnlyArrayArg(func, argIdx, visiting);
}

bool SystemCModuleEmitter::readOnlyArrayArg(
    func::FuncOp func, unsigned argIdx,
    std::set<std::pair<Operation *, unsigned>> &visiting) {
  if (func.isExternal() || argIdx >= func.getNumArguments())
    return false;
  Value arg = func.getArgument(argIdx);
  auto memref = llvm::dyn_cast<MemRefType>(arg.getType());
  if (!memref || !memref.hasStaticShape())
    return false;
  if (auto space = memref.getMemorySpace())
    if (auto str = llvm::dyn_cast<StringAttr>(space))
      if (str.getValue().starts_with("stream"))
        return false;
  Type elt = memref.getElementType();
  if (!elt.isIntOrIndexOrFloat())
    return false;
  // A recursive call chain back to this function: assume read-only on the
  // way round; any store on it is still seen at its own use.
  auto key = std::make_pair(func.getOperation(), argIdx);
  if (!visiting.insert(key).second)
    return true;
  bool readOnly = true;
  for (OpOperand &use : arg.getUses()) {
    Operation *user = use.getOwner();
    if (isa<affine::AffineLoadOp, memref::LoadOp>(user))
      continue;
    if (auto call = dyn_cast<func::CallOp>(user)) {
      auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
          call, call.getCalleeAttr());
      if (callee && !callee->hasAttr("top") && !callee->hasAttr("df.kernel") &&
          !callee->hasAttr("dataflow") &&
          readOnlyArrayArg(callee, use.getOperandNumber(), visiting))
        continue;
    }
    readOnly = false;
    break;
  }
  visiting.erase(key);
  return readOnly;
}

bool SystemCModuleEmitter::isBakedConstGlobal(memref::GlobalOp g) {
  if (!g.getInitialValue().has_value())
    return false;
  return !(isStatefulGlobal(g) && !g->hasAttr("constant"));
}

void SystemCModuleEmitter::emitStaticConstGlobal(memref::GlobalOp g) {
  // Emit as `static const`. These are read-only baked-in constants (e.g.
  // `W: T[M,N] = np_W` weights). Plain locals live on the SC_THREAD
  // coroutine stack, which is small (~64KB); a large weight array overflows
  // it and segfaults at run time (test_mlp: W0[256][128] = 128KB crashes
  // linear1_0::run in the initializer). `static` moves it to static
  // storage; `const` is correct (never written) and lets multiple kernel
  // instances share one copy. It also synthesizes as a ROM under Catapult.
  // (Reuses emitGlobal's static/const attr hooks; attrs restored after.)
  bool hadStatic = g->hasAttr("static");
  bool hadConst = g->hasAttr("constant");
  if (!hadStatic)
    g->setAttr("static", UnitAttr::get(g->getContext()));
  if (!hadConst)
    g->setAttr("constant", UnitAttr::get(g->getContext()));
  emitGlobal(g);
  if (!hadStatic)
    g->removeAttr("static");
  if (!hadConst)
    g->removeAttr("constant");
}

void SystemCModuleEmitter::emitModule(ModuleOp module) {  // override (base emitter)
  // The SystemC backend is a DATAFLOW backend: it emits SC_MODULEs + a self-
  // contained sc_main testbench for @df.region / @df.kernel designs. A plain
  // (customize) kernel has no dataflow region, so it would emit only as a bodiless
  // helper function with no top module and no testbench -- it compiles but cannot
  // be simulated (there is nothing to drive). Fail early with a clear message so
  // the user picks the right backend, instead of a confusing csim failure later.
  bool hasDataflow = false;
  for (auto f : module.getOps<func::FuncOp>())
    if (f->hasAttr("dataflow") || f->hasAttr("df.kernel")) {
      hasDataflow = true;
      break;
    }
  if (!hasDataflow) {
    module.emitError(
        "target=\"systemc\" requires a dataflow design (@df.region with "
        "@df.kernel); this module has no dataflow region, so no top module or "
        "testbench can be generated. Use target=\"vhls\" for non-dataflow "
        "(customize) kernels.");
    state.encounteredError = true;
    return;
  }

  // Flatten any @df.region hierarchy (sub-regions called from kernels) into a
  // flat top before emission — SystemC can't nest regions inside a thread.
  // Promote IP-only kernels first, so the wrapper is gone before flattening
  // and its dead-func sweep collects it.
  promoteIPKernels(module);
  flattenHierarchy(module);

  // Argument classification (streamDir / argDir) indexes `stypes` / `arg_dirs` by
  // argument position and returns 0 -- "not a stream" / "no direction" -- for an
  // out-of-range index. So a string one char SHORT silently reclassifies the last
  // argument: a stream port becomes a plain value, a 'b' memory port loses its
  // write side. Wrong hardware, no diagnostic. Both strings are produced by the
  // frontend (dataflow.py), so a length mismatch is a frontend bug, not user
  // input: fail the build rather than emit. Checked AFTER flattening, so it sees
  // the functions actually emitted.
  for (auto f : module.getOps<func::FuncOp>())
    for (const char *an : {"stypes", "arg_dirs"})
      if (auto a = f->getAttrOfType<StringAttr>(an))
        if (a.getValue().size() != f.getNumArguments()) {
          f.emitError("`")
              << an << "` has " << a.getValue().size() << " chars but `"
              << f.getName() << "` has " << f.getNumArguments()
              << " arguments; argument classification would silently mis-assign "
                 "the trailing ones";
          state.encounteredError = true;
          return;
        }

  // A stateful variable declared at REGION scope and touched by more than one kernel
  // is shared mutable state between concurrently-running SC_MODULEs. There is no
  // correct local form for it: emitting the declaration into each kernel's reset action
  // (what the single-kernel path does) gives every kernel its OWN copy, so writes by one
  // are invisible to the others -- wrong answers, no diagnostic. Real sharing needs a
  // memory with arbitration, i.e. the AlloMem memory-port path, which is a separate
  // feature. Reject it here rather than emit plausible-looking wrong hardware.
  {
    llvm::DenseMap<StringRef, unsigned> statefulUsers;
    for (auto f : module.getOps<func::FuncOp>()) {
      if (!f->hasAttr("df.kernel"))
        continue;
      llvm::DenseSet<StringRef> seenInThisKernel;
      f.walk([&](memref::GetGlobalOp gg) {
        auto g = module.lookupSymbol<memref::GlobalOp>(gg.getName());
        if (!g || !isStatefulGlobal(g) || g->hasAttr("constant"))
          return;
        if (seenInThisKernel.insert(g.getSymName()).second)
          statefulUsers[g.getSymName()]++;
      });
    }
    for (auto &kv : statefulUsers)
      if (kv.second > 1) {
        module.emitError("stateful variable `")
            << kv.first << "` is used by " << kv.second
            << " kernels. A region-scope `@ Stateful` shared between kernels is shared "
               "mutable state between concurrent hardware modules; the SystemC backend "
               "cannot express it (each kernel would get a private copy and silently "
               "disagree). Give each kernel its own `@ Stateful` variable, or pass the "
               "state between them over a Stream/Channel so the ordering is explicit. "
               "NOTE: passing it as a region argument does NOT work either -- the "
               "memory-port path REPLICATES a shared array (one AlloMem per client, "
               "writes summed at readout), which reproduces this same failure.";
        state.encounteredError = true;
        return;
      }
  }

  // A stream passed to exactly ONE kernel call is a self-FIFO (one kernel both
  // produces and queries it) -> realize as a local ac_channel, not a directional
  // Connections port. Mark the construct result + the callee's block arg.
  for (auto topf : module.getOps<func::FuncOp>()) {
    if (!topf->hasAttr("dataflow"))
      continue;
    llvm::DenseMap<Value, int> cnt;
    SmallVector<func::CallOp> callv;
    topf.walk([&](func::CallOp c) {
      callv.push_back(c);
      for (Value o : c.getArgOperands())
        if (llvm::isa<StreamType>(o.getType()))
          cnt[o]++;
    });
    for (auto c : callv) {
      auto callee = module.lookupSymbol<func::FuncOp>(c.getCallee());
      // External IP: no block args, and it is never a self-FIFO producer.
      if (!callee || callee.isExternal())
        continue;
      for (auto it : llvm::enumerate(c.getArgOperands()))
        if (llvm::isa<StreamType>(it.value().getType()) && cnt[it.value()] == 1) {
          localStreamConstructs.insert(it.value());
          localStreamArgs.insert(callee.getArgument(it.index()));
        }
    }
  }

  // A boundary array that would seq-stream but is driven/consumed by >1 kernel
  // call (fan-in output / fan-out input) must go to the memory-port path instead
  // -- binding a 2nd producer/consumer to one Combinational aborts MatchLib.
  for (auto topf : module.getOps<func::FuncOp>()) {
    if (!topf->hasAttr("dataflow"))
      continue;
    llvm::DenseMap<Value, int> useCnt; // seq-streamable directional uses per array
    SmallVector<func::CallOp> callv;
    topf.walk([&](func::CallOp c) { callv.push_back(c); });
    auto seqDirArg = [&](func::CallOp c, unsigned idx, char &d) -> Value {
      auto callee = module.lookupSymbol<func::FuncOp>(c.getCallee());
      if (!callee || callee.isExternal())
        return nullptr; // external IP: no block args
      Value carg = callee.getArgument(idx);
      d = argDir(callee, idx);
      if ((d == 'i' || d == 'o' || d == 'b') && isSeqStreamable(carg))
        return carg;
      return nullptr;
    };
    for (auto c : callv)
      for (auto it : llvm::enumerate(c.getArgOperands())) {
        char d;
        if (llvm::isa<MemRefType>(it.value().getType()) &&
            seqDirArg(c, it.index(), d))
          useCnt[it.value()]++;
      }
    for (auto c : callv)
      for (auto it : llvm::enumerate(c.getArgOperands())) {
        char d;
        Value carg;
        if (llvm::isa<MemRefType>(it.value().getType()) && useCnt[it.value()] > 1 &&
            (carg = seqDirArg(c, it.index(), d)))
          forceMemPortArgs.insert(carg);
      }
  }

  // Same stream/channel passed to MULTIPLE arg positions of one call -> alias the
  // duplicate callee block-args onto the first so they share a single port.
  for (auto topf : module.getOps<func::FuncOp>()) {
    if (!topf->hasAttr("dataflow"))
      continue;
    topf.walk([&](func::CallOp c) {
      auto callee = module.lookupSymbol<func::FuncOp>(c.getCallee());
      // External IP: no block args to alias, and getArgument would assert.
      if (!callee || callee.isExternal())
        return;
      llvm::DenseMap<Value, Value> primaryArg; // operand -> its first callee arg
      for (auto it : llvm::enumerate(c.getArgOperands())) {
        Value ov = it.value();
        if (!llvm::isa<StreamType>(ov.getType()) &&
            !llvm::isa<ChannelType>(ov.getType()))
          continue;
        Value carg = callee.getArgument(it.index());
        if (Value first = primaryArg.lookup(ov))
          streamArgAlias[carg] = first;
        else
          primaryArg[ov] = carg;
      }
    });
  }

// README D-25: appended after the device header only when a stream is flushed.
static const char *allo_fifo_clr_header = R"XXX(
// AlloFifoClr -- README D-25: a flushable stream's FIFO, the vendor
// Connections::Fifo's structure (combinational enq.rdy / deq.vld / deq.dat /
// next-state methods + one sequential thread) plus a synchronous clear. The
// consumer drives `clr` as a TOGGLE: during the cycle in which clr differs from
// `seen` the FIFO is clearing -- deq.vld is low (no token is handed out), and
// at the edge that ends the cycle every buffered token AND this cycle's enq are
// discarded (the enq handshake still completes: the put is dropped, as
// sequencer_fetch_queue.sv drops the landing response of the flush cycle).
// Zero cycles; nothing to deassert, so two flushes on consecutive cycles are
// two clears. Unlike Connections::Fifo it has no line_trace and no marshalled
// port variant (AUTO_PORT only, as the emitted kernels use).
template <typename T, int N>
SC_MODULE(AlloFifoClr) {
  sc_in_clk clk;
  sc_in<bool> rst;
  Connections::In<T> enq;
  Connections::Out<T> deq;
  sc_in<bool> clr;
  sc_signal<bool> seen, full, full_next;
  sc_signal<int> head, tail, head_next, tail_next;  // head: enqueue slot; tail: dequeue slot
  Connections::FifoElem<T> buf[N];  // the vendor's element: T in csim, its bits in synthesis
  SC_HAS_PROCESS(AlloFifoClr);
  AlloFifoClr(sc_module_name nm) : sc_module(nm), enq("enq"), deq("deq"), clr("clr") {
#ifdef CONNECTIONS_SIM_ONLY
    enq.disable_spawn();
    deq.disable_spawn();
#endif
    SC_METHOD(EnqRdy); sensitive << full;
    SC_METHOD(DeqVal); sensitive << full << head << tail << clr << seen;
    SC_METHOD(DeqMsg); sensitive << tail << head << full;
    for (int i = 0; i < N; ++i) sensitive << buf[i]._DATNAME_;
    SC_METHOD(Next);
    sensitive << enq._VLDNAME_ << deq._RDYNAME_ << full << head << tail << clr << seen;
    SC_THREAD(Seq); sensitive << clk.pos(); async_reset_signal_is(rst, false);
    tail.write(0);
  }
  static int inc(int i) { return i + 1 == N ? 0 : i + 1; }
  bool empty() { return !full.read() && head.read() == tail.read(); }
  bool clearing() { return clr.read() != seen.read(); }
  void EnqRdy() { enq._RDYNAME_.write(!full.read()); }
  void DeqVal() { deq._VLDNAME_.write(!empty() && !clearing()); }
  void DeqMsg() { deq._DATNAME_.write(buf[tail.read()]._DATNAME_.read()); }
  void Next() {
    bool do_enq = enq._VLDNAME_.read() && !full.read();
    bool do_deq = deq._RDYNAME_.read() && !empty() && !clearing();
    if (clearing()) {          // discard all, and this cycle's enq
      head_next.write(head.read());
      tail_next.write(head.read());
      full_next.write(false);
      return;
    }
    int h = do_enq ? inc(head.read()) : head.read();
    int t = do_deq ? inc(tail.read()) : tail.read();
    head_next.write(h);
    tail_next.write(t);
    if (do_enq && !do_deq && h == tail.read()) full_next.write(true);
    else if (do_deq && full.read()) full_next.write(false);
    else full_next.write(full.read());
  }
  void Seq() {
    full.write(false);
    head.write(0);
    tail.write(0);
    seen.write(false);
#pragma hls_unroll yes
    for (int i = 0; i < N; ++i) buf[i].reset_state();
    wait();
    while (1) {
      if (enq._VLDNAME_.read() && !full.read() && !clearing())
        buf[head.read()]._DATNAME_.write(enq._DATNAME_.read());
      head.write(head_next.read());
      tail.write(tail_next.read());
      full.write(full_next.read());
      seen.write(clr.read());
      wait();
    }
  }
};

)XXX";

  std::string device_header = R"XXX(
//===------------------------------------------------------------*- C++ -*-===//
// Automatically generated file for SystemC (Catapult HLS / MatchLib Connections).
//===----------------------------------------------------------------------===//
#include <systemc.h>
// ac::bfloat16's operators round toward zero by default; MLIR's arith.addf/mulf
// on bf16 round to nearest-even. Must precede ac_std_float.h.
#ifndef AC_STD_FLOAT_BFLOAT16_ROUND_OVERRIDE
#define AC_STD_FLOAT_BFLOAT16_ROUND_OVERRIDE AC_RND_CONV
#endif
// The ac types come BEFORE mc_connections.h: Connections' marshaller.h defines
// its Wrapped<> specializations (ac::bfloat16's AC_SPECIAL_FLOAT_WRAPPER, the
// ac_std_float one) only for the ac headers already included. With
// ac_std_float.h after it, Catapult's `go analyze` failed every bf16 port with
// CRD-135 "class ac::bfloat16 has no member Marshall"; g++ csim compiles the
// non-synthesis Connections path and never saw it.
#include <ac_int.h>
#include <ac_fixed.h>
#include <ac_std_float.h>   // IEEE floats: ac_ieee_float<binaryNN>; ac::bfloat16
#include <mc_connections.h>   // MatchLib Connections (LI valid/ready channels)
#include <connections/connections_fifo.h>  // vendor FWFT Connections::Fifo (buffered streams)
#include <ac_channel.h>     // local self-FIFO streams (one-kernel put+get+status)
#include <cstring>          // std::memcpy for bit-reinterpret (bitcast)
#include <stdint.h>
// f16: Catapult has no native `half`; alias it to ac_ieee_float<binary16>.
// (f32 -> ac_ieee_float<binary32> is emitted directly by getCatapultTypeName.)
typedef ac_ieee_float<binary16> half;
#include <iostream>
#include <fstream>
#include <cstdlib>          // std::getenv: ALLO_STATE_RESUME (@ Stateful across calls)
#include <iomanip>          // std::setprecision for lossless float tb output
#include <algorithm>
// --- float support helpers (half / ac_ieee_float<binary32> / double) ---
// Floats have no implicit int/stream conversions (and half is non-trivial), so
// memory ports (which transport a raw bit pattern in an ac_int req word) and the
// testbench (text I/O + waveform trace) need these shims.
// float -> raw bits. Catapult's front end rejects memcpy/void* casts under
// __SYNTHESIS__ (CIN-71: "Invalid pointer cast from ... to void *"), which broke
// every float MEMORY-PORT design at csynth. Floats use their IEEE type's own bit
// accessor (data_ac_int(), works in csim AND synthesis); the generic template is
// a csim-only fallback for any non-float mem-port payload (memcpy guarded out of
// synthesis, where it would only be reached by an untested double mem-port).
// data_ac_int() is SIGNED: a negative 16-bit float's bits would sign-extend
// (0x8000 -> 0xffff8000), so go through the unsigned type of the float's width.
inline unsigned long long _fbits(const half &v) {
  return (unsigned long long)(unsigned short)v.data_ac_int().to_int();
}
inline unsigned long long _fbits(const ac::bfloat16 &v) {
  return (unsigned long long)(unsigned short)v.data_ac_int().to_int();
}
inline unsigned long long _fbits(const ac_ieee_float<binary32> &v) {
  return (unsigned long long)(unsigned)v.data_ac_int().to_int();
}
template <class T> inline unsigned long long _fbits(const T &v) {
#ifdef __SYNTHESIS__
  return (unsigned long long)v;
#else
  unsigned long long b = 0; std::memcpy(&b, &v, sizeof(T)); return b;
#endif
}
// Reconstruct a memory element from the DATAW raw bits: value-cast for integers,
// set_data() bit-load for floats (a value-cast would corrupt the float; memcpy is
// rejected under synthesis as above).
// raw bits -> float: the inverse of _fbits, for the testbench's data files.
// The files carry a float's IEEE bit pattern as an unsigned integer, never
// decimal text: `>> float` fails on "nan"/"inf" (failbit, after which every
// later read silently yields 0), loses a NaN's sign and payload, and
// ac::bfloat16(float) truncates toward zero, so the shortest decimal of a bf16
// value (e.g. "1.00781" for 1.0078125) parsed and converted to the bf16 BELOW.
template <class T> inline T _ffrombits(unsigned long long b) {
#ifdef __SYNTHESIS__
  return (T)b;
#else
  T v; std::memcpy(&v, &b, sizeof(T)); return v; // double (csim/tb only)
#endif
}
template <> inline half _ffrombits<half>(unsigned long long b) {
  half v; v.set_data(ac_int<16, true>((long long)b)); return v;
}
template <> inline ac::bfloat16 _ffrombits<ac::bfloat16>(unsigned long long b) {
  ac::bfloat16 v; v.set_data(ac_int<16, true>((long long)b)); return v;
}
template <>
inline ac_ieee_float<binary32> _ffrombits<ac_ieee_float<binary32> >(unsigned long long b) {
  ac_ieee_float<binary32> v; v.set_data(ac_int<32, true>((long long)b)); return v;
}
// Integers WIDER than 64 bits in the testbench's data files: decimal text of
// any length, read and written by digit arithmetic on the ac_int itself (the
// same text the Python side writes and parses for every width). `long long`
// cannot carry them, and a plain ac_int has no conversion to it under
// __SYNTHESIS__ (Catapult CRD-413), so a 256-bit port used to need a
// hand-patched testbench. Every step is an explicit T(...) so the csim shim
// (an ac_int subclass) and the bare ac_int alias both construct from the
// wider intermediate.
template <class T> inline void _rdwide(std::istream &f, T &v) {
  std::string s; f >> s; v = T(0);
  size_t i = 0; bool neg = false;
  if (i < s.size() && (s[i] == '-' || s[i] == '+')) { neg = (s[i] == '-'); ++i; }
  for (; i < s.size(); ++i) v = T(v * 10 + (int)(s[i] - '0'));
  if (neg) v = T(-v);
}
template <class T> inline void _wrwide(std::ostream &f, const T &v) {
  // The magnitude in a type one bit wider: T(-v) of a signed T's minimum
  // (ac_int<8,true> -128) wraps back to itself and the digits came out below '0'.
  typedef ac_int<T::width + 1, true> U;
  U u = v; bool neg = (u < 0); if (neg) u = U(-u);
  std::string s;
  do { s.insert(s.begin(), (char)('0' + (u % 10).to_int())); u = U(u / 10); } while (u != 0);
  if (neg) s.insert(s.begin(), '-');
  f << s;
}
// Float conversions (casts). ac floats have explicit constructors only, and
// ac::bfloat16's hard-code round-toward-zero; arith casts round to nearest
// even. So convert through ac_std_float, whose conversions are AC_RND_CONV:
// _fstd(x) is the source as an ac_std_float, _fto/_ito round it (once) into D.
template <class D> struct _fstd_of;
template <> struct _fstd_of<ac::bfloat16> { typedef ac_std_float<16, 8> t; };
template <> struct _fstd_of<half> { typedef ac_std_float<16, 5> t; };
template <> struct _fstd_of<ac_ieee_float<binary32> > { typedef ac_std_float<32, 8> t; };
inline ac_std_float<16, 8> _fstd(const ac::bfloat16 &x) { return x.to_ac_std_float(); }
template <ac_ieee_float_format F>
inline typename ac_ieee_float<F>::ac_std_float_t _fstd(const ac_ieee_float<F> &x) {
  return x.to_ac_std_float();
}
inline ac_std_float<64, 11> _fstd(double x) { return ac_std_float<64, 11>(x); }
template <> struct _fstd_of<double> { typedef ac_std_float<64, 11> t; };
template <class D> struct _fconv {
  template <int W, int E> static D from(const ac_std_float<W, E> &s) {
    return D(typename _fstd_of<D>::t(s));
  }
  template <int WI, bool SI> static D fromi(const ac_int<WI, SI> &x) {
    return D(typename _fstd_of<D>::t(x));
  }
};
template <> struct _fconv<double> {
  template <int W, int E> static double from(const ac_std_float<W, E> &s) {
    return ac_std_float<64, 11>(s).to_double();
  }
  template <int WI, bool SI> static double fromi(const ac_int<WI, SI> &x) {
    return ac_std_float<64, 11>(x).to_double();
  }
};
template <class D, int W, int E> inline D _fto(const ac_std_float<W, E> &s) {
  return _fconv<D>::from(s);
}
template <class D, int WI, bool SI> inline D _ito(const ac_int<WI, SI> &x) {
  return _fconv<D>::fromi(x);
}
// Waveform trace of a float: Connections/sc_signal ports call sc_trace on their
// payload, unqualified, from inside sc_core and Connections. ac_sc.h (pulled in
// by mc_connections.h) supplies those overloads for every ac float, ac::bfloat16
// included, in namespace ac_tracing made visible to sc_core -- but only when
// ac_std_float.h was included first, which the include order above guarantees.
// The emitter used to write its own; with the library's in scope they are
// ambiguous, and without them a global bf16 overload was never found by ADL.
// csim: a float signal must compare BITS, not values. sc_signal::write() and
// update() skip a write whose value `==` the current one, and IEEE says
// +0 == -0: a -0 written after a +0 (or the reverse) never reaches the reader,
// on every Connections channel (sc_signal<Message>) and memory pin alike. A
// wire in RTL carries the sign bit, so csim disagreed with the RTL. Specialize
// both members for each float payload and writer policy to compare _fbits.
// Only for the OSCI kernel these members are written for (2.3.2+, sc_signal_t);
// never under synthesis, and not under Xcelium's own SystemC (NCSC).
#if !defined(__SYNTHESIS__) && !defined(NCSC) && defined(SC_VERSION_MAJOR) &&     \
    (SC_VERSION_MAJOR * 100 + SC_VERSION_MINOR) * 100 + SC_VERSION_PATCH >= 20302
namespace sc_core {
#define ALLO_SIGNAL_BITS_EQ(T, POL)                                              \
  template <> inline void sc_signal_t<T, POL>::write(const T &value_) {          \
    bool value_changed = _fbits(m_new_val) != _fbits(value_);                    \
    if (!policy_type::check_write(this, value_changed))                         \
      return;                                                                    \
    m_new_val = value_;                                                          \
    if (value_changed || policy_type::needs_update())                            \
      request_update();                                                          \
  }                                                                              \
  template <> inline void sc_signal_t<T, POL>::update() {                        \
    policy_type::update();                                                       \
    if (_fbits(m_new_val) != _fbits(m_cur_val))                                  \
      do_update();                                                               \
  }
#define ALLO_SIGNAL_BITS_EQ_ALL(T)                                               \
  ALLO_SIGNAL_BITS_EQ(T, SC_ONE_WRITER)                                          \
  ALLO_SIGNAL_BITS_EQ(T, SC_MANY_WRITERS)                                        \
  ALLO_SIGNAL_BITS_EQ(T, SC_UNCHECKED_WRITERS)
ALLO_SIGNAL_BITS_EQ_ALL(ac::bfloat16)
ALLO_SIGNAL_BITS_EQ_ALL(half)
ALLO_SIGNAL_BITS_EQ_ALL(ac_ieee_float<binary32>)
ALLO_SIGNAL_BITS_EQ_ALL(double)
#undef ALLO_SIGNAL_BITS_EQ_ALL
#undef ALLO_SIGNAL_BITS_EQ
} // namespace sc_core
#endif
// Make ac_ieee_float<Format> a valid Connections channel/Combinational payload.
// (bf16 needs nothing HERE: marshaller.h has AC_SPECIAL_FLOAT_WRAPPER(ac::bfloat16,
// 16) -- but only if ac_std_float.h was included before mc_connections.h, which
// is why that include sits above it.)
// (Since ac_std_float.h precedes mc_connections.h, marshaller.h also defines
// Wrapped<ac_ieee_float<binaryNN>> for the IEEE widths, and those explicit
// specializations win; this partial one is kept for the SCVerify TU below.)
// Connections' marshaller.h ships Wrapped<> specializations for ac_std_float,
// ac::bfloat16 and ac_float, but NOT ac_ieee_float -- so a Stream/Channel of
// f32 (ac_ieee_float<binary32>) fails to synthesize (marshaller.h needs
// T::width + T::Marshall()). This specialization marshals the raw IEEE bits
// (data_ac_int()/set_data(), a lossless bit copy through the standard ac_int
// AddField path), exactly as the ac_std_float specialization does. Wrapped lives
// at GLOBAL scope (marshaller.h opens no namespace), so this must be global too.
// Guarded: the SCVerify wrapper TU (sysc_sim.cpp) needs this same specialization,
// and the cosim flow re-injects an identical guarded copy into sysc_sim.h; the
// guard keeps the kernel.cpp TU (which sees both this AND, via mc_scverify ->
// sysc_sim.h, the injected copy) from double-defining it.
#ifndef ALLO_IEEE_FLOAT_MARSHALL_DEF
#define ALLO_IEEE_FLOAT_MARSHALL_DEF
template <ac_ieee_float_format Format>
class Wrapped<ac_ieee_float<Format> > {
public:
  ac_ieee_float<Format> val;
  Wrapped() : val(0.0f) {}
  Wrapped(const ac_ieee_float<Format> &v) : val(v) {}
  static const unsigned int width = ac_ieee_float<Format>::width;
  static const bool is_signed = 1;
  template <unsigned int Size>
  void Marshall(Marshaller<Size> &m) {
    ac_int<ac_ieee_float<Format>::width, true> bits = val.data_ac_int();
    m & bits;                // packs bits on marshal-out, fills bits on marshal-in
    val.set_data(bits);      // write unpacked bits back into the float
  }
};
#endif // ALLO_IEEE_FLOAT_MARSHALL_DEF
// mc_scverify.h MUST come after the float shims above: under CCS_DUT_RTL it pulls
// in the SCVerify RTL wrapper (sysc_sim.h), which instantiates the ports'
// Wrapped<ac_ieee_float<...>>::Marshall and sc_trace(ac_ieee_float) at include
// time. A C++ specialization must be visible BEFORE the first implicit
// instantiation, so both must be declared above this include -- otherwise the
// wrapper binds the primary Wrapped<T> template ("ac_ieee_float has no member
// Marshall") and float-channel cosim fails to compile.
#include <mc_scverify.h>      // SCVerify testbench macros (CCS_MAIN / CCS_DESIGN)
// Single-shot completion counter (csim/testbench ONLY). Each kernel bumps this
// once, right after its body finishes its single pass; the sc_main testbench for
// memory-mapped-output designs advances the clock until all kernels are done
// before reading the memories out. Declared unconditionally so the tb compiles
// under __SYNTHESIS__ too, but the kernel's increment is guarded out of synthesis
// (see emitKernelModule) so the synthesized logic stays side-effect free.
static long __allo_done = 0;
// The reused body emits bare max()/min() for the Allo max/min intrinsics (Vitis
// resolves them via hls::); bind them to std:: so the same body compiles here.
using std::max;
using std::min;
// The reused Vivado-emitter body prints Vitis ap_(u)int types; alias them to
// Catapult's ac_int so the same body compiles.
// TODO: REVISIT — this ap_int/ap_rng shim exists ONLY to keep the reused Vivado body
// compiling; ap_int is just ac_int + two Vitis affordances (x(hi,lo) via ap_rng, >64-bit
// operator long long() narrowing). Emitting ac_int natively everywhere (a type-name
// override like getCatapultTypeName, plus the bit-op overrides already doing slc/set_slc)
// would let this shim + ap_rng be deleted. See EmitSystemC.md.
// ap_(u)int is a thin ac_int subclass adding the two Vitis affordances the reused
// body relies on and ac_int lacks:
//  (1) the x(hi,lo) BIT-RANGE operator (packed streams unpack via v(31,16) etc) —
//      a proxy that extracts on read and inserts on write, for const/runtime hi,lo;
//  (2) for W>64 only, an implicit narrowing conversion (`int32_t x = wide;`, e.g. a
//      GEMM accumulator past 64 bits) which ac_int omits above 64 bits.
// Adding operator() doesn't disturb arithmetic (it's the call operator, not a
// conversion); the W>64 narrowing stays gated so ac_int's own operators keep
// winning overload resolution (no builtin-conversion ambiguity).
//
// CSYNTH NOTE: the subclass-of-ac_int form below is CSIM-ONLY. Catapult's front-
// end treats ac_int as a builtin, so a struct deriving from it trips
// "struct assignment from non-struct type" (CIN-15) on every `v = <ac_int expr>;`
// — breaking synthesis branch-wide. Under __SYNTHESIS__ we therefore fall back to
// a PLAIN ac_int alias, which loses the two csim affordances (the x(hi,lo) bit-
// range and the >64-bit implicit narrowing). Consequence: every non-bit-slicing
// design synthesizes; a design that actually bit-slices (packed streams) fails at
// its `(hi,lo)` site instead — a clear, local error, and those need native ac_int
// .slc emission anyway. csim keeps the full-featured shim so behavior is unchanged.
// TODO: REVISIT — packed/wide bit-slicing fails at csynth here (CIN-15 forces this bare
// alias); emit those slices as native ac_int .slc<>()/.set_slc() (cf. emitGetSlice/
// emitSetSlice) so packed streams synthesize. Empirically checked 2026-08 (see EmitSystemC.md).
#ifdef __SYNTHESIS__
template <int W> using ap_int = ac_int<W, true>;
template <int W> using ap_uint = ac_int<W, false>;
#else
template <class AC> struct ap_rng {
  AC &r;
  int hi, lo;
  ap_rng(AC &x, int h, int l) : r(x), hi(h), lo(l) {}
  operator long long() const { // read bits [hi:lo]
    AC m = (AC(1) << (hi - lo + 1)) - 1;
    return ((r >> lo) & m).to_int64();
  }
  template <class V> ap_rng &operator=(V v) { // write bits [hi:lo] = v
    AC m = (AC(1) << (hi - lo + 1)) - 1;
    r = (r & ~(m << lo)) | ((AC(v) & m) << lo);
    return *this;
  }
};
// `using ac_int<W,S>::ac_int;` inherits ac_int's ctors, but C++ never inherits the
// copy-shaped ctor (parameter = the base type), so building the wrapper from an ac_int
// expression -- what every arith/logic op yields -- needs this explicit converting ctor.
// Without it construction fails "non-scalar conversion" at EVERY width (verified 16/22/34/
// 64/68); standard widths 8/16/32/64 dodge it only because they emit as native (u)intN_t,
// not this shim. (>64 additionally has no native-int narrowing -- see getSCTypeName.)
template <int W, bool Big = (W > 64)> struct ap_sel {
  struct s : ac_int<W, true> {
    using ac_int<W, true>::ac_int;
    s() = default;
    s(const ac_int<W, true> &v) : ac_int<W, true>(v) {}
    ap_rng<ac_int<W, true>> operator()(int hi, int lo) { return {*this, hi, lo}; }
  };
  struct u : ac_int<W, false> {
    using ac_int<W, false>::ac_int;
    u() = default;
    u(const ac_int<W, false> &v) : ac_int<W, false>(v) {}
    ap_rng<ac_int<W, false>> operator()(int hi, int lo) { return {*this, hi, lo}; }
  };
};
template <int W> struct ap_sel<W, true> {
  struct s : ac_int<W, true> {
    using ac_int<W, true>::ac_int;
    s() = default;
    s(const ac_int<W, true> &v) : ac_int<W, true>(v) {}
    ap_rng<ac_int<W, true>> operator()(int hi, int lo) { return {*this, hi, lo}; }
    operator long long() const { return this->to_int64(); }
  };
  struct u : ac_int<W, false> {
    using ac_int<W, false>::ac_int;
    u() = default;
    u(const ac_int<W, false> &v) : ac_int<W, false>(v) {}
    ap_rng<ac_int<W, false>> operator()(int hi, int lo) { return {*this, hi, lo}; }
    operator unsigned long long() const { return this->to_uint64(); }
  };
};
template <int W> using ap_int = typename ap_sel<W>::s;
template <int W> using ap_uint = typename ap_sel<W>::u;
#endif

// A DEFINED zero for any memory element type. `T()` is not usable: ac_ieee_float's
// default constructor is `{}`, which leaves the payload uninitialised, and a plain
// literal 0 does not convert (sc_out<ac_ieee_float>::write takes const T& and there is
// no implicit int->T conversion). Only needed for the reset action; the float cases get
// an explicit construction from 0.0f.
template <typename T> inline T _mem_zero() { return (T)0; }
template <> inline half _mem_zero<half>() { return half(0.0f); }
template <>
inline ac_ieee_float<binary32> _mem_zero<ac_ieee_float<binary32> >() {
  return ac_ieee_float<binary32>(0.0f);
}

// Pin-interface memory: the counterpart of the RAM pins a kernel presents. Used in BOTH
// places, which is the point -- a kernel cannot tell whether its memory sits inside the
// design (a replicated, multi-client array) or in the testbench (a single-client array
// exposed at the boundary). Only the binding differs.
//
// Synchronous read: the address is captured on the clock edge and `q` is presented on the
// NEXT one, which is why the kernel-side _rd() accessor waits twice.
template <typename T, int SIZE, int ADDRW>
SC_MODULE(AlloMemPins) {
  sc_in_clk clk;
  sc_in<bool> rst;
  sc_in< ac_int<ADDRW, false> > radr;
  sc_in<bool> re;
  sc_out<T> q;
  sc_out<bool> rrdy;
  sc_in< ac_int<ADDRW, false> > wadr;
  sc_in<T> d;
  sc_in<bool> we;
  sc_out<bool> wrdy;
  T mem[SIZE];
  SC_HAS_PROCESS(AlloMemPins);
  AlloMemPins(sc_module_name n) : sc_module(n) {
    SC_THREAD(run);
    sensitive << clk.pos();
    async_reset_signal_is(rst, false);
  }
  void run() {
    // NOTE: mem[] is deliberately NOT cleared here -- the testbench preloads it before
    // reset is released, exactly as it did with AlloMem, and clearing would wipe that.
    // This memory is ALWAYS READY: single-cycle, unarbitrated, no bank conflicts. The
    // ready lines exist for the integrator's memory, which may not be -- here they are
    // simply held high, so the accessors' stall loops fall through in one edge.
    rrdy.write(true);
    wrdy.write(true);
    // `q` is a driven sc_out, so Catapult requires it written in the reset action too
    // (CIN-233). Only reachable when this memory is INSIDE the design -- a replicated,
    // multi-client array -- since a testbench-side instance is never synthesized.
    //
    // NOT `T()`: ac_ieee_float's default constructor is `{}`, so that would leave the
    // payload UNINITIALISED and the reset value of a float data pin indeterminate.
    q.write(_mem_zero<T>());
    wait();
    while (1) {
      // Both accesses are GUARDED BY THEIR ENABLE and bounds-checked. Not defensive
      // padding: a write-only array leaves `radr` an undriven sc_signal, and reading
      // mem[] at that uninitialized address indexes out of bounds and segfaults --
      // which is exactly how this first showed up (mem_port_scatter).
      unsigned wa = wadr.read().to_uint();
      if (we.read() && wa < (unsigned)SIZE)
        mem[wa] = d.read();
      unsigned ra = radr.read().to_uint();
      if (re.read() && ra < (unsigned)SIZE)
        q.write(mem[ra]);
      wait();
    }
  }
};

// Depth-N buffered stream channel (Stream[T, N>=1]) — a TWO-THREAD ring-buffer
// FIFO that Catapult can synthesize AND schedule.
//
// Single-thread ring FIFO. This was historically TWO threads (enq/deq) because a
// single SC_THREAD doing BOTH in.PopNB() and out.PushNB() couples the two
// handshakes' sc_signal writes, and Catapult's DEFAULT -IO_MODE fixed can't place
// them at the fixed cycle offsets its iomode requires -> the loop won't close at
// II=1 (SCHD-30). The systemc flow now sets -IO_MODE super (catapult.py), which
// lets the scheduler place BOTH handshakes within the loop window -- the same fix
// that makes multi-handshake router kernels schedule -- so the bidirectional FIFO
// schedules in ONE thread. That collapses everything the split needed: the
// cross-thread head/tail sc_signals, the shared sc_signal register file (the
// HIER-41 dodge for a plain array shared across threads), and the sacrificed N+1
// slot -> plain single-owner locals + a count. PushNB runs before PopNB so an
// empty FIFO does not forward an arriving element the same cycle (preserves the
// >=1-cycle buffer latency of the two-thread version).
template <typename T, int N>
SC_MODULE(AlloFifo) {
  sc_in_clk clk;
  sc_in<bool> rst;
  Connections::In<T> in;
  Connections::Out<T> out;
  // Occupancy sidebands: regular Connections In/Out ports cannot report Empty/Full
  // in HLS (In::Empty() reads a sim-only latched-data flag our channel never sets),
  // so a Stream.empty()/full() query reads these plain status wires instead. `count`
  // mirrors the thread-local `cnt`; empty_o/full_o are driven COMBINATIONALLY from it
  // (registered-pointers + combinational-empty, matching RTL FIFO semantics -- a
  // registered flag would be a cycle stale and shift arbitration traces).
  sc_signal<int> count;
  sc_out<bool> empty_o;
  sc_out<bool> full_o;
  SC_HAS_PROCESS(AlloFifo);
  AlloFifo(sc_module_name nm) : sc_module(nm), in("in"), out("out") {
    SC_THREAD(run); sensitive << clk.pos(); async_reset_signal_is(rst, false);
    SC_METHOD(set_flags); sensitive << count;
  }
  void set_flags() {
    empty_o.write(count.read() == 0);
    full_o.write(count.read() == N);
  }
  void run() {
    in.Reset();
    out.Reset();
    T buf[N];                         // single owner -> plain local, no HIER-41
    int head = 0, tail = 0, cnt = 0;  // full N slots (cnt distinguishes full/empty)
    count.write(0);
    wait();
    while (1) {
      if (cnt > 0 && out.PushNB(buf[head])) { head = (head + 1) % N; cnt = cnt - 1; }
      if (cnt < N) {
        T v;
        if (in.PopNB(v)) { buf[tail] = v; tail = (tail + 1) % N; cnt = cnt + 1; }
      }
      count.write(cnt);               // mirror cnt out for the combinational flags
      wait();
    }
  }
};

// AlloFifoC -- the ACTIVE buffered-stream FIFO. Subclasses the vendor's
// first-word-fall-through Connections::Fifo (enq/deq In/Out ports) and adds
// coherent occupancy flags from the port signals (deq.vld == !empty,
// enq.rdy == !full, the vendor Fifo_with_idle pattern). Because Connections::Fifo
// is FWFT (the head word is presented combinationally and a slot is only freed
// AFTER the consumer's Pop handshake completes), empty_o agrees with what the
// consumer can read THIS cycle -- fixing the last-item drop that AlloFifo's eager
// PushNB + early decrement caused for empty()/full()-polling consumers. It is
// also smaller/faster (~49% area, higher Fmax) since it uses nbits<N> pointers
// and a 1-bit full instead of a 32-bit count. AlloFifo above is kept as an
// unused reference/backup.
template <typename T, int N>
struct AlloFifoC : public Connections::Fifo<T, N> {
  SC_HAS_PROCESS(AlloFifoC);
  typedef Connections::Fifo<T, N> Base;
  using Base::enq;   // In<T>  -- the top binds this via .enq(<stream>_in)
  using Base::deq;   // Out<T> -- the top binds this via .deq(<stream>_out)
  using Base::sensitive;
  sc_out<bool> empty_o;
  sc_out<bool> full_o;
  AlloFifoC(sc_module_name nm) : Base(nm), empty_o("empty_o"), full_o("full_o") {
    SC_METHOD(gen_status);
    sensitive << enq._RDYNAME_ << deq._VLDNAME_;
  }
  void gen_status() {
    empty_o.write(!deq._VLDNAME_.read()); // deq.vld == !empty (FWFT-coherent)
    full_o.write(!enq._RDYNAME_.read());  // enq.rdy == !full
  }
};

)XXX";
  // README D-25: the cleared FIFO is emitted only into a design that flushes a
  // stream, so every other design's text (and hash) is unchanged.
  bool anyFlush = false;
  module.walk([&](allo::StreamFlushOp) { anyFlush = true; });
  if (std::getenv("ALLO_SYNC_RESET")) {
    // swap the async reset in the module templates (AlloMemPins/AlloFifo) to sync
    std::string dh(device_header);
    if (anyFlush)
      dh += allo_fifo_clr_header;
    for (size_t p; (p = dh.find("async_reset_signal_is")) != std::string::npos;)
      dh.replace(p, /*len("async_reset_signal_is")=*/21, "reset_signal_is");
    os << dh;
  } else {
    os << device_header;
    if (anyFlush)
      os << allo_fifo_clr_header;
  }

  // Every external SystemC IP the design instantiates needs its own header: the
  // SC_MODULE is defined there, not generated here, and copy_ext_libs only
  // copies the file into the project without splicing an include. Emitted once
  // per distinct header, after the standard preamble so the IP can rely on
  // Connections and the ac_* types being visible.
  {
    llvm::SmallSetVector<StringRef, 4> ipHeaders;
    module.walk([&](func::CallOp c) {
      if (auto impl = c->getAttrOfType<StringAttr>("sc_impl"))
        if (auto callee = module.lookupSymbol<func::FuncOp>(c.getCallee()))
          if (callee.isExternal())
            ipHeaders.insert(impl.getValue());
    });
    for (auto h : ipHeaders)
      os << "#include \"" << h << "\"   // external SystemC IP\n";
    if (!ipHeaders.empty())
      os << "\n";
  }

  // Helper functions (pure compute — no `top`/`df.kernel`/`dataflow` attr) are
  // emitted first as plain C++ free functions (reusing the base emitter's
  // return-by-pointer convention, matching the `helper(a,b,&r)` call sites the
  // kernel bodies already emit). They must precede the modules that call them.
  // A2: a helper is a plain C++ function, so a constant array it reads has no
  // kernel thread to be declared in; declare each such array once at file
  // scope, before the helpers. Kernels reading the same array use this copy.
  {
    bool any = false;
    for (auto func : module.getOps<func::FuncOp>()) {
      if (func.isExternal() || func->hasAttr("top") ||
          func->hasAttr("df.kernel") || func->hasAttr("dataflow"))
        continue;
      func.walk([&](memref::GetGlobalOp gg) {
        auto g = module.lookupSymbol<memref::GlobalOp>(gg.getName());
        if (!g || !isBakedConstGlobal(g) ||
            !fileScopeConsts.insert(g.getSymName()).second)
          return;
        emitStaticConstGlobal(g);
        any = true;
      });
    }
    if (any)
      os << "\n";
  }

  for (auto func : module.getOps<func::FuncOp>()) {
    // An external IP is a BODYLESS `func.func private`: its SC_MODULE lives in
    // the IP's own header, which copy_ext_libs brings in. Emitting it here would
    // produce a stray C++ free-function declaration for something that is not a
    // function at all, so skip every declaration-only func.
    if (func.isExternal())
      continue;
    if (!func->hasAttr("top") && !func->hasAttr("df.kernel") &&
        !func->hasAttr("dataflow"))
      VhlsModuleEmitter::emitFunction(func);
  }

  StringRef topName;
  for (auto func : module.getOps<func::FuncOp>()) {
    if (func->hasAttr("top")) {
      topName = func.getName();
      emitTopModule(func);
    } else if (func->hasAttr("df.kernel")) {
      emitKernelModule(func);
    }
    // else: sub-region (`dataflow` attr) — hierarchy, TODO (structural).
  }

  // Testbench: a Combinational channel per top stream port + clocked src/sink
  // threads. src Pushes a known pattern into every INPUT port; sink Pops + prints
  // every OUTPUT port then sc_stop()s. (Ignored by synthesis; only for csim.)
  if (!topName.empty()) {
    os << "SC_MODULE(tb) {\n";
    addIndent();
    indent(); os << "sc_clock clk;\n";
    indent(); os << "sc_signal<bool> rst;\n";
    indent(); os << topName << " dut;\n";
    indent(); os << "sc_signal<bool> done_sig;  // DUT completion (polled by sc_main)\n";
    for (auto &a : ioArrays) {
      indent();
      os << "Connections::Combinational< " << a.ctype << " > ch_" << a.member
         << ";\n";
    }
    // The random-access memories live HERE, not in the DUT: a boundary array is
    // storage the design ACCESSES, not storage it CONTAINS. Keeping them inside made
    // every workload array synthesize into the design (a region whose arrays are all
    // random-access emitted `module top(clk, rst, done)` with the arrays as registers),
    // which inflates every area number and is not an integratable interface.
    for (auto &mi : memInsts) {
      if (!mi.exposed)
        continue; // replicated: still inside the DUT
      std::string aT = "ac_int<" + std::to_string(mi.addrw) + ", false>";
      indent(); os << "sc_signal< " << aT << " > " << mi.chan << "_radr, " << mi.chan
                   << "_wadr;\n";
      indent(); os << "sc_signal<bool> " << mi.chan << "_re, " << mi.chan << "_we, "
                   << mi.chan << "_rrdy, " << mi.chan << "_wrdy;\n";
      indent(); os << "sc_signal< " << mi.ctype << " > " << mi.chan << "_q, "
                   << mi.chan << "_d;\n";
      indent();
      os << "AlloMemPins< " << mi.ctype << ", " << mi.total << ", " << mi.addrw
         << " > " << mi.chan << "_mem;\n";
    }
    indent(); os << "SC_HAS_PROCESS(tb);\n";
    indent();
    os << "tb(sc_module_name n) : sc_module(n), clk(\"clk\", 1, SC_NS), dut(\"dut\")";
    for (auto &a : ioArrays)
      os << ", ch_" << a.member << "(\"ch_" << a.member << "\")";
    for (auto &mi : memInsts) {
      if (!mi.exposed)
        continue;
      os << ", " << mi.chan << "_mem(\"" << mi.chan << "_mem\")";
    }
    os << " {\n";
    addIndent();
    indent(); os << "dut.clk(clk); dut.rst(rst); dut.done(done_sig);\n";
    for (auto &a : ioArrays) {
      indent();
      os << "dut." << a.member << "(ch_" << a.member << ");\n";
    }
    // Bind each exposed memory to the DUT's matching port pair, and clock it here.
    for (auto &mi : memInsts) {
      if (!mi.exposed)
        continue;
      indent();
      os << mi.chan << "_mem.clk(clk); " << mi.chan << "_mem.rst(rst);\n";
      // The memory has all six pins and EVERY one must be bound or SystemC rejects
      // elaboration; the DUT only has the pins for its direction. So always bind the
      // memory, and bind the DUT side only where that pin exists. An unused side ends
      // up on a signal nobody drives, which is harmless.
      for (const char *sfx : {"_radr", "_re", "_q", "_rrdy", "_wadr", "_d", "_we", "_wrdy"}) {
        // _radr/_re/_q/_rrdy are the read side; _wadr/_d/_we/_wrdy the write side.
        bool isRead = (sfx[1] == 'r' || sfx[1] == 'q');
        bool dutHas = isRead ? (mi.dir != 'o') : (mi.dir != 'i');
        indent();
        if (dutHas)
          os << "dut." << mi.base << sfx << "(" << mi.chan << sfx << "); ";
        os << mi.chan << "_mem." << (sfx + 1) << "(" << mi.chan << sfx << ");\n";
      }
    }
    // ONE thread per boundary stream, never one thread for all of them. A single
    // src() that pushed all of input 0 and then all of input 1 deadlocked any
    // kernel that pops its inputs interleaved (a[i] + b[i]): Combinational
    // channels hold no data, so src blocks on input 0's second Push while the
    // kernel blocks on input 1's first Pop. One snk() draining output 0 before
    // output 1 deadlocks the mirror case. With a thread per channel the testbench
    // accepts every order the kernel can produce or consume in, so a tb hang
    // means the DESIGN deadlocks, not the testbench.
    for (auto &a : ioArrays) {
      if (a.dir != 'i' && a.dir != 'o')
        continue;
      indent();
      os << "SC_THREAD(" << (a.dir == 'i' ? "src_" : "snk_") << a.member
         << "); sensitive << clk.posedge_event(); "
            "async_reset_signal_is(rst, false);\n";
    }
    reduceIndent();
    indent(); os << "}\n";
    // A stream OUTPUT (a snk drains it) drives sc_stop; if there are only
    // memory-port outputs, fall back to a time-based run (below).
    int numStreamOut = 0;
    for (auto &a : ioArrays)
      if (a.dir == 'o')
        ++numStreamOut;
    bool hasStreamOut = numStreamOut > 0;
    int64_t maxTotal = 1;
    for (auto &a : ioArrays)
      maxTotal = std::max(maxTotal, a.total);
    for (auto &m : memArrays)
      maxTotal = std::max(maxTotal, m.total);
    // A5: with memory-port outputs as well, the last sink's sc_stop() must
    // not land before the kernels have finished: a kernel whose last
    // iteration pushes its stream words and then stores to a memory had
    // those stores cut off (only the first of them landed). The memories are
    // read out after the run, so the last sink waits for the DUT's done, lets
    // in-flight writes settle as the memory-only path does, then stops.
    bool hasMemOut = false;
    for (auto &m : memArrays)
      if (m.dir != 'i')
        hasMemOut = true;
    int settleCycles = memInsts.empty() ? 64 : 256;
    if (hasStreamOut) {
      indent(); os << "int _snk_done = 0;  // stream sinks drained; the last one sc_stop()s\n";
    }
    for (auto &a : ioArrays) {
      bool isF = isFloatCType(a.ctype);
      if (a.dir == 'i') {
        // src_<port>: drive one INPUT port from input<k>.data (written by hls.py)
        indent(); os << "void src_" << a.member << "() {\n";
        addIndent();
        indent(); os << "ch_" << a.member << ".ResetWrite();\n";
        indent(); os << "wait();\n";
        indent();
        // Wide read temp so a char-width element (int8_t/uint8_t) parses as an
        // integer, not a single character (see the memory-port preload note).
        // Floats arrive as their raw bits (see _ffrombits).
        std::string rt = isF ? "unsigned long long" : "long long";
        std::string conv = isF ? "_ffrombits< " + a.ctype + " >(_v)"
                               : "(" + a.ctype + ")_v";
        std::string rd = "_f >> _v;";
        char kind = tbIntKind(a.ctype);
        if (kind == 'a') { // any-width ac_int: no long long (see tbIntKind)
          rt = a.ctype;
          conv = "_v";
          rd = "_rdwide(_f, _v);";
        } else if (kind == 'u') {
          rt = "unsigned long long";
        }
        os << "{ const char *_fn = \"input" << a.fileIdx << ".data\"; std::ifstream _f(_fn); " << rt
           << " _v; for (int f = 0; f < " << a.total << "; ++f) { " << rd << " " << TB_READ_CHECK << "ch_"
           << a.member << ".Push(" << conv << "); } }\n";
        reduceIndent();
        indent(); os << "}\n";
      } else if (a.dir == 'o') {
        // snk_<port>: write one OUTPUT port to output<k>.data (read back by hls.py)
        indent(); os << "void snk_" << a.member << "() {\n";
        addIndent();
        indent(); os << "ch_" << a.member << ".ResetRead();\n";
        indent(); os << "wait();\n";
        indent();
        // Symmetric to the input read: cast a char-width element to a wide int so
        // operator<< prints its NUMERIC value, not a character; floats are
        // written as their raw bits (exact for every value, NaN included).
        if (isF)
          os << "{ std::ofstream _f(\"output" << a.fileIdx
             << ".data\"); for (int f = 0; f < " << a.total
             << "; ++f) _f << _fbits(ch_" << a.member
             << ".Pop()) << \"\\n\"; }\n";
        else if (tbIntKind(a.ctype) == 'a') // any-width ac_int: no long long (see _wrwide)
          os << "{ std::ofstream _f(\"output" << a.fileIdx
             << ".data\"); for (int f = 0; f < " << a.total << "; ++f) { "
             << a.ctype << " _v = ch_" << a.member
             << ".Pop(); _wrwide(_f, _v); _f << \"\\n\"; } }\n";
        else
          os << "{ std::ofstream _f(\"output" << a.fileIdx
             << ".data\"); for (int f = 0; f < " << a.total
             << "; ++f) _f << (" << (tbIntKind(a.ctype) == 'u' ? "unsigned long long" : "long long")
             << ")(ch_" << a.member
             << ".Pop()) << \"\\n\"; }\n";
        if (hasMemOut) {
          indent();
          os << "if (++_snk_done == " << numStreamOut
             << ") { while (!done_sig.read()) wait(); for (int _w = 0; _w < "
             << settleCycles
             << "; ++_w) wait(); sc_stop(); }  // memory outputs: DUT done, "
                "writes settled\n";
        } else {
          indent(); os << "if (++_snk_done == " << numStreamOut << ") sc_stop();\n";
        }
        reduceIndent();
        indent(); os << "}\n";
      }
    }
    reduceIndent();
    os << "};\n\n";

    os << "int sc_main(int, char *[]) {\n";
    addIndent();
    // static (not a stack local): the tb inlines the whole design (every
    // sub-module + AlloFifo buf[] + AlloMem mem[]), which at large mesh sizes
    // (e.g. EVA 8x8) overflows the ~8MB stack. Static storage has no such cap;
    // sc_main runs once so the single construction is unchanged.
    indent(); os << "static tb t(\"t\");\n";
    // RTL cosim (Catapult SCVerify on Xcelium/NCSC) compiles with
    // -DCONNECTIONS_ACCURATE_SIM, under which the Connections ConManager
    // requires the sim clock be registered before sc_start() -- else
    // connections.h asserts "call Connections::set_sim_clk(&clk)". Plain csim
    // (OSCI, no such define) does not need it, so this is compiled out there.
    indent(); os << "#ifdef CONNECTIONS_ACCURATE_SIM\n";
    indent(); os << "Connections::set_sim_clk(&t.clk);\n";
    indent(); os << "#endif\n";
    // Preload every INPUT memory (each shared-read replica gets its own copy)
    // from the array's input file (csim only: direct hierarchical poke of
    // AlloMem.mem[], done before reset is released).
    for (auto &mi : memInsts)
      if (mi.dir != 'o') { // 'i' and 'b' preload from their input file
        indent();
        // Read integers into a WIDE temp: a char-width element (int8_t/uint8_t is
        // signed/unsigned char) would otherwise trigger operator>>'s FORMATTED
        // CHARACTER extraction (reads '6','5' from "65"), not integer parsing.
        // Floats are read as raw bits (see _ffrombits).
        bool isF = isFloatCType(mi.ctype);
        std::string rt = isF ? "unsigned long long" : "long long";
        std::string conv = isF ? "_ffrombits< " + mi.ctype + " >(_v)"
                               : "(" + mi.ctype + ")_v";
        std::string rd = "_f >> _v;";
        char kind = tbIntKind(mi.ctype);
        if (kind == 'a') { // any-width ac_int: no long long (see tbIntKind)
          rt = mi.ctype;
          conv = "_v";
          rd = "_rdwide(_f, _v);";
        } else if (kind == 'u') {
          rt = "unsigned long long";
        }
        // Exposed memories live in the tb; replicated ones are still inside the DUT.
        std::string owner = mi.exposed ? "t." : "t.dut.";
        os << "{ const char *_fn = \"input" << mi.inIdx << ".data\"; std::ifstream _f(_fn); " << rt
           << " _v; for (int f = 0; f < " << mi.total << "; ++f) { " << rd << " " << TB_READ_CHECK
           << owner << mi.chan << "_mem.mem[f] = " << conv << "; } }\n";
      }
    indent(); os << "t.rst = 0; sc_start(1, SC_NS);\n";
    // A stream output stops the sim via sc_stop (self-synchronizing: the sink
    // drains exactly N tokens). Memory-mapped outputs have no such token, so we
    // SINGLE-SHOT: advance the clock until every kernel has finished its one pass
    // (__allo_done == numKernelInsts), then settle any in-flight STORE handshakes,
    // then read the memories. This replaces the old fixed maxTotal*8 guess, which
    // under-ran deep/tiled designs (late tiles caught mid-compute) and, with the
    // former free-running body, over-accumulated `both` outputs.
    indent(); os << "t.rst = 1;\n";
    if (hasStreamOut) {
      // Bounded, so a deadlocked design FAILS instead of spinning forever (an
      // unbounded sc_start() keeps ticking the clock with nothing to do). Same
      // cap as the memory-output path below; -DALLO_TB_MAX_CYCLES=N overrides.
      int64_t capCycles = maxTotal * 2000 + 200000;
      indent(); os << "#ifndef ALLO_TB_MAX_CYCLES\n";
      indent(); os << "#define ALLO_TB_MAX_CYCLES " << capCycles << "LL\n";
      indent(); os << "#endif\n";
      indent(); os << "sc_start((double)ALLO_TB_MAX_CYCLES, SC_NS);\n";
      indent();
      os << "if (sc_core::sc_get_status() != sc_core::SC_STOPPED) {\n";
      indent();
      os << "  std::cerr << \"TB DEADLOCK: stream outputs not drained after \" "
            "<< ALLO_TB_MAX_CYCLES << \" cycles (\" << t._snk_done << \" of "
         << numStreamOut << " sinks done"
         << (hasMemOut ? "; then waiting for the DUT's done" : "")
         << ")\" << std::endl;\n";
      indent(); os << "  return 1;\n";
      indent(); os << "}\n";
    } else {
      // Poll the DUT's hardware `done` port (AND of all kernels' completion) --
      // valid in BOTH csim and RTL cosim, unlike the C-side __allo_done counter
      // (which the synthesized DUT can't touch). The cap only bounds wall-clock if
      // the design never asserts done (deadlock / missing token).
      int64_t capCycles = maxTotal * 2000 + 200000;
      indent();
      os << "for (long long _c = 0; _c < " << capCycles
         << "LL && !t.done_sig.read(); ++_c) sc_start(1, SC_NS); // until DUT done\n";
      indent();
      os << "sc_start(" << settleCycles
         << ", SC_NS); // settle in-flight memory writes\n";
    }
    // Read each OUTPUT array out to output<k>.data (into B by hls.py). Shared-
    // write arrays are SPLIT across replicas that each wrote disjoint elements
    // (zero-initialized elsewhere), so sum the replicas element-wise.
    for (auto &m : memArrays)
      if (m.dir != 'i') { // 'o' and 'b' read out to their output file
        indent();
        os << "{ std::ofstream _f(\"output" << m.outIdx << ".data\");\n";
        indent();
        os << "  for (int f = 0; f < " << m.total << "; ++f) {\n";
        // Floats are written as raw bits. Replicas hold disjoint elements and
        // +0 (all-zero bits) elsewhere, so OR-ing their bits merges them exactly
        // (a float sum would turn -0 into +0 and could not carry NaN bits).
        bool isFloat = isFloatCType(m.ctype);
        bool isWide = tbIntKind(m.ctype) == 'a'; // any-width ac_int: no long long
        indent();
        if (isWide)
          os << "    " << m.ctype << " _s = 0;\n";
        else
          os << (isFloat || tbIntKind(m.ctype) == 'u' ? "    unsigned long long _s = 0;\n"
                                                        : "    long long _s = 0;\n");
        for (auto &mi : memInsts)
          if (mi.dir != 'i' && mi.outIdx == m.outIdx) {
            // Exposed memories live in the tb; replicated ones inside the DUT.
            std::string owner = mi.exposed ? "t." : "t.dut.";
            indent();
            if (isFloat)
              os << "    _s |= _fbits(" << owner << mi.chan << "_mem.mem[f]);\n";
            else if (isWide)
              os << "    _s = " << m.ctype << "(_s + " << owner << mi.chan
                 << "_mem.mem[f]);\n";
            else
              os << "    _s += (" << (tbIntKind(m.ctype) == 'u' ? "unsigned long long" : "long long")
                 << ") " << owner << mi.chan << "_mem.mem[f];\n";
          }
        indent();
        if (isWide)
          os << "    _wrwide(_f, _s); _f << \"\\n\";\n";
        else
          os << "    _f << _s << \"\\n\";\n";
        indent();
        os << "  } }\n";
      }
    // `@ Stateful` persistence (README D-11): save every stateful instance's
    // members for the next call of the built module to resume from (the thread
    // reloads them in __allo_state_resume when ALLO_STATE_RESUME is set). Done
    // here, after the run is quiescent, not at the end of each thread's pass: a
    // stream sink's sc_stop() can land before a producer's thread reaches the
    // end of its body. Guarded: the members exist only outside __SYNTHESIS__,
    // and Catapult parses sc_main too (CRD-135 "class has no member
    // __allo_state_save" aborted `go analyze` of every @ Stateful design).
    bool anySaved = false;
    for (auto &ki : kernelInsts)
      if (statefulKernels.count(ki.second)) {
        if (!anySaved)
          os << "#ifndef __SYNTHESIS__\n";
        anySaved = true;
        indent();
        os << "{ std::ofstream _f(\"allo_state_" << ki.first << ".data\"); t.dut."
           << ki.first << ".__allo_state_save(_f); }\n";
      }
    if (anySaved)
      os << "#endif\n";
    indent(); os << "return 0;\n";
    reduceIndent();
    os << "}\n";
  }
}

//===----------------------------------------------------------------------===//
// Registration
// - entry point that actually runs emitter
//===----------------------------------------------------------------------===//

LogicalResult allo::emitSystemC(ModuleOp module, llvm::raw_ostream &os) {
  AlloEmitterState state(os); // creates shared emitter state around output stream os
  takeCatapultUnsupportedType();                  // clear any stale record
  SystemCModuleEmitter(state).emitModule(module); // constructs emitter and walks whole module, printing SystemC
  if (std::string bad = takeCatapultUnsupportedType(); !bad.empty()) {
    module.emitError("SystemC emitter has no C++ spelling for type '")
        << bad << "'.";
    return failure();
  }
  return failure(state.encounteredError); // reports success/failure
}

void allo::registerEmitSystemCTranslation() { // registers emitter as an MLIR translation named emit-systemc
  static TranslateFromMLIRRegistration toSystemC(
      "emit-systemc", "Emit SystemC", emitSystemC,
      [&](DialectRegistry &registry) {
        // clang-format off
        registry.insert<
          mlir::allo::AlloDialect,
          mlir::func::FuncDialect,
          mlir::arith::ArithDialect,
          mlir::scf::SCFDialect,
          mlir::affine::AffineDialect,
          mlir::math::MathDialect,
          mlir::memref::MemRefDialect,
          mlir::linalg::LinalgDialect
        >();
        // clang-format on
      });
}
