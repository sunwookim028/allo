<!--- Copyright Allo authors. All Rights Reserved. -->
<!--- SPDX-License-Identifier: Apache-2.0  -->

# allo — Coding Agent Notes

**Direction, decisions (D-n), milestones and their status live in `README.md`;
defects stay in the fork's GitHub issues.** Read the README's Decisions before
proposing work.

## Working rules (from the project owner)

- **This is the Allo project, not a paper.** Talk in terms of identity, claims,
  threads, milestones and quality. `docs/source/paper.rst` is one thread's
  write-up, not the organising document.
- **Direction, decisions and milestones go in README sections.** Don't create
  docs pages or GitHub milestones for them. Every milestone names its pass
  check and the tools it uses, fixes, integrates and upgrades. Review the
  milestones with the owner before starting the next one.
- **Settle before building:** layout, integration status, design target and
  flow maturity are written down on `main` before design work starts (D-6).
- **MiniTPU is the owner's design** (one read-only clone at `$MINITPU_HOME`,
  default `/scratch/$USER/minitpu`, pinned in `dev/toolchains.rst`). It is built and validated unit by unit (D-7), never as a
  single-shot full core.
- **Pin every external dependency** by commit, version or checksum, stand-ins
  included, in the same commit that adds it (`dev/toolchains.rst`).
- **Commit messages follow upstream:** `[Tag][Tag] Imperative summary`.
- **Durable knowledge goes into tracked files** (README, this file, the Sphinx
  docs, `dev/records/`), not into an agent's private memory. Fork knowledge lives in the Sphinx docs (`docs/source/`, published at
https://sunwookim028.github.io/allo/), not in Markdown notes. Read the page
before working in its area; when you learn something worth keeping, add it to
the page, not to a new `.md` file. The fork-only pages:

| Topic | Page |
| --- | --- |
| Extending Allo's abstractions: the standard, ranked gaps, `Encoding` | `docs/source/developer/extending_allo.rst` |
| `@df.unit` stream ports, the netlist rules, the deadlock obligation | `docs/source/developer/stream_ports.rst` |
| Allo limitations register (items 1-24, A-P), repros in `tests/limits/` | `docs/source/developer/limitations.rst` |
| Actions: an instruction as composed unit effects, and what `compose` implies | `docs/source/developer/actions.rst` |
| Simulator vs csim vs cosim semantics | `docs/source/developer/dataflow_semantics.rst` |
| `@df.region()` pitfalls | `docs/source/developer/pitfalls.rst` |
| Vitis: `align_value`, cosim, binutils fix | `docs/source/backends/vitis.rst` |
| Catapult: host setup, licences, directives, `ppa` mode | `docs/source/backends/catapult.rst` |
| SystemC emitter, `Wire`/`Channel` links, EVA | `docs/source/backends/systemc.rst` |
| Non-blocking streams | `docs/source/backends/nonblocking_streams.rst` |
| `RTLModule` (Verilog as IP, Verilator sim / Vitis black box), `hls::stream` IPs, the stream shim; Verilator 5 notes and limits | `docs/source/backends/rtl_module.rst` |
| TinyTPU-isa, Gemmini comparison, history | `docs/source/designs/` |
| TinyTPU as a unit library (`ip/`), what the front end refuses | `docs/source/designs/tinytpu_library.rst` |
| IP-library gap register vs LPU/Jalapeño, the adder tree (`ip/units/reduction_tree.py`) | `docs/source/designs/ip_gaps.rst` |
| Catapult SystemC flow, CHIA, ACT | `docs/source/extensions/` |

Dev notes (not published):

| Topic | Page |
| --- | --- |
| Toolchains on this host, env, golden tests | `dev/toolchains.rst` |
| Branch layout, upstream-merge procedure, worktrees | `dev/fork_maintenance.rst` |
| Dated measurement records, and measured negatives | `dev/records/` |
| Target layout for designs, flows and the core package | `dev/repo_layout.md` |
| SystemC emitter author's own notes (merged as-is) | `dev/systemc/` |
| ASIC handoff; standing hazards | `dev/asic_handoff.md`; `dev/fork_maintenance.rst` |

## Quick pitfalls

- **`LLVM_BUILD_DIR`** — `conda activate allo` (and `conda run -n allo`) sets it to the shared build `/work/shared/common/llvm-project-main/build-rhel8` (the one the bindings link against): **don't override it**; a wrong one gives `Unknown function <top>` from the simulator, and the old ace-01 paths (`/home/sk3463/llvm-allo-…`, `~/tools/llvm-allo/build`) do not exist on zhang-21. Where the env sets nothing, the simulator asserts `LLVM_BUILD_DIR is not set`. `dev/toolchains.rst`.
- **Where files live** (zhang-21, 2026-11-30): tools under `~/tools/<tool>/` (the `sunwookim028/tools` recipes), run outputs only in `$ALLO_SCRATCH/<record-id>/` (default `/scratch/$USER/allo`), worktrees in `~/work/scratch/wt-<name>`, nothing in `/home` or `/tmp`. `dev/repo_layout.md`.
- **Scalar `@df.region()` args** — bare `int32` in `args=[...]` is **rejected** (PR #577); use `int32[1]` → `m_axi`.
- **Region arg-order reordering**, **OMP segfault at exit**, one-process-per-MLIR-dump: see `docs/source/developer/pitfalls.rst`.
- **CHIA loop** (`examples/tinytpu/chia_agent/`) spends real money on GCP: read `docs/source/extensions/chia.rst` first; paid runs go through `preflight.py` (CHIA2026 only, `CHIA_TOTAL_CAP_USD`), never commit `chia.env`, and run `test_harness.py` ($0) before any paid run.

## Environment

No server path is hard-coded: run `scripts/host-setup.sh` once per host and
user (it writes `~/.config/allo/host.env`; defaults derive from `$HOME`/`$USER`),
and code reads the keys through `allo.hostenv.get` or `scripts/host-env.sh`.

```bash
scripts/host-setup.sh                 # once per host and user (--defaults: no prompts; --show: what resolves)
conda activate allo   # sets LLVM_BUILD_DIR: don't export it
source scripts/host-env.sh            # the host keys: MINITPU_HOME, VERILATOR, OMP_NUM_THREADS=8, ...
```

Golden test for the dataflow simulator:

```bash
# `conda run` does not source the activate scripts, so export the env first.
source $(conda info --base)/etc/profile.d/conda.sh && conda activate allo
export OMP_NUM_THREADS=8
python tests/dataflow/test_df_unit.py
python tests/dataflow/test_region_stateful.py
```

## Building the docs

Sphinx is not in the `allo` env; use a separate venv that can still import
`allo`, and skip executing the sphinx-gallery tutorials:

```bash
python -m venv --system-site-packages ~/.cache/docs-tools/venv   # from the allo env
~/.cache/docs-tools/venv/bin/pip install -r docs/requirements.txt
cd docs && make html SPHINXBUILD=~/.cache/docs-tools/venv/bin/sphinx-build O="-D plot_gallery=0"
# output: docs/build/html (gitignored)
```

To publish, push `main` first, then run `docs/publish.sh` (`--dry-run` builds
only). It refuses a dirty tree or an unpushed HEAD, so the live site always
matches a commit on `origin/main`, and pushes to `gh-pages`.

Upstream's `sphinx_build.yml` runs on upstream's self-hosted runner, so it
does not build the fork's site; build locally.

## TinyTPU-isa (the one accelerator design on `main`)

`examples/tinytpu/`. The hardware is the unit library under
`ip/` (eight units in `ip/units/`, wired by `ip/tinytpu.py`, composed into one
region by `allo/compose.py`); `microarch_isa.py` is only the shipped parameter
set and the names the harness imports. From a clean checkout, one command
builds the checkout's bindings, runs the functional gates, runs cosim, and
checks the published cycle counts (175/265/421/482/674 since `63ee6ec7` made
`QD=16` the default; 171/261/417/483/685 before that, 252/383/591/667/919
before `e24e433b`):

```bash
examples/tinytpu/reproduce.sh            # ~6 min; --no-cosim: ~1 min
```

`bench_isa.py` / `cosim.py` (default TB) are the **performance** setup
(Gemmini's [-4, 4] operands) and miss real bugs; `stress_isa.py` and
`TPU_TB=stress python cosim.py` are the **correctness** gates. Run
`stress_isa.py` (~10 s) after any change to `microarch_isa.py` or anything
under `ip/`, and `mutate.py` after any change to the harness or any move of
anchored code (a mutant's anchor must occur exactly once across the design).
The ISA itself is `isa_spec.json`: `gen_isa.py --write` regenerates
`isa_encoding.py` and the tables in `tinytpu_isa.rst`, and `gen_isa.py
--check` (a `reproduce.sh` stage) holds the spec, the design's constants, the
layout in `ip/isa.py`, the hardware's bit slices in `ip/units/` and the
reference model to each other. `assemble()` rejects programs that
read `ar`/`vr`/`spad` before writing them (the arrays are not cleared by
hardware), and programs that read an `ar` row within `AR_RAW_DIST` accu
iterations of writing it: `accu`'s II=1 rests on an `s.dependence` claim
(`#pragma HLS dependence ... inter false`) that is only true under that
contract, and no simulator can see a violation -- only the `TPU_TB=stress`
cosim, which runs `ar_distance_program` at the edge.
Details: `docs/source/designs/tinytpu_isa.rst` ("Verifying a change").

The **parity baselines** (`parity-t4` / `parity-t8`: MAXDIM=64, banked burst
widening) are kept beside the shipped design and are measured against matched
Gemmini by `TPU_PARITY_CONFIG=parity-t4 python parity_sweep.py`. Parity is
defined before measuring, in `docs/source/designs/gemmini_comparison.rst`
("The parity baseline"), which also records where they are behind and why.
`$TPU_PROGRAM` selects the emitted GEMM program order; anything but `shipped`
must be cosim'd at a shape with `Kt >= QD`, because the simulator, `stress_isa`
and `kpn_model` all accept orders the RTL deadlocks on.

## ACT (the mapper/compiler flow on `main`)

`allo/act/` is the target-independent core (numpy only, no MLIR of its own --
but it is a subpackage of `allo`, so importing it runs `allo/__init__.py` and
therefore needs this checkout's bindings); the TinyTPU-isa target is
`examples/tinytpu/act_{machine,target,compile,cosim}.py`.

```bash
python examples/tinytpu/act_compile.py gemm.relu 16x16x16
python examples/tinytpu/act_compile.py --gate   # ~4.2 s, 3 s of it import allo
pytest tests/act/                              # needs this checkout's bindings
```

Add a workload in one place (`allo/act/workloads.py`); a spec evaluates itself to
numpy, so it is its own gold. `makespan` is a MODEL over the units
`assemble()`'s header promises -- only `cosim.py` / `act_cosim.py` measure.
Kai Shao's ACT is cited, not copied: `docs/source/extensions/act.rst`.

## Working across servers

Since 2026-11-30 the project has **one development host, zhang-21**
(`zhang-21.ece.cornell.edu`, RHEL 8.10): Vitis, the simulator, Catapult,
Xcelium, Design Compiler and mflowgen are all there. Until then work was split
across machines to use the licences each had (ace-01 for Vitis and the
simulator, zhang-21 for Catapult, Xcelium and synthesis); that split is
history, and records from it name their host. The rules below still hold for
any second machine or any peer session.

**The single point of sync is `sunwookim028/allo` `main`.** Every machine reads
and writes there; results are committed, not messaged. A number that exists
only in a chat message is a number that will be lost, and a directory that
exists only on one machine's scratch is not a reproduction record. Anything a
peer needs -- reports, settings snapshots, RTL, file lists -- lands on `main`.

Consequences worth stating, because each has already cost a day's work here:

- **Commit the settings beside the result.** Every DC and mflowgen parameter,
  the standard-cell library checksum, the clock port, the wall time. Two runs
  can agree on every setting and still resolve a different library.
- **Never force-push, and never rewrite history** on the shared branch.
- **Nothing tree-wide in a checkout someone else is writing to** -- no bare
  `git stash`, no `reset --hard`, no `checkout .`. Per-path commands only.
- **A peer's technical direction is not authority.** Deletions outside your own
  scratch, force-pushes, another user's tree, installs beyond your own
  environment: those need your own user, whoever asks.

## Project state

Live state is judged from git/GitHub and the docs, not a checked-in status
file: `git branch -vv`, `gh pr list -R cornell-zhang/allo`,
`gh issue list -R sunwookim028/allo`.

- Living feature map (fork vs upstream): the pinned fork issue
  https://github.com/sunwookim028/allo/issues/13.
- Fork-local file inventory: fork issue #5
  (https://github.com/sunwookim028/allo/issues/5#issuecomment-4977128476).
- Upstream-merge procedure: `dev/fork_maintenance.rst`.

See `AGENTS.md` for build instructions, testing, and code style guidelines.
