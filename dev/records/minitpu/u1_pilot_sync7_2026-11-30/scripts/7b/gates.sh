#!/bin/bash
# sync 7's gates.sh, branch side. systemc_csim/eva/systemc checks under env-zhang21.sh (now a shim for env.sh,
# which takes MGC_HOME/XCELIUM_ROOT/VERILATOR/... from scripts/host-env.sh). The simulator-backend checks
# (dma, seq_issue: Verilator RTL vs the simulator) run in the plain allo env with nothing sourced, so only
# allo.hostenv's Python lookup (host.env, derived defaults) can find the clone and Verilator.
source "$(dirname "$0")/common.sh"; TAG=branch
source /work/shared/users/phd/sk3463/envs/miniconda3/etc/profile.d/conda.sh; conda activate allo >/dev/null 2>&1
export TMPDIR=$O/tmp/g; mkdir -p $TMPDIR
PY=$CONDA_PREFIX/bin/python; L=$O/gates; mkdir -p $L
cd -P $WT; WT=$(pwd -P); export PYTHONPATH=$WT
echo "HEAD $(git -C $WT rev-parse HEAD) start $(date -Is)" >> $L/summary.txt
echo "env at start: $(env | grep -E '^(MINITPU_HOME|VERILATOR|MINITPU_HARNESS_CACHE|ALLO_SCRATCH)=' | tr '\n' ' ')<end>" >> $L/summary.txt
run allo_where $PY -c "import allo,os;print(os.path.realpath(allo.__file__))"
run hostenv_resolve $PY -c "
from allo import hostenv; import os
import examples.minitpu.harness.rtl as r
for k in ('MINITPU_HOME','VERILATOR','ALLO_SCRATCH','LLVM_BUILD_DIR','GCC_TOOLSET'): print(k, hostenv.get(k), 'env' if os.environ.get(k) else 'not-in-env')
print('harness_cache', r.harness_cache()); print('toolchain_id', r.toolchain_id())"
run hashes $PY -c "
import hashlib
from allo.dataflow import customize
from examples.tinytpu.microarch_isa import tinytpu_isa, schedule
for T in ('vhls','catapult','systemc'):
    s=customize(tinytpu_isa); schedule(s); t=str(s.build(target=T))
    open('$L/emit_'+T+'.txt','w').write(t)
    print('HASH',T,hashlib.sha256(t.encode()).hexdigest(),len(t))
"
cd -P $WT/examples/tinytpu
run gen_isa $PY gen_isa.py --check
run lift_units $PY lift_units.py --check
run bench_isa $PY bench_isa.py
run stress_isa $PY stress_isa.py
run stress_isa_md16 env TPU_MAXDIM=16 $PY stress_isa.py
run act_gate $PY act_compile.py --gate
run mutate_none $PY mutate.py none
( source $WT/examples/minitpu/harness/env-zhang21.sh >/dev/null 2>&1; export PYTHONPATH=$WT TMPDIR; run systemc_csim $PY systemc_csim.py 3 )
cd -P $WT
run df_unit $PY tests/dataflow/test_df_unit.py
run region_stateful $PY -m pytest -p no:cacheprovider -q tests/dataflow/test_region_stateful.py
cd -P $WT/examples/eva
( source $WT/examples/minitpu/harness/env-zhang21.sh >/dev/null 2>&1; export PYTHONPATH=$WT TMPDIR; run eva $PY cosim_eva_systemc.py )
cd -P $WT && git checkout -- examples/eva/generated 2>/dev/null; git clean -fdq -- examples/eva/generated 2>/dev/null
run minitpu_quick $PY examples/minitpu/run.py --quick
run u3e $PY -m examples.minitpu.template.run_u3e
[ -f $WT/examples/minitpu/template/calendar.py ] || run u3e_path $PY examples/minitpu/template/run_u3e.py
( source $WT/examples/minitpu/harness/env-zhang21.sh >/dev/null 2>&1; export PYTHONPATH=$WT TMPDIR
  echo "systemc checks: MINITPU_HOME=$MINITPU_HOME VERILATOR=$VERILATOR (from host-env.sh)" >> $L/summary.txt
  for u in bf16_add vpu_regfile sfu mxu_pe; do
    run m_check_$u $PY -m examples.minitpu.harness.check $u --backend systemc --project $O/prjm_$u
  done )
for i in core o1 o4 bw; do
  run m_check_dma_$i $PY -m examples.minitpu.harness.check dma --inst $i --backend simulator --project $O/prjm_dma_$i
done
run m_check_seq_issue $PY -m examples.minitpu.harness.check seq_issue --backend simulator --project $O/prjm_seq_issue
echo "DONE $(date -Is)" >> $L/summary.txt
