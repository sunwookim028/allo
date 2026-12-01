#!/bin/bash
# sync 7's branch_checks.sh: the 30 branch-only verdicts, simulator + systemc, under env-zhang21.sh (-> env.sh ->
# host-env.sh); no hand-set MINITPU_HOME/VERILATOR, the shared $ALLO_SCRATCH/minitpu_harness_cache
source "$(dirname "$0")/common.sh"; L=$O/gates
source /work/shared/users/phd/sk3463/envs/miniconda3/etc/profile.d/conda.sh; conda activate allo >/dev/null 2>&1
PY=$CONDA_PREFIX/bin/python
source $WT/examples/minitpu/harness/env-zhang21.sh >/dev/null 2>&1
export TMPDIR=$O/tmp/c; mkdir -p $TMPDIR
cd -P $WT; export PYTHONPATH=$(pwd -P)
B="--backend simulator --backend systemc"
run c_sequencer $PY -m examples.minitpu.harness.check sequencer $B --project $O/prjc_sequencer
run c_seq_issue $PY -m examples.minitpu.harness.check seq_issue $B --project $O/prjc_seq_issue
run c_fetch_iram $PY -m examples.minitpu.harness.check fetch --inst iram $B --project $O/prjc_fetch
for i in core o1 o4 bw; do
  run c_dma_$i $PY -m examples.minitpu.harness.check dma --inst $i --variant bits --variant bits_reset $B --project $O/prjc_dma_$i
done
for i in core o1 o4; do
  run c_dmavmem_$i $PY -m examples.minitpu.harness.check dma_vmem --inst $i --variant d12_reset_r256 $B --project $O/prjc_dmavmem_$i
done
echo "CHECKS DONE $(date -Is)" >> $L/summary.txt
