#!/bin/bash
# branch only (the units are not on main): sync6's U4 / core_fixes_4 check verdicts on simulator + systemc
WT=/work/shared/users/phd/sk3463/scratch/wt-reg7-br; source "$(dirname "$0")/common.sh"; L=$O/gates_branch
export MINITPU_HARNESS_CACHE=$O/harness_cache_checks   # its own: runs beside rerun_checks.sh branch
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate allo >/dev/null 2>&1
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
