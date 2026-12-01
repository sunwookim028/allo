#!/bin/bash
# usage: rerun_checks.sh <worktree> <tag>: gates.sh's m_check_* block again, with common.sh's fresh harness cache
# (the first pass ran against the clone's stale cache; its logs are kept as m_check_*.stale.log)
WT=$1 TAG=$2; source "$(dirname "$0")/common.sh"
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate allo >/dev/null 2>&1
export TMPDIR=$O/tmp/g_$TAG; mkdir -p $TMPDIR
PY=$CONDA_PREFIX/bin/python; L=$O/gates_$TAG
cd -P $WT; WT=$(pwd -P)
for f in $L/m_check_*.log; do case $f in *.stale.log) ;; *) mv $f ${f%.log}.stale.log;; esac; done
echo "rerun_checks start $(date -Is) cache $MINITPU_HARNESS_CACHE" >> $L/summary.txt
( source $WT/examples/minitpu/harness/env-zhang21.sh >/dev/null 2>&1; export PYTHONPATH=$WT TMPDIR VERILATOR PATH=$PATH:$HOME/tools/verilator/env/bin
  for u in bf16_add vpu_regfile sfu mxu_pe; do
    run m_check_$u $PY -m examples.minitpu.harness.check $u --backend systemc --project $O/prjm2_${TAG}_$u
  done
  for i in core o1 o4 bw; do
    run m_check_dma_$i $PY -m examples.minitpu.harness.check dma --inst $i --backend simulator --project $O/prjm2_${TAG}_dma_$i
  done
  if [ -f $WT/examples/minitpu/units/seq_issue.py ]; then
    run m_check_seq_issue $PY -m examples.minitpu.harness.check seq_issue --backend simulator --project $O/prjm2_${TAG}_seq_issue
  fi )
echo "rerun_checks DONE $(date -Is)" >> $L/summary.txt
