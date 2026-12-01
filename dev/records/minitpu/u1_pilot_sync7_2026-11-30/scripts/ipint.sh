#!/bin/bash
# usage: ipint.sh <worktree> <tag>. tests/ip_integration as its own invocation: plain allo env, gcc-toolset-13,
# Verilator from ~/tools/verilator (env.sh: VERILATOR set, its bin/ appended to PATH for verilated.mk's compiler)
WT=$1 TAG=$2; source "$(dirname "$0")/common.sh"; L=$O/gates_$TAG; mkdir -p $L
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate allo >/dev/null 2>&1
export TMPDIR=$O/tmp/i_$TAG; mkdir -p $TMPDIR
PY=$CONDA_PREFIX/bin/python
source /opt/rh/gcc-toolset-13/enable
source $HOME/tools/verilator/env.sh
cd -P $WT; export PYTHONPATH=$(pwd -P)
s=$(date +%s); $PY -m pytest -p no:cacheprovider -q tests/ip_integration tests/utils/test_backend_utils.py -k "not csynth and not lib_gemm" --junitxml=$O/ipint_$TAG.xml > $L/ip_integration.log 2>&1
echo "ip_integration EXIT $? $(( $(date +%s)-s ))s" | tee -a $L/summary.txt
