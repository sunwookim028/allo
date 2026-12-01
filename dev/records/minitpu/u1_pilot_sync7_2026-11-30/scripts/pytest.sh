#!/bin/bash
# usage: pytest.sh <worktree> <tag>. sync6's selection (its run-2 form) on both sides; tests/ip_integration's two
# Verilator files run in their own invocation (ipint.sh)
WT=$1 TAG=$2; source "$(dirname "$0")/common.sh"
source $WT/examples/minitpu/harness/env-zhang21.sh >/dev/null 2>&1
export TMPDIR=$O/tmp/p_$TAG VERILATOR PATH=$PATH:$HOME/tools/verilator/env/bin; mkdir -p $TMPDIR
cd -P $WT; export PYTHONPATH=$(pwd -P)
start=$(date +%s)
$ALLO_PYTHON -m pytest -p no:cacheprovider -q tests/dataflow --ignore=tests/dataflow/aie tests/act tests/test_*.py tests/utils/test_backend_utils.py tests/ip_integration \
  --ignore=tests/ip_integration/test_rtl.py --ignore=tests/ip_integration/test_rtl_adapter.py --junitxml=$O/pytest_$TAG.xml > $O/pytest_$TAG.log 2>&1
echo "PYTEST_EXIT $? WALL $(( $(date +%s)-start ))s" >> $O/pytest_$TAG.log
