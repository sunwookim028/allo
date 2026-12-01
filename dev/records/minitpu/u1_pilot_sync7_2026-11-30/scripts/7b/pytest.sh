#!/bin/bash
# sync 7's pytest.sh selection, branch side, under env-zhang21.sh (-> env.sh -> host-env.sh); no hand-set paths
source "$(dirname "$0")/common.sh"
source $WT/examples/minitpu/harness/env-zhang21.sh >/dev/null 2>&1
export TMPDIR=$O/tmp/p; mkdir -p $TMPDIR
cd -P $WT; export PYTHONPATH=$(pwd -P)
start=$(date +%s)
$ALLO_PYTHON -m pytest -p no:cacheprovider -q tests/dataflow --ignore=tests/dataflow/aie tests/act tests/test_*.py tests/utils/test_backend_utils.py tests/ip_integration \
  --ignore=tests/ip_integration/test_rtl.py --ignore=tests/ip_integration/test_rtl_adapter.py --junitxml=$O/pytest.xml > $O/pytest.log 2>&1
echo "PYTEST_EXIT $? WALL $(( $(date +%s)-start ))s" >> $O/pytest.log
