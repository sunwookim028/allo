#!/bin/bash
# branch only: the new opt-in Catapult-RTL case of test_compose_registers_write_first.py (skipped in pytest.sh's run)
WT=/work/shared/users/phd/sk3463/scratch/wt-reg7-br; source "$(dirname "$0")/common.sh"; L=$O/gates_branch
source $WT/examples/minitpu/harness/env-zhang21.sh >/dev/null 2>&1
export TMPDIR=$O/tmp/k VERILATOR PATH=$PATH:$HOME/tools/verilator/env/bin ALLO_TEST_CATAPULT=1; mkdir -p $TMPDIR
cd -P $WT; export PYTHONPATH=$(pwd -P)
run catapult_write_first $ALLO_PYTHON -m pytest -p no:cacheprovider -q -rs tests/dataflow/test_compose_registers_write_first.py
