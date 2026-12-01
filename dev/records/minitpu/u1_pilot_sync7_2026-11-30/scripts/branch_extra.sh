#!/bin/bash
# branch only (cosim run by hand after run_all.sh, as sync6's late step did): rtl) M-R1 reproduce --all (Verilator); late) TinyTPU reproduce.sh --no-cosim (after the branch pytest)
WT=/work/shared/users/phd/sk3463/scratch/wt-reg7-br; source "$(dirname "$0")/common.sh"; L=$O/gates_branch
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate allo >/dev/null 2>&1
export TMPDIR=$O/tmp/x; mkdir -p $TMPDIR
PY=$CONDA_PREFIX/bin/python
cd -P $WT
case "$1" in
rtl) ( source /opt/rh/gcc-toolset-13/enable; source $HOME/tools/verilator/env.sh
       export MR0_WORK=$O/mr0 MR1_WORK=$O/mr1/work; run rtl_reproduce_all examples/minitpu/rtl/reproduce.sh --all ) ;;
late) run tinytpu_reproduce_nocosim env PYTHONPATH=$WT examples/tinytpu/reproduce.sh --no-cosim ;;
cosim) cd -P $WT/examples/tinytpu; run mlp_cosim env PYTHONPATH=$WT make mlp-cosim MODEL=mlp_small PYTHON=$PY ;;
esac
