#!/bin/bash
# sync 7's branch_extra.sh: rtl) M-R1 reproduce --all, Verilator via host-env.sh; late) TinyTPU reproduce.sh --no-cosim; show) host-setup.sh --show
source "$(dirname "$0")/common.sh"; L=$O/gates; mkdir -p $L
source /work/shared/users/phd/sk3463/envs/miniconda3/etc/profile.d/conda.sh; conda activate allo >/dev/null 2>&1
export TMPDIR=$O/tmp/x; mkdir -p $TMPDIR
cd -P $WT
case "$1" in
rtl) ( source /opt/rh/gcc-toolset-13/enable; source scripts/host-env.sh
       export MR0_WORK=$O/mr0 MR1_WORK=$O/mr1/work; run rtl_reproduce_all examples/minitpu/rtl/reproduce.sh --all ) ;;
late) run tinytpu_reproduce_nocosim env PYTHONPATH=$WT examples/tinytpu/reproduce.sh --no-cosim ;;
show) run host_setup_show scripts/host-setup.sh --show ;;
esac
