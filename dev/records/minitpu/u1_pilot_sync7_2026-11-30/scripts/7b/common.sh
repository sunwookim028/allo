# sourced by every sync-7b script (branch side only; the baseline edb73a78 is unchanged, sync 7's results stand).
# Differs from sync 7's common.sh on purpose: NO MINITPU_HOME, VERILATOR or MINITPU_HARNESS_CACHE set by hand --
# the host keys (allo/hostenv.py: env, then ~/.config/allo/host.env, then derived defaults) must carry them, and
# the harness cache must land in $ALLO_SCRATCH/minitpu_harness_cache (keyed on rtl.toolchain_id()).
O=/scratch/sk3463/allo/u1_pilot_sync7b_2026-11-30
WT=/work/shared/users/phd/sk3463/scratch/wt-reg7b-br
unset MINITPU_HOME VERILATOR MINITPU_HARNESS_CACHE ALLO_SCRATCH
export OMP_NUM_THREADS=8
run() { n=$1; shift; s=$(date +%s); ( "$@" ) > $L/$n.log 2>&1; echo "$n EXIT $? $(( $(date +%s)-s ))s" | tee -a $L/summary.txt; }
