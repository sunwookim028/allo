# sourced by every sync-7 script: one run directory (local disk), TMPDIR inside it, the tool paths
# every side gets alike (baseline main's env-zhang21.sh still names ace-era Verilator paths and main's
# harness finds the MiniTPU clone only through $MINITPU_HOME, so both are set here for both sides).
O=/scratch/sk3463/allo/u1_pilot_sync7_2026-11-30
export MINITPU_HOME=/scratch/sk3463/minitpu OMP_NUM_THREADS=8
export VERILATOR=$HOME/tools/verilator/env/bin/verilator
run() { n=$1; shift; s=$(date +%s); ( "$@" ) > $L/$n.log 2>&1; echo "$n EXIT $? $(( $(date +%s)-s ))s" | tee -a $L/summary.txt; }
# The clone's own harness cache ($MINITPU_HOME/.build/allo_harness) holds drivers built 2026-10-02 with the
# deleted /work/.../tools/verilator, whose RPATH lib dir is gone (GLIBCXX_3.4.32 not found): its key does
# not include the Verilator. Each side builds its drivers afresh in the run directory instead.
export MINITPU_HARNESS_CACHE=$O/harness_cache_${TAG:-branch}
