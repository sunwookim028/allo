#!/bin/bash
# sync 7's ipint.sh, but the Verilator comes from the host keys (source scripts/host-env.sh inside the
# gcc-toolset-13 shell), not ~/tools/verilator/env.sh. scl re-joins its arguments into one shell string, so a
# quoted `bash -c "..."` loses its quoting: the inner commands are in ipint_inner.sh. (The first sync 7b run
# used that broken form; host-env.sh was not sourced and pytest ran with no VERILATOR set -- kept as *_noenv.)
H=$(cd "$(dirname "$0")" && pwd); source $H/common.sh; L=$O/gates; mkdir -p $L
source /work/shared/users/phd/sk3463/envs/miniconda3/etc/profile.d/conda.sh; conda activate allo >/dev/null 2>&1
export TMPDIR=$O/tmp/i; mkdir -p $TMPDIR
s=$(date +%s)
scl enable gcc-toolset-13 -- bash $H/ipint_inner.sh > $L/ip_integration.log 2>&1
echo "ip_integration EXIT $? $(( $(date +%s)-s ))s" | tee -a $L/summary.txt
