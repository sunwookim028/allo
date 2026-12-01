#!/bin/bash
# sync 7b order: gates and pytest concurrently; then (Verilator, one at a time) ip_integration, the branch-only
# checks and M-R1; reproduce.sh last, after pytest, since it runs ninja in the worktree (sync 6 s.5)
H=$(cd "$(dirname "$0")" && pwd); O=/scratch/sk3463/allo/u1_pilot_sync7b_2026-11-30
echo "start $(date -Is)" > $O/run_all.txt
$H/branch_extra.sh show
$H/pytest.sh & p=$!
$H/gates.sh > $O/gates.out 2>&1
echo "gates done $(date -Is)" >> $O/run_all.txt
# ipint.sh ran here first in a form whose scl call dropped the bash -c quoting (kept as *_noenv); the fixed ipint.sh ran again after ALL DONE
$H/ipint.sh; $H/branch_checks.sh; $H/branch_extra.sh rtl
echo "verilator+checks done $(date -Is)" >> $O/run_all.txt
wait $p; echo "pytest done $(date -Is)" >> $O/run_all.txt
$H/branch_extra.sh late
echo "ALL DONE $(date -Is)" >> $O/run_all.txt
