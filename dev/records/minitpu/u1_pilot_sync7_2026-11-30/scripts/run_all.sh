#!/bin/bash
# the order sync 7 ran in: both sides' gates and pytest concurrently; then the Verilator runs one at a time
# (ipint base, ipint branch, M-R1) and the branch-only checks; reproduce.sh last, because it runs ninja in the
# branch worktree itself and must not relink modules under a running pytest (sync6 s.5)
H=$(cd "$(dirname "$0")" && pwd); O=/scratch/sk3463/allo/u1_pilot_sync7_2026-11-30
B=/work/shared/users/phd/sk3463/scratch/wt-reg7-base W=/work/shared/users/phd/sk3463/scratch/wt-reg7-br
echo "start $(date -Is)" > $O/run_all.txt
$H/pytest.sh $B base & p1=$!
$H/pytest.sh $W branch & p2=$!
$H/gates.sh $B base > $O/gates_base.out 2>&1 & g1=$!
$H/gates.sh $W branch > $O/gates_branch.out 2>&1 & g2=$!
wait $g1 $g2; echo "gates done $(date -Is)" >> $O/run_all.txt
$H/ipint.sh $B base; $H/ipint.sh $W branch
$H/branch_checks.sh
$H/branch_extra.sh rtl
echo "verilator+checks done $(date -Is)" >> $O/run_all.txt
wait $p1 $p2; echo "pytest done $(date -Is)" >> $O/run_all.txt
$H/branch_extra.sh late
echo "ALL DONE $(date -Is)" >> $O/run_all.txt
