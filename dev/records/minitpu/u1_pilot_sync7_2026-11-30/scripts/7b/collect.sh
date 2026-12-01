#!/bin/bash
# builds results.txt for sync 7b, compared against sync 7's branch side (its run directory is kept)
O=/scratch/sk3463/allo/u1_pilot_sync7b_2026-11-30; S=/scratch/sk3463/allo/u1_pilot_sync7_2026-11-30
H=$(cd "$(dirname "$0")" && pwd); J=$H/../jdiff.py
PY=/work/shared/users/phd/sk3463/envs/miniconda3/envs/allo/bin/python
strip() { sed -E 's/\x1b\[[0-9;]*m//g; s/ \(build [^)]*\)$//; s/, [0-9.]+s$//; s/ \([0-9.]+s\)$//; s/ +$//' ; }
{
echo "# u1-pilot sync 7b raw results (2026-11-30, zhang-21). Branch $(git -C /work/shared/users/phd/sk3463/scratch/wt-reg7b-br rev-parse --short=8 HEAD); compared with sync 7's branch side (9c2c98e5)."
echo; echo "## build"; cat $O/build.out | grep BUILD
echo; echo "## host-setup.sh --show"; cat $O/gates/host_setup_show.log
echo; echo "## host keys as the harness resolves them (nothing set by hand)"; cat $O/gates/hostenv_resolve.log
echo; echo "## emission hashes (sync 7b, then sync 7 branch)"; grep -h HASH $O/gates/hashes.log; grep -h HASH $S/gates_branch/hashes.log
echo; echo "## gate summary"; cat $O/gates/summary.txt
echo; echo "## gate result lines"
for n in gen_isa lift_units bench_isa stress_isa stress_isa_md16 act_gate mutate_none systemc_csim df_unit region_stateful eva minitpu_quick u3e u3e_path tinytpu_reproduce_nocosim; do
  f=$O/gates/$n.log; [ -f $f ] || continue
  echo "$n: $(grep -E 'OK|EXACT|Passed|passed|failed|PASS|FAIL|REPRODUCED|mismatches|Error' $f | sed -E 's/\x1b\[[0-9;]*m//g' | tr '\n' '|' | cut -c1-600)"
done
echo; echo "## check verdict lines (m_check_*), sorted, timings stripped, vs sync 7 branch"
grep -hE '^(UNIT-|RTL )' $O/gates/m_check_*.log | strip | sort > $O/verdicts.txt
if cmp -s $O/verdicts.txt $S/verdicts_branch.txt; then echo "equal to sync 7 branch ($(wc -l < $O/verdicts.txt) lines)"; else echo "DIFFER:"; diff $S/verdicts_branch.txt $O/verdicts.txt; fi
cat $O/verdicts.txt
echo; echo "## branch-only check verdict lines vs sync 7"
grep -hE '^UNIT-' $O/gates/c_*.log | strip | sort > $O/verdicts_c.txt
if cmp -s $O/verdicts_c.txt $S/verdicts_c.txt; then echo "equal to sync 7 ($(wc -l < $O/verdicts_c.txt) lines)"; else echo "DIFFER from sync 7:"; diff $S/verdicts_c.txt $O/verdicts_c.txt; fi
cat $O/verdicts_c.txt
echo; echo "## harness cache"; echo "$(ls /scratch/sk3463/allo/minitpu_harness_cache | wc -l) entries in /scratch/sk3463/allo/minitpu_harness_cache"
echo; echo "## M-R1 rtl/reproduce.sh --all"; tail -5 $O/gates/rtl_reproduce_all.log
echo; echo "## ip_integration (own invocation, scl gcc-toolset-13, host-env.sh)"
head -1 $O/gates/ip_integration.log; tail -1 $O/gates/ip_integration.log
$PY $J $S/ipint_branch.xml $O/ipint.xml
echo "### first form (scl dropped the bash -c quoting: host-env.sh not sourced, no VERILATOR in the env)"
head -1 $O/gates/ip_integration_noenv.log; tail -1 $O/gates/ip_integration_noenv.log
$PY $J $S/ipint_branch.xml $O/ipint_noenv.xml
echo; echo "## full pytest vs sync 7 branch"
echo "sync7b: $(grep -E 'passed|failed' $O/pytest.log | tail -1) $(grep PYTEST_EXIT $O/pytest.log)"
$PY $J $S/pytest_branch.xml $O/pytest.xml
} > $O/results.txt 2>&1
echo written $O/results.txt
