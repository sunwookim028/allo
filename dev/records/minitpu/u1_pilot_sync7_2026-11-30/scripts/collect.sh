#!/bin/bash
# builds results.txt from the run directory (sync6's results.txt sections)
O=/scratch/sk3463/allo/u1_pilot_sync7_2026-11-30; H=$(cd "$(dirname "$0")" && pwd)
PY=/work/shared/users/phd/sk3463/envs/miniconda3/envs/allo/bin/python
strip() { sed -E 's/\x1b\[[0-9;]*m//g; s/ \(build [^)]*\)$//; s/, [0-9.]+s$//; s/ \([0-9.]+s\)$//; s/ +$//' ; }
mlogs() { ls $1/m_check_*.log | grep -v '\.stale\.log$'; }
{
echo "# u1-pilot sync 7 raw results (2026-11-30, zhang-21). Branch $(git -C /work/shared/users/phd/sk3463/scratch/wt-reg7-br rev-parse --short=8 HEAD), baseline $(git -C /work/shared/users/phd/sk3463/scratch/wt-reg7-base rev-parse --short=8 HEAD)."
echo; echo "## builds"; grep -h BUILD $O/build_*.out
echo; echo "## emission hashes"; for t in base branch; do grep -h HASH $O/gates_$t/hashes.log | sed "s/^/$t /"; done
echo; echo "## gate summaries"; for t in base branch; do echo "### $t"; cat $O/gates_$t/summary.txt; done
echo; echo "## gate result lines"
for n in allo_where gen_isa lift_units bench_isa stress_isa stress_isa_md16 act_gate mutate_none systemc_csim df_unit region_stateful eva minitpu_quick u3e u3e_path tinytpu_reproduce_nocosim mlp_cosim; do
  for t in base branch; do f=$O/gates_$t/$n.log; [ -f $f ] || continue
    echo "$t $n: $(grep -E 'OK|EXACT|Passed|passed|failed|PASS|FAIL|REPRODUCED|mismatches|cycles over|Error|site-packages|wt-reg7' $f | sed -E 's/\x1b\[[0-9;]*m//g' | tr '\n' '|' | cut -c1-600)"
  done; done
echo; echo "## check verdict lines (m_check_*), sorted, timings stripped"
for t in base branch; do grep -hE '^(UNIT-|RTL )' $(mlogs $O/gates_$t) | strip | sort > $O/verdicts_$t.txt; done
if cmp -s $O/verdicts_base.txt $O/verdicts_branch.txt; then echo "base and branch: equal ($(wc -l < $O/verdicts_base.txt) lines each)"; cat $O/verdicts_base.txt; else echo "DIFFER:"; diff $O/verdicts_base.txt $O/verdicts_branch.txt; fi
echo; echo "## branch-only check verdict lines vs sync 6's committed lines"
grep -hE '^UNIT-' $O/gates_branch/c_*.log | strip | sort > $O/verdicts_c.txt
sed -n '/^## branch-only check verdict lines/,/^## M-R1/p' /work/shared/users/phd/sk3463/scratch/wt-reg7-br/dev/records/minitpu/u1_pilot_sync6_2026-10-08/results.txt | grep '^UNIT-' | strip | sort > $O/verdicts_c_sync6.txt
if cmp -s $O/verdicts_c.txt $O/verdicts_c_sync6.txt; then echo "equal to sync 6 ($(wc -l < $O/verdicts_c.txt) lines)"; else echo "DIFFER from sync 6:"; diff $O/verdicts_c_sync6.txt $O/verdicts_c.txt; fi
cat $O/verdicts_c.txt
echo; echo "## M-R1 rtl/reproduce.sh --all"; tail -5 $O/gates_branch/rtl_reproduce_all.log 2>/dev/null
echo; echo "## ip_integration (own invocation)"
for t in base branch; do echo "$t: $(tail -1 $O/gates_$t/ip_integration.log)"; done
$PY $H/jdiff.py $O/ipint_base.xml $O/ipint_branch.xml
echo; echo "## full pytest"
for t in base branch; do echo "$t: $(grep -E 'passed|failed' $O/pytest_$t.log | tail -1) $(grep PYTEST_EXIT $O/pytest_$t.log)"; done
$PY $H/jdiff.py $O/pytest_base.xml $O/pytest_branch.xml
echo "new on branch (every one; all pass except the opt-in Catapult case, skipped here, run in catapult_write_first below):"
$PY - $O/pytest_base.xml $O/pytest_branch.xml <<'PY'
import sys, xml.etree.ElementTree as ET
ks=lambda p:{tc.get('classname')+'::'+tc.get('name') for tc in ET.parse(p).iter('testcase')}
for k in sorted(ks(sys.argv[2])-ks(sys.argv[1])): print('  ',k)
PY
echo; echo "## branch extras"
for n in catapult_write_first mlp_cosim; do echo "### $n"; tail -n 6 $O/gates_branch/$n.log; done
echo "### mvoutrelu.patch"; cat $O/gates_branch/mvoutrelu.log
echo; echo "## first m_check pass, against the clone's stale harness cache (kept as m_check_*.stale.log)"
for t in base branch; do for f in $O/gates_$t/m_check_*.stale.log; do echo "$t $(basename $f): $(grep -m1 -oE 'GLIBCXX_[0-9.]+. not found|^UNIT-[A-Z]+ .*' $f | head -1)"; done; done
} > $O/results.txt 2>&1
echo written $O/results.txt
