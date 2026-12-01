#!/bin/bash
# branch only, after every other run in the branch worktree: examples/tinytpu/mvoutrelu.patch applies from the
# repository root, gen_isa.py --check passes with it applied, and git apply -R restores every file byte for byte
WT=/work/shared/users/phd/sk3463/scratch/wt-reg7-br; source "$(dirname "$0")/common.sh"; L=$O/gates_branch
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate allo >/dev/null 2>&1
export TMPDIR=$O/tmp/x; mkdir -p $TMPDIR; PY=$CONDA_PREFIX/bin/python
cd -P $WT; P=examples/tinytpu/mvoutrelu.patch
{
echo "patch sha256 $(sha256sum $P | cut -d' ' -f1)"
F=$(git apply --numstat $P | awk '{print $3}'); echo "$(echo "$F" | wc -l) files $(git apply --numstat $P | awk '{a+=$1;d+=$2} END {print "+"a"/-"d}')"
sha256sum $F > $O/patch_before.sha
git apply --check $P && echo "apply --check OK"
git apply $P && echo "apply OK"
echo "$(git status --porcelain -- $F | wc -l) tracked files modified after apply"
( cd examples/tinytpu; s=$(date +%s); PYTHONPATH=$WT $PY gen_isa.py --check 2>&1 | tail -2; echo "gen_isa(patched) EXIT ${PIPESTATUS[0]} $(( $(date +%s)-s ))s" )
git apply -R $P && echo "apply -R OK"
sha256sum -c --quiet $O/patch_before.sha && echo "all files byte-identical after -R"
echo "git status after -R:"; git status --porcelain
} > $L/mvoutrelu.log 2>&1
cat $L/mvoutrelu.log
