#!/bin/bash
# sync 7's build.sh: own mlir/build in the throwaway worktree, ninja twice
source "$(dirname "$0")/common.sh"; TAG=branch
source /work/shared/users/phd/sk3463/envs/miniconda3/etc/profile.d/conda.sh; conda activate allo
source /opt/rh/gcc-toolset-13/enable
export TMPDIR=$O/tmp/b; mkdir -p $TMPDIR
mkdir -p $WT/mlir/build && cd $WT/mlir/build
s=$(date +%s)
cmake -G Ninja .. -DCMAKE_C_COMPILER=/opt/rh/gcc-toolset-13/root/usr/bin/cc -DCMAKE_CXX_COMPILER=/opt/rh/gcc-toolset-13/root/usr/bin/c++ \
  -DCMAKE_MAKE_PROGRAM=$CONDA_PREFIX/bin/ninja \
  -DLLVM_DIR=/work/shared/common/llvm-project-main/build-rhel8/lib/cmake/llvm \
  -DMLIR_DIR=/work/shared/common/llvm-project-main/build-rhel8/lib/cmake/mlir \
  -DPython3_EXECUTABLE=$CONDA_PREFIX/bin/python > $O/cmake.log 2>&1 || { echo "CMAKE FAIL"; exit 1; }
nice ninja -j16 > $O/build.log 2>&1; e=$?
nice ninja -j16 > $O/build2.log 2>&1
echo "BUILD branch EXIT $e $(( $(date +%s)-s ))s; second pass: $(tail -1 $O/build2.log)"
