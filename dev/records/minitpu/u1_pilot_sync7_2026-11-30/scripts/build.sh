#!/bin/bash
# usage: build.sh <worktree> <tag>  (sync6's; ninja run twice so the tree is converged before any test, sync6 s.5)
WT=$1 TAG=$2; source "$(dirname "$0")/common.sh"
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate allo
source /opt/rh/gcc-toolset-13/enable
export TMPDIR=$O/tmp/b_$TAG; mkdir -p $TMPDIR
mkdir -p $WT/mlir/build && cd $WT/mlir/build
s=$(date +%s)
cmake -G Ninja .. -DCMAKE_C_COMPILER=/opt/rh/gcc-toolset-13/root/usr/bin/cc -DCMAKE_CXX_COMPILER=/opt/rh/gcc-toolset-13/root/usr/bin/c++ \
  -DCMAKE_MAKE_PROGRAM=$CONDA_PREFIX/bin/ninja \
  -DLLVM_DIR=/work/shared/common/llvm-project-main/build-rhel8/lib/cmake/llvm \
  -DMLIR_DIR=/work/shared/common/llvm-project-main/build-rhel8/lib/cmake/mlir \
  -DPython3_EXECUTABLE=$CONDA_PREFIX/bin/python > $O/cmake_$TAG.log 2>&1 || { echo "CMAKE FAIL $TAG"; exit 1; }
nice ninja -j16 > $O/build_$TAG.log 2>&1; e=$?
nice ninja -j16 > $O/build2_$TAG.log 2>&1
echo "BUILD $TAG EXIT $e $(( $(date +%s)-s ))s; second pass: $(tail -1 $O/build2_$TAG.log)"
