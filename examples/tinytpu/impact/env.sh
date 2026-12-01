# source env.sh -- what the scripts here expect (the `allo` env sets only LLVM_BUILD_DIR)
source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate allo
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/scripts/host-env.sh"   # host keys (LLVM_BUILD_DIR, OMP_NUM_THREADS, ...)
export TMPDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scratch/tmp"; mkdir -p "$TMPDIR"
