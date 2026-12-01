#!/bin/bash
# Wrapper for conda run -n allo that sets the required LD_LIBRARY_PATH
# for libstdc++ compatibility on RHEL 8 (zhang-21).
#
# Usage:
#   ./run_allo.sh python tests/dataflow/catapult_synth_decoupled_2x1.py
#   ./run_allo.sh python -m pytest tests/dataflow/test_decoupled_mesh.py -v

# Both derived, no server path: the allo env's lib (via `conda info --base`) and this
# checkout's own bindings.
CONDA_ENV_LIB="$(conda info --base)/envs/allo/lib"
MLIR_BUILD_LIB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/mlir/build/tools/allo/_mlir"
export LD_LIBRARY_PATH="${MLIR_BUILD_LIB}:${CONDA_ENV_LIB}:${LD_LIBRARY_PATH}"

exec conda run -n allo "$@"
