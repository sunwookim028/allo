#!/bin/bash
# run by ipint.sh inside `scl enable gcc-toolset-13`
source "$(dirname "$0")/common.sh"
cd -P $WT; export PYTHONPATH=$(pwd -P)
source scripts/host-env.sh
echo "VERILATOR=$VERILATOR MINITPU_HOME=$MINITPU_HOME g++=$(command -v g++)"
$CONDA_PREFIX/bin/python -m pytest -p no:cacheprovider -q tests/ip_integration tests/utils/test_backend_utils.py -k "not csynth and not lib_gemm" --junitxml=$O/ipint.xml
