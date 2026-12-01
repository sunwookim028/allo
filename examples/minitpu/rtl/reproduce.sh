#!/usr/bin/env bash
# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# M-R1 from a checkout with built bindings: shim up to date, then every oracle.json launch through the region.
# Needs the pinned MiniTPU clone, Verilator and gcc-toolset: host keys MINITPU_HOME, VERILATOR,
# GCC_TOOLSET (scripts/host-setup.sh; env.sh exports them).
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../../.." && pwd)
set +eu   # the env script (conda, module) is not written for -eu
source "$root/examples/minitpu/harness/env.sh" >/dev/null 2>&1
set -eu
if [ -n "${GCC_TOOLSET:-}" ]; then                            # env.sh puts Catapult's g++ 10.3 first
  export PATH=$GCC_TOOLSET/root/usr/bin:$PATH CXX=$GCC_TOOLSET/root/usr/bin/g++
fi
export PYTHONPATH=$root OMP_NUM_THREADS=8
"$ALLO_PYTHON" "$here/gen_shim.py" --check
"$ALLO_PYTHON" "$here/run_kernel.py" "${@:---all}"
