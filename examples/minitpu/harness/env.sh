# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Source (bash) before running the harness against every backend. No server
# path is written here: the host keys (MGC_HOME, XCELIUM_ROOT, VERILATOR, ...)
# come from scripts/host-env.sh -- the environment, then ~/.config/allo/host.env
# (scripts/host-setup.sh, once per host and user), then $HOME/$USER-derived
# defaults.
# Order matters: the allo env's activate script prepends gcc-toolset, and
# Catapult's module prepends its own bin/ (with a python of its own), so the
# conda python is pinned by path and Catapult's g++ 10.3 is put first last --
# Catapult's libsystemc needs its libstdc++ (GLIBCXX_3.4.26 at link time).
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate allo                      # sets LLVM_BUILD_DIR to the host's build
# The licence variables come from the host's module, where there is one
# ($ALLO_CATAPULT_MODULE, default catapult-2024); MGC_HOME is a host key.
if type module >/dev/null 2>&1; then module load "${ALLO_CATAPULT_MODULE:-catapult-2024}" 2>/dev/null; fi
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/scripts/host-env.sh"
export PATH="${MGC_HOME:+$MGC_HOME/bin:}${XCELIUM_ROOT:+$XCELIUM_ROOT/tools.lnx86/bin:}$PATH:$(dirname "$VERILATOR")"
export VERILATOR                         # its bin/ appended above: its env ships a python
export ALLO_PYTHON="$CONDA_PREFIX/bin/python"
unset LD_PRELOAD
export SYSTEMC_HOME=$MGC_HOME/shared
export ALLO_CXX_EXTRA="-DSC_INCLUDE_DYNAMIC_PROCESSES -DCONNECTIONS_ACCURATE_SIM -L$MGC_HOME/shared/lib/Linux/gcc-10.3.0-64 -Wl,-rpath,$MGC_HOME/shared/lib/Linux/gcc-10.3.0-64 -Wl,-rpath,$MGC_HOME/lib"
