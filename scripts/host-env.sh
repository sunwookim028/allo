# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Source (bash) to export the host keys: the environment first, then
# ~/.config/allo/host.env (scripts/host-setup.sh writes it), then the derived
# defaults of allo/hostenv.py KEYS -- the one defaults table, so a host without
# the file still gets $HOME/$USER-derived paths and no path is hard-coded here.
_allo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
eval "$("${ALLO_PYTHON:-python3}" -I "$_allo_root/allo/hostenv.py" --export)"
unset _allo_root
