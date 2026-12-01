#!/usr/bin/env bash
# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Write this host's and user's paths to ~/.config/allo/host.env ($ALLO_HOST_ENV
# names another file). Run once per host and user; nothing in the fork
# hard-codes a server path. The keys and their derived defaults live in ONE
# table, allo/hostenv.py KEYS; this script only asks, checks and writes.
# Defaults come from the environment ($HOME, $USER, a value already set) and the
# usual vendor install locations, never from a literal user or host name.
#
#   scripts/host-setup.sh                 # prompt for every key (Enter keeps the default, '-' clears it)
#   scripts/host-setup.sh --defaults      # take every default, no prompt (automation)
#   scripts/host-setup.sh --show          # print the resolved values and where each came from
#   scripts/host-setup.sh --conda-hook    # also install $CONDA_PREFIX/etc/conda/activate.d/zz-allo-host.sh
#                                         # (interactive mode offers it), so `conda activate` exports the keys
#
# Python reads the same values through allo.hostenv.get(KEY); shell scripts
# source scripts/host-env.sh. Precedence everywhere: environment, then the file,
# then the derived default.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=${ALLO_PYTHON:-$(command -v python3 || command -v python)}
he() { "$PY" -I "$root/allo/hostenv.py" "$@"; }

mode=ask hook=ask
for a in "$@"; do
  case "$a" in
    --defaults) mode=defaults ;;
    --show) he --show; exit 0 ;;
    --conda-hook) hook=yes ;;
    --no-conda-hook) hook=no ;;
    -h|--help) sed -n '5,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "host-setup: unknown argument $a (see --help)" >&2; exit 2 ;;
  esac
done
if [ "$mode" = ask ] && [ ! -t 0 ]; then
  echo "host-setup: stdin is not a terminal; use --defaults for unattended setup" >&2; exit 2
fi
[ "$mode" = defaults ] && [ "$hook" = ask ] && hook=no

file=$(he --path)
safe='^[][A-Za-z0-9_./~${}:+,@=-]*$'
lines=()
echo "host-setup: writing $file (environment first, then the existing file, then derived defaults)"
for key in $(he --keys); do
  IFS=$'\x1f' read -r def src help < <(he --row "$key")
  if [ "$mode" = ask ]; then
    echo "  # $help"
    read -r -p "  $key [${def:--}] ($src): " ans
    case "$ans" in "") ans=$def ;; -) ans= ;; esac
  else
    ans=$def
  fi
  st=$(he --status "$key" "$ans")
  case "$st" in
    ok) ;;
    unset) echo "  note: $key left empty" ;;
    *) echo "  warning: $key=$ans is $st here; kept" ;;
  esac
  if ! [[ "$ans" =~ $safe ]]; then
    [[ "$ans" == *"'"* ]] && { echo "host-setup: $key contains a single quote; refused" >&2; exit 2; }
    ans="'$ans'"
  fi
  lines+=("$key=$ans")
  # later defaults derive from this answer (e.g. VERILATOR from ALLO_TOOLS)
  if [ -n "$ans" ]; then export "$key=$(he --expand "${ans//\'/}")"; else unset "$key"; fi
done

mkdir -p "$(dirname "$file")"
[ -f "$file" ] && cp "$file" "$file.bak" && echo "host-setup: previous file kept as $file.bak"
{
  echo "# allo host paths for $USER on this host; written by scripts/host-setup.sh on $(date +%F)."
  echo "# KEY=VALUE, ~ and \$VAR allowed. Keys and derivation rules: allo/hostenv.py, scripts/host.env.example."
  printf '%s\n' "${lines[@]}"
} > "$file.tmp"
mv "$file.tmp" "$file"
echo "host-setup: wrote $file"

if [ "$hook" = ask ]; then
  if [ -n "${CONDA_PREFIX:-}" ]; then
    read -r -p "Install a conda activate hook in $CONDA_PREFIX so 'conda activate' exports these? [y/N] " yn
    case "$yn" in [yY]*) hook=yes ;; *) hook=no ;; esac
  else
    hook=no
  fi
fi
if [ "$hook" = yes ]; then
  [ -n "${CONDA_PREFIX:-}" ] || { echo "host-setup: --conda-hook needs an active conda env (CONDA_PREFIX)" >&2; exit 2; }
  hookfile="$CONDA_PREFIX/etc/conda/activate.d/zz-allo-host.sh"
  marker="written by allo scripts/host-setup.sh"
  if [ -e "$hookfile" ] && ! grep -q "$marker" "$hookfile"; then
    echo "host-setup: $hookfile exists and is not ours; left alone" >&2; exit 1
  fi
  mkdir -p "$(dirname "$hookfile")"
  cat > "$hookfile" <<'HOOK'
# allo host paths (written by allo scripts/host-setup.sh): export each key of
# ~/.config/allo/host.env ($ALLO_HOST_ENV) that is not already set -- the same
# precedence as allo/hostenv.py (environment, then the file).
_allo_he="${ALLO_HOST_ENV:-$HOME/.config/allo/host.env}"
if [ -f "$_allo_he" ]; then
  while IFS= read -r _allo_l || [ -n "$_allo_l" ]; do
    case "$_allo_l" in ''|'#'*) continue ;; esac
    _allo_k="${_allo_l%%=*}"
    case "$_allo_k" in ''|*[!A-Za-z0-9_]*) continue ;; esac
    [ -n "${_allo_l#*=}" ] || continue
    eval "_allo_cur=\${$_allo_k:-}"
    [ -n "$_allo_cur" ] || eval "export $_allo_l"
  done < "$_allo_he"
fi
unset _allo_he _allo_l _allo_k _allo_cur
HOOK
  echo "host-setup: wrote $hookfile (sources $file on 'conda activate'; delete it to undo)"
fi
