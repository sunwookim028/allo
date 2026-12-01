# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host paths: where this host and user keep tools, clones and run outputs.

No server path is hard-coded in the fork. Every such path is one of the keys
in ``KEYS`` below, resolved in this order:

1. the process environment (a non-empty value wins);
2. ``~/.config/allo/host.env`` (``$ALLO_HOST_ENV`` names another file), plain
   ``KEY=VALUE`` lines, ``~`` and ``$VAR`` allowed, written once per host and
   user by ``scripts/host-setup.sh``;
3. the derived default in ``KEYS``, built only from ``$HOME``, ``$USER``,
   other keys and the usual vendor install locations -- never from a literal
   user or host name.

``KEYS`` is the only defaults table. Python reads it through ``get``; shell
scripts read it through this file run as a script (stdlib only, Python >= 3.6,
run with ``-I`` so ``allo/`` does not shadow the standard library):

    python3 -I allo/hostenv.py --export        # `export KEY=value` lines (eval them)
    python3 -I allo/hostenv.py --show          # value, where it came from, ok/missing
    python3 -I allo/hostenv.py --get KEY       # one value

``scripts/host-env.sh`` is the sourceable form of ``--export``;
``scripts/host-setup.sh`` writes the file. A script that cannot import
``allo`` (no bindings) loads this file by path; see
``examples/minitpu/rtl/oracle.py``.
"""

import glob
import os
import re
import shlex
import sys

__all__ = ["KEYS", "get", "resolve", "config_path", "load_file"]


def _home():
    return os.path.expanduser("~")


def _user():
    return os.environ.get("USER") or os.path.basename(_home())


def _vendor(pattern, pinned=None, suffix="", aliases=()):
    """A vendor root: an alias variable already set, else ``pinned`` under
    ``pattern``'s directory if it exists, else the newest existing match, else
    empty. ``suffix`` is appended to the version directory (Catapult's root
    is ``<version>/Mgc_home``)."""

    def default(_get):
        for alias in aliases:
            if os.environ.get(alias):
                return os.environ[alias]
        found = [p for p in glob.glob(pattern) if os.path.isdir(p + suffix)]
        if pinned:
            for p in found:
                if os.path.basename(p) == pinned:
                    return p + suffix
        return (sorted(found)[-1] + suffix) if found else ""

    return default


def _conda_python(env):
    """``env``'s python: the active prefix if it is ``env``, else
    ``<conda base>/envs/<env>/bin/python`` from ``$CONDA_EXE``, else empty."""

    def default(_get):
        prefix = os.environ.get("CONDA_PREFIX", "")
        if prefix and os.path.basename(prefix) == env:
            return os.path.join(prefix, "bin", "python")
        exe = os.environ.get("CONDA_EXE", "")
        if exe:
            return os.path.join(os.path.dirname(os.path.dirname(exe)), "envs", env, "bin", "python")
        return ""

    return default


def _join(key, *parts):
    return lambda get_: os.path.join(get_(key), *parts)


# (key, kind, derived default, what it is). kind: "dir", "file", "int".
# The order is the prompt order; a default may name only keys above it.
KEYS = [
    ("ALLO_TOOLS", "dir", lambda g: os.path.join(_home(), "tools"),
     "tool recipes (verilator, openram, amc, rtlgen, llvm-allo); default ~/tools"),
    ("VERILATOR", "file", _join("ALLO_TOOLS", "verilator", "env", "bin", "verilator"),
     "pinned Verilator binary; default $ALLO_TOOLS/verilator/env/bin/verilator"),
    ("MINITPU_HOME", "dir", lambda g: os.path.join("/scratch", _user(), "minitpu"),
     "the one MiniTPU clone (pinned in dev/toolchains.rst); default /scratch/$USER/minitpu"),
    ("ALLO_SCRATCH", "dir", lambda g: os.path.join("/scratch", _user(), "allo"),
     "run outputs, one directory per record; default /scratch/$USER/allo"),
    ("LLVM_BUILD_DIR", "dir", _join("ALLO_TOOLS", "llvm-allo", "build"),
     "LLVM build the bindings link against; default: the current value, else $ALLO_TOOLS/llvm-allo/build"),
    ("ALLO_PYTHON", "file", _conda_python("allo"),
     "the allo env's python; default $CONDA_PREFIX/bin/python if that env is allo, else <conda base>/envs/allo/bin/python"),
    ("OPENRAM_HOME", "dir", _join("ALLO_TOOLS", "openram", "src", "compiler"),
     "OpenRAM compiler; default $ALLO_TOOLS/openram/src/compiler"),
    ("OPENRAM_TECH", "dir", _join("ALLO_TOOLS", "openram", "src", "technology"),
     "OpenRAM technology dir; default $ALLO_TOOLS/openram/src/technology"),
    ("MGC_HOME", "dir", _vendor("/opt/siemens/catapult/*", "2024.2", "/Mgc_home"),
     "Catapult root; default: current value, else /opt/siemens/catapult/<2024.2|newest>/Mgc_home"),
    ("XILINX_VITIS_HLS", "dir", _vendor("/opt/xilinx/Vitis_HLS/*", "2023.2", aliases=("XILINX_HLS",)),
     "Vitis HLS root; default: current value or $XILINX_HLS, else /opt/xilinx/Vitis_HLS/<2023.2|newest>"),
    ("XILINX_VIVADO", "dir", _vendor("/opt/xilinx/Vivado/*", "2023.2"),
     "Vivado root; default: current value, else /opt/xilinx/Vivado/<2023.2|newest>"),
    ("XCELIUM_ROOT", "dir", _vendor("/opt/cadence/XCELIUM*", "XCELIUM2403", aliases=("NCSim_NC_ROOT", "NC_ROOT")),
     "Xcelium root; default: current value or $NC_ROOT, else /opt/cadence/<XCELIUM2403|newest XCELIUM*>"),
    ("GCC_TOOLSET", "dir", _vendor("/opt/rh/gcc-toolset-*", "gcc-toolset-13"),
     "g++ >= 10 for Verilator 5; default: current value, else /opt/rh/<gcc-toolset-13|newest>"),
    ("OMP_NUM_THREADS", "int", lambda g: "8",
     "simulator OpenMP threads; default 8"),
]
_BY_KEY = {k[0]: k for k in KEYS}

_VAR = re.compile(r"\$\{(\w+)\}|\$(\w+)")


def config_path():
    return os.environ.get("ALLO_HOST_ENV") or os.path.join(_home(), ".config", "allo", "host.env")


def _expand(value, scope):
    if value.startswith("~"):
        value = os.path.expanduser(value)
    return _VAR.sub(lambda m: scope.get(m.group(1) or m.group(2), os.environ.get(m.group(1) or m.group(2), "")), value)


def load_file(path=None):
    """The file's ``KEY=VALUE`` pairs, expanded as ``source`` would expand them
    (``~`` at the start, ``$VAR`` from earlier lines, then the environment; no
    expansion inside single quotes). Missing file: ``{}``."""
    path = path or config_path()
    out = {}
    if not os.path.isfile(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].lstrip()
            key, sep, value = line.partition("=")
            if not sep or not re.match(r"^\w+$", key):
                continue
            if len(value) >= 2 and value[0] == value[-1] == "'":
                out[key] = value[1:-1]
                continue
            if len(value) >= 2 and value[0] == value[-1] == '"':
                value = value[1:-1]
            out[key] = _expand(value, out)
    return out


def resolve(key, _file=None):
    """``(value, source)``: source is ``env``, ``file`` or ``default``."""
    if key not in _BY_KEY:
        raise KeyError(f"{key} is not a host key (allo/hostenv.py KEYS)")
    if os.environ.get(key):
        return os.environ[key], "env"
    file_values = load_file() if _file is None else _file
    if key in file_values:
        return file_values[key], "file"
    return _BY_KEY[key][2](lambda k: resolve(k, file_values)[0]), "default"


def get(key, default=None):
    """The value of host key ``key`` (env, then host.env, then the derived
    default); ``default`` if that is empty."""
    value = resolve(key)[0]
    return value if value else default


def status(key, value):
    """``ok`` / ``missing`` / ``unset`` / ``bad`` for a value of ``key``."""
    kind = _BY_KEY[key][1]
    if not value:
        return "unset"
    if kind == "int":
        return "ok" if value.isdigit() and int(value) > 0 else "bad"
    path = os.path.expanduser(value)
    return "ok" if (os.path.isdir(path) if kind == "dir" else os.path.isfile(path)) else "missing"


def _main(argv):
    file_values = load_file()
    if argv[:1] == ["--get"] and len(argv) == 2:
        print(resolve(argv[1], file_values)[0])
    elif argv == ["--export"]:
        for key, *_ in KEYS:
            value = resolve(key, file_values)[0]
            if value:
                print(f"export {key}={shlex.quote(value)}")
    elif argv == ["--show"]:
        print(f"# host file: {config_path()} ({'present' if os.path.isfile(config_path()) else 'absent'})")
        for key, *_ in KEYS:
            value, source = resolve(key, file_values)
            print(f"{key:<17} {value or '-':<60} {source:<8} {status(key, value)}")
    # The rest serve scripts/host-setup.sh.
    elif argv == ["--keys"]:
        print(" ".join(k[0] for k in KEYS))
    elif argv[:1] == ["--row"] and len(argv) == 2:  # value, source, help (US-separated: values may be empty)
        value, source = resolve(argv[1], file_values)
        print("\x1f".join([value, source, _BY_KEY[argv[1]][3]]))
    elif argv[:1] == ["--status"] and len(argv) == 3:  # of a value as typed (~, $VAR expanded)
        print(status(argv[1], _expand(argv[2], {})))
    elif argv[:1] == ["--expand"] and len(argv) == 2:
        print(_expand(argv[1], {}))
    elif argv == ["--path"]:
        print(config_path())
    else:
        print(__doc__, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
