"""Command-line entry points for fcorr diagnostics and standalone binaries."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Sequence

import fcorr
from fcorr.backend import _REPO_ROOT, active_backend, resolve_lib_path


def resolve_cli_binary(name: str) -> tuple[Path | None, Path]:
    """Locate a compiled standalone binary (`fcorr2` or `fcorr3`).

    Returns ``(found_path, default_path)`` where ``found_path`` is ``None`` if no
    executable binary was found in the search locations.
    """
    env_root = os.environ.get("FCORR_ROOT")
    if env_root:
        root = Path(env_root).resolve()
        candidates = (
            root / "build" / name,
            root / "build" / f"{name}_cpu",
        )
        default_path = root / "build" / name
    else:
        pkg_libs = Path(__file__).resolve().parent / "_libs"
        candidates = (
            _REPO_ROOT / "build" / name,
            _REPO_ROOT / "build" / f"{name}_cpu",
            pkg_libs / name,
            pkg_libs / f"{name}_cpu",
        )
        default_path = _REPO_ROOT / "build" / name

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand, default_path

    return None, default_path


def _collect_info() -> dict[str, Any]:
    lib_specs = (
        ("cpu/gfortran", {"device": "cpu", "compiler": "gfortran"}),
        ("cpu/nvfortran", {"device": "cpu", "compiler": "nvfortran"}),
        ("gpu", {"device": "gpu"}),
        ("stdpar", {"device": "stdpar"}),
    )
    libraries: dict[str, dict[str, Any]] = {}
    for label, kwargs in lib_specs:
        path = resolve_lib_path(**kwargs)
        libraries[label] = {
            "found": path.is_file(),
            "path": str(path),
        }

    binaries: dict[str, dict[str, Any]] = {}
    for name in ("fcorr2", "fcorr3"):
        found_path, default_path = resolve_cli_binary(name)
        binaries[name] = {
            "found": found_path is not None,
            "path": str(found_path if found_path is not None else default_path),
        }

    return {
        "version": fcorr.__version__,
        "python": platform.python_version(),
        "fcorr_root": os.environ.get("FCORR_ROOT") or None,
        "active_backend": active_backend(),
        "libraries": libraries,
        "binaries": binaries,
    }


def main_info(argv: Sequence[str] | None = None) -> int:
    """Print fcorr installation, backend, and binary availability diagnostics."""
    parser = argparse.ArgumentParser(
        prog="fcorr-info",
        description="Display fcorr version, active backend, and compiled library/binary status.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    info = _collect_info()
    if args.as_json:
        print(json.dumps(info, indent=2))
        return 0

    print(f"fcorr {info['version']}")
    print(f"Python: {info['python']}")
    if info["fcorr_root"]:
        print(f"FCORR_ROOT: {info['fcorr_root']}")
    backend = info["active_backend"]
    if backend is None:
        print("Active backend: none")
    else:
        print(
            f"Active backend: {backend['device']}/{backend['compiler']} "
            f"({backend['lib_path']})"
        )

    print("Libraries:")
    for label, entry in info["libraries"].items():
        status = "FOUND" if entry["found"] else "missing"
        print(f"  {label:14s} [{status:7s}] {entry['path']}")

    print("Binaries:")
    for label, entry in info["binaries"].items():
        status = "FOUND" if entry["found"] else "missing"
        print(f"  {label:14s} [{status:7s}] {entry['path']}")

    return 0


def _exec_cli_binary(name: str, argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    bin_path, _ = resolve_cli_binary(name)
    if bin_path is None:
        print(
            f"fcorr: compiled binary '{name}' not found.\n"
            f"Build it first with: make {name}_cpu  (or: make {name}_gpu)",
            file=sys.stderr,
        )
        raise SystemExit(1)
    os.execv(str(bin_path), [str(bin_path), *args])
    return 0  # pragma: no cover


def main_fcorr2(argv: Sequence[str] | None = None) -> int:
    """Launch the compiled `fcorr2` standalone 2-point correlation binary."""
    return _exec_cli_binary("fcorr2", argv=argv)


def main_fcorr3(argv: Sequence[str] | None = None) -> int:
    """Launch the compiled `fcorr3` standalone 3-point correlation binary."""
    return _exec_cli_binary("fcorr3", argv=argv)
