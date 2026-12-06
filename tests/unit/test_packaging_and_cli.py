"""Unit tests for fcorr packaging metadata, library discovery fallbacks, and CLI entry points."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import fcorr
import fcorr.backend as backend_mod
from fcorr import cli

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_version_and_pyproject_metadata():
    """Verify __version__ matches pyproject.toml and required entry points are declared."""
    assert fcorr.__version__ == "1.1.0"
    assert "__version__" in fcorr.__all__

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    proj = pyproject["project"]
    assert proj["name"] == "fcorr"
    assert proj["version"] == fcorr.__version__
    assert proj["scripts"] == {
        "fcorr-info": "fcorr.cli:main_info",
        "fcorr2": "fcorr.cli:main_fcorr2",
        "fcorr3": "fcorr.cli:main_fcorr3",
    }
    assert pyproject["tool"]["setuptools"]["packages"]["find"]["where"] == ["python"]
    assert pyproject["tool"]["pytest"]["ini_options"]["testpaths"] == ["tests/unit"]


def test_resolve_lib_path_explicit_and_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Explicit lib_path and FCORR_ROOT override take precedence over fallback locations."""
    explicit = tmp_path / "custom.so"
    assert fcorr.resolve_lib_path(lib_path=explicit) == explicit.resolve()

    monkeypatch.setenv("FCORR_ROOT", str(tmp_path))
    assert (
        fcorr.resolve_lib_path(device="cpu", compiler="gfortran")
        == (tmp_path / "build" / "libfcorr_cpu_gfortran.so").resolve()
    )
    assert (
        fcorr.resolve_lib_path(device="cpu", compiler="nvfortran")
        == (tmp_path / "build" / "libfcorr_cpu_nvfortran.so").resolve()
    )
    assert (
        fcorr.resolve_lib_path(device="gpu")
        == (tmp_path / "build" / "libfcorr_gpu.so").resolve()
    )
    assert (
        fcorr.resolve_lib_path(device="stdpar")
        == (tmp_path / "build" / "libfcorr_stdpar.so").resolve()
    )


def test_resolve_lib_path_invalid_args():
    """Invalid device or compiler raises ValueError."""
    with pytest.raises(ValueError, match="Unsupported compiler"):
        fcorr.resolve_lib_path(device="cpu", compiler="clang")
    with pytest.raises(ValueError, match="Unsupported device"):
        fcorr.resolve_lib_path(device="tpu")


def test_resolve_lib_path_wheel_and_prefix_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """When FCORR_ROOT is unset, search _REPO_ROOT/build -> fcorr/_libs -> sys.prefix/lib -> default."""
    monkeypatch.delenv("FCORR_ROOT", raising=False)

    fake_repo = tmp_path / "repo"
    fake_pkg_dir = tmp_path / "site_pkg" / "fcorr"
    fake_prefix = tmp_path / "venv"
    fake_pkg_file = fake_pkg_dir / "backend.py"
    fake_pkg_dir.mkdir(parents=True)
    fake_pkg_file.write_text("", encoding="utf-8")

    monkeypatch.setattr(backend_mod, "_REPO_ROOT", fake_repo)
    monkeypatch.setattr(backend_mod, "__file__", str(fake_pkg_file))
    monkeypatch.setattr(sys, "prefix", str(fake_prefix))

    filename = "libfcorr_cpu_gfortran.so"

    # 1. None exist -> default fallback is _REPO_ROOT / "build" / filename
    assert fcorr.resolve_lib_path("cpu", "gfortran") == fake_repo / "build" / filename

    # 2. sys.prefix / "lib" / filename exists -> found there
    prefix_lib = fake_prefix / "lib" / filename
    prefix_lib.parent.mkdir(parents=True)
    prefix_lib.write_bytes(b"prefix")
    assert fcorr.resolve_lib_path("cpu", "gfortran") == prefix_lib.resolve()

    # 3. Packaged wheel location fcorr/_libs/filename takes precedence over sys.prefix/lib
    wheel_lib = fake_pkg_dir / "_libs" / filename
    wheel_lib.parent.mkdir(parents=True)
    wheel_lib.write_bytes(b"wheel")
    assert fcorr.resolve_lib_path("cpu", "gfortran") == wheel_lib.resolve()

    # 4. _REPO_ROOT / "build" / filename takes precedence over wheel location
    repo_lib = fake_repo / "build" / filename
    repo_lib.parent.mkdir(parents=True)
    repo_lib.write_bytes(b"repo")
    assert fcorr.resolve_lib_path("cpu", "gfortran") == repo_lib


def test_cli_main_info_text_and_json(capsys: pytest.CaptureFixture[str]):
    """Verify fcorr-info produces expected text and valid JSON payloads."""
    rc = cli.main_info([])
    assert rc == 0
    out = capsys.readouterr().out
    assert f"fcorr {fcorr.__version__}" in out
    assert "cpu/gfortran" in out
    assert "FOUND" in out
    assert "fcorr2" in out
    assert "fcorr3" in out

    rc_json = cli.main_info(["--json"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["version"] == fcorr.__version__
    assert payload["libraries"]["cpu/gfortran"]["found"] is True
    assert payload["libraries"]["cpu/gfortran"]["path"].endswith("libfcorr_cpu_gfortran.so")
    assert set(payload["libraries"].keys()) == {"cpu/gfortran", "cpu/nvfortran", "gpu", "stdpar"}
    assert set(payload["binaries"].keys()) == {"fcorr2", "fcorr3"}


def test_cli_missing_binary_exits_with_helpful_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """When fcorr2/fcorr3 binaries are absent, CLI prints build hint to stderr and exits 1."""
    monkeypatch.setenv("FCORR_ROOT", str(tmp_path))

    for fn, name in ((cli.main_fcorr2, "fcorr2"), (cli.main_fcorr3, "fcorr3")):
        with pytest.raises(SystemExit) as excinfo:
            fn(["--help"])
        assert excinfo.value.code == 1
        err = capsys.readouterr().err
        assert f"make {name}_cpu" in err
        assert f"make {name}_gpu" in err


def test_cli_exec_dispatches_to_binary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify main_fcorr2/main_fcorr3 dispatch via os.execv to build/fcorr{2,3} or _cpu fallback."""
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    fake_bin = build_dir / "fcorr2_cpu"
    fake_bin.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)

    monkeypatch.setenv("FCORR_ROOT", str(tmp_path))
    captured: list[tuple[str, list[str]]] = []

    def fake_execv(path: str, args: list[str]) -> None:
        captured.append((path, args))

    monkeypatch.setattr(os, "execv", fake_execv)
    cli.main_fcorr2(["--flag", "val"])
    assert captured == [(str(fake_bin.resolve()), [str(fake_bin.resolve()), "--flag", "val"])]


def test_installed_console_script_fcorr_info():
    """Verify the installed `fcorr-info` console script runs cleanly in a subprocess."""
    script = Path(sys.executable).with_name("fcorr-info")
    if not script.is_file():
        pytest.skip("fcorr-info console script not installed in current Python bin/")
    res = subprocess.run(
        [str(script), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(res.stdout)
    assert payload["version"] == fcorr.__version__
    assert payload["libraries"]["cpu/gfortran"]["found"] is True
