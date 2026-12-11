"""Regression tests for cross-compiler, C-ABI boundary, and build-hygiene fixes."""

from __future__ import annotations

import ctypes
import math
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import fcorr
from fcorr.backend import _configure_capi

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
GF_LIB = BUILD / "libfcorr_cpu_gfortran.so"
NV_LIB = BUILD / "libfcorr_cpu_nvfortran.so"
GPU_LIB = BUILD / "libfcorr_gpu.so"


def _rss_kib() -> int:
    status = Path("/proc/self/status")
    if not status.is_file():
        return -1
    for line in status.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return -1


@pytest.mark.skipif(
    platform.system() != "Linux" or not GF_LIB.is_file(),
    reason="Linux + build/libfcorr_cpu_gfortran.so required",
)
def test_linux_gfortran_imports_sincos_and_matches_nvfortran():
    """Verify FC_HAVE_SINCOS=1 binds glibc sincos directly in gfortran builds."""
    nm = subprocess.run(
        ["nm", "-D", str(GF_LIB)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "sincos" in nm.stdout
    assert "__fc_libm_MOD_c_sincos" not in nm.stdout

    if NV_LIB.is_file():
        rng = np.random.default_rng(12345)
        n = 4096
        ra = rng.uniform(0.0, 2.0 * np.pi, size=n)
        dec = rng.uniform(-0.5 * np.pi, 0.5 * np.pi, size=n)
        xg, yg, zg = np.empty(n), np.empty(n), np.empty(n)
        xn, yn, zn = np.empty(n), np.empty(n), np.empty(n)

        lib_gf = _configure_capi(ctypes.CDLL(str(GF_LIB)))
        lib_nv = _configure_capi(ctypes.CDLL(str(NV_LIB)))
        lib_gf.fc_generate_xyz(
            n, ra.ctypes.data, dec.ctypes.data, None, 0, xg.ctypes.data, yg.ctypes.data, zg.ctypes.data
        )
        lib_nv.fc_generate_xyz(
            n, ra.ctypes.data, dec.ctypes.data, None, 0, xn.ctypes.data, yn.ctypes.data, zn.ctypes.data
        )
        assert np.array_equal(xg.view(np.uint64), xn.view(np.uint64))
        assert np.array_equal(yg.view(np.uint64), yn.view(np.uint64))
        assert np.array_equal(zg.view(np.uint64), zn.view(np.uint64))


@pytest.mark.parametrize(
    "lib_path",
    [
        pytest.param(
            GF_LIB,
            marks=pytest.mark.skipif(not GF_LIB.is_file(), reason="libfcorr_cpu_gfortran.so not built"),
        ),
        pytest.param(
            GPU_LIB,
            marks=pytest.mark.skipif(not GPU_LIB.is_file(), reason="libfcorr_gpu.so not built"),
        ),
    ],
    ids=["cpu_gfortran", "gpu"],
)
def test_capi_kmeans_sample_and_utility_boundary_guards(lib_path: Path):
    """C-ABI functions must reject NULL pointers, npatch<=0, and short assign buffers cleanly."""
    lib = _configure_capi(ctypes.CDLL(str(lib_path)))
    rng = np.random.default_rng(99)
    n = 64
    x = np.ascontiguousarray(rng.uniform(0.0, 5.0, size=n), dtype=np.float64)
    y = np.ascontiguousarray(rng.uniform(0.0, 5.0, size=n), dtype=np.float64)
    w = np.ones(n, dtype=np.float64)
    cen = np.zeros(8, dtype=np.float64)
    pat = np.zeros(n, dtype=np.int64)

    # Utility functions with NULL pointers must return safely without crashing.
    lib.fc_generate_xyz(n, None, y.ctypes.data, None, 0, x.ctypes.data, y.ctypes.data, x.ctypes.data)
    lib.fc_quick_assign(None, 4, 0, n, x.ctypes.data, y.ctypes.data, None, pat.ctypes.data)
    lib.fc_select_patch(0, None, 4, 0, n, x.ctypes.data, y.ctypes.data, None, pat.ctypes.data)

    def one_round() -> None:
        h = lib.fc_field_create(
            0, 1, n, x.ctypes.data, y.ctypes.data, None, 0,
            None, None, 0, 0, w.ctypes.data, None, 0,
            0.0, 1e30, 0, 7, 0, 3, 10,
        )
        assert h > 0

        for fn in (lib.fc_field_kmeans_init_tree, lib.fc_field_kmeans_init_rand, lib.fc_field_kmeans_init_kmpp):
            assert fn(h, None, 4, 1) == -2
            assert fn(h, cen.ctypes.data, 0, 1) == -2
            assert fn(h, cen.ctypes.data, -3, 1) == -2

        assert lib.fc_field_kmeans_run(h, None, 4, 10, 1e-4, 0) == -2
        assert lib.fc_field_kmeans_run(h, cen.ctypes.data, 0, 10, 1e-4, 0) == -2

        assert lib.fc_field_kmeans_assign(h, None, 4, pat.ctypes.data, n) == -2
        assert lib.fc_field_kmeans_assign(h, cen.ctypes.data, 4, None, n) == -2
        assert lib.fc_field_kmeans_assign(h, cen.ctypes.data, 0, pat.ctypes.data, n) == -2
        assert lib.fc_field_kmeans_assign(h, cen.ctypes.data, 4, pat.ctypes.data, n - 1) == -2

        bs = math.log(50.0) / 10.0
        assert lib.fc_corr2_sample_pairs(
            0, 0, 0, 0.1, 5.0, 10, bs, 0.1, 0.0, -1e30, 1e30, 0.0, 0.0, 0.0,
            h, h, 0.2, 1.0, 1, 42, None, None, None, -1,
        ) == -2
        assert lib.fc_corr2_sample_pairs(
            0, 0, 0, 0.1, 5.0, 10, bs, 0.1, 0.0, -1e30, 1e30, 0.0, 0.0, 0.0,
            h, h, 0.2, 1.0, 1, 42, None, None, None, 0,
        ) >= 0
        assert lib.fc_corr2_sample_pairs(
            0, 0, 0, 0.1, 5.0, 10, bs, 0.1, 0.0, -1e30, 1e30, 0.0, 0.0, 0.0,
            h, h, 0.2, 1.0, 1, 42, None, None, None, 5,
        ) == -2

        assert lib.fc_field_free(h) == 0

    for _ in range(25):
        one_round()
    rss0 = _rss_kib()
    for _ in range(200):
        one_round()
    rss1 = _rss_kib()
    if rss0 > 0 and rss1 > 0:
        assert rss1 - rss0 == 0, f"Unexpected RSS growth on error-path tight loop: {rss1 - rss0} KiB"


def test_resolve_lib_path_ifx_and_flang_aliases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """ifx and flang compiler names resolve to libfcorr_cpu_gfortran.so."""
    monkeypatch.setenv("FCORR_ROOT", str(tmp_path))
    expected = (tmp_path / "build" / "libfcorr_cpu_gfortran.so").resolve()
    assert fcorr.resolve_lib_path(device="cpu", compiler="ifx") == expected
    assert fcorr.resolve_lib_path(device="cpu", compiler="flang") == expected


def test_build_files_compatibility_hygiene():
    """Verify Makefile & run_smoke.sh compatibility guards remain intact."""
    makefile_text = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "-no-fma" in makefile_text
    assert "-syntax-only" in makefile_text
    assert "cc75,cc80,cc86,cc89,cc90" in makefile_text
    assert "cc70," not in makefile_text

    smoke_text = (ROOT / "tests" / "smoke" / "run_smoke.sh").read_text(encoding="utf-8")
    assert "cc75,cc80,cc86,cc89,cc90" in smoke_text
    assert "cc70," not in smoke_text
    assert '-module "${BUILD_DIR}"' in smoke_text
