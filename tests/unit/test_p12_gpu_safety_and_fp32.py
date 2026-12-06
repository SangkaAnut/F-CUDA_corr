"""P12 GPU safety, determinism, and mixed-precision fp32/fp64 tests."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import fcorr
from fcorr.backend import _configure_capi, get_lib

ROOT = Path(__file__).resolve().parents[2]
GPU_LIB = ROOT / "build" / "libfcorr_gpu.so"

pytestmark = pytest.mark.skipif(not GPU_LIB.is_file(), reason="build/libfcorr_gpu.so not built")


def _cuda_peek_last_error() -> int:
    for name in ("libcudart.so", "libcudart.so.13", "libcudart.so.12"):
        try:
            rt = ctypes.CDLL(name)
            rt.cudaPeekAtLastError.restype = ctypes.c_int32
            return int(rt.cudaPeekAtLastError())
        except OSError:
            continue
    return 0


def test_s4_01a_nbins0_returns_negative_rc_clean_cuda():
    lib = _configure_capi(ctypes.CDLL(str(ROOT / "build" / "libfcorr_gpu.so")))
    n = 16
    rng = np.random.default_rng(1)
    x = np.ascontiguousarray(rng.uniform(0.0, 1.0, n), dtype=np.float64)
    y = np.ascontiguousarray(rng.uniform(0.0, 1.0, n), dtype=np.float64)
    z = np.zeros(n, dtype=np.float64)
    w = np.ones(n, dtype=np.float32)
    zero_f32 = np.zeros(n, dtype=np.float32)
    h = lib.fc_field_create(
        0, 1, n,
        x.ctypes.data, y.ctypes.data, z.ctypes.data, 0,
        zero_f32.ctypes.data, zero_f32.ctypes.data, 0, 0,
        w.ctypes.data, zero_f32.ctypes.data, 0,
        0.0, 0.0, 2, 0, 0, 3, 10,
    )
    assert h > 0
    try:
        out = np.zeros(1, dtype=np.float64)
        p = out.ctypes.data
        rc = lib.fc_corr2_process_auto(
            0, 0, 0.1, 1.0, 0, 0.5, 0.0, 0.0, -1e30, 1e30, 0.0, 0.0, 0.0,
            h, 1, 0, p, p, p, p, p, p, p, p,
        )
        assert rc < 0
        assert _cuda_peek_last_error() == 0
    finally:
        lib.fc_field_free(h)


def test_s4_01b_logmultipole_grid_y_over_65535():
    import treecorr

    rng = np.random.default_rng(42)
    n = 150_000
    x = rng.uniform(0.0, 500.0, n)
    y = rng.uniform(0.0, 500.0, n)

    fcorr.install(device="cpu", compiler="gfortran")
    try:
        cat_c = treecorr.Catalog(x=x, y=y)
        cpu = treecorr.NNNCorrelation(
            min_sep=1e-4, max_sep=1000.0, nbins=2, max_n=1, bin_slop=0.0005,
            bin_type="LogMultipole", min_top=0, max_top=0,
        )
        cpu.process(cat_c)
    finally:
        fcorr.uninstall()

    fcorr.install(device="gpu")
    try:
        lib = get_lib()
        lib.fc_gpu_reset_stats()
        cat_g = treecorr.Catalog(x=x, y=y)
        gpu = treecorr.NNNCorrelation(
            min_sep=1e-4, max_sep=1000.0, nbins=2, max_n=1, bin_slop=0.0005,
            bin_type="LogMultipole", min_top=0, max_top=0,
        )
        gpu.process(cat_g)
        peak_b = ctypes.c_int64()
        max_ms = ctypes.c_double()
        slices = ctypes.c_int64()
        calls = ctypes.c_int64()
        lib.fc_gpu_get_stats(
            ctypes.byref(peak_b), ctypes.byref(max_ms), ctypes.byref(slices), ctypes.byref(calls)
        )
        assert max_ms.value < 500.0
        assert _cuda_peek_last_error() == 0
        np.testing.assert_allclose(gpu.weight, cpu.weight, rtol=1e-12, atol=1e-14)
        np.testing.assert_array_equal(gpu.ntri, cpu.ntri)
    finally:
        fcorr.uninstall()


def test_s4_03_frontier2_98m_seeds():
    import treecorr

    rng = np.random.default_rng(7)
    n = 16_384
    x = rng.uniform(0.0, 100.0, n)
    y = rng.uniform(0.0, 100.0, n)

    fcorr.install(device="cpu", compiler="gfortran")
    try:
        cat_c = treecorr.Catalog(x=x, y=y)
        cpu = treecorr.NNCorrelation(min_sep=1.0, max_sep=20.0, nbins=8, min_top=14, max_top=14)
        cpu.process(cat_c)
    finally:
        fcorr.uninstall()

    fcorr.install(device="gpu")
    try:
        lib = get_lib()
        lib.fc_gpu_reset_stats()
        cat_g = treecorr.Catalog(x=x, y=y)
        gpu = treecorr.NNCorrelation(min_sep=1.0, max_sep=20.0, nbins=8, min_top=14, max_top=14)
        gpu.process(cat_g)
        peak_b = ctypes.c_int64()
        max_ms = ctypes.c_double()
        slices = ctypes.c_int64()
        calls = ctypes.c_int64()
        lib.fc_gpu_get_stats(
            ctypes.byref(peak_b), ctypes.byref(max_ms), ctypes.byref(slices), ctypes.byref(calls)
        )
        assert max_ms.value < 500.0
        np.testing.assert_array_equal(gpu.npairs, cpu.npairs)
        np.testing.assert_allclose(gpu.weight, cpu.weight, rtol=1e-12, atol=1e-14)
    finally:
        fcorr.uninstall()


def _run_det_subproc(omp_threads: int) -> dict[str, list[float]]:
    code = """
import json, numpy as np, treecorr, fcorr
fcorr.install(device="gpu", deterministic=True)
rng = np.random.default_rng(999)
n = 180
x = rng.uniform(0.0, 10.0, n)
y = rng.uniform(0.0, 10.0, n)
k = rng.normal(0.0, 0.5, n)
g1 = rng.normal(0.0, 0.2, n)
g2 = rng.normal(0.0, 0.2, n)
cat = treecorr.Catalog(x=x, y=y, k=k, g1=g1, g2=g2)
out = {}
for bt in ("LogRUV", "LogSAS_tri", "LogSAS_mp", "LogMultipole"):
    btype = "LogSAS" if bt.startswith("LogSAS") else bt
    kw = dict(min_sep=0.5, max_sep=5.0, nbins=3, bin_type=btype)
    p_kw = {}
    if btype == "LogRUV":
        kw.update(min_u=0.2, max_u=0.8, nubins=3, min_v=0.0, max_v=0.6, nvbins=3)
    elif btype == "LogSAS":
        kw.update(min_phi=0.0, max_phi=np.pi, nphi_bins=4)
        p_kw["algo"] = "triangle" if bt == "LogSAS_tri" else "multipole"
    else:
        kw.update(max_n=3)
    for name, cls in (("nnn", treecorr.NNNCorrelation), ("kkk", treecorr.KKKCorrelation), ("ggg", treecorr.GGGCorrelation)):
        c = cls(**kw)
        c.process(cat, **p_kw)
        if name == "nnn":
            arr = np.concatenate([
                np.asarray(c.ntri, dtype=np.float64).ravel(),
                np.asarray(c.weight, dtype=np.float64).ravel(),
                np.asarray(c.meand2, dtype=np.float64).ravel(),
            ])
        elif name == "kkk":
            arr = np.asarray(c.zeta, dtype=np.float64).ravel()
        else:
            arr = np.concatenate([
                np.asarray(g.real, dtype=np.float64).ravel()
                for g in (c.gam0, c.gam1, c.gam2, c.gam3)
            ] + [
                np.asarray(g.imag, dtype=np.float64).ravel()
                for g in (c.gam0, c.gam1, c.gam2, c.gam3)
            ])
        out[f"{bt}_{name}"] = arr.tolist()
print(json.dumps(out))
"""
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(omp_threads)
    res = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env, capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def test_p12_gpu_deterministic_bitwise_and_omp_invariance():
    r1_a = _run_det_subproc(1)
    r1_b = _run_det_subproc(1)
    r8 = _run_det_subproc(8)
    for k in r1_a:
        a = np.array(r1_a[k], dtype=np.float64)
        b = np.array(r1_b[k], dtype=np.float64)
        c = np.array(r8[k], dtype=np.float64)
        assert np.array_equal(a, b), f"Repeat mismatch on {k}: max diff {np.max(np.abs(a - b))}"
        assert np.array_equal(a, c), f"OMP 1 vs 8 mismatch on {k}: max diff {np.max(np.abs(a - c))}"


def test_p12_fp32_switch_and_fp64_restore():
    import treecorr

    rng = np.random.default_rng(321)
    n = 2000
    ra = rng.uniform(0.0, 5.0, n)
    dec = rng.uniform(-2.0, 2.0, n)
    g1 = rng.normal(0.0, 0.2, n)
    g2 = rng.normal(0.0, 0.2, n)

    fcorr.install(device="cpu", compiler="gfortran")
    try:
        cat_c = treecorr.Catalog(ra=ra, dec=dec, ra_units="deg", dec_units="deg", g1=g1, g2=g2)
        cpu = treecorr.GGCorrelation(min_sep=0.05, max_sep=2.0, nbins=8, sep_units="deg")
        cpu.process(cat_c)
    finally:
        fcorr.uninstall()

    fcorr.install(device="gpu", precision="fp32")
    try:
        assert fcorr.get_gpu_precision() == "fp32"
        cat_g = treecorr.Catalog(ra=ra, dec=dec, ra_units="deg", dec_units="deg", g1=g1, g2=g2)
        gpu32 = treecorr.GGCorrelation(min_sep=0.05, max_sep=2.0, nbins=8, sep_units="deg")
        gpu32.process(cat_g)
        np.testing.assert_allclose(gpu32.xip, cpu.xip, rtol=1e-5, atol=1e-12)
        np.testing.assert_allclose(gpu32.weight, cpu.weight, rtol=1e-5, atol=1e-12)

        fcorr.set_gpu_precision("fp64")
        assert fcorr.get_gpu_precision() == "fp64"
        gpu64 = treecorr.GGCorrelation(min_sep=0.05, max_sep=2.0, nbins=8, sep_units="deg")
        gpu64.process(cat_g)
        np.testing.assert_allclose(gpu64.xip, cpu.xip, rtol=1e-12, atol=1e-14)
        np.testing.assert_array_equal(gpu64.npairs, cpu.npairs)
    finally:
        fcorr.uninstall()
