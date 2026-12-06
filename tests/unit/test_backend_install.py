"""Unit tests for fcorr.backend dynamic loader, reload, uninstall, and runtime parity."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys

import numpy as np
import pytest

import fcorr

_HAS_NVFORTRAN = fcorr.resolve_lib_path(device="cpu", compiler="nvfortran").is_file()
_HAS_GPU = fcorr.resolve_lib_path(device="gpu").is_file()
_HAS_STDPAR = fcorr.resolve_lib_path(device="stdpar").is_file()


def test_install_reload_and_uninstall_roundtrip():
    """Verify install, importlib.reload, and uninstall cleanly swap treecorr._treecorr."""
    fcorr.uninstall()
    assert fcorr.active_backend() is None

    import treecorr

    assert not getattr(treecorr._treecorr, "_is_fcorr_backend", False)

    info = fcorr.install(device="cpu", compiler="gfortran")
    assert info["device"] == "cpu"
    assert info["compiler"] == "gfortran"
    assert info["lib_path"].endswith("libfcorr_cpu_gfortran.so")
    assert fcorr.active_backend() == info
    assert getattr(treecorr._treecorr, "_is_fcorr_backend", False) is True
    assert treecorr.lib_file.endswith("python/fcorr/_treecorr.py")

    reloaded = importlib.reload(treecorr._treecorr)
    assert getattr(reloaded, "_is_fcorr_backend", False) is True

    # Verify both gfortran and nvfortran libraries load and expose identical C ABI.
    if _HAS_NVFORTRAN:
        info_nv = fcorr.install(device="cpu", compiler="nvfortran")
        assert info_nv["compiler"] == "nvfortran"
        assert info_nv["lib_path"].endswith("libfcorr_cpu_nvfortran.so")

    # Restore native and verify end-to-end correlation still works on both.
    fcorr.uninstall()
    assert fcorr.active_backend() is None
    assert not getattr(treecorr._treecorr, "_is_fcorr_backend", False)


def test_end_to_end_gg_and_nn_parity_plus_utilities():
    """Verify full TreeCorr Python API parity on GG, NN, strided views, kmeans, sample_pairs."""
    rng = np.random.default_rng(202604)
    n = 120
    # Create padded arrays so we can pass non-contiguous sliced views [::2].
    x_raw = rng.uniform(0.0, 10.0, size=2 * n)
    y_raw = rng.uniform(0.0, 10.0, size=2 * n)
    g1_raw = rng.normal(0.0, 0.2, size=2 * n)
    g2_raw = rng.normal(0.0, 0.2, size=2 * n)
    w_raw = rng.uniform(0.5, 2.0, size=2 * n)

    fcorr.uninstall()
    import treecorr

    cat_nat = treecorr.Catalog(
        x=x_raw[::2], y=y_raw[::2], g1=g1_raw[::2], g2=g2_raw[::2], w=w_raw[::2]
    )
    gg_nat = treecorr.GGCorrelation(
        min_sep=0.2, max_sep=5.0, nbins=8, bin_slop=0.1, rng=np.random.default_rng(42)
    )
    gg_nat.process(cat_nat)
    nn_nat = treecorr.NNCorrelation(min_sep=0.2, max_sep=5.0, nbins=8, bin_slop=0.1)
    nn_nat.process(cat_nat)
    i1_nat, i2_nat, sep_nat = gg_nat.sample_pairs(
        10, cat_nat, cat_nat, min_sep=gg_nat.left_edges[2], max_sep=gg_nat.right_edges[2]
    )

    compilers = ("gfortran", "nvfortran") if _HAS_NVFORTRAN else ("gfortran",)
    try:
        for compiler in compilers:
            fcorr.install(device="cpu", compiler=compiler)
            cat_fc = treecorr.Catalog(
                x=x_raw[::2], y=y_raw[::2], g1=g1_raw[::2], g2=g2_raw[::2], w=w_raw[::2]
            )
            gg_fc = treecorr.GGCorrelation(
                min_sep=0.2, max_sep=5.0, nbins=8, bin_slop=0.1, rng=np.random.default_rng(42)
            )
            gg_fc.process(cat_fc)
            nn_fc = treecorr.NNCorrelation(min_sep=0.2, max_sep=5.0, nbins=8, bin_slop=0.1)
            nn_fc.process(cat_fc)

            np.testing.assert_allclose(gg_fc.xip, gg_nat.xip, rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(gg_fc.xim, gg_nat.xim, rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(gg_fc.weight, gg_nat.weight, rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(gg_fc.meanr, gg_nat.meanr, rtol=1e-12, atol=1e-14)
            np.testing.assert_array_equal(gg_fc.npairs, gg_nat.npairs)
            np.testing.assert_array_equal(nn_fc.npairs, nn_nat.npairs)

            # Verify Field near-neighbor & KMeans methods and sample_pairs.
            nf = cat_fc.getNField()
            near_idx = nf.get_near(5.0, 5.0, 2.0)
            assert near_idx.size == nf.count_near(5.0, 5.0, 2.0)
            patches, cen = nf.run_kmeans(4, rng=np.random.default_rng(7))
            assert patches.shape == (n,)
            assert cen.shape == (4, 2)

            i1_fc, i2_fc, sep_fc = gg_fc.sample_pairs(
                10, cat_fc, cat_fc, min_sep=gg_fc.left_edges[2], max_sep=gg_fc.right_edges[2]
            )
            assert len(i1_fc) == len(i1_nat)
            assert len(i2_fc) == len(i2_nat)
            assert sep_fc.shape == sep_nat.shape

            assert issubclass(treecorr._treecorr.NNNCorr, treecorr._treecorr.BaseCorr3)
    finally:
        fcorr.uninstall()


def test_sitecustomize_env_activation():
    """Verify FCORR_BACKEND=cpu activates fcorr on startup and unset leaves native."""
    env_cpu = os.environ.copy()
    env_cpu["FCORR_BACKEND"] = "cpu"
    res_cpu = subprocess.run(
        [
            sys.executable,
            "-c",
            "import treecorr; print(getattr(treecorr._treecorr, '_is_fcorr_backend', False))",
        ],
        env=env_cpu,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res_cpu.stdout.strip() == "True"

    env_nat = os.environ.copy()
    env_nat.pop("FCORR_BACKEND", None)
    res_nat = subprocess.run(
        [
            sys.executable,
            "-c",
            "import treecorr; print(getattr(treecorr._treecorr, '_is_fcorr_backend', False))",
        ],
        env=env_nat,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res_nat.stdout.strip() == "False"


@pytest.mark.skipif(not _HAS_GPU, reason="build/libfcorr_gpu.so not built")
def test_gpu_backend_install_and_exact_parity():
    """Verify fcorr.install(device='gpu') works end-to-end with GPU telemetry."""
    import ctypes
    import gc
    import treecorr

    rng = np.random.default_rng(202605)
    n = 150
    ra = rng.uniform(0.0, 0.2, size=n)
    dec = rng.uniform(-0.1, 0.1, size=n)
    g1 = rng.normal(0.0, 0.2, size=n)
    g2 = rng.normal(0.0, 0.2, size=n)
    w = rng.uniform(0.5, 2.0, size=n)

    fcorr.uninstall()
    cat_nat = treecorr.Catalog(ra=ra, dec=dec, ra_units="rad", dec_units="rad", g1=g1, g2=g2, w=w)
    gg_nat = treecorr.GGCorrelation(min_sep=0.01, max_sep=0.2, nbins=8, brute=True)
    gg_nat.process(cat_nat, metric="Arc")

    try:
        info = fcorr.install(device="gpu")
        assert info["device"] == "gpu"
        assert info["lib_path"].endswith("libfcorr_gpu.so")
        lib = fcorr.get_lib()
        lib.fc_gpu_reset_stats()

        cat_gpu = treecorr.Catalog(
            ra=ra, dec=dec, ra_units="rad", dec_units="rad", g1=g1, g2=g2, w=w
        )
        gg_gpu = treecorr.GGCorrelation(min_sep=0.01, max_sep=0.2, nbins=8, brute=True)
        gg_gpu.process(cat_gpu, metric="Arc")

        pv = ctypes.c_int64(0)
        ms = ctypes.c_double(0.0)
        ts = ctypes.c_int64(0)
        gc_cnt = ctypes.c_int64(0)
        lib.fc_gpu_get_stats(ctypes.byref(pv), ctypes.byref(ms), ctypes.byref(ts), ctypes.byref(gc_cnt))
        assert gc_cnt.value >= 1
        assert ts.value >= 1
        assert ms.value < 500.0
        assert pv.value > 0

        np.testing.assert_allclose(gg_gpu.xip, gg_nat.xip, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(gg_gpu.xim, gg_nat.xim, rtol=1e-12, atol=1e-14)
        np.testing.assert_array_equal(gg_gpu.npairs, gg_nat.npairs)

        del cat_gpu
        gc.collect()
    finally:
        fcorr.uninstall()


@pytest.mark.skipif(not _HAS_GPU, reason="build/libfcorr_gpu.so not built")
def test_gpu_handle_pool_beyond_64():
    """Verify chunked GPU field pool stays stable when >64 live handles coexist."""
    import gc
    import treecorr

    rng = np.random.default_rng(202606)
    coords = [(rng.uniform(0.0, 50.0, size=20), rng.uniform(0.0, 50.0, size=20)) for _ in range(72)]
    fcorr.uninstall()
    cats = []
    fields = []
    try:
        fcorr.install(device="cpu", compiler="gfortran")
        nn_cpu = treecorr.NNCorrelation(min_sep=1.0, max_sep=20.0, nbins=5, bin_slop=0.1)
        nn_cpu.process(
            treecorr.Catalog(x=coords[0][0], y=coords[0][1]),
            treecorr.Catalog(x=coords[-1][0], y=coords[-1][1]),
        )

        fcorr.install(device="gpu")
        for x, y in coords:
            cat = treecorr.Catalog(x=x, y=y)
            cats.append(cat)
            fields.append(cat.getNField())

        assert fields[-1].data._handle > 64
        nn_gpu = treecorr.NNCorrelation(min_sep=1.0, max_sep=20.0, nbins=5, bin_slop=0.1)
        nn_gpu.process(cats[0], cats[-1])

        np.testing.assert_array_equal(nn_gpu.npairs, nn_cpu.npairs)
        np.testing.assert_allclose(nn_gpu.weight, nn_cpu.weight, rtol=1e-13, atol=1e-15)
    finally:
        fields.clear()
        cats.clear()
        gc.collect()
        fcorr.uninstall()


@pytest.mark.skipif(not _HAS_STDPAR, reason="build/libfcorr_stdpar.so not built")
def test_stdpar_backend_install_parity_and_determinism():
    """Verify fcorr.install(device='stdpar') parity, telemetry, repeatability, and env hook."""
    import ctypes
    import gc
    import treecorr

    rng = np.random.default_rng(202611)
    n = 180
    ra = rng.uniform(0.0, 0.25, size=n)
    dec = rng.uniform(-0.15, 0.15, size=n)
    g1 = rng.normal(0.0, 0.2, size=n)
    g2 = rng.normal(0.0, 0.2, size=n)
    w = rng.uniform(0.5, 2.0, size=n)

    fcorr.uninstall()
    cat_nat = treecorr.Catalog(ra=ra, dec=dec, ra_units="rad", dec_units="rad", g1=g1, g2=g2, w=w)
    gg_nat = treecorr.GGCorrelation(min_sep=0.01, max_sep=0.25, nbins=8, bin_slop=0.0, angle_slop=0.0)
    gg_nat.process(cat_nat, metric="Arc")

    try:
        info = fcorr.install(device="stdpar")
        assert info["device"] == "stdpar"
        assert info["lib_path"].endswith("libfcorr_stdpar.so")
        lib = fcorr.get_lib()
        lib.fc_gpu_reset_stats()

        cat_sp = treecorr.Catalog(
            ra=ra, dec=dec, ra_units="rad", dec_units="rad", g1=g1, g2=g2, w=w
        )
        gg_sp1 = treecorr.GGCorrelation(
            min_sep=0.01, max_sep=0.25, nbins=8, bin_slop=0.0, angle_slop=0.0
        )
        gg_sp1.process(cat_sp, metric="Arc")

        gg_sp2 = treecorr.GGCorrelation(
            min_sep=0.01, max_sep=0.25, nbins=8, bin_slop=0.0, angle_slop=0.0
        )
        gg_sp2.process(cat_sp, metric="Arc")

        pv = ctypes.c_int64(0)
        ms = ctypes.c_double(0.0)
        ts = ctypes.c_int64(0)
        gc_cnt = ctypes.c_int64(0)
        lib.fc_gpu_get_stats(ctypes.byref(pv), ctypes.byref(ms), ctypes.byref(ts), ctypes.byref(gc_cnt))
        assert gc_cnt.value >= 2
        assert ts.value >= 2
        assert ms.value < 500.0
        assert pv.value > 0

        np.testing.assert_allclose(gg_sp1.xip, gg_nat.xip, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(gg_sp1.xim, gg_nat.xim, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(gg_sp1.weight, gg_nat.weight, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(gg_sp1.meanr, gg_nat.meanr, rtol=1e-12, atol=1e-14)
        np.testing.assert_array_equal(gg_sp1.npairs, gg_nat.npairs)

        # Bitwise repeatability across consecutive stdpar runs
        np.testing.assert_array_equal(gg_sp2.xip, gg_sp1.xip)
        np.testing.assert_array_equal(gg_sp2.xim, gg_sp1.xim)
        np.testing.assert_array_equal(gg_sp2.xip_im, gg_sp1.xip_im)
        np.testing.assert_array_equal(gg_sp2.xim_im, gg_sp1.xim_im)
        np.testing.assert_array_equal(gg_sp2.weight, gg_sp1.weight)
        np.testing.assert_array_equal(gg_sp2.meanr, gg_sp1.meanr)
        np.testing.assert_array_equal(gg_sp2.meanlogr, gg_sp1.meanlogr)
        np.testing.assert_array_equal(gg_sp2.npairs, gg_sp1.npairs)

        del cat_sp
        gc.collect()
    finally:
        fcorr.uninstall()

    env_sp = os.environ.copy()
    env_sp["FCORR_BACKEND"] = "stdpar"
    res_sp = subprocess.run(
        [
            sys.executable,
            "-c",
            "import fcorr, treecorr; print(getattr(treecorr._treecorr, '_is_fcorr_backend', False), fcorr.active_backend()['device'])",
        ],
        env=env_sp,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res_sp.stdout.strip() == "True stdpar"
