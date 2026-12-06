"""Unit tests for CPU core utilities and tree parity vs TreeCorr 5.1.4."""

from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from treecorr import _treecorr as tc

ROOT = Path(__file__).resolve().parents[2]
_NV_LIB = ROOT / "build" / "libfcorr_cpu_nvfortran.so"
LIBS = [
    pytest.param(ROOT / "build" / "libfcorr_cpu_gfortran.so", id="gfortran"),
    pytest.param(
        _NV_LIB,
        id="nvfortran",
        marks=pytest.mark.skipif(
            not _NV_LIB.is_file(), reason="build/libfcorr_cpu_nvfortran.so not built"
        ),
    ),
]


def load_lib(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    c_i32, c_i64, c_f64, c_p = ctypes.c_int32, ctypes.c_int64, ctypes.c_double, ctypes.c_void_p

    lib.fc_set_omp_threads.argtypes = [c_i32]
    lib.fc_set_omp_threads.restype = c_i32
    lib.fc_generate_xyz.argtypes = [c_i64, c_p, c_p, c_p, c_i32, c_p, c_p, c_p]
    lib.fc_quick_assign.argtypes = [c_p, c_i32, c_i32, c_i64, c_p, c_p, c_p, c_p]
    lib.fc_select_patch.argtypes = [c_i32, c_p, c_i32, c_i32, c_i64, c_p, c_p, c_p, c_p]

    lib.fc_field_create.argtypes = [
        c_i32, c_i32, c_i64, c_p, c_p, c_p, c_i32, c_p, c_p, c_i32, c_i32,
        c_p, c_p, c_i32, c_f64, c_f64, c_i32, c_i64, c_i32, c_i32, c_i32,
    ]
    lib.fc_field_create.restype = c_i32
    lib.fc_field_free.argtypes = [c_i32]
    lib.fc_field_free.restype = c_i32
    lib.fc_field_get_nobj.argtypes = [c_i32]
    lib.fc_field_get_nobj.restype = c_i64
    lib.fc_field_get_size.argtypes = [c_i32]
    lib.fc_field_get_size.restype = c_f64
    lib.fc_field_get_ntoplevel.argtypes = [c_i32]
    lib.fc_field_get_ntoplevel.restype = c_i64
    lib.fc_field_get_tree_stats.argtypes = [c_i32, c_p, c_p, c_p, c_p, c_p, c_p, c_p, c_i64]
    lib.fc_field_get_tree_stats.restype = c_i32
    lib.fc_field_count_near.argtypes = [c_i32, c_f64, c_f64, c_f64, c_f64]
    lib.fc_field_count_near.restype = c_i64
    lib.fc_field_get_near.argtypes = [c_i32, c_f64, c_f64, c_f64, c_f64, c_p, c_i64]
    lib.fc_field_get_near.restype = c_i32

    lib.fc_field_kmeans_init_tree.argtypes = [c_i32, c_p, c_i32, c_i64]
    lib.fc_field_kmeans_init_tree.restype = c_i32
    lib.fc_field_kmeans_init_rand.argtypes = [c_i32, c_p, c_i32, c_i64]
    lib.fc_field_kmeans_init_rand.restype = c_i32
    lib.fc_field_kmeans_init_kmpp.argtypes = [c_i32, c_p, c_i32, c_i64]
    lib.fc_field_kmeans_init_kmpp.restype = c_i32
    lib.fc_field_kmeans_run.argtypes = [c_i32, c_p, c_i32, c_i32, c_f64, c_i32]
    lib.fc_field_kmeans_run.restype = c_i32
    lib.fc_field_kmeans_assign.argtypes = [c_i32, c_p, c_i32, c_p, c_i64]
    lib.fc_field_kmeans_assign.restype = c_i32

    lib.fc_corr2_trivially_zero.argtypes = [
        c_i32, c_f64, c_f64, c_i32, c_f64, c_f64, c_f64,
        c_f64, c_f64, c_f64, c_f64, c_f64, c_i32, c_i32,
        c_f64, c_f64, c_f64, c_f64, c_f64, c_f64, c_f64, c_f64,
    ]
    lib.fc_corr2_trivially_zero.restype = c_i32
    lib.fc_corr2_sample_pairs.argtypes = [
        c_i32, c_i32, c_i32, c_f64, c_f64, c_i32, c_f64, c_f64, c_f64,
        c_f64, c_f64, c_f64, c_f64, c_f64, c_i32, c_i32, c_f64, c_f64,
        c_i32, c_i64, c_p, c_p, c_p, c_i64,
    ]
    lib.fc_corr2_sample_pairs.restype = c_i64
    return lib


@pytest.mark.parametrize("lib_path", LIBS)
def test_generate_xyz_and_near_and_tree_stats(lib_path: Path) -> None:
    lib = load_lib(lib_path)
    rng = np.random.default_rng(101)
    n = 300
    ra = rng.uniform(0.0, 2.0 * np.pi, n)
    dec = np.arcsin(rng.uniform(-0.8, 0.8, n))
    r_dist = rng.uniform(10.0, 50.0, n)
    w = rng.uniform(0.5, 2.0, n)

    x_tc = np.empty(n); y_tc = np.empty(n); z_tc = np.empty(n)
    x_fc = np.empty(n); y_fc = np.empty(n); z_fc = np.empty(n)
    tc.GenerateXYZ(x_tc, y_tc, z_tc, ra, dec, r_dist)
    lib.fc_generate_xyz(n, ra.ctypes.data, dec.ctypes.data, r_dist.ctypes.data, 1,
                        x_fc.ctypes.data, y_fc.ctypes.data, z_fc.ctypes.data)
    np.testing.assert_array_equal(x_fc, x_tc)
    np.testing.assert_array_equal(y_fc, y_tc)
    np.testing.assert_array_equal(z_fc, z_tc)

    f_tc = tc.NFieldThreeD(x_tc, y_tc, z_tc, w, np.array([]), 0.1, 5.0, tc.Mean, 0, False, 2, 6)
    h = lib.fc_field_create(0, 2, n, x_fc.ctypes.data, y_fc.ctypes.data, z_fc.ctypes.data, 1,
                            None, None, 0, 0, w.ctypes.data, None, 0, 0.1, 5.0, 2, 0, 0, 2, 6)
    try:
        assert lib.fc_field_get_nobj(h) == f_tc.getNObj()
        assert lib.fc_field_get_size(h) == pytest.approx(f_tc.getSize(), rel=1e-14, abs=0.0)
        assert lib.fc_field_get_ntoplevel(h) == f_tc.getNTopLevel()

        nnodes = ctypes.c_int64(0)
        ntop = ctypes.c_int64(0)
        rc = lib.fc_field_get_tree_stats(h, ctypes.byref(nnodes), ctypes.byref(ntop),
                                         None, None, None, None, None, 0)
        assert rc == 0
        assert ntop.value == f_tc.getNTopLevel()
        assert ntop.value <= nnodes.value <= 2 * n

        qx, qy, qz, qsep = float(x_tc[0]), float(y_tc[0]), float(z_tc[0]), 12.0
        cnt_tc = f_tc.countNear(qx, qy, qz, qsep)
        cnt_fc = lib.fc_field_count_near(h, qx, qy, qz, qsep)
        assert cnt_fc == cnt_tc and cnt_fc > 0

        idx_tc = np.empty(cnt_tc, dtype=np.int64)
        idx_fc = np.empty(cnt_fc, dtype=np.int64)
        f_tc.getNear(qx, qy, qz, qsep, idx_tc)
        lib.fc_field_get_near(h, qx, qy, qz, qsep, idx_fc.ctypes.data, cnt_fc)
        np.testing.assert_array_equal(np.sort(idx_fc), np.sort(idx_tc))
    finally:
        lib.fc_field_free(h)


@pytest.mark.parametrize("lib_path", LIBS)
def test_kmeans_quick_assign_select_patch_and_sample_pairs(lib_path: Path) -> None:
    lib = load_lib(lib_path)
    lib.fc_set_omp_threads(1)
    tc.SetOMPThreads(1)

    rng = np.random.default_rng(202)
    n = 400
    ra = rng.uniform(0.0, 1.0, n)
    dec = rng.uniform(-0.4, 0.4, n)
    w = rng.uniform(0.5, 2.0, n)
    x = np.empty(n); y = np.empty(n); z = np.empty(n)
    tc.GenerateXYZ(x, y, z, ra, dec, np.array([]))

    f_tc = tc.NFieldSphere(x, y, z, w, np.array([]), 0.0, 0.1, tc.Mean, 0, False, 2, 6)
    h = lib.fc_field_create(0, 3, n, x.ctypes.data, y.ctypes.data, z.ctypes.data, 1,
                            None, None, 0, 0, w.ctypes.data, None, 0, 0.0, 0.1, 2, 0, 0, 2, 6)
    try:
        npatch = 6
        seed = 98765
        for method_tc, fn_fc in [
            (f_tc.KMeansInitTree, lib.fc_field_kmeans_init_tree),
            (f_tc.KMeansInitRand, lib.fc_field_kmeans_init_rand),
            (f_tc.KMeansInitKMPP, lib.fc_field_kmeans_init_kmpp),
        ]:
            cen_tc = np.empty((npatch, 3), dtype=np.float64)
            cen_fc = np.empty((npatch, 3), dtype=np.float64)
            method_tc(cen_tc, npatch, seed)
            fn_fc(h, cen_fc.ctypes.data, npatch, seed)
            np.testing.assert_allclose(cen_fc, cen_tc, rtol=1e-13, atol=1e-14)

        for alt in (False, True):
            cen_tc = np.empty((npatch, 3), dtype=np.float64)
            cen_fc = np.empty((npatch, 3), dtype=np.float64)
            f_tc.KMeansInitTree(cen_tc, npatch, seed)
            lib.fc_field_kmeans_init_tree(h, cen_fc.ctypes.data, npatch, seed)
            f_tc.KMeansRun(cen_tc, npatch, 50, 1e-5, alt)
            lib.fc_field_kmeans_run(h, cen_fc.ctypes.data, npatch, 50, 1e-5, 1 if alt else 0)
            np.testing.assert_allclose(cen_fc, cen_tc, rtol=1e-12, atol=1e-13)

            p_tc = np.empty(n, dtype=np.int64)
            p_fc = np.empty(n, dtype=np.int64)
            f_tc.KMeansAssign(cen_tc, npatch, p_tc)
            lib.fc_field_kmeans_assign(h, cen_fc.ctypes.data, npatch, p_fc.ctypes.data, n)
            np.testing.assert_array_equal(p_fc, p_tc)

            qa_tc = np.empty(n, dtype=np.int64)
            qa_fc = np.empty(n, dtype=np.int64)
            tc.QuickAssign(cen_tc, npatch, x, y, z, qa_tc)
            lib.fc_quick_assign(cen_fc.ctypes.data, npatch, 1, n,
                                x.ctypes.data, y.ctypes.data, z.ctypes.data, qa_fc.ctypes.data)
            np.testing.assert_array_equal(qa_fc, qa_tc)

            use_tc = np.empty(n, dtype=np.int64)
            use_fc = np.empty(n, dtype=np.int64)
            tc.SelectPatch(2, cen_tc, npatch, x, y, z, use_tc)
            lib.fc_select_patch(2, cen_fc.ctypes.data, npatch, 1, n,
                                x.ctypes.data, y.ctypes.data, z.ctypes.data, use_fc.ctypes.data)
            np.testing.assert_array_equal(use_fc, use_tc)

        # samplePairs + triviallyZero
        minsep, maxsep, nbins = 0.05, 0.5, 5
        binsize = math.log(maxsep / minsep) / nbins
        arr = lambda: np.zeros(nbins, dtype=np.float64)
        c_tc = tc.NNCorr(tc.Log, minsep, maxsep, nbins, binsize, 0.1 * binsize, 1.0,
                         -sys.float_info.max, sys.float_info.max, 0.0, 0.0, 0.0,
                         np.array([]), np.array([]), np.array([]), np.array([]),
                         arr(), arr(), arr(), arr())
        assert (
            lib.fc_corr2_trivially_zero(0, minsep, maxsep, nbins, binsize, 0.1 * binsize, 1.0,
                                        -sys.float_info.max, sys.float_info.max, 0.0, 0.0, 0.0,
                                        4, 3, 1.0, 0.0, 0.0, 0.05, -1.0, 0.0, 0.0, 0.05)
            == c_tc.triviallyZero(tc.Arc, tc.Sphere, 1.0, 0.0, 0.0, 0.05, -1.0, 0.0, 0.0, 0.05)
        )

        nsamp = 40
        i1_tc = np.empty(nsamp, dtype=np.int64)
        i2_tc = np.empty(nsamp, dtype=np.int64)
        sep_tc = np.empty(nsamp, dtype=np.float64)
        k_tc = c_tc.samplePairs(f_tc, f_tc, 0.1, 0.3, tc.Arc, 54321, i1_tc, i2_tc, sep_tc)

        i1_fc = np.empty(nsamp, dtype=np.int64)
        i2_fc = np.empty(nsamp, dtype=np.int64)
        sep_fc = np.empty(nsamp, dtype=np.float64)
        k_fc = lib.fc_corr2_sample_pairs(
            0, 0, 0, minsep, maxsep, nbins, binsize, 0.1 * binsize, 1.0,
            -sys.float_info.max, sys.float_info.max, 0.0, 0.0, 0.0,
            h, h, 0.1, 0.3, 4, 54321,
            i1_fc.ctypes.data, i2_fc.ctypes.data, sep_fc.ctypes.data, nsamp,
        )
        assert k_fc == k_tc
        m = min(k_tc, nsamp)
        np.testing.assert_array_equal(i1_fc[:m], i1_tc[:m])
        np.testing.assert_array_equal(i2_fc[:m], i2_tc[:m])
        np.testing.assert_allclose(sep_fc[:m], sep_tc[:m], rtol=1e-14, atol=0.0)
    finally:
        lib.fc_field_free(h)
