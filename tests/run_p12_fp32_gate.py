"""Gate P12.3: Opt-in mixed-precision (precision='fp32') accuracy gate and fp64 restore."""

from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import treecorr

import fcorr
from fcorr.backend import get_lib


def _gpu_stats() -> tuple[float, int, float]:
    lib = get_lib()
    pv = ctypes.c_int64(0)
    ms = ctypes.c_double(0.0)
    ts = ctypes.c_int64(0)
    gc_cnt = ctypes.c_int64(0)
    lib.fc_gpu_get_stats(ctypes.byref(pv), ctypes.byref(ms), ctypes.byref(ts), ctypes.byref(gc_cnt))
    return float(ms.value), int(ts.value), float(pv.value) / (1024.0 * 1024.0)


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)
    if np.iscomplexobj(a_arr) or np.iscomplexobj(b_arr):
        a_arr = np.concatenate([np.real(a_arr).ravel(), np.imag(a_arr).ravel()])
        b_arr = np.concatenate([np.real(b_arr).ravel(), np.imag(b_arr).ravel()])
    denom = float(np.max(np.abs(b_arr)))
    if denom == 0.0:
        return float(np.max(np.abs(a_arr - b_arr)))
    return float(np.max(np.abs(a_arr - b_arr)) / denom)


def _check_arrays(ref: Any, cand: Any, keys: list[str]) -> tuple[float, dict[str, float]]:
    errs: dict[str, float] = {}
    worst = 0.0
    for k in keys:
        v_ref = getattr(ref, k)
        v_cand = getattr(cand, k)
        if v_ref is None or v_cand is None:
            continue
        r = _rel_err(v_cand, v_ref)
        errs[k] = r
        if r > worst:
            worst = r
    return worst, errs


def main() -> int:
    rng = np.random.default_rng(20261205)
    results: list[dict[str, Any]] = []

    # 1. 2-pt 100k spherical & flat {NN, NG, GG} tree + exact
    n2 = 100_000
    ra = rng.uniform(10.0, 30.0, n2)
    dec = np.rad2deg(np.arcsin(rng.uniform(np.sin(np.deg2rad(-10.0)), np.sin(np.deg2rad(10.0)), n2)))
    x2 = rng.uniform(0.0, 20.0, n2)
    y2 = rng.uniform(0.0, 20.0, n2)
    # Coherent halo+wave E/B shear fields so xip, xim, xip_im, xim_im all have O(1e-3..1e-2) signal
    dx_c = (ra - 20.0)
    dy_c = (dec - 0.0)
    r2_c = dx_c * dx_c + dy_c * dy_c + 0.01
    g1_ng = -0.2 * (dx_c * dx_c - dy_c * dy_c) / r2_c + 0.1 * (2.0 * dx_c * dy_c) / r2_c
    g2_ng = -0.2 * (2.0 * dx_c * dy_c) / r2_c - 0.1 * (dx_c * dx_c - dy_c * dy_c) / r2_c
    g1 = 0.15 * np.cos(0.3 * ra + 0.2 * dec) + 0.6 * g1_ng + 0.05 * rng.normal(0.0, 0.2, n2)
    g2 = 0.15 * np.sin(0.3 * ra + 0.2 * dec) + 0.6 * g2_ng + 0.05 * rng.normal(0.0, 0.2, n2)
    w2 = 1.0 + 0.5 * np.exp(-r2_c / 4.0)

    n_lens = 20_000
    ra_lens = 20.0 + rng.normal(0.0, 0.02, n_lens)
    dec_lens = 0.0 + rng.normal(0.0, 0.02, n_lens)
    sph_cat = treecorr.Catalog(ra=ra, dec=dec, ra_units="deg", dec_units="deg", g1=g1, g2=g2, w=w2)
    sph_cat_ng_l = treecorr.Catalog(ra=ra_lens, dec=dec_lens, ra_units="deg", dec_units="deg", w=np.ones(n_lens))
    sph_cat_ng_s = treecorr.Catalog(ra=ra, dec=dec, ra_units="deg", dec_units="deg", g1=g1_ng, g2=g2_ng, w=w2)

    dx_f = x2 - 10.0
    dy_f = y2 - 10.0
    r2_f = dx_f * dx_f + dy_f * dy_f + 0.01
    g1_f_ng = -0.2 * (dx_f * dx_f - dy_f * dy_f) / r2_f + 0.1 * (2.0 * dx_f * dy_f) / r2_f
    g2_f_ng = -0.2 * (2.0 * dx_f * dy_f) / r2_f - 0.1 * (dx_f * dx_f - dy_f * dy_f) / r2_f
    g1_f = 0.15 * np.cos(0.3 * x2 + 0.2 * y2) + 0.6 * g1_f_ng + 0.05 * rng.normal(0.0, 0.2, n2)
    g2_f = 0.15 * np.sin(0.3 * x2 + 0.2 * y2) + 0.6 * g2_f_ng + 0.05 * rng.normal(0.0, 0.2, n2)
    w2_f = 1.0 + 0.5 * np.exp(-r2_f / 4.0)
    flat_cat = treecorr.Catalog(x=x2, y=y2, g1=g1_f, g2=g2_f, w=w2_f)
    flat_cat_ng_l = treecorr.Catalog(x=10.0 + rng.normal(0.0, 0.02, n_lens), y=10.0 + rng.normal(0.0, 0.02, n_lens), w=np.ones(n_lens))
    flat_cat_ng_s = treecorr.Catalog(x=x2, y=y2, g1=g1_f_ng, g2=g2_f_ng, w=w2_f)

    n2_ex = 20_000
    sph_cat_ex = treecorr.Catalog(
        ra=ra[:n2_ex], dec=dec[:n2_ex], ra_units="deg", dec_units="deg",
        g1=g1[:n2_ex], g2=g2[:n2_ex], w=w2[:n2_ex],
    )
    sph_cat_ng_l_ex = treecorr.Catalog(ra=ra_lens[:4000], dec=dec_lens[:4000], ra_units="deg", dec_units="deg", w=np.ones(4000))
    sph_cat_ng_s_ex = treecorr.Catalog(
        ra=ra[:n2_ex], dec=dec[:n2_ex], ra_units="deg", dec_units="deg",
        g1=g1_ng[:n2_ex], g2=g2_ng[:n2_ex], w=w2[:n2_ex],
    )
    flat_cat_ex = treecorr.Catalog(x=x2[:n2_ex], y=y2[:n2_ex], g1=g1_f[:n2_ex], g2=g2_f[:n2_ex], w=w2_f[:n2_ex])
    flat_cat_ng_l_ex = treecorr.Catalog(x=flat_cat_ng_l.x[:4000], y=flat_cat_ng_l.y[:4000], w=np.ones(4000))
    flat_cat_ng_s_ex = treecorr.Catalog(
        x=x2[:n2_ex], y=y2[:n2_ex],
        g1=g1_f_ng[:n2_ex], g2=g2_f_ng[:n2_ex], w=w2_f[:n2_ex],
    )

    two_pt_specs = []
    for geom, cat_t, cat_ng_lt, cat_ng_st, cat_e, cat_ng_le, cat_ng_se, u_kw in [
        ("sph", sph_cat, sph_cat_ng_l, sph_cat_ng_s, sph_cat_ex, sph_cat_ng_l_ex, sph_cat_ng_s_ex,
         {"min_sep": 0.5, "max_sep": 100.0, "nbins": 20, "sep_units": "arcmin"}),
        ("flat", flat_cat, flat_cat_ng_l, flat_cat_ng_s, flat_cat_ex, flat_cat_ng_l_ex, flat_cat_ng_s_ex,
         {"min_sep": 0.05, "max_sep": 2.5, "nbins": 20}),
    ]:
        for ctype, cls, keys, ct, ce in [
            ("NN", treecorr.NNCorrelation, ["weight", "meanr", "meanlogr", "npairs"], (cat_t,), (cat_e,)),
            ("NG", treecorr.NGCorrelation, ["xi", "xi_im", "weight", "meanr", "meanlogr", "npairs"], (cat_ng_lt, cat_ng_st), (cat_ng_le, cat_ng_se)),
            ("GG", treecorr.GGCorrelation, ["xip", "xim", "xip_im", "xim_im", "weight", "meanr", "meanlogr", "npairs"], (cat_t,), (cat_e,)),
        ]:
            kw_tree = dict(u_kw, bin_slop=0.1, angle_slop=0.1)
            two_pt_specs.append((f"2pt_{geom}_{ctype}_tree_100k", cls, kw_tree, ct, keys))
            kw_ex = dict(u_kw, bin_slop=0.0, brute=True)
            two_pt_specs.append((f"2pt_{geom}_{ctype}_exact_20k", cls, kw_ex, ce, keys))

    fcorr.install(device="gpu", precision="fp64")
    try:
        lib = get_lib()
        for name, cls, kw, cats, keys in two_pt_specs:
            fcorr.set_gpu_precision("fp64")
            c64 = cls(**kw)
            c64.process(*cats)

            fcorr.set_gpu_precision("fp32")
            lib.fc_gpu_reset_stats()
            c32 = cls(**kw)
            c32.process(*cats)
            ms, sl, vram = _gpu_stats()
            worst, errs = _check_arrays(c64, c32, keys)
            assert worst <= 1e-5, f"{name} fp32 rel_err={worst:.3e} > 1e-5 ({errs})"
            assert ms < 500.0, f"{name} max_slice_ms={ms:.3f} >= 500"
            results.append({"case": name, "worst_rel": worst, "max_slice_ms": ms, "slices": sl, "vram_mib": vram})
            print(f"[PASS] {name:26s} worst_rel={worst:.3e} max_slice={ms:.2f}ms", flush=True)

        # 2. All 6 3-pt LogRUV / LogSAS cases (plus LogSAS algo='multipole')
        n3 = 700
        x3 = rng.uniform(0.0, 10.0, n3)
        y3 = rng.uniform(0.0, 10.0, n3)
        z3 = rng.uniform(0.0, 10.0, n3)
        ra3 = rng.uniform(0.0, 10.0, n3)
        dec3 = rng.uniform(-5.0, 5.0, n3)
        k3 = 0.5 * np.cos(0.4 * x3 + 0.3 * y3) + 0.1 * rng.normal(0.0, 0.5, n3)
        g1_3 = 0.15 + 0.15 * np.cos(0.4 * x3 - 0.3 * y3) + 0.05 * rng.normal(0.0, 0.2, n3)
        g2_3 = 0.08 + 0.15 * np.sin(0.4 * x3 - 0.3 * y3) + 0.05 * rng.normal(0.0, 0.2, n3)
        g1_3s = 0.15 + 0.15 * np.cos(0.4 * ra3 - 0.3 * dec3) + 0.05 * rng.normal(0.0, 0.2, n3)
        g2_3s = 0.08 + 0.15 * np.sin(0.4 * ra3 - 0.3 * dec3) + 0.05 * rng.normal(0.0, 0.2, n3)
        w3 = rng.uniform(0.5, 1.5, n3)

        cat3_3d = treecorr.Catalog(x=x3, y=y3, z=z3, w=w3)
        cat3_flat = treecorr.Catalog(x=x3, y=y3, k=k3, g1=g1_3, g2=g2_3, w=w3)
        cat3_sph = treecorr.Catalog(ra=ra3, dec=dec3, ra_units="deg", dec_units="deg", g1=g1_3s, g2=g2_3s, w=w3)

        sas_kw = dict(min_sep=0.5, max_sep=4.0, nbins=4, nphi_bins=6, bin_type="LogSAS")
        sas_sph_kw = dict(min_sep=0.2, max_sep=2.0, nbins=4, nphi_bins=6, sep_units="deg", bin_type="LogSAS")
        ruv_kw = dict(min_sep=0.5, max_sep=4.0, nbins=4, min_u=0.2, max_u=0.8, nubins=4, min_v=0.0, max_v=0.6, nvbins=4, bin_type="LogRUV")
        ruv_sph_kw = dict(min_sep=0.2, max_sep=2.0, nbins=4, min_u=0.2, max_u=0.8, nubins=4, min_v=0.0, max_v=0.6, nvbins=4, sep_units="deg", bin_type="LogRUV")

        three_pt_specs = [
            ("logsas_nnn_3d_euc", treecorr.NNNCorrelation, sas_kw, (cat3_3d,), "Euclidean", "triangle", ["weight", "meand1", "meand2", "meand3", "ntri"]),
            ("logsas_ggg_flat_euc", treecorr.GGGCorrelation, sas_kw, (cat3_flat,), "Euclidean", "triangle", ["gam0", "gam1", "gam2", "gam3", "weight", "meand1", "meand2", "meand3", "ntri"]),
            ("logsas_ggg_sph_arc", treecorr.GGGCorrelation, sas_sph_kw, (cat3_sph,), "Arc", "triangle", ["gam0", "gam1", "gam2", "gam3", "weight", "meand1", "meand2", "meand3", "ntri"]),
            ("logsas_mp_ggg_flat_euc", treecorr.GGGCorrelation, sas_kw, (cat3_flat,), "Euclidean", "multipole", ["gam0", "gam1", "gam2", "gam3", "weight", "meand2", "meand3", "ntri"]),
            ("logsas_mp_ggg_sph_arc", treecorr.GGGCorrelation, sas_sph_kw, (cat3_sph,), "Arc", "multipole", ["gam0", "gam1", "gam2", "gam3", "weight", "meand2", "meand3", "ntri"]),
            ("logruv_ggg_flat_euc", treecorr.GGGCorrelation, ruv_kw, (cat3_flat,), "Euclidean", None, ["gam0", "gam1", "gam2", "gam3", "weight", "meand1", "meand2", "meand3", "ntri"]),
            ("logruv_kgg_cross_flat_euc", treecorr.KGGCorrelation, ruv_kw, (cat3_flat, cat3_flat), "Euclidean", None, ["gam0", "gam1", "gam2", "gam3", "weight", "meand1", "meand2", "meand3", "ntri"]),
            ("logruv_nnn_sph_arc", treecorr.NNNCorrelation, ruv_sph_kw, (cat3_sph,), "Arc", None, ["weight", "meand1", "meand2", "meand3", "ntri"]),
        ]

        for name, cls, kw, cats, metric, algo, keys in three_pt_specs:
            p_kw = {"metric": metric}
            if algo is not None:
                p_kw["algo"] = algo
            fcorr.set_gpu_precision("fp64")
            c64 = cls(**kw)
            c64.process(*cats, **p_kw)

            fcorr.set_gpu_precision("fp32")
            lib.fc_gpu_reset_stats()
            c32 = cls(**kw)
            c32.process(*cats, **p_kw)
            ms, sl, vram = _gpu_stats()
            worst, errs = _check_arrays(c64, c32, keys)
            assert worst <= 1e-5, f"{name} fp32 rel_err={worst:.3e} > 1e-5 ({errs})"
            assert ms < 500.0, f"{name} max_slice_ms={ms:.3f} >= 500"
            results.append({"case": name, "worst_rel": worst, "max_slice_ms": ms, "slices": sl, "vram_mib": vram})
            print(f"[PASS] {name:26s} worst_rel={worst:.3e} max_slice={ms:.2f}ms", flush=True)

        # 3. 3-pt LogMultipole {NNN, GGG}
        n_mp = 3000
        xm = rng.uniform(0.0, 20.0, n_mp)
        ym = rng.uniform(0.0, 20.0, n_mp)
        cat_mp = treecorr.Catalog(
            x=xm,
            y=ym,
            g1=0.2 * np.cos(0.3 * xm + 0.2 * ym) + 0.05 * rng.normal(0.0, 0.2, n_mp),
            g2=0.2 * np.sin(0.3 * xm + 0.2 * ym) + 0.05 * rng.normal(0.0, 0.2, n_mp),
            w=rng.uniform(0.5, 1.5, n_mp),
        )
        mp_kw = dict(min_sep=0.2, max_sep=4.0, nbins=10, max_n=10, bin_type="LogMultipole")
        mp_kw50 = dict(min_sep=0.2, max_sep=4.0, nbins=10, max_n=50, bin_type="LogMultipole")
        for name, cls, kw_m, keys in [
            ("logmp_nnn_3k_n10", treecorr.NNNCorrelation, mp_kw, ["weight", "meand2", "meand3", "ntri"]),
            ("logmp_ggg_3k_n10", treecorr.GGGCorrelation, mp_kw, ["gam0", "gam1", "gam2", "gam3", "weight", "meand2", "meand3", "ntri"]),
            ("logmp_ggg_3k_n50", treecorr.GGGCorrelation, mp_kw50, ["gam0", "gam1", "gam2", "gam3", "weight", "meand2", "meand3", "ntri"]),
        ]:
            fcorr.set_gpu_precision("fp64")
            c64 = cls(**kw_m); c64.process(cat_mp)
            fcorr.set_gpu_precision("fp32")
            lib.fc_gpu_reset_stats()
            c32 = cls(**kw_m); c32.process(cat_mp)
            ms, sl, vram = _gpu_stats()
            worst, errs = _check_arrays(c64, c32, keys)
            assert worst <= 1e-5, f"{name} fp32 rel_err={worst:.3e} > 1e-5 ({errs})"
            assert ms < 500.0, f"{name} max_slice_ms={ms:.3f} >= 500"
            results.append({"case": name, "worst_rel": worst, "max_slice_ms": ms, "slices": sl, "vram_mib": vram})
            print(f"[PASS] {name:26s} worst_rel={worst:.3e} max_slice={ms:.2f}ms", flush=True)

        # 4. Clean in-process switch back to fp64 -> rtol <= 1e-12 vs CPU
        fcorr.set_gpu_precision("fp64")
        assert fcorr.get_gpu_precision() == "fp64"
        g_restore_2 = treecorr.GGCorrelation(min_sep=0.5, max_sep=100.0, nbins=20, sep_units="arcmin", bin_slop=0.1)
        g_restore_2.process(sph_cat_ex, metric="Euclidean")
        g_restore_3 = treecorr.GGGCorrelation(**mp_kw)
        g_restore_3.process(cat_mp)
    finally:
        fcorr.uninstall()

    fcorr.install(device="cpu", compiler="gfortran")
    try:
        c_ref_2 = treecorr.GGCorrelation(min_sep=0.5, max_sep=100.0, nbins=20, sep_units="arcmin", bin_slop=0.1)
        c_ref_2.process(
            treecorr.Catalog(ra=ra[:n2_ex], dec=dec[:n2_ex], ra_units="deg", dec_units="deg", g1=g1[:n2_ex], g2=g2[:n2_ex], w=w2[:n2_ex]),
            metric="Euclidean",
        )
        c_ref_3 = treecorr.GGGCorrelation(**mp_kw)
        c_ref_3.process(treecorr.Catalog(x=cat_mp.x, y=cat_mp.y, g1=cat_mp.g1, g2=cat_mp.g2, w=cat_mp.w))
        r2, _ = _check_arrays(c_ref_2, g_restore_2, ["xip", "xim", "weight", "npairs"])
        r3, _ = _check_arrays(c_ref_3, g_restore_3, ["gam0", "gam1", "gam2", "gam3", "weight", "ntri"])
        assert r2 <= 1e-12, f"restore 2pt rtol={r2:.3e} > 1e-12"
        assert r3 <= 1e-12, f"restore 3pt rtol={r3:.3e} > 1e-12"
        print(f"[PASS] fp64_restore 2pt_rel={r2:.3e} 3pt_rel={r3:.3e}", flush=True)
    finally:
        fcorr.uninstall()

    out = {"passed": len(results), "results": results, "restore_2pt_rel": r2, "restore_3pt_rel": r3}
    Path("/tmp/p12_fp32_gate.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Gate P12.3 PASS: {len(results)}/{len(results)} workloads within rtol <= 1e-5 and max_slice < 500ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
