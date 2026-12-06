"""Phase P12 quiet-machine interleaved GPU vs CPU vs Native TreeCorr benchmark suite.

Measures:
  1. Suite 1: All 6 3-point LogRUV / LogSAS triangle benchmarks
  2. Suite 2: 4 3-point LogMultipole scaling benchmarks (including N=20k nbins=50 max_n=100)
  3. Suite 3: 2-point Spherical {GG, NG, NN} (100k exact, 100k tree, 1M tree, 4M tree)
"""

from __future__ import annotations

import ctypes
import gc
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

import fcorr


def _uptime_str() -> str:
    return subprocess.check_output(["uptime"], text=True).strip()


def _clear_cat_fields(cat: Any) -> None:
    for attr in ("_nfields", "_kfields", "_zfields", "_vfields", "_gfields", "_tfields", "_qfields"):
        d = getattr(cat, attr, None)
        if isinstance(d, dict):
            d.clear()
    gc.collect()


def _install_backend(backend_name: str) -> bool:
    if backend_name.startswith("native"):
        fcorr.uninstall()
        return False
    if backend_name.startswith("fcorr_cpu"):
        fcorr.install(device="cpu", compiler="gfortran")
        return False
    if backend_name == "fcorr_gpu_fp64":
        fcorr.install(device="gpu", precision="fp64")
        return True
    if backend_name == "fcorr_gpu_fp32":
        fcorr.install(device="gpu", precision="fp32")
        return True
    raise ValueError(f"Unknown backend: {backend_name}")


def _gpu_reset(lib: Any, is_gpu: bool) -> None:
    if is_gpu and lib is not None:
        lib.fc_gpu_reset_stats()


def _gpu_read(lib: Any, is_gpu: bool) -> dict[str, Any]:
    if not is_gpu or lib is None:
        return {}
    pv = ctypes.c_int64(0)
    ms = ctypes.c_double(0.0)
    ts = ctypes.c_int64(0)
    gc_cnt = ctypes.c_int64(0)
    lib.fc_gpu_get_stats(ctypes.byref(pv), ctypes.byref(ms), ctypes.byref(ts), ctypes.byref(gc_cnt))
    max_ms = float(ms.value)
    if max_ms >= 500.0:
        raise RuntimeError(f"Watchdog limit exceeded: max_slice_ms={max_ms:.3f} >= 500")
    return {
        "gpu_calls": int(gc_cnt.value),
        "total_slices": int(ts.value),
        "max_slice_ms": round(max_ms, 3),
        "peak_vram_mib": round(float(pv.value) / (1024.0 * 1024.0), 3),
    }


def _backend_threads(backend_name: str) -> int:
    if backend_name.endswith("_4t"):
        return 4
    return 22


def _make_tri3_cats(seed: int = 42) -> dict[str, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    n2k = 2000
    x2k = rng.uniform(0.0, 20.0, n2k)
    y2k = rng.uniform(0.0, 20.0, n2k)
    z2k = rng.uniform(0.0, 20.0, n2k)
    g1_2k = rng.normal(0.0, 0.05, n2k)
    g2_2k = rng.normal(0.0, 0.05, n2k)
    k_2k = rng.normal(0.0, 0.2, n2k)
    w_2k = rng.uniform(0.5, 1.5, n2k)

    n15 = 1500
    ra = rng.uniform(10.0, 25.0, n15)
    dec = rng.uniform(-10.0, 10.0, n15)
    g1_15 = rng.normal(0.0, 0.05, n15)
    g2_15 = rng.normal(0.0, 0.05, n15)
    k_15 = rng.normal(0.0, 0.2, n15)
    w_15 = rng.uniform(0.5, 1.5, n15)
    x15 = rng.uniform(0.0, 20.0, n15)
    y15 = rng.uniform(0.0, 20.0, n15)

    return {
        "3d_2k": dict(x=x2k, y=y2k, z=z2k, g1=g1_2k, g2=g2_2k, k=k_2k, w=w_2k),
        "flat_2k": dict(x=x2k, y=y2k, g1=g1_2k, g2=g2_2k, k=k_2k, w=w_2k),
        "sph_15": dict(ra=ra, dec=dec, ra_units="deg", dec_units="deg", g1=g1_15, g2=g2_15, k=k_15, w=w_15),
        "flat_15": dict(x=x15, y=y15, g1=g1_15, g2=g2_15, k=k_15, w=w_15),
        "flat_15_b": dict(x=x15 + 0.1, y=y15 + 0.1, g1=g1_15 * 0.9, g2=g2_15 * 1.1, k=k_15 * 0.8, w=w_15),
        "flat_15_c": dict(x=x15 + 0.2, y=y15 - 0.1, g1=g1_15 * 1.1, g2=g2_15 * 0.8, k=k_15 * 1.2, w=w_15),
    }


def _run_tri3_once(backend_name: str, spec: dict[str, Any], cat_data: dict[str, dict[str, Any]]) -> dict[str, Any]:
    import treecorr

    is_gpu = _install_backend(backend_name)
    lib = fcorr.get_lib() if not backend_name.startswith("native") else None
    nthreads = _backend_threads(backend_name)

    cats = [treecorr.Catalog(**cat_data[k]) for k in spec["cats"]]
    for c in cats:
        _clear_cat_fields(c)

    cls = getattr(treecorr, spec["cls"])
    corr_kw = dict(spec["corr_kw"], num_threads=nthreads)
    proc_kw = dict(spec["proc_kw"])

    _gpu_reset(lib, is_gpu)
    c1 = cls(**corr_kw)
    t0 = time.perf_counter()
    c1.process(*cats, **proc_kw)
    cold_s = time.perf_counter() - t0
    cold_stats = _gpu_read(lib, is_gpu)

    _gpu_reset(lib, is_gpu)
    c2 = cls(**corr_kw)
    t0 = time.perf_counter()
    c2.process(*cats, **proc_kw)
    warm_s = time.perf_counter() - t0
    warm_stats = _gpu_read(lib, is_gpu)

    ntri_sum = int(round(float(np.sum(c1.ntri))))
    for c in cats:
        _clear_cat_fields(c)
    del cats, c1, c2
    gc.collect()

    out: dict[str, Any] = {"cold_s": cold_s, "warm_s": warm_s, "ntri": ntri_sum}
    out.update({f"cold_{k}": v for k, v in cold_stats.items()})
    out.update({f"warm_{k}": v for k, v in warm_stats.items()})
    return out


def _bench_suite1() -> list[dict[str, Any]]:
    cat_data = _make_tri3_cats(seed=42)
    specs = [
        {
            "name": "logsas_nnn_3d_euc",
            "cls": "NNNCorrelation",
            "cats": ["3d_2k"],
            "corr_kw": dict(min_sep=0.5, max_sep=8.0, nbins=8, min_phi=0.0, max_phi=float(np.pi), nphi_bins=8, bin_type="LogSAS", bin_slop=0.1),
            "proc_kw": dict(metric="Euclidean", algo="triangle"),
            "pre_p12_gpu_warm_s": 24.825,
            "repeats": 2,
        },
        {
            "name": "logsas_ggg_flat_euc",
            "cls": "GGGCorrelation",
            "cats": ["flat_2k"],
            "corr_kw": dict(min_sep=0.5, max_sep=8.0, nbins=8, min_phi=0.0, max_phi=float(np.pi), nphi_bins=8, bin_type="LogSAS", bin_slop=0.1),
            "proc_kw": dict(metric="Euclidean", algo="triangle"),
            "pre_p12_gpu_warm_s": ">84s timeout",
            "repeats": 2,
        },
        {
            "name": "logsas_ggg_sph_arc",
            "cls": "GGGCorrelation",
            "cats": ["sph_15"],
            "corr_kw": dict(min_sep=0.2, max_sep=5.0, sep_units="deg", nbins=8, min_phi=0.0, max_phi=float(np.pi), nphi_bins=8, bin_type="LogSAS", bin_slop=0.1),
            "proc_kw": dict(metric="Arc", algo="triangle"),
            "pre_p12_gpu_warm_s": None,
            "repeats": 2,
        },
        {
            "name": "logruv_ggg_flat_euc",
            "cls": "GGGCorrelation",
            "cats": ["flat_2k"],
            "corr_kw": dict(min_sep=0.5, max_sep=8.0, nbins=8, min_u=0.1, max_u=0.9, nubins=4, min_v=0.0, max_v=0.8, nvbins=4, bin_type="LogRUV", bin_slop=0.1),
            "proc_kw": dict(metric="Euclidean"),
            "pre_p12_gpu_warm_s": None,
            "repeats": 2,
        },
        {
            "name": "logruv_kgg_cross_flat_euc",
            "cls": "KGGCorrelation",
            "cats": ["flat_15", "flat_15_b", "flat_15_c"],
            "corr_kw": dict(min_sep=0.5, max_sep=8.0, nbins=8, min_u=0.1, max_u=0.9, nubins=4, min_v=0.0, max_v=0.8, nvbins=4, bin_type="LogRUV", bin_slop=0.1),
            "proc_kw": dict(metric="Euclidean", ordered=1),
            "pre_p12_gpu_warm_s": None,
            "repeats": 2,
        },
        {
            "name": "logruv_nnn_sph_arc",
            "cls": "NNNCorrelation",
            "cats": ["sph_15"],
            "corr_kw": dict(min_sep=0.2, max_sep=5.0, sep_units="deg", nbins=6, min_u=0.1, max_u=0.9, nubins=4, min_v=0.0, max_v=0.8, nvbins=4, bin_type="LogRUV", bin_slop=0.1),
            "proc_kw": dict(metric="Arc"),
            "pre_p12_gpu_warm_s": 6.413,
            "repeats": 2,
        },
    ]
    backends = ["native_4t", "native_22t", "fcorr_cpu_4t", "fcorr_cpu_22t", "fcorr_gpu_fp64", "fcorr_gpu_fp32"]
    rows: list[dict[str, Any]] = []
    for spec in specs:
        runs_by_b: dict[str, list[dict[str, Any]]] = {b: [] for b in backends}
        for rep in range(spec["repeats"]):
            for b in backends:
                res = _run_tri3_once(b, spec, cat_data)
                runs_by_b[b].append(res)
                extra = (
                    f" slices={res.get('cold_total_slices')} max_slice={res.get('cold_max_slice_ms')}ms"
                    f" vram={res.get('cold_peak_vram_mib')}MiB"
                    if b.startswith("fcorr_gpu") else ""
                )
                print(
                    f"[Suite1] {spec['name']:26s} rep={rep+1}/{spec['repeats']} {b:15s}: "
                    f"cold={res['cold_s']:.4f}s warm={res['warm_s']:.4f}s ntri={res['ntri']}{extra}",
                    flush=True,
                )
        fp64_backends = [b for b in backends if b != "fcorr_gpu_fp32"]
        ntri_set = {runs_by_b[b][0]["ntri"] for b in fp64_backends}
        if len(ntri_set) != 1:
            raise RuntimeError(f"Suite 1 ntri mismatch for {spec['name']}: { {b: runs_by_b[b][0]['ntri'] for b in fp64_backends} }")
        row: dict[str, Any] = {
            "name": spec["name"],
            "ntri": runs_by_b["native_4t"][0]["ntri"],
            "pre_p12_gpu_warm_s": spec["pre_p12_gpu_warm_s"],
        }
        for b in backends:
            rs = runs_by_b[b]
            entry: dict[str, Any] = {
                "min_cold_s": round(min(r["cold_s"] for r in rs), 4),
                "min_warm_s": round(min(r["warm_s"] for r in rs), 4),
            }
            if b.startswith("fcorr_gpu"):
                entry.update({
                    "ntri": rs[0]["ntri"],
                    "cold_gpu_calls": max(r["cold_gpu_calls"] for r in rs),
                    "cold_total_slices": max(r["cold_total_slices"] for r in rs),
                    "cold_max_slice_ms": max(r["cold_max_slice_ms"] for r in rs),
                    "warm_max_slice_ms": max(r["warm_max_slice_ms"] for r in rs),
                    "peak_vram_mib": max(r["cold_peak_vram_mib"] for r in rs),
                })
            row[b] = entry
        rows.append(row)
    return rows


def _make_mp_cat(n: int) -> dict[str, Any]:
    rng = np.random.default_rng(123)
    return dict(
        x=rng.uniform(0.0, 100.0, n),
        y=rng.uniform(0.0, 100.0, n),
        g1=rng.normal(0.0, 0.05, n),
        g2=rng.normal(0.0, 0.05, n),
    )


def _run_mp_once(backend_name: str, spec: dict[str, Any], raw_cat: dict[str, Any]) -> dict[str, Any]:
    import treecorr

    is_gpu = _install_backend(backend_name)
    lib = fcorr.get_lib() if not backend_name.startswith("native") else None
    nthreads = _backend_threads(backend_name)

    if spec["cls"] == "NNNCorrelation":
        cat = treecorr.Catalog(x=raw_cat["x"], y=raw_cat["y"])
        cls = treecorr.NNNCorrelation
    else:
        cat = treecorr.Catalog(**raw_cat)
        cls = treecorr.GGGCorrelation
    _clear_cat_fields(cat)

    kw = dict(min_sep=1.0, max_sep=50.0, nbins=spec["nbins"], max_n=spec["max_n"], bin_type="LogMultipole", bin_slop=0.1, num_threads=nthreads)
    _gpu_reset(lib, is_gpu)
    c1 = cls(**kw)
    t0 = time.perf_counter()
    c1.process(cat)
    cold_s = time.perf_counter() - t0
    cold_stats = _gpu_read(lib, is_gpu)

    _gpu_reset(lib, is_gpu)
    c2 = cls(**kw)
    t0 = time.perf_counter()
    c2.process(cat)
    warm_s = time.perf_counter() - t0
    warm_stats = _gpu_read(lib, is_gpu)

    # LogMultipole broadcasts the per-slot triangle counts over all 2*max_n+1 slots, so the raw
    # sum is (2*max_n+1)x the true count; report the max_n slot sum and keep the raw slot total
    # as provenance.
    ntri_sum = int(round(float(np.sum(c1.ntri[:, :, c1.max_n]))))
    ntri_slot_sum = int(round(float(np.sum(c1.ntri))))
    _clear_cat_fields(cat)
    del cat, c1, c2
    gc.collect()

    out: dict[str, Any] = {"cold_s": cold_s, "warm_s": warm_s, "ntri": ntri_sum,
                           "ntri_slot_sum": ntri_slot_sum}
    out.update({f"cold_{k}": v for k, v in cold_stats.items()})
    out.update({f"warm_{k}": v for k, v in warm_stats.items()})
    return out


def _bench_suite2() -> list[dict[str, Any]]:
    specs = [
        {"name": "logmp_nnn_5k_n10", "n": 5000, "nbins": 10, "max_n": 10, "cls": "NNNCorrelation",
         "backends": ["native_22t", "fcorr_cpu_4t", "fcorr_cpu_22t", "fcorr_gpu_fp64", "fcorr_gpu_fp32"],
         "pre_p12_gpu_warm_s": 0.972, "repeats": 2},
        {"name": "logmp_ggg_5k_n10", "n": 5000, "nbins": 10, "max_n": 10, "cls": "GGGCorrelation",
         "backends": ["native_22t", "fcorr_cpu_4t", "fcorr_cpu_22t", "fcorr_gpu_fp64", "fcorr_gpu_fp32"],
         "pre_p12_gpu_warm_s": 1.665, "repeats": 2},
        {"name": "logmp_ggg_5k_n100", "n": 5000, "nbins": 50, "max_n": 100, "cls": "GGGCorrelation",
         "backends": ["native_22t", "fcorr_cpu_22t", "fcorr_gpu_fp64", "fcorr_gpu_fp32"],
         "pre_p12_gpu_warm_s": 12.616, "repeats": 2},
        {"name": "logmp_ggg_20k_n100", "n": 20000, "nbins": 50, "max_n": 100, "cls": "GGGCorrelation",
         "backends": ["native_22t", "fcorr_cpu_22t", "fcorr_gpu_fp64", "fcorr_gpu_fp32"],
         "pre_p12_gpu_warm_s": ">25s timeout", "repeats": 1},
    ]
    rows: list[dict[str, Any]] = []
    for spec in specs:
        raw_cat = _make_mp_cat(spec["n"])
        backends = spec["backends"]
        runs_by_b: dict[str, list[dict[str, Any]]] = {b: [] for b in backends}
        for rep in range(spec["repeats"]):
            for b in backends:
                res = _run_mp_once(b, spec, raw_cat)
                runs_by_b[b].append(res)
                extra = (
                    f" slices={res.get('cold_total_slices')} max_slice={res.get('cold_max_slice_ms')}ms"
                    f" vram={res.get('cold_peak_vram_mib')}MiB"
                    if b.startswith("fcorr_gpu") else ""
                )
                print(
                    f"[Suite2] {spec['name']:20s} rep={rep+1}/{spec['repeats']} {b:15s}: "
                    f"cold={res['cold_s']:.4f}s warm={res['warm_s']:.4f}s ntri={res['ntri']}{extra}",
                    flush=True,
                )
        fp64_backends = [b for b in backends if b != "fcorr_gpu_fp32"]
        ntri_set = {runs_by_b[b][0]["ntri"] for b in fp64_backends}
        if len(ntri_set) != 1:
            raise RuntimeError(f"Suite 2 ntri mismatch for {spec['name']}: { {b: runs_by_b[b][0]['ntri'] for b in fp64_backends} }")
        row: dict[str, Any] = {
            "name": spec["name"],
            "n": spec["n"],
            "nbins": spec["nbins"],
            "max_n": spec["max_n"],
            "ntri": runs_by_b["native_22t"][0]["ntri"],
            "ntri_slot_sum": runs_by_b["native_22t"][0]["ntri_slot_sum"],
            "pre_p12_gpu_warm_s": spec["pre_p12_gpu_warm_s"],
        }
        for b in backends:
            rs = runs_by_b[b]
            entry: dict[str, Any] = {
                "min_cold_s": round(min(r["cold_s"] for r in rs), 4),
                "min_warm_s": round(min(r["warm_s"] for r in rs), 4),
            }
            if b.startswith("fcorr_gpu"):
                entry.update({
                    "ntri": rs[0]["ntri"],
                    "cold_gpu_calls": max(r["cold_gpu_calls"] for r in rs),
                    "cold_total_slices": max(r["cold_total_slices"] for r in rs),
                    "cold_max_slice_ms": max(r["cold_max_slice_ms"] for r in rs),
                    "warm_max_slice_ms": max(r["warm_max_slice_ms"] for r in rs),
                    "peak_vram_mib": max(r["cold_peak_vram_mib"] for r in rs),
                })
            row[b] = entry
        rows.append(row)
        del raw_cat
        gc.collect()
    return rows


def _make_survey_catalogs(n: int, seed: int = 202612, need_cross: bool = True) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    ra1 = rng.uniform(10.0, 30.0, size=n)
    sin_dec1 = rng.uniform(np.sin(np.deg2rad(-10.0)), np.sin(np.deg2rad(10.0)), size=n)
    dec1 = np.rad2deg(np.arcsin(sin_dec1))
    g1 = rng.normal(0.0, 0.25, size=n)
    g2 = rng.normal(0.0, 0.25, size=n)
    w1 = rng.uniform(0.5, 1.5, size=n)
    out: dict[str, Any] = {"ra1": ra1, "dec1": dec1, "g1": g1, "g2": g2, "w1": w1}
    if need_cross:
        rng2 = np.random.default_rng(seed + 999)
        ra2 = rng2.uniform(10.0, 30.0, size=n)
        sin_dec2 = rng2.uniform(np.sin(np.deg2rad(-10.0)), np.sin(np.deg2rad(10.0)), size=n)
        dec2 = np.rad2deg(np.arcsin(sin_dec2))
        out.update({"ra2": ra2, "dec2": dec2, "w2": rng2.uniform(0.5, 1.5, size=n)})
    return out


def _run_2pt_once(backend_name: str, data: dict[str, Any], corr_type: str, mode: str) -> dict[str, Any]:
    import treecorr

    is_gpu = _install_backend(backend_name)
    lib = fcorr.get_lib() if not backend_name.startswith("native") else None
    slop = 0.0 if mode == "exact" else 0.1
    common_kw = dict(
        min_sep=0.5, max_sep=100.0, nbins=20, sep_units="arcmin", bin_type="Log",
        bin_slop=slop, angle_slop=slop, num_threads=22,
    )
    if corr_type == "GG":
        cat1 = treecorr.Catalog(ra=data["ra1"], dec=data["dec1"], ra_units="deg", dec_units="deg", g1=data["g1"], g2=data["g2"], w=data["w1"])
        cat2 = None
        cls = treecorr.GGCorrelation
    elif corr_type == "NN":
        cat1 = treecorr.Catalog(ra=data["ra1"], dec=data["dec1"], ra_units="deg", dec_units="deg", w=data["w1"])
        cat2 = None
        cls = treecorr.NNCorrelation
    elif corr_type == "NG":
        cat1 = treecorr.Catalog(ra=data["ra2"], dec=data["dec2"], ra_units="deg", dec_units="deg", w=data["w2"])
        cat2 = treecorr.Catalog(ra=data["ra1"], dec=data["dec1"], ra_units="deg", dec_units="deg", g1=data["g1"], g2=data["g2"], w=data["w1"])
        cls = treecorr.NGCorrelation
    else:
        raise ValueError(corr_type)

    _clear_cat_fields(cat1)
    if cat2 is not None:
        _clear_cat_fields(cat2)

    _gpu_reset(lib, is_gpu)
    c1 = cls(**common_kw)
    t0 = time.perf_counter()
    if cat2 is None:
        c1.process(cat1, metric="Euclidean")
    else:
        c1.process(cat1, cat2, metric="Euclidean")
    cold_s = time.perf_counter() - t0
    cold_stats = _gpu_read(lib, is_gpu)

    _gpu_reset(lib, is_gpu)
    c2 = cls(**common_kw)
    t0 = time.perf_counter()
    if cat2 is None:
        c2.process(cat1, metric="Euclidean")
    else:
        c2.process(cat1, cat2, metric="Euclidean")
    warm_s = time.perf_counter() - t0
    warm_stats = _gpu_read(lib, is_gpu)

    npairs_sum = int(round(float(np.sum(c1.npairs))))
    _clear_cat_fields(cat1)
    if cat2 is not None:
        _clear_cat_fields(cat2)
    del cat1, cat2, c1, c2
    gc.collect()

    out: dict[str, Any] = {"cold_s": cold_s, "warm_s": warm_s, "npairs": npairs_sum}
    out.update({f"cold_{k}": v for k, v in cold_stats.items()})
    out.update({f"warm_{k}": v for k, v in warm_stats.items()})
    return out


def _bench_suite3() -> list[dict[str, Any]]:
    pre_p12_warm = {
        (100_000, "exact", "GG"): 0.8176,
        (100_000, "exact", "NG"): 0.9532,
        (100_000, "exact", "NN"): 0.3716,
        (100_000, "tree", "GG"): 0.3057,
        (100_000, "tree", "NG"): 0.4614,
        (100_000, "tree", "NN"): 0.2100,
        (1_000_000, "tree", "GG"): 5.4574,
        (1_000_000, "tree", "NG"): 9.9512,
        (1_000_000, "tree", "NN"): 3.3228,
        (4_000_000, "tree", "GG"): 24.3380,
        (4_000_000, "tree", "NG"): 40.1903,
        (4_000_000, "tree", "NN"): 15.6551,
    }
    configs = [
        (100_000, "exact", 2, 2),
        (100_000, "tree", 2, 2),
        (1_000_000, "tree", 2, 2),
        (4_000_000, "tree", 1, 2),
    ]
    backends = ["native_22t", "fcorr_cpu_22t", "fcorr_gpu_fp64", "fcorr_gpu_fp32"]
    corr_types = ["GG", "NG", "NN"]
    rows: list[dict[str, Any]] = []
    for n, mode, cpu_rep, gpu_rep in configs:
        data = _make_survey_catalogs(n, seed=202612 + n, need_cross=True)
        for ctype in corr_types:
            runs_by_b: dict[str, list[dict[str, Any]]] = {b: [] for b in backends}
            max_rep = max(cpu_rep, gpu_rep)
            for rep in range(max_rep):
                for b in backends:
                    rep_lim = gpu_rep if b.startswith("fcorr_gpu") else cpu_rep
                    if rep >= rep_lim:
                        continue
                    res = _run_2pt_once(b, data, ctype, mode)
                    runs_by_b[b].append(res)
                    extra = (
                        f" slices={res.get('cold_total_slices')} max_slice={res.get('cold_max_slice_ms')}ms"
                        f" vram={res.get('cold_peak_vram_mib')}MiB"
                        if b.startswith("fcorr_gpu") else ""
                    )
                    print(
                        f"[Suite3] n={n:7d} {mode:5s} {ctype} rep={rep+1}/{rep_lim} {b:15s}: "
                        f"cold={res['cold_s']:.4f}s warm={res['warm_s']:.4f}s npairs={res['npairs']}{extra}",
                        flush=True,
                    )
            fp64_backends = [b for b in backends if b != "fcorr_gpu_fp32"]
            npairs_set = {runs_by_b[b][0]["npairs"] for b in fp64_backends}
            if len(npairs_set) != 1:
                raise RuntimeError(f"Suite 3 npairs mismatch for n={n} {mode} {ctype}: {npairs_set}")
            row: dict[str, Any] = {
                "n": n,
                "mode": mode,
                "corr_type": ctype,
                "npairs": runs_by_b["native_22t"][0]["npairs"],
                "pre_p12_gpu_warm_s": pre_p12_warm[(n, mode, ctype)],
            }
            for b in backends:
                rs = runs_by_b[b]
                entry: dict[str, Any] = {
                    "min_cold_s": round(min(r["cold_s"] for r in rs), 4),
                    "min_warm_s": round(min(r["warm_s"] for r in rs), 4),
                }
                if b.startswith("fcorr_gpu"):
                    entry.update({
                        "npairs": rs[0]["npairs"],
                        "cold_gpu_calls": max(r["cold_gpu_calls"] for r in rs),
                        "cold_total_slices": max(r["cold_total_slices"] for r in rs),
                        "cold_max_slice_ms": max(r["cold_max_slice_ms"] for r in rs),
                        "warm_max_slice_ms": max(r["warm_max_slice_ms"] for r in rs),
                        "peak_vram_mib": max(r["cold_peak_vram_mib"] for r in rs),
                    })
                row[b] = entry
            rows.append(row)
        del data
        gc.collect()
    return rows


def main() -> int:
    load_before = _uptime_str()
    print("Load before:", load_before, flush=True)

    tri3_rows = _bench_suite1()
    mp3_rows = _bench_suite2()
    two_pt_rows = _bench_suite3()

    fcorr.uninstall()
    load_after = _uptime_str()
    print("Load after:", load_after, flush=True)

    out_path = Path("/home/anut/F-CUDA_corr/bench/p12_gpu_bench.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "load_before": load_before,
                "load_after": load_after,
                "tri3_results": tri3_rows,
                "mp3_results": mp3_rows,
                "two_pt_results": two_pt_rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
