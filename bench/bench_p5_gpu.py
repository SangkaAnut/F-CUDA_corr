"""Phase 5 GPU vs fcorr CPU vs native TreeCorr benchmark suite (for User Gate U2)."""

from __future__ import annotations

import ctypes
import gc
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

import fcorr


def _uptime_str() -> str:
    return subprocess.check_output(["uptime"], text=True).strip()


def _make_survey_catalogs(n: int, seed: int = 202612, need_cross: bool = False) -> dict[str, Any]:
    """Generate a realistic ~20x20 deg spherical survey catalog (~400 deg^2)."""
    rng = np.random.default_rng(seed)
    # 20 deg in RA (near dec=0..20 deg) keeps realistic KiDS/DES density up to N=4e6.
    ra1 = rng.uniform(10.0, 30.0, size=n)
    sin_dec1 = rng.uniform(np.sin(np.deg2rad(-10.0)), np.sin(np.deg2rad(10.0)), size=n)
    dec1 = np.rad2deg(np.arcsin(sin_dec1))
    g1 = rng.normal(0.0, 0.25, size=n)
    g2 = rng.normal(0.0, 0.25, size=n)
    w1 = rng.uniform(0.5, 1.5, size=n)

    out = {"ra1": ra1, "dec1": dec1, "g1": g1, "g2": g2, "w1": w1}
    if need_cross:
        rng2 = np.random.default_rng(seed + 999)
        ra2 = rng2.uniform(10.0, 30.0, size=n)
        sin_dec2 = rng2.uniform(np.sin(np.deg2rad(-10.0)), np.sin(np.deg2rad(10.0)), size=n)
        dec2 = np.rad2deg(np.arcsin(sin_dec2))
        out.update({"ra2": ra2, "dec2": dec2, "w2": rng2.uniform(0.5, 1.5, size=n)})
    return out


def _clear_cat_fields(cat) -> None:
    for attr in ("_nfields", "_kfields", "_zfields", "_vfields", "_gfields", "_tfields", "_qfields"):
        d = getattr(cat, attr, None)
        if isinstance(d, dict):
            d.clear()
    gc.collect()


def _run_once(backend_name: str, data: dict[str, Any], corr_type: str, mode: str, nthreads: int) -> dict[str, Any]:
    import treecorr

    if backend_name == "native":
        fcorr.uninstall()
    elif backend_name == "fcorr_cpu":
        fcorr.install(device="cpu", compiler="gfortran")
    elif backend_name == "fcorr_gpu":
        fcorr.install(device="gpu")
    else:
        raise ValueError(backend_name)

    slop = 0.0 if mode == "exact" else 0.1
    common_kw = dict(
        min_sep=0.5,
        max_sep=100.0,
        nbins=20,
        sep_units="arcmin",
        bin_type="Log",
        bin_slop=slop,
        angle_slop=slop,
        num_threads=nthreads,
    )

    if corr_type == "GG":
        cat1 = treecorr.Catalog(
            ra=data["ra1"], dec=data["dec1"], ra_units="deg", dec_units="deg",
            g1=data["g1"], g2=data["g2"], w=data["w1"],
        )
        cat2 = None
        cls = treecorr.GGCorrelation
    elif corr_type == "NN":
        cat1 = treecorr.Catalog(
            ra=data["ra1"], dec=data["dec1"], ra_units="deg", dec_units="deg",
            w=data["w1"],
        )
        cat2 = None
        cls = treecorr.NNCorrelation
    elif corr_type == "NG":
        cat1 = treecorr.Catalog(
            ra=data["ra2"], dec=data["dec2"], ra_units="deg", dec_units="deg",
            w=data["w2"],
        )
        cat2 = treecorr.Catalog(
            ra=data["ra1"], dec=data["dec1"], ra_units="deg", dec_units="deg",
            g1=data["g1"], g2=data["g2"], w=data["w1"],
        )
        cls = treecorr.NGCorrelation
    else:
        raise ValueError(corr_type)

    lib = fcorr.get_lib() if backend_name in ("fcorr_cpu", "fcorr_gpu") else None

    def reset_gpu():
        if backend_name == "fcorr_gpu":
            lib.fc_gpu_reset_stats()

    def read_gpu():
        if backend_name != "fcorr_gpu":
            return {}
        pv = ctypes.c_int64(0)
        ms = ctypes.c_double(0.0)
        ts = ctypes.c_int64(0)
        gc_cnt = ctypes.c_int64(0)
        lib.fc_gpu_get_stats(ctypes.byref(pv), ctypes.byref(ms), ctypes.byref(ts), ctypes.byref(gc_cnt))
        return {
            "gpu_calls": int(gc_cnt.value),
            "total_slices": int(ts.value),
            "max_slice_ms": round(float(ms.value), 3),
            "peak_vram_mb": round(float(pv.value) / (1024.0 * 1024.0), 3),
        }

    # 1. Cold run: includes host field/tree build (+ upload on first GPU use) + correlation
    _clear_cat_fields(cat1)
    if cat2 is not None:
        _clear_cat_fields(cat2)
    reset_gpu()
    c1 = cls(**common_kw)
    t0 = time.perf_counter()
    if cat2 is None:
        c1.process(cat1, metric="Euclidean")
    else:
        c1.process(cat1, cat2, metric="Euclidean")
    cold_s = time.perf_counter() - t0
    cold_stats = read_gpu()

    # 2. Warm run: reuses cached Field & GPU device arrays (pure correlation + reduction)
    reset_gpu()
    c2 = cls(**common_kw)
    t0 = time.perf_counter()
    if cat2 is None:
        c2.process(cat1, metric="Euclidean")
    else:
        c2.process(cat1, cat2, metric="Euclidean")
    warm_s = time.perf_counter() - t0
    warm_stats = read_gpu()

    npairs_sum = int(round(float(np.sum(c1.npairs))))
    _clear_cat_fields(cat1)
    if cat2 is not None:
        _clear_cat_fields(cat2)
    del cat1, cat2, c1, c2
    gc.collect()

    out = {
        "cold_s": cold_s,
        "warm_s": warm_s,
        "npairs": npairs_sum,
    }
    out.update({f"cold_{k}": v for k, v in cold_stats.items()})
    out.update({f"warm_{k}": v for k, v in warm_stats.items()})
    return out


def main() -> int:
    nthreads = 22
    load_before = _uptime_str()
    print("Load before:", load_before, flush=True)

    configs = [
        (100_000, "exact", 2),
        (100_000, "tree", 3),
        (1_000_000, "tree", 2),
        (4_000_000, "tree", 2),
    ]
    corr_types = ["GG", "NG", "NN"]
    backends = ["native", "fcorr_cpu", "fcorr_gpu"]

    records = []
    for n, mode, repeats in configs:
        data = _make_survey_catalogs(n, seed=202612 + n, need_cross=True)
        for ctype in corr_types:
            runs_by_b: dict[str, list[dict[str, Any]]] = {b: [] for b in backends}
            for rep in range(repeats):
                for b in backends:
                    res = _run_once(b, data, ctype, mode, nthreads)
                    runs_by_b[b].append(res)
                    print(
                        f"n={n:7d} mode={mode:5s} {ctype} rep={rep+1}/{repeats} {b:9s}: "
                        f"cold={res['cold_s']:.4f}s warm={res['warm_s']:.4f}s npairs={res['npairs']}"
                        + (
                            f" slices={res.get('cold_total_slices')} max_slice={res.get('cold_max_slice_ms')}ms vram={res.get('cold_peak_vram_mb')}MiB"
                            if b == "fcorr_gpu"
                            else ""
                        ),
                        flush=True,
                    )
            # Sanity-check exact npairs agreement across backends
            npairs_set = {runs_by_b[b][0]["npairs"] for b in backends}
            if len(npairs_set) != 1:
                raise RuntimeError(f"npairs mismatch for n={n} {mode} {ctype}: {npairs_set}")

            summary_row: dict[str, Any] = {
                "n": n,
                "mode": mode,
                "corr_type": ctype,
                "repeats": repeats,
                "npairs": runs_by_b["native"][0]["npairs"],
            }
            for b in backends:
                rs = runs_by_b[b]
                min_cold = min(r["cold_s"] for r in rs)
                min_warm = min(r["warm_s"] for r in rs)
                b_entry = {
                    "min_cold_s": round(min_cold, 4),
                    "min_warm_s": round(min_warm, 4),
                }
                if b == "fcorr_gpu":
                    b_entry.update(
                        {
                            "cold_total_slices": max(r["cold_total_slices"] for r in rs),
                            "cold_max_slice_ms": max(r["cold_max_slice_ms"] for r in rs),
                            "warm_max_slice_ms": max(r["warm_max_slice_ms"] for r in rs),
                            "peak_vram_mb": max(r["cold_peak_vram_mb"] for r in rs),
                        }
                    )
                summary_row[b] = b_entry

            nat_cold = summary_row["native"]["min_cold_s"]
            nat_warm = summary_row["native"]["min_warm_s"]
            gpu_cold = summary_row["fcorr_gpu"]["min_cold_s"]
            gpu_warm = summary_row["fcorr_gpu"]["min_warm_s"]
            summary_row["speedup_cold_vs_native"] = round(nat_cold / gpu_cold, 2)
            summary_row["speedup_warm_vs_native"] = round(nat_warm / gpu_warm, 2)
            records.append(summary_row)
        del data
        gc.collect()

    fcorr.uninstall()
    load_after = _uptime_str()
    print("Load after:", load_after, flush=True)

    out_path = Path("/home/anut/F-CUDA_corr/bench/p5_gpu_bench.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "nthreads_cpu": nthreads,
                "load_before": load_before,
                "load_after": load_after,
                "results": records,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
