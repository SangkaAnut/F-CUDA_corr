"""Phase 8 real-data acceptance benchmark on kidspipe DR5 Bin6_Bin6 chunks (bin5.npz)."""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

import fcorr

BIN5_PATH = Path("/home/anut/kidspipe_sync/dr5_work/bin5.npz")
CHUNK_DIR = Path("/home/anut/kidspipe_sync/runs/dr5_measure/xi_chunked/chunks/Bin6_Bin6")


def chunk_masks(ra: np.ndarray, nchunks: int = 16) -> list[np.ndarray]:
    """Reproduce kidspipe's deterministic quantile RA strip decomposition."""
    edges = np.quantile(np.asarray(ra, np.float64), np.linspace(0.0, 1.0, nchunks + 1))
    masks = []
    for k in range(nchunks):
        lo, hi = edges[k], edges[k + 1]
        m = (ra >= lo) & (ra < hi) if k < nchunks - 1 else (ra >= lo) & (ra <= hi)
        masks.append(m)
    return masks


def peak_rel_err(val: np.ndarray, ref: np.ndarray, alt_ref: np.ndarray | None = None) -> float:
    """Section 2 / tests/compare.py metric: max(|val - ref|) / max(max(|ref|), max(|alt_ref|))."""
    denom = float(np.max(np.abs(ref)))
    if alt_ref is not None:
        denom = max(denom, float(np.max(np.abs(alt_ref))))
    if denom == 0.0:
        return 0.0
    return float(np.max(np.abs(val - ref))) / denom


def per_bin_rel_err(val: np.ndarray, ref: np.ndarray, alt_ref: np.ndarray | None = None) -> float:
    scale = np.abs(ref) if alt_ref is None else np.maximum(np.abs(ref), np.abs(alt_ref))
    mask = (scale > 0.0) & ((val != 0.0) | (ref != 0.0))
    if not np.any(mask):
        return 0.0
    return float(np.max(np.abs(val[mask] - ref[mask]) / scale[mask]))


def compare_against_ref(gg, ref_npz: Path, is_auto: bool) -> dict[str, Any]:
    with np.load(ref_npz) as ref:
        got = {
            "r_nom": np.asarray(gg.rnom, dtype=np.float64),
            "meanr": np.asarray(gg.meanr, dtype=np.float64),
            "weight": np.asarray(gg.weight, dtype=np.float64),
            "xip": np.asarray(gg.xip, dtype=np.float64),
            "xim": np.asarray(gg.xim, dtype=np.float64),
            "xip_im": np.asarray(gg.xip_im, dtype=np.float64),
            "xim_im": np.asarray(gg.xim_im, dtype=np.float64),
            "varxi": np.asarray(gg.varxip, dtype=np.float64),
            "npairs": np.asarray(gg.npairs, dtype=np.float64),
        }
        ref_np = np.asarray(ref["npairs"], dtype=np.float64)
        npairs_diff_sum = float(np.sum(np.abs(got["npairs"] - ref_np)))
        boundary_ties = int(round(npairs_diff_sum / 2.0))
        bins_differing = int(np.sum(got["npairs"] != ref_np))

        metrics = {
            "npairs_sum": int(round(float(np.sum(got["npairs"])))),
            "ref_npairs_sum": int(round(float(np.sum(ref_np)))),
            "boundary_tie_mismatches": boundary_ties,
            "bins_differing": bins_differing,
            "r_nom_rel": peak_rel_err(got["r_nom"], ref["r_nom"]),
            "meanr_rel": peak_rel_err(got["meanr"], ref["meanr"]),
            "weight_rel": peak_rel_err(got["weight"], ref["weight"]),
            "xip_rel": peak_rel_err(got["xip"], ref["xip"], ref["xip_im"]),
            "xim_rel": peak_rel_err(got["xim"], ref["xim"], ref["xim_im"]),
            "xim_im_rel": peak_rel_err(got["xim_im"], ref["xim_im"], ref["xim"]),
            "varxi_rel": peak_rel_err(got["varxi"], ref["varxi"]),
        }
        per_bin_rels = [
            per_bin_rel_err(got["r_nom"], ref["r_nom"]),
            per_bin_rel_err(got["meanr"], ref["meanr"]),
            per_bin_rel_err(got["weight"], ref["weight"]),
            per_bin_rel_err(got["xip"], ref["xip"], ref["xip_im"]),
            per_bin_rel_err(got["xim"], ref["xim"], ref["xim_im"]),
            per_bin_rel_err(got["xim_im"], ref["xim_im"], ref["xim"]),
            per_bin_rel_err(got["varxi"], ref["varxi"]),
        ]
        if is_auto:
            metrics["xip_im_abs"] = float(np.max(np.abs(got["xip_im"] - ref["xip_im"])))
            xip_im_ok = metrics["xip_im_abs"] <= 1e-15
        else:
            metrics["xip_im_rel"] = peak_rel_err(got["xip_im"], ref["xip_im"], ref["xip"])
            per_bin_rels.append(per_bin_rel_err(got["xip_im"], ref["xip_im"], ref["xip"]))
            xip_im_ok = metrics["xip_im_rel"] <= 1e-12

        metrics["per_bin_worst_rel"] = max(per_bin_rels)
        rel_keys = ("r_nom_rel", "meanr_rel", "weight_rel", "xip_rel", "xim_rel", "xim_im_rel", "varxi_rel")
        max_rel = max(metrics[k] for k in rel_keys)
        if not is_auto:
            max_rel = max(max_rel, metrics["xip_im_rel"])
        metrics["worst_rel"] = max_rel
        metrics["passed"] = (boundary_ties == 0 and bins_differing == 0 and max_rel <= 1e-12 and xip_im_ok)
        return metrics


def read_gpu_stats(lib) -> dict[str, Any]:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", nargs="+", default=["c00_01", "c00_00"], choices=["c00_00", "c00_01"])
    parser.add_argument("--backend", default="gpu", choices=["gpu", "cpu", "native"])
    parser.add_argument("--threads", type=int, default=22)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    if args.backend == "native":
        fcorr.uninstall()
    elif args.backend == "cpu":
        fcorr.install(device="cpu", compiler="gfortran")
    else:
        fcorr.install(device="gpu")

    import treecorr

    lib = fcorr.get_lib() if args.backend in ("cpu", "gpu") else None

    t_load0 = time.perf_counter()
    with np.load(BIN5_PATH) as d:
        ra = np.asarray(d["ra"], dtype=np.float64)
        dec = np.asarray(d["dec"], dtype=np.float64)
        e1 = np.asarray(d["e1"], dtype=np.float64)
        e2 = np.asarray(d["e2"], dtype=np.float64)
        w = np.asarray(d["w"], dtype=np.float64)
    masks = chunk_masks(ra, 16)
    need_c1 = "c00_01" in args.chunks

    m0 = masks[0]
    t_cat0 = time.perf_counter()
    cat0 = treecorr.Catalog(
        ra=ra[m0], dec=dec[m0], ra_units="deg", dec_units="deg",
        g1=e1[m0], g2=e2[m0], w=w[m0],
    )
    cat0_build_s = time.perf_counter() - t_cat0
    n0 = int(cat0.nobj)

    cat1 = None
    cat1_build_s = 0.0
    n1 = 0
    if need_c1:
        m1 = masks[1]
        t_cat1 = time.perf_counter()
        cat1 = treecorr.Catalog(
            ra=ra[m1], dec=dec[m1], ra_units="deg", dec_units="deg",
            g1=e1[m1], g2=e2[m1], w=w[m1],
        )
        cat1_build_s = time.perf_counter() - t_cat1
        n1 = int(cat1.nobj)

    del ra, dec, e1, e2, w, masks
    gc.collect()
    load_s = time.perf_counter() - t_load0

    results: dict[str, Any] = {
        "backend": args.backend,
        "threads": args.threads,
        "n0": n0,
        "n1": n1,
        "load_and_cat_s": round(load_s, 3),
        "cat0_build_s": round(cat0_build_s, 3),
        "cat1_build_s": round(cat1_build_s, 3),
        "chunks": {},
    }

    all_passed = True
    for cname in args.chunks:
        is_auto = (cname == "c00_00")
        ref_path = CHUNK_DIR / f"{cname}.npz"
        if args.backend == "gpu":
            lib.fc_gpu_reset_stats()

        gg = treecorr.GGCorrelation(
            nbins=1000, bin_type="Log", min_sep=2.0, max_sep=300.0,
            sep_units="arcmin", bin_slop=0.0, angle_slop=0.0,
            num_threads=args.threads, verbose=0,
        )
        t0 = time.perf_counter()
        if is_auto:
            gg.process(cat0, cat0, metric="Euclidean")
        else:
            gg.process(cat0, cat1, metric="Euclidean")
        process_s = time.perf_counter() - t0
        gpu_stats = read_gpu_stats(lib) if args.backend == "gpu" else {}

        parity = compare_against_ref(gg, ref_path, is_auto=is_auto)
        all_passed = all_passed and parity["passed"]
        pairs_per_s = parity["npairs_sum"] / max(process_s, 1e-9)

        entry = {
            "is_auto": is_auto,
            "process_s": round(process_s, 3),
            "total_with_cat_s": round(process_s + (cat0_build_s if is_auto else cat0_build_s + cat1_build_s), 3),
            "pairs_per_s": pairs_per_s,
            "gpu_stats": gpu_stats,
            "parity": parity,
        }
        results["chunks"][cname] = entry
        print(
            f"[{args.backend}] {cname}: process={process_s:.3f}s ({pairs_per_s:.3e} pairs/s) | "
            f"ties={parity['boundary_tie_mismatches']} | worst_rel={parity['worst_rel']:.3e} | "
            f"gpu={gpu_stats} | PASS={parity['passed']}",
            flush=True,
        )

    results["peak_rss_kb"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    results["all_passed"] = all_passed
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)

    if not all_passed:
        print("FAIL: Gate P8 parity check failed", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
