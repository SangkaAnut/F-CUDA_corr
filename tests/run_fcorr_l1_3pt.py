"""Run the L1 fcorr 3-point core (CPU or GPU) over tests/matrix_3pt.yaml via ctypes."""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT_DIR = Path("/home/anut/F-CUDA_corr")
sys.path.insert(0, str(ROOT_DIR / "oracle"))

from run_treecorr_l1_3pt import (  # noqa: E402
    allocate_corr3_arrays,
    make_3pt_catalog,
    merge_defaults,
    resolve_3pt_params,
)

DTYPE_MAP = {"N": 0, "K": 1, "Z": 2, "V": 3, "G": 4, "T": 5, "Q": 6}
COORD_MAP = {"flat": 1, "3d": 2, "spherical": 3}
METRIC_MAP = {
    "Euclidean": 1,
    "Rperp": 2,
    "Rlens": 3,
    "Arc": 4,
    "OldRperp": 5,
    "Periodic": 6,
}
BINTYPE_MAP = {"LogRUV": 3, "LogSAS": 4, "LogMultipole": 5}
SPLIT_MAP = {"middle": 0, "median": 1, "mean": 2, "random": 3}


def load_fcorr_3pt_lib(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_f64 = ctypes.c_double
    c_p = ctypes.c_void_p

    lib.fc_set_omp_threads.argtypes = [c_i32]
    lib.fc_set_omp_threads.restype = c_i32
    lib.fc_generate_xyz.argtypes = [c_i64, c_p, c_p, c_p, c_i32, c_p, c_p, c_p]
    lib.fc_generate_xyz.restype = None

    lib.fc_field_create.argtypes = [
        c_i32, c_i32, c_i64,
        c_p, c_p, c_p, c_i32,
        c_p, c_p, c_i32, c_i32,
        c_p, c_p, c_i32,
        c_f64, c_f64, c_i32, c_i64,
        c_i32, c_i32, c_i32,
    ]
    lib.fc_field_create.restype = c_i32
    lib.fc_field_free.argtypes = [c_i32]
    lib.fc_field_free.restype = c_i32

    lib.fc_get_mp_k_clamp_count.argtypes = []
    lib.fc_get_mp_k_clamp_count.restype = c_i64
    lib.fc_reset_mp_k_clamp_count.argtypes = []
    lib.fc_reset_mp_k_clamp_count.restype = None

    common_geom = [
        c_f64, c_f64, c_i32, c_f64, c_f64, c_f64,
        c_f64, c_f64, c_i32, c_f64, c_f64,
        c_f64, c_f64, c_i32, c_f64, c_f64,
        c_f64, c_f64, c_f64, c_f64, c_f64,
    ]
    out_ptrs = [c_p] * 19

    lib.fc_corr3_process_auto.argtypes = [c_i32, c_i32] + common_geom + [c_i32, c_i32, c_i32] + out_ptrs
    lib.fc_corr3_process_auto.restype = c_i32

    lib.fc_corr3_process_cross12.argtypes = [c_i32, c_i32, c_i32, c_i32] + common_geom + [c_i32, c_i32, c_i32, c_i32, c_i32] + out_ptrs
    lib.fc_corr3_process_cross12.restype = c_i32

    lib.fc_corr3_process_cross21.argtypes = [c_i32, c_i32, c_i32, c_i32] + common_geom + [c_i32, c_i32, c_i32, c_i32, c_i32] + out_ptrs
    lib.fc_corr3_process_cross21.restype = c_i32

    lib.fc_corr3_process_cross.argtypes = [c_i32, c_i32, c_i32, c_i32] + common_geom + [c_i32, c_i32, c_i32, c_i32, c_i32, c_i32] + out_ptrs
    lib.fc_corr3_process_cross.restype = c_i32

    if hasattr(lib, "fc_gpu_reset_stats"):
        lib.fc_gpu_reset_stats.argtypes = []
        lib.fc_gpu_reset_stats.restype = None
    if hasattr(lib, "fc_gpu_get_stats"):
        lib.fc_gpu_get_stats.argtypes = [c_p, c_p, c_p, c_p]
        lib.fc_gpu_get_stats.restype = None
    return lib


def build_fc_field(lib: ctypes.CDLL, cat: dict[str, Any], dtype_ch: str, p: dict[str, Any], case: dict[str, Any]) -> int:
    coords = cat["coords"]
    n = cat["n"]
    if coords == "spherical" and "x" not in cat:
        x = np.empty(n, dtype=np.float64)
        y = np.empty(n, dtype=np.float64)
        z = np.empty(n, dtype=np.float64)
        lib.fc_generate_xyz(n, cat["ra"].ctypes.data, cat["dec"].ctypes.data, None, 0,
                            x.ctypes.data, y.ctypes.data, z.ctypes.data)
        cat["x"], cat["y"], cat["z"] = x, y, z

    has_z = 1 if coords != "flat" else 0
    z_ptr = cat["z"].ctypes.data if has_z else 0
    if dtype_ch == "N":
        d1_ptr, d2_ptr, has_d1, has_d2 = 0, 0, 0, 0
    elif dtype_ch == "K":
        d1_ptr, d2_ptr, has_d1, has_d2 = cat["k"].ctypes.data, 0, 1, 0
    else:
        d1_ptr, d2_ptr, has_d1, has_d2 = cat["g1"].ctypes.data, cat["g2"].ctypes.data, 1, 1

    h = lib.fc_field_create(
        DTYPE_MAP[dtype_ch], COORD_MAP[coords], n,
        cat["x"].ctypes.data, cat["y"].ctypes.data, z_ptr, has_z,
        d1_ptr, d2_ptr, has_d1, has_d2,
        cat["w"].ctypes.data, 0, 0,
        p["min_size"], p["max_size"], SPLIT_MAP[case["split_method"]],
        int(case["seed"]), 1 if bool(case.get("brute", False)) else 0, 3, 10,
    )
    if h < 1:
        raise RuntimeError(f"fc_field_create failed: {h}")
    return h


def ptr_or_null(a: np.ndarray) -> int:
    return a.ctypes.data if a.size > 0 else 0


def run_case(lib: ctypes.CDLL, case: dict[str, Any], num_threads: int) -> dict[str, Any]:
    lib.fc_set_omp_threads(num_threads)
    p = resolve_3pt_params(case)
    corr_name = case["corr"]
    coords = case["coords"]
    n_key = "n_flat" if coords == "flat" else ("n_sph" if coords == "spherical" else "n_3d")
    n = int(case[n_key])
    seed = int(case["seed"])
    box = float(case["box_size"])
    edge = str(case.get("edge", ""))

    cat1 = make_3pt_catalog(coords, n, seed, box, edge)
    kind = case["kind"]
    h1 = build_fc_field(lib, cat1, corr_name[0], p, case)
    if kind == "cross12":
        h2 = build_fc_field(lib, make_3pt_catalog(coords, n, seed + 101, box, edge), corr_name[1], p, case)
        h3 = 0
    elif kind == "cross21":
        h2 = build_fc_field(lib, make_3pt_catalog(coords, n, seed + 101, box, edge), corr_name[2], p, case)
        h3 = 0
    elif kind == "cross":
        h2 = build_fc_field(lib, make_3pt_catalog(coords, n, seed + 101, box, edge), corr_name[1], p, case)
        h3 = build_fc_field(lib, make_3pt_catalog(coords, n, seed + 202, box, edge), corr_name[2], p, case)
    else:
        h2 = 0
        h3 = 0

    arrs = allocate_corr3_arrays(corr_name, case["bin_type"], p["ntot"])
    bt = BINTYPE_MAP[case["bin_type"]]
    metric = METRIC_MAP[case["metric"]]
    ordered = int(case["ordered"])
    quick = 1 if bool(case.get("corr_only", False)) else 0
    geom = [
        p["min_sep"], p["max_sep"], p["nbins"], p["bin_size"], p["b"], p["a"],
        p["minu"], p["maxu"], p["nubins"], p["ubinsize"], p["bu"],
        p["minv"], p["maxv"], p["nvbins"], p["vbinsize"], p["bv"],
        p["minrpar"], p["maxrpar"], p["xp"], p["yp"], p["zp"],
    ]
    out_ptrs = [
        ptr_or_null(arrs["zeta0"]), ptr_or_null(arrs["zeta1"]),
        ptr_or_null(arrs["zeta2"]), ptr_or_null(arrs["zeta3"]),
        ptr_or_null(arrs["zeta4"]), ptr_or_null(arrs["zeta5"]),
        ptr_or_null(arrs["zeta6"]), ptr_or_null(arrs["zeta7"]),
        ptr_or_null(arrs["meand1"]), ptr_or_null(arrs["meanlogd1"]),
        ptr_or_null(arrs["meand2"]), ptr_or_null(arrs["meanlogd2"]),
        ptr_or_null(arrs["meand3"]), ptr_or_null(arrs["meanlogd3"]),
        ptr_or_null(arrs["meanu"]), ptr_or_null(arrs["meanv"]),
        ptr_or_null(arrs["weight"]), ptr_or_null(arrs["weight_im"]),
        ptr_or_null(arrs["ntri"]),
    ]

    t0 = time.perf_counter()
    if kind == "auto":
        rc = lib.fc_corr3_process_auto(DTYPE_MAP[corr_name[0]], bt, *geom, h1, metric, quick, *out_ptrs)
    elif kind == "cross12":
        rc = lib.fc_corr3_process_cross12(DTYPE_MAP[corr_name[0]], DTYPE_MAP[corr_name[1]], DTYPE_MAP[corr_name[2]], bt, *geom, h1, h2, ordered, metric, quick, *out_ptrs)
    elif kind == "cross21":
        rc = lib.fc_corr3_process_cross21(DTYPE_MAP[corr_name[0]], DTYPE_MAP[corr_name[1]], DTYPE_MAP[corr_name[2]], bt, *geom, h1, h2, ordered, metric, quick, *out_ptrs)
    elif kind == "cross":
        rc = lib.fc_corr3_process_cross(DTYPE_MAP[corr_name[0]], DTYPE_MAP[corr_name[1]], DTYPE_MAP[corr_name[2]], bt, *geom, h1, h2, h3, ordered, metric, quick, *out_ptrs)
    else:
        raise ValueError(f"Unknown kind={kind}")
    dt = time.perf_counter() - t0

    lib.fc_field_free(h1)
    if h2:
        lib.fc_field_free(h2)
    if h3:
        lib.fc_field_free(h3)
    if rc != 0:
        raise RuntimeError(f"fc_corr3_process_{kind} failed with rc={rc}")
    return {"arrays": arrs, "elapsed_s": dt, "ntot": p["ntot"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", type=Path, default=Path("/home/anut/F-CUDA_corr/build/libfcorr_cpu.so"))
    ap.add_argument("--matrix", type=Path, default=Path("/home/anut/F-CUDA_corr/tests/matrix_3pt.yaml"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--filter", type=str, default="")
    args = ap.parse_args()

    lib = load_fcorr_3pt_lib(args.lib)
    lib.fc_reset_mp_k_clamp_count()
    if hasattr(lib, "fc_gpu_reset_stats"):
        lib.fc_gpu_reset_stats()

    cfg = yaml.safe_load(args.matrix.read_text())
    defaults = cfg["defaults"]
    cases = [merge_defaults(defaults, c) for c in cfg["cases"]]
    if args.filter:
        cases = [c for c in cases if args.filter in c["id"]]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "runner": f"fcorr_3pt:{args.lib.name}",
        "threads": args.threads,
        "host": platform.node(),
        "cases": {},
    }

    t_all = time.perf_counter()
    for idx, case in enumerate(cases, 1):
        cid = case["id"]
        res = run_case(lib, case, args.threads)
        np.savez(args.out_dir / f"{cid}.npz", **res["arrays"])
        manifest["cases"][cid] = {
            "elapsed_s": res["elapsed_s"],
            "ntot": res["ntot"],
            "sum_ntri": float(np.sum(res["arrays"]["ntri"])),
            "sum_weight": float(np.sum(res["arrays"]["weight"])),
        }
        if idx % 20 == 0 or idx == len(cases):
            print(f"[fcorr 3pt {args.lib.name} t={args.threads}] {idx}/{len(cases)} last={cid} ({res['elapsed_s']:.3f}s)")

    manifest["total_elapsed_s"] = time.perf_counter() - t_all
    manifest["mp_k_clamp_count"] = int(lib.fc_get_mp_k_clamp_count())
    if hasattr(lib, "fc_gpu_get_stats"):
        pv = ctypes.c_int64(0)
        ms = ctypes.c_double(0.0)
        ts = ctypes.c_int64(0)
        gc_cnt = ctypes.c_int64(0)
        lib.fc_gpu_get_stats(ctypes.byref(pv), ctypes.byref(ms), ctypes.byref(ts), ctypes.byref(gc_cnt))
        manifest["gpu_stats"] = {
            "peak_vram_bytes": pv.value,
            "peak_vram_mib": pv.value / (1024.0 * 1024.0),
            "max_slice_ms": ms.value,
            "total_slices": ts.value,
            "gpu_calls": gc_cnt.value,
        }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
