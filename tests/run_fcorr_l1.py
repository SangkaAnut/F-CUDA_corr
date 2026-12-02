"""Run the L1 fcorr CPU core over tests/matrix.yaml via ctypes."""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT_DIR = Path("/home/anut/F-CUDA_corr")
sys.path.insert(0, str(ROOT_DIR / "oracle"))

from catalogs import make_catalog  # noqa: E402
from run_treecorr_l1 import allocate_xi, resolve_params, subset_cat  # noqa: E402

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
BINTYPE_MAP = {"Log": 0, "Linear": 1, "TwoD": 2}
SPLIT_MAP = {"middle": 0, "median": 1, "mean": 2, "random": 3}


def load_fcorr_lib(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))

    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_f64 = ctypes.c_double
    c_p = ctypes.c_void_p

    lib.fc_set_omp_threads.argtypes = [c_i32]
    lib.fc_set_omp_threads.restype = c_i32
    lib.fc_get_omp_threads.argtypes = []
    lib.fc_get_omp_threads.restype = c_i32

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
    lib.fc_field_get_nobj.argtypes = [c_i32]
    lib.fc_field_get_nobj.restype = c_i64
    lib.fc_field_get_size.argtypes = [c_i32]
    lib.fc_field_get_size.restype = c_f64
    lib.fc_field_get_ntoplevel.argtypes = [c_i32]
    lib.fc_field_get_ntoplevel.restype = c_i64

    lib.fc_field_kmeans_assign.argtypes = [c_i32, c_p, c_i32, c_p, c_i64]
    lib.fc_field_kmeans_assign.restype = c_i32

    lib.fc_corr2_process_auto.argtypes = [
        c_i32, c_i32,
        c_f64, c_f64, c_i32, c_f64, c_f64, c_f64,
        c_f64, c_f64, c_f64, c_f64, c_f64,
        c_i32, c_i32, c_i32,
        c_p, c_p, c_p, c_p, c_p, c_p, c_p, c_p,
    ]
    lib.fc_corr2_process_auto.restype = c_i32

    lib.fc_corr2_process_cross.argtypes = [
        c_i32, c_i32, c_i32,
        c_f64, c_f64, c_i32, c_f64, c_f64, c_f64,
        c_f64, c_f64, c_f64, c_f64, c_f64,
        c_i32, c_i32, c_i32, c_i32,
        c_p, c_p, c_p, c_p, c_p, c_p, c_p, c_p,
    ]
    lib.fc_corr2_process_cross.restype = c_i32

    if hasattr(lib, "fc_gpu_reset_stats"):
        lib.fc_gpu_reset_stats.argtypes = []
        lib.fc_gpu_reset_stats.restype = None
    if hasattr(lib, "fc_gpu_get_stats"):
        lib.fc_gpu_get_stats.argtypes = [c_p, c_p, c_p, c_p]
        lib.fc_gpu_get_stats.restype = None

    return lib


def prepare_xyz_fcorr(lib: ctypes.CDLL, cat: dict[str, Any]) -> dict[str, Any]:
    if cat["coords"] == "spherical":
        n = cat["n"]
        ra = np.ascontiguousarray(cat["ra"], dtype=np.float64)
        dec = np.ascontiguousarray(cat["dec"], dtype=np.float64)
        x = np.empty(n, dtype=np.float64)
        y = np.empty(n, dtype=np.float64)
        z = np.empty(n, dtype=np.float64)
        lib.fc_generate_xyz(
            n, ra.ctypes.data, dec.ctypes.data, None, 0,
            x.ctypes.data, y.ctypes.data, z.ctypes.data,
        )
        cat["x"] = x
        cat["y"] = y
        cat["z"] = z
    return cat


def build_field_fcorr(
    lib: ctypes.CDLL,
    letter: str,
    cat: dict[str, Any],
    *,
    min_size: float,
    max_size: float,
    split_method: str,
    brute: bool,
    min_top: int,
    max_top: int,
) -> int:
    x = np.ascontiguousarray(cat["x"], dtype=np.float64)
    y = np.ascontiguousarray(cat["y"], dtype=np.float64)
    has_z = 1 if "z" in cat else 0
    z_ptr = np.ascontiguousarray(cat["z"], dtype=np.float64).ctypes.data if has_z else None
    w = np.ascontiguousarray(cat["w"], dtype=np.float64)
    has_wpos = 1 if cat["wpos"].size > 0 else 0
    wpos_ptr = np.ascontiguousarray(cat["wpos"], dtype=np.float64).ctypes.data if has_wpos else None

    has_d1 = 0
    has_d2 = 0
    d1_ptr = None
    d2_ptr = None
    if letter == "K":
        has_d1 = 1
        d1_ptr = np.ascontiguousarray(cat["k"], dtype=np.float64).ctypes.data
    elif letter != "N":
        has_d1 = 1
        has_d2 = 1
        d1_ptr = np.ascontiguousarray(cat["z1"], dtype=np.float64).ctypes.data
        d2_ptr = np.ascontiguousarray(cat["z2"], dtype=np.float64).ctypes.data

    h = lib.fc_field_create(
        DTYPE_MAP[letter],
        COORD_MAP[cat["coords"]],
        int(cat["n"]),
        x.ctypes.data,
        y.ctypes.data,
        z_ptr,
        has_z,
        d1_ptr,
        d2_ptr,
        has_d1,
        has_d2,
        w.ctypes.data,
        wpos_ptr,
        has_wpos,
        float(min_size),
        float(max_size),
        SPLIT_MAP[split_method],
        0,
        1 if brute else 0,
        int(min_top),
        int(max_top),
    )
    if h < 1:
        raise RuntimeError(f"fc_field_create failed with handle={h}")
    return int(h)


def run_case(lib: ctypes.CDLL, case: dict[str, Any]) -> dict[str, Any]:
    p = resolve_params(case)
    coords = case["coords"]
    pt = case["pair_type"]
    d1, d2 = pt[0], pt[1]
    cat_kind = case.get("cat_kind", "standard")
    bin_info = {
        "min_sep": p["_min_sep"],
        "max_sep": p["_max_sep"],
        "nbins": int(case["nbins"]),
        "bin_type": case["bin_type"],
    }

    cat1 = prepare_xyz_fcorr(
        lib,
        make_catalog(
            coords=coords,
            n=int(case["n"]),
            seed=int(case["seed"]),
            kind=cat_kind,
            weights=case["weights"],
            dtype_letters=pt,
            bin_edges_info=bin_info,
            npatch=int(case.get("npatch", 0)),
        ),
    )

    cat2 = None
    if cat_kind == "patches":
        h_full = build_field_fcorr(
            lib, d1, cat1,
            min_size=p["min_size"], max_size=p["max_size"],
            split_method=case["split_method"], brute=bool(case["brute"]),
            min_top=int(case["min_top"]), max_top=int(case["max_top"]),
        )
        centers = np.ascontiguousarray(cat1["patch_centers"], dtype=np.float64)
        patches = np.empty(cat1["n"], dtype=np.int64)
        rc = lib.fc_field_kmeans_assign(
            h_full, centers.ctypes.data, centers.shape[0], patches.ctypes.data, cat1["n"]
        )
        if rc != 0:
            raise RuntimeError(f"fc_field_kmeans_assign failed rc={rc}")
        lib.fc_field_free(h_full)
        cat_p0 = subset_cat(cat1, patches == 0)
        cat_p1 = subset_cat(cat1, patches == 1)
        del cat1
        cat1, cat2 = cat_p0, cat_p1
        effective_kind = "cross"
    elif case["kind"] == "cross":
        cat2 = prepare_xyz_fcorr(
            lib,
            make_catalog(
                coords=coords,
                n=int(case["n"]),
                seed=int(case["seed"]) + 100000,
                kind=cat_kind,
                weights=case["weights"],
                dtype_letters=pt,
                bin_edges_info=bin_info,
            ),
        )
        effective_kind = "cross"
    else:
        effective_kind = "auto"

    nb_tot = p["_nbins"]
    xi = allocate_xi(pt, nb_tot)
    meanr = np.zeros(nb_tot, dtype=np.float64)
    meanlogr = np.zeros(nb_tot, dtype=np.float64)
    weight = np.zeros(nb_tot, dtype=np.float64)
    npairs = np.zeros(nb_tot, dtype=np.float64)

    xi_ptrs = [arr.ctypes.data if arr.size > 0 else None for arr in xi]

    h1 = build_field_fcorr(
        lib, d1, cat1,
        min_size=p["min_size"], max_size=p["max_size"],
        split_method=case["split_method"], brute=bool(case["brute"]),
        min_top=int(case["min_top"]), max_top=int(case["max_top"]),
    )
    quick = 1 if bool(case.get("corr_only", False)) else 0
    metric_enum = METRIC_MAP[case["metric"]]
    bt_enum = BINTYPE_MAP[case["bin_type"]]

    h2 = -1
    if effective_kind == "auto":
        rc = lib.fc_corr2_process_auto(
            DTYPE_MAP[d1], bt_enum,
            p["_min_sep"], p["_max_sep"], nb_tot, p["_bin_size"],
            p["b"], p["a"], p["minrpar"], p["maxrpar"],
            p["xperiod"], p["yperiod"], p["zperiod"],
            h1, metric_enum, quick,
            xi_ptrs[0], xi_ptrs[1], xi_ptrs[2], xi_ptrs[3],
            meanr.ctypes.data, meanlogr.ctypes.data, weight.ctypes.data, npairs.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"fc_corr2_process_auto failed rc={rc}")
        f2_nobj = int(lib.fc_field_get_nobj(h1))
        f2_size = float(lib.fc_field_get_size(h1))
        f2_ntop = int(lib.fc_field_get_ntoplevel(h1))
    else:
        assert cat2 is not None
        h2 = build_field_fcorr(
            lib, d2, cat2,
            min_size=p["min_size"], max_size=p["max_size"],
            split_method=case["split_method"], brute=bool(case["brute"]),
            min_top=int(case["min_top"]), max_top=int(case["max_top"]),
        )
        rc = lib.fc_corr2_process_cross(
            DTYPE_MAP[d1], DTYPE_MAP[d2], bt_enum,
            p["_min_sep"], p["_max_sep"], nb_tot, p["_bin_size"],
            p["b"], p["a"], p["minrpar"], p["maxrpar"],
            p["xperiod"], p["yperiod"], p["zperiod"],
            h1, h2, metric_enum, quick,
            xi_ptrs[0], xi_ptrs[1], xi_ptrs[2], xi_ptrs[3],
            meanr.ctypes.data, meanlogr.ctypes.data, weight.ctypes.data, npairs.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"fc_corr2_process_cross failed rc={rc}")
        f2_nobj = int(lib.fc_field_get_nobj(h2))
        f2_size = float(lib.fc_field_get_size(h2))
        f2_ntop = int(lib.fc_field_get_ntoplevel(h2))

    res = {
        "xi0": xi[0],
        "xi1": xi[1],
        "xi2": xi[2],
        "xi3": xi[3],
        "meanr": meanr,
        "meanlogr": meanlogr,
        "weight": weight,
        "npairs": npairs,
        "field1_nobj": np.int64(lib.fc_field_get_nobj(h1)),
        "field1_size": np.float64(lib.fc_field_get_size(h1)),
        "field1_ntop": np.int64(lib.fc_field_get_ntoplevel(h1)),
        "field2_nobj": np.int64(f2_nobj),
        "field2_size": np.float64(f2_size),
        "field2_ntop": np.int64(f2_ntop),
        "min_sep_nat": np.float64(p["_min_sep"]),
        "max_sep_nat": np.float64(p["_max_sep"]),
        "bin_size_nat": np.float64(p["_bin_size"]),
        "nbins_total": np.int64(nb_tot),
        "nbins_1d": np.int64(case["nbins"]),
        "pair_type": np.array(pt),
        "bin_type": np.array(case["bin_type"]),
        "kind": np.array(effective_kind),
    }

    lib.fc_field_free(h1)
    if h2 >= 1:
        lib.fc_field_free(h2)
    del cat1, cat2
    gc.collect()
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="Run L1 fcorr CPU core over matrix.yaml")
    parser.add_argument("--lib", default="/home/anut/F-CUDA_corr/build/libfcorr_cpu_gfortran.so")
    parser.add_argument("--matrix", default="/home/anut/F-CUDA_corr/tests/matrix.yaml")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-threads", type=int, default=1)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--case", default=None)
    parser.add_argument("--exact-only", action="store_true")
    parser.add_argument("--tree-only", action="store_true")
    parser.add_argument("--gpu-stats", action="store_true")
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    lib = load_fcorr_lib(Path(args.lib))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = yaml.safe_load(Path(args.matrix).read_text())["cases"]

    if args.tag:
        cases = [c for c in cases if args.tag in c.get("tags", [])]
    if args.exact_only:
        cases = [c for c in cases if c["mode"].startswith("exact")]
    if args.tree_only:
        cases = [c for c in cases if c["mode"].startswith("tree")]
    if args.case:
        cases = [c for c in cases if c["id"] == args.case]
    if not cases:
        print("No matching cases found", file=sys.stderr)
        return 1

    actual_threads = lib.fc_set_omp_threads(int(args.n_threads))
    per_case_stats = []
    max_slice_overall_ms = 0.0
    max_vram_overall_bytes = 0

    t0 = time.perf_counter()
    for idx, c in enumerate(cases, 1):
        if args.gpu_stats and hasattr(lib, "fc_gpu_reset_stats"):
            lib.fc_gpu_reset_stats()
        ct0 = time.perf_counter()
        res = run_case(lib, c)
        np.savez(out_dir / f"{c['id']}.npz", **res)
        dt = time.perf_counter() - ct0

        gpu_info = {}
        if args.gpu_stats and hasattr(lib, "fc_gpu_get_stats"):
            pv = ctypes.c_int64(0)
            ms = ctypes.c_double(0.0)
            ts = ctypes.c_int64(0)
            gc_cnt = ctypes.c_int64(0)
            lib.fc_gpu_get_stats(
                ctypes.byref(pv), ctypes.byref(ms), ctypes.byref(ts), ctypes.byref(gc_cnt)
            )
            max_slice_overall_ms = max(max_slice_overall_ms, float(ms.value))
            max_vram_overall_bytes = max(max_vram_overall_bytes, int(pv.value))
            gpu_info = {
                "id": c["id"],
                "wall_time_s": round(dt, 4),
                "npairs": int(np.sum(res["npairs"])),
                "gpu_calls": int(gc_cnt.value),
                "total_slices": int(ts.value),
                "max_slice_ms": round(float(ms.value), 3),
                "peak_vram_bytes": int(pv.value),
                "peak_vram_mb": round(float(pv.value) / (1024.0 * 1024.0), 3),
            }
            per_case_stats.append(gpu_info)

        if not args.quiet:
            extra = ""
            if gpu_info:
                extra = (
                    f" gpu_calls={gpu_info['gpu_calls']} slices={gpu_info['total_slices']}"
                    f" max_slice={gpu_info['max_slice_ms']:6.2f}ms"
                    f" vram={gpu_info['peak_vram_mb']:6.2f}MiB"
                )
            print(
                f"[{idx:3d}/{len(cases)}] {c['id']:50s} "
                f"npairs={int(np.sum(res['npairs'])):12d} dt={dt:6.3f}s{extra}"
            )
    total_dt = time.perf_counter() - t0
    ru = resource.getrusage(resource.RUSAGE_SELF)

    manifest = {
        "lib_path": str(Path(args.lib).resolve()),
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "n_threads_requested": int(args.n_threads),
        "n_threads_active": int(actual_threads),
        "hostname": platform.node(),
        "matrix_path": str(Path(args.matrix).resolve()),
        "case_count": len(cases),
        "wall_time_s": round(total_dt, 3),
        "peak_rss_kb": int(ru.ru_maxrss),
    }
    if args.gpu_stats:
        manifest["gpu_summary"] = {
            "max_slice_ms": round(max_slice_overall_ms, 3),
            "peak_vram_bytes": int(max_vram_overall_bytes),
            "peak_vram_mb": round(float(max_vram_overall_bytes) / (1024.0 * 1024.0), 3),
            "cases": per_case_stats,
        }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if args.summary_json:
        Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary_json).write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Done: {len(cases)} cases in {total_dt:.2f}s (peak RSS {ru.ru_maxrss / 1024:.1f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
