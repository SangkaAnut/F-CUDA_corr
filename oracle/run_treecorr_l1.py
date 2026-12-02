"""Run the L1 TreeCorr 5.1.4 compiled (_treecorr) oracle over tests/matrix.yaml."""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

import coord
import numpy as np
import treecorr
from treecorr import _treecorr
import yaml

from catalogs import make_catalog

REF_COMMIT = "bc49781e1b5318deb5a067f0604eba8fe07c2510"

COORD_MAP = {
    "flat": _treecorr.Flat,
    "spherical": _treecorr.Sphere,
    "3d": _treecorr.ThreeD,
}
COORD_SUFFIX = {
    "flat": "Flat",
    "spherical": "Sphere",
    "3d": "ThreeD",
}
METRIC_MAP = {
    "Euclidean": _treecorr.Euclidean,
    "Rperp": _treecorr.Rperp,
    "Rlens": _treecorr.Rlens,
    "Arc": _treecorr.Arc,
    "OldRperp": _treecorr.OldRperp,
    "Periodic": _treecorr.Periodic,
}
BINTYPE_MAP = {
    "Log": _treecorr.Log,
    "Linear": _treecorr.Linear,
    "TwoD": _treecorr.TwoD,
}
SPLIT_MAP = {
    "mean": _treecorr.Mean,
    "median": _treecorr.Median,
    "middle": _treecorr.Middle,
    "random": _treecorr.Random,
}


def resolve_sep_units(sep_units: str) -> float:
    if not sep_units:
        return 1.0
    return float(coord.AngleUnit.from_name(sep_units) / coord.radians)


def resolve_params(case: dict[str, Any]) -> dict[str, Any]:
    bin_type = case["bin_type"]
    sep_unit_val = resolve_sep_units(case.get("sep_units", ""))
    min_sep = float(case["min_sep"])
    max_sep = float(case["max_sep"])
    nbins = int(case["nbins"])

    _min_sep = min_sep * sep_unit_val
    _max_sep = max_sep * sep_unit_val
    if bin_type == "Log":
        bin_size = math.log(max_sep / min_sep) / nbins
        _bin_size = bin_size
        _nbins = nbins
    elif bin_type == "Linear":
        bin_size = (max_sep - min_sep) / nbins
        _bin_size = bin_size * sep_unit_val
        _nbins = nbins
    elif bin_type == "TwoD":
        bin_size = 2.0 * max_sep / nbins
        _bin_size = bin_size * sep_unit_val
        _nbins = nbins * nbins
    else:
        raise ValueError(f"Unknown bin_type={bin_type}")

    bin_slop = float(case["bin_slop"])
    angle_slop = float(case["angle_slop"])
    b = _bin_size * bin_slop
    a = angle_slop

    if case["metric"] == "Euclidean":
        if bin_type == "Log":
            b1 = min(a, b)
            min_size = _min_sep * b1 / (2.0 + 3.0 * b1)
            max_size = _max_sep * b1
        else:
            min_size = min(a * _min_sep / (2.0 + 3.0 * a), b / 2.0)
            max_size = min(a * _max_sep, b)
    else:
        min_size = 0.0
        max_size = 0.0

    if bool(case.get("brute", False)):
        min_size = 0.0

    min_rpar = case.get("min_rpar")
    max_rpar = case.get("max_rpar")
    minrpar = -sys.float_info.max if min_rpar is None else float(min_rpar)
    maxrpar = sys.float_info.max if max_rpar is None else float(max_rpar)

    return {
        "_min_sep": _min_sep,
        "_max_sep": _max_sep,
        "_nbins": _nbins,
        "_bin_size": _bin_size,
        "b": b,
        "a": a,
        "min_size": min_size,
        "max_size": max_size,
        "minrpar": minrpar,
        "maxrpar": maxrpar,
        "xperiod": float(case.get("xperiod", 0.0)),
        "yperiod": float(case.get("yperiod", 0.0)),
        "zperiod": float(case.get("zperiod", 0.0)),
    }


def prepare_xyz(cat: dict[str, Any]) -> dict[str, Any]:
    if cat["coords"] == "spherical":
        n = cat["n"]
        x = np.empty(n, dtype=np.float64)
        y = np.empty(n, dtype=np.float64)
        z = np.empty(n, dtype=np.float64)
        rx = np.array([], dtype=np.float64)
        _treecorr.GenerateXYZ(x, y, z, cat["ra"], cat["dec"], rx)
        cat["x"] = x
        cat["y"] = y
        cat["z"] = z
    return cat


def build_field(
    letter: str,
    cat: dict[str, Any],
    *,
    min_size: float,
    max_size: float,
    split_method: str,
    brute: bool,
    min_top: int,
    max_top: int,
) -> Any:
    cls_name = f"{letter}Field{COORD_SUFFIX[cat['coords']]}"
    cls = getattr(_treecorr, cls_name)
    z = cat["z"] if "z" in cat else np.array([], dtype=np.float64)
    w = cat["w"]
    wpos = cat["wpos"]
    sm = SPLIT_MAP[split_method]
    seed = 0
    if letter == "N":
        return cls(cat["x"], cat["y"], z, w, wpos, min_size, max_size, sm, seed, brute, min_top, max_top)
    if letter == "K":
        return cls(cat["x"], cat["y"], z, cat["k"], w, wpos, min_size, max_size, sm, seed, brute, min_top, max_top)
    return cls(cat["x"], cat["y"], z, cat["z1"], cat["z2"], w, wpos, min_size, max_size, sm, seed, brute, min_top, max_top)


def allocate_xi(pair_type: str, nbins_total: int) -> list[np.ndarray]:
    d1, d2 = pair_type[0], pair_type[1]
    empty = np.array([], dtype=np.float64)
    if pair_type == "NN":
        return [empty.copy(), empty.copy(), empty.copy(), empty.copy()]
    if pair_type in ("NK", "KK"):
        return [np.zeros(nbins_total, dtype=np.float64), empty.copy(), empty.copy(), empty.copy()]
    if d1 in ("N", "K") or d2 in ("N", "K"):
        return [
            np.zeros(nbins_total, dtype=np.float64),
            np.zeros(nbins_total, dtype=np.float64),
            empty.copy(),
            empty.copy(),
        ]
    return [
        np.zeros(nbins_total, dtype=np.float64),
        np.zeros(nbins_total, dtype=np.float64),
        np.zeros(nbins_total, dtype=np.float64),
        np.zeros(nbins_total, dtype=np.float64),
    ]


def subset_cat(cat: dict[str, Any], mask: np.ndarray) -> dict[str, Any]:
    out = {"coords": cat["coords"], "n": int(np.count_nonzero(mask))}
    for key in ("x", "y", "z", "w", "k", "z1", "z2"):
        if key in cat:
            out[key] = np.ascontiguousarray(cat[key][mask], dtype=np.float64)
    out["wpos"] = (
        np.ascontiguousarray(cat["wpos"][mask], dtype=np.float64)
        if cat["wpos"].size > 0
        else np.array([], dtype=np.float64)
    )
    return out


def run_case(case: dict[str, Any]) -> dict[str, Any]:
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

    cat1 = prepare_xyz(
        make_catalog(
            coords=coords,
            n=int(case["n"]),
            seed=int(case["seed"]),
            kind=cat_kind,
            weights=case["weights"],
            dtype_letters=pt,
            bin_edges_info=bin_info,
            npatch=int(case.get("npatch", 0)),
        )
    )

    cat2 = None
    if cat_kind == "patches":
        # Exercise KMeansAssign on explicit patch_centers, then cross patch 0 vs patch 1
        f_full = build_field(
            d1, cat1,
            min_size=p["min_size"], max_size=p["max_size"],
            split_method=case["split_method"], brute=bool(case["brute"]),
            min_top=int(case["min_top"]), max_top=int(case["max_top"]),
        )
        centers = cat1["patch_centers"]
        patches = np.empty(cat1["n"], dtype=np.int64)
        f_full.KMeansAssign(centers, centers.shape[0], patches)
        cat_p0 = subset_cat(cat1, patches == 0)
        cat_p1 = subset_cat(cat1, patches == 1)
        del f_full, cat1
        cat1, cat2 = cat_p0, cat_p1
        effective_kind = "cross"
    elif case["kind"] == "cross":
        cat2 = prepare_xyz(
            make_catalog(
                coords=coords,
                n=int(case["n"]),
                seed=int(case["seed"]) + 100000,
                kind=cat_kind,
                weights=case["weights"],
                dtype_letters=pt,
                bin_edges_info=bin_info,
            )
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

    corr_cls = getattr(_treecorr, f"{pt}Corr")
    corr = corr_cls(
        BINTYPE_MAP[case["bin_type"]],
        p["_min_sep"],
        p["_max_sep"],
        nb_tot,
        p["_bin_size"],
        p["b"],
        p["a"],
        p["minrpar"],
        p["maxrpar"],
        p["xperiod"],
        p["yperiod"],
        p["zperiod"],
        xi[0],
        xi[1],
        xi[2],
        xi[3],
        meanr,
        meanlogr,
        weight,
        npairs,
    )

    f1 = build_field(
        d1, cat1,
        min_size=p["min_size"], max_size=p["max_size"],
        split_method=case["split_method"], brute=bool(case["brute"]),
        min_top=int(case["min_top"]), max_top=int(case["max_top"]),
    )
    quick = bool(case.get("corr_only", False))
    metric_enum = METRIC_MAP[case["metric"]]

    f2 = None
    if effective_kind == "auto":
        corr.processAuto(f1, False, quick, metric_enum)
        f2_nobj = int(f1.getNObj())
        f2_size = float(f1.getSize())
        f2_ntop = int(f1.getNTopLevel())
    else:
        assert cat2 is not None
        f2 = build_field(
            d2, cat2,
            min_size=p["min_size"], max_size=p["max_size"],
            split_method=case["split_method"], brute=bool(case["brute"]),
            min_top=int(case["min_top"]), max_top=int(case["max_top"]),
        )
        corr.processCross(f1, f2, False, quick, metric_enum)
        f2_nobj = int(f2.getNObj())
        f2_size = float(f2.getSize())
        f2_ntop = int(f2.getNTopLevel())

    res = {
        "xi0": xi[0],
        "xi1": xi[1],
        "xi2": xi[2],
        "xi3": xi[3],
        "meanr": meanr,
        "meanlogr": meanlogr,
        "weight": weight,
        "npairs": npairs,
        "field1_nobj": np.int64(f1.getNObj()),
        "field1_size": np.float64(f1.getSize()),
        "field1_ntop": np.int64(f1.getNTopLevel()),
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

    del f1, f2, corr, cat1, cat2
    gc.collect()
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="Run L1 TreeCorr oracle over matrix.yaml")
    parser.add_argument("--matrix", default="/home/anut/F-CUDA_corr/tests/matrix.yaml")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-threads", type=int, default=1)
    parser.add_argument("--tag", default=None, help="Filter to cases with this tag")
    parser.add_argument("--case", default=None, help="Run only one case id")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = yaml.safe_load(Path(args.matrix).read_text())["cases"]

    if args.tag:
        cases = [c for c in cases if args.tag in c.get("tags", [])]
    if args.case:
        cases = [c for c in cases if c["id"] == args.case]
    if not cases:
        print("No matching cases found", file=sys.stderr)
        return 1

    actual_threads = _treecorr.SetOMPThreads(int(args.n_threads))
    t0 = time.perf_counter()
    for idx, c in enumerate(cases, 1):
        ct0 = time.perf_counter()
        res = run_case(c)
        np.savez(out_dir / f"{c['id']}.npz", **res)
        dt = time.perf_counter() - ct0
        if not args.quiet:
            print(
                f"[{idx:3d}/{len(cases)}] {c['id']:50s} "
                f"npairs={int(np.sum(res['npairs'])):12d} dt={dt:6.3f}s"
            )
    total_dt = time.perf_counter() - t0
    ru = resource.getrusage(resource.RUSAGE_SELF)

    manifest = {
        "treecorr_version": treecorr.__version__,
        "treecorr_ref_commit": REF_COMMIT,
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
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Done: {len(cases)} cases in {total_dt:.2f}s (peak RSS {ru.ru_maxrss / 1024:.1f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
