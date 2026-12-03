"""Run the L1 TreeCorr 5.1.4 compiled (_treecorr) 3-point oracle over tests/matrix_3pt.yaml."""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from treecorr import _treecorr
import yaml

COORD_MAP = {"flat": _treecorr.Flat, "spherical": _treecorr.Sphere, "3d": _treecorr.ThreeD}
COORD_SUFFIX = {"flat": "Flat", "spherical": "Sphere", "3d": "ThreeD"}
METRIC_MAP = {
    "Euclidean": _treecorr.Euclidean,
    "Rperp": _treecorr.Rperp,
    "Rlens": _treecorr.Rlens,
    "Arc": _treecorr.Arc,
    "OldRperp": _treecorr.OldRperp,
    "Periodic": _treecorr.Periodic,
}
BINTYPE_MAP = {
    "LogRUV": _treecorr.LogRUV,
    "LogSAS": _treecorr.LogSAS,
    "LogMultipole": _treecorr.LogMultipole,
}
SPLIT_MAP = {
    "mean": _treecorr.Mean,
    "median": _treecorr.Median,
    "middle": _treecorr.Middle,
    "random": _treecorr.Random,
}


def make_3pt_catalog(
    coords: str,
    n: int,
    seed: int,
    box_size: float = 10.0,
    edge: str = "",
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    cat: dict[str, Any] = {"coords": coords, "n": n}
    if coords == "flat":
        x = rng.uniform(0.0, box_size, size=n)
        y = rng.uniform(0.0, box_size, size=n)
        if edge == "dups" and n >= 10:
            x[1:5] = x[0]
            y[1:5] = y[0]
            x[6:9] = x[5]
            y[6:9] = y[5]
        cat["x"] = np.ascontiguousarray(x, dtype=np.float64)
        cat["y"] = np.ascontiguousarray(y, dtype=np.float64)
    elif coords == "spherical":
        ra = rng.uniform(0.0, 0.8, size=n)
        dec = rng.uniform(-0.4, 0.4, size=n)
        cat["ra"] = np.ascontiguousarray(ra, dtype=np.float64)
        cat["dec"] = np.ascontiguousarray(dec, dtype=np.float64)
    elif coords == "3d":
        x = rng.uniform(2.0, 2.0 + box_size, size=n)
        y = rng.uniform(2.0, 2.0 + box_size, size=n)
        z = rng.uniform(2.0, 2.0 + box_size, size=n)
        cat["x"] = np.ascontiguousarray(x, dtype=np.float64)
        cat["y"] = np.ascontiguousarray(y, dtype=np.float64)
        cat["z"] = np.ascontiguousarray(z, dtype=np.float64)
    else:
        raise ValueError(f"Unknown coords={coords}")

    w = rng.uniform(0.3, 1.7, size=n)
    if edge == "wzero":
        w[::5] = 0.0
    elif edge == "negw":
        w[::4] = -w[::4]
    k = rng.normal(0.1, 0.5, size=n)
    g1 = rng.normal(0.02, 0.25, size=n)
    g2 = rng.normal(-0.01, 0.25, size=n)
    cat["w"] = np.ascontiguousarray(w, dtype=np.float64)
    cat["k"] = np.ascontiguousarray(k, dtype=np.float64)
    cat["g1"] = np.ascontiguousarray(g1, dtype=np.float64)
    cat["g2"] = np.ascontiguousarray(g2, dtype=np.float64)
    return cat


def merge_defaults(defaults: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    out = dict(defaults)
    out.update(case)
    return out


def resolve_3pt_params(case: dict[str, Any]) -> dict[str, Any]:
    bt = case["bin_type"]
    min_sep = float(case["min_sep"])
    max_sep = float(case["max_sep"])
    nbins = int(case["nbins"])
    bin_size = math.log(max_sep / min_sep) / nbins
    b = bin_size * float(case["bin_slop"])
    a = float(case["angle_slop"])

    if bt == "LogRUV":
        minu = float(case["min_u"])
        maxu = float(case["max_u"])
        nubins = int(case["nubins"])
        ubinsize = (maxu - minu) / nubins
        bu = ubinsize * float(case["u_slop"])
        minv = float(case["min_v"])
        maxv = float(case["max_v"])
        nvbins = int(case["nvbins"])
        vbinsize = (maxv - minv) / nvbins
        bv = vbinsize * float(case["v_slop"])
        ntot = nbins * nubins * nvbins * 2
    elif bt == "LogSAS":
        minu = float(case["min_phi"])
        maxu = float(case["max_phi"])
        nubins = int(case["nphibins"])
        ubinsize = (maxu - minu) / nubins
        bu = ubinsize * float(case["u_slop"])
        minv = 0.0
        maxv = 0.0
        nvbins = 0
        vbinsize = 0.0
        bv = 0.0
        ntot = nbins * nbins * nubins
    elif bt == "LogMultipole":
        minu = 0.0
        maxu = 0.0
        nubins = int(case["max_n"])
        ubinsize = 0.0
        bu = 0.0
        minv = 0.0
        maxv = 0.0
        nvbins = nbins * (2 * nubins + 1)
        vbinsize = 0.0
        bv = 0.0
        ntot = nbins * nbins * (2 * nubins + 1)
    else:
        raise ValueError(f"Unknown bin_type={bt}")

    if case["metric"] == "Euclidean":
        b1 = min(a, b)
        min_size = min_sep * b1 / (2.0 + 3.0 * b1)
        max_size = max_sep * b1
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
        "min_sep": min_sep,
        "max_sep": max_sep,
        "nbins": nbins,
        "bin_size": bin_size,
        "b": b,
        "a": a,
        "minu": minu,
        "maxu": maxu,
        "nubins": nubins,
        "ubinsize": ubinsize,
        "bu": bu,
        "minv": minv,
        "maxv": maxv,
        "nvbins": nvbins,
        "vbinsize": vbinsize,
        "bv": bv,
        "minrpar": minrpar,
        "maxrpar": maxrpar,
        "xp": float(case.get("xperiod", 0.0)),
        "yp": float(case.get("yperiod", 0.0)),
        "zp": float(case.get("zperiod", 0.0)),
        "min_size": min_size,
        "max_size": max_size,
        "ntot": ntot,
    }


def allocate_corr3_arrays(corr: str, bin_type: str, ntot: int) -> dict[str, np.ndarray]:
    nreal = sum(1 for c in corr if c in ("N", "K"))
    if corr == "NNN":
        n_zeta = 0
    elif nreal == 3:
        n_zeta = 2 if bin_type == "LogMultipole" else 1
    elif nreal == 2:
        n_zeta = 2
    elif nreal == 1:
        n_zeta = 4
    else:
        n_zeta = 8

    arrs: dict[str, np.ndarray] = {}
    for i in range(8):
        arrs[f"zeta{i}"] = np.zeros(ntot if i < n_zeta else 0, dtype=np.float64)
    for name in ("meand1", "meanlogd1", "meand2", "meanlogd2", "meand3", "meanlogd3", "meanu", "meanv", "weight", "ntri"):
        arrs[name] = np.zeros(ntot, dtype=np.float64)
    arrs["weight_im"] = np.zeros(ntot if bin_type == "LogMultipole" else 0, dtype=np.float64)
    return arrs


def build_tc_field(cat: dict[str, Any], dtype_ch: str, p: dict[str, Any], case: dict[str, Any]) -> Any:
    coords = cat["coords"]
    if coords == "spherical" and "x" not in cat:
        n = cat["n"]
        x = np.empty(n, dtype=np.float64)
        y = np.empty(n, dtype=np.float64)
        z = np.empty(n, dtype=np.float64)
        _treecorr.GenerateXYZ(x, y, z, cat["ra"], cat["dec"], np.zeros(0, dtype=np.float64))
        cat["x"], cat["y"], cat["z"] = x, y, z

    x = cat["x"]
    y = cat["y"]
    z = cat.get("z", np.zeros(0, dtype=np.float64))
    w = cat["w"]
    wpos = np.zeros(0, dtype=np.float64)
    sm = SPLIT_MAP[case["split_method"]]
    brute = bool(case.get("brute", False))
    seed = int(case["seed"])
    cls_name = f"{dtype_ch}Field{COORD_SUFFIX[coords]}"
    cls = getattr(_treecorr, cls_name)

    if dtype_ch == "N":
        return cls(x, y, z, w, wpos, p["min_size"], p["max_size"], sm, seed, brute, 3, 10)
    elif dtype_ch == "K":
        return cls(x, y, z, cat["k"], w, wpos, p["min_size"], p["max_size"], sm, seed, brute, 3, 10)
    else:
        return cls(x, y, z, cat["g1"], cat["g2"], w, wpos, p["min_size"], p["max_size"], sm, seed, brute, 3, 10)


def run_case(case: dict[str, Any], num_threads: int) -> dict[str, Any]:
    _treecorr.SetOMPThreads(num_threads)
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
    f1 = build_tc_field(cat1, corr_name[0], p, case)
    if kind == "cross12":
        f2 = build_tc_field(make_3pt_catalog(coords, n, seed + 101, box, edge), corr_name[1], p, case)
        f3 = None
    elif kind == "cross21":
        f2 = build_tc_field(make_3pt_catalog(coords, n, seed + 101, box, edge), corr_name[2], p, case)
        f3 = None
    elif kind == "cross":
        f2 = build_tc_field(make_3pt_catalog(coords, n, seed + 101, box, edge), corr_name[1], p, case)
        f3 = build_tc_field(make_3pt_catalog(coords, n, seed + 202, box, edge), corr_name[2], p, case)
    else:
        f2 = None
        f3 = None

    arrs = allocate_corr3_arrays(corr_name, case["bin_type"], p["ntot"])
    cls = getattr(_treecorr, f"{corr_name}Corr")
    cobj = cls(
        BINTYPE_MAP[case["bin_type"]],
        p["min_sep"], p["max_sep"], p["nbins"], p["bin_size"], p["b"], p["a"],
        p["minu"], p["maxu"], p["nubins"], p["ubinsize"], p["bu"],
        p["minv"], p["maxv"], p["nvbins"], p["vbinsize"], p["bv"],
        p["minrpar"], p["maxrpar"], p["xp"], p["yp"], p["zp"],
        arrs["zeta0"], arrs["zeta1"], arrs["zeta2"], arrs["zeta3"],
        arrs["zeta4"], arrs["zeta5"], arrs["zeta6"], arrs["zeta7"],
        arrs["meand1"], arrs["meanlogd1"], arrs["meand2"], arrs["meanlogd2"],
        arrs["meand3"], arrs["meanlogd3"], arrs["meanu"], arrs["meanv"],
        arrs["weight"], arrs["weight_im"], arrs["ntri"],
    )

    metric = METRIC_MAP[case["metric"]]
    ordered = int(case["ordered"])
    quick = bool(case.get("corr_only", False))

    t0 = time.perf_counter()
    if kind == "auto":
        cobj.processAuto(f1, False, quick, metric)
    elif kind == "cross12":
        cobj.processCross12(f1, f2, ordered, False, quick, metric)
    elif kind == "cross21":
        cobj.processCross21(f1, f2, ordered, False, quick, metric)
    elif kind == "cross":
        cobj.processCross(f1, f2, f3, ordered, False, quick, metric)
    else:
        raise ValueError(f"Unknown kind={kind}")
    dt = time.perf_counter() - t0
    return {"arrays": arrs, "elapsed_s": dt, "ntot": p["ntot"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", type=Path, default=Path("/home/anut/F-CUDA_corr/tests/matrix_3pt.yaml"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--filter", type=str, default="")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.matrix.read_text())
    defaults = cfg["defaults"]
    cases = [merge_defaults(defaults, c) for c in cfg["cases"]]
    if args.filter:
        cases = [c for c in cases if args.filter in c["id"]]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "runner": "treecorr_5.1.4_3pt",
        "threads": args.threads,
        "host": platform.node(),
        "cases": {},
    }

    t_all = time.perf_counter()
    for idx, case in enumerate(cases, 1):
        cid = case["id"]
        res = run_case(case, args.threads)
        np.savez(args.out_dir / f"{cid}.npz", **res["arrays"])
        manifest["cases"][cid] = {
            "elapsed_s": res["elapsed_s"],
            "ntot": res["ntot"],
            "sum_ntri": float(np.sum(res["arrays"]["ntri"])),
            "sum_weight": float(np.sum(res["arrays"]["weight"])),
        }
        if idx % 20 == 0 or idx == len(cases):
            print(f"[treecorr 3pt t={args.threads}] {idx}/{len(cases)} last={cid} ({res['elapsed_s']:.3f}s)")
    manifest["total_elapsed_s"] = time.perf_counter() - t_all
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
