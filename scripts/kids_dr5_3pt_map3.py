#!/usr/bin/env python3
"""KiDS-Legacy (DR5) tomographic 3-point cosmic shear (GGG LogMultipole -> SAS -> Map3) pipeline.

Runs fcorr (CPU or GPU) or native TreeCorr 5.1.4 across tomographic triplets (i, j, k),
converts LogMultipole to LogSAS via toSAS(), computes aperture-mass skewness statistics
<Map^3>, <Map^2 Mx>, <Map Mx^2>, <Mx^3> via calculateMap3(), applies Wright et al. (2025,
Table 1) multiplicative shear calibration 1 / ((1 + m_i)(1 + m_j)(1 + m_k)), and writes
per-triplet .npz/.json plus summary_3pt.json and MANIFEST_3pt.json.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

M_GOLD: tuple[float, ...] = (-0.023, -0.016, -0.011, 0.020, 0.030, 0.045)
AUTO_TRIPLETS: list[tuple[int, int, int]] = [(i, i, i) for i in range(1, 7)]


def parse_triplets(spec: str) -> list[tuple[int, int, int]]:
    if spec.strip().lower() == "auto":
        return list(AUTO_TRIPLETS)
    triplets: list[tuple[int, int, int]] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        parts = tok.split("-")
        if len(parts) != 3:
            raise ValueError(f"Invalid triplet token {tok!r}; expected 'i-j-k'")
        i, j, k = int(parts[0]), int(parts[1]), int(parts[2])
        if not (1 <= i <= 6 and 1 <= j <= 6 and 1 <= k <= 6):
            raise ValueError(f"Triplet {(i, j, k)} out of range (expected 1..6)")
        triplets.append((i, j, k))
    if not triplets:
        raise ValueError("No valid triplets specified")
    return triplets


def md5_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def git_info(repo_dir: Path) -> tuple[str | None, str | None]:
    head = branch = None
    try:
        head = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        branch = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--abbrev-ref", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        pass
    return head, branch


def read_gpu_stats(lib: Any) -> dict[str, Any]:
    pv = ctypes.c_int64(0)
    ms = ctypes.c_double(0.0)
    ts = ctypes.c_int64(0)
    gc_cnt = ctypes.c_int64(0)
    lib.fc_gpu_get_stats(ctypes.byref(pv), ctypes.byref(ms), ctypes.byref(ts), ctypes.byref(gc_cnt))
    return {
        "gpu_calls": int(gc_cnt.value),
        "total_slices": int(ts.value),
        "max_slice_ms": round(float(ms.value), 3),
        "peak_vram_mib": round(float(pv.value) / (1024.0 * 1024.0), 3),
    }


def load_catalog(treecorr_mod: Any, data_dir: Path, bin_idx: int, subsample: int) -> tuple[Any, int, float]:
    t0 = time.perf_counter()
    npz_path = data_dir / f"bin{bin_idx - 1}.npz"
    with np.load(npz_path) as d:
        s = slice(None, None, subsample) if subsample > 1 else slice(None)
        ra = np.ascontiguousarray(d["ra"][s], dtype=np.float64)
        dec = np.ascontiguousarray(d["dec"][s], dtype=np.float64)
        e1 = np.ascontiguousarray(d["e1"][s], dtype=np.float64)
        e2 = np.ascontiguousarray(d["e2"][s], dtype=np.float64)
        w = np.ascontiguousarray(d["w"][s], dtype=np.float64)
    cat = treecorr_mod.Catalog(
        ra=ra,
        dec=dec,
        ra_units="deg",
        dec_units="deg",
        g1=e1,
        g2=e2,
        w=w,
    )
    n_gal = int(cat.nobj)
    del ra, dec, e1, e2, w
    return cat, n_gal, time.perf_counter() - t0


def main() -> None:
    parser = argparse.ArgumentParser(description="KiDS-DR5 tomographic 3-pt GGG/Map3 pipeline")
    parser.add_argument("--backend", default="cpu", choices=["gpu", "cpu", "native"])
    parser.add_argument("--compiler", default="gfortran", choices=["gfortran", "nvfortran"])
    parser.add_argument("--precision", default="fp64", choices=["fp64", "fp32"])
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--threads", type=int, default=20)
    parser.add_argument("--data-dir", type=Path, default=Path("/home/anut/kids_dr5_work"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--triplets", default="auto", help="'auto' or comma-separated 'i-j-k' list")
    parser.add_argument("--min-sep", type=float, default=2.0)
    parser.add_argument("--max-sep", type=float, default=120.0)
    parser.add_argument("--nbins", type=int, default=12)
    parser.add_argument("--max-n", type=int, default=15)
    parser.add_argument("--nphi-bins", type=int, default=0, help="0 -> use max_n")
    parser.add_argument("--bin-slop", type=float, default=0.1)
    parser.add_argument("--R-arcmin", default="4,8,16,32")
    parser.add_argument("--subsample", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-hash-inputs", action="store_true")
    args = parser.parse_args()

    triplets = parse_triplets(args.triplets)
    R_arr = np.array([float(x.strip()) for x in args.R_arcmin.split(",") if x.strip()], dtype=np.float64)
    nphi = args.nphi_bins if args.nphi_bins > 0 else args.max_n
    args.out_dir.mkdir(parents=True, exist_ok=True)

    import fcorr

    if args.backend == "native":
        fcorr.uninstall()
        lib = None
    else:
        fcorr.install(
            device=args.backend,
            compiler=args.compiler,
            precision=args.precision,
            deterministic=args.deterministic,
        )
        lib = fcorr.get_lib()

    import treecorr

    metrics_list: list[dict[str, Any]] = []
    used_bins: set[int] = set()

    for i, j, k in triplets:
        used_bins.update((i, j, k))
        npz_out = args.out_dir / f"ggg_b{i}_b{j}_b{k}.npz"
        json_out = args.out_dir / f"metrics_b{i}_b{j}_b{k}.json"

        if args.resume and npz_out.is_file() and json_out.is_file():
            try:
                with np.load(npz_out) as chk:
                    _ = chk["map3"].shape
                rec = json.loads(json_out.read_text(encoding="utf-8"))
                metrics_list.append(rec)
                print(
                    f"[SKIP/RESUME] triplet ({i},{j},{k}) process_s={rec['process_s']:.2f}s ntri={rec['ntri_sum']}",
                    flush=True,
                )
                continue
            except Exception:
                pass

        # Load unique catalogs needed for this triplet
        cats: dict[int, Any] = {}
        ngals: dict[int, int] = {}
        load_s = 0.0
        for b in sorted({i, j, k}):
            cat_b, n_b, ls_b = load_catalog(treecorr, args.data_dir, b, args.subsample)
            cats[b] = cat_b
            ngals[b] = n_b
            load_s += ls_b

        if args.backend == "gpu" and lib is not None and hasattr(lib, "fc_gpu_reset_stats"):
            lib.fc_gpu_reset_stats()

        ggg = treecorr.GGGCorrelation(
            min_sep=args.min_sep,
            max_sep=args.max_sep,
            nbins=args.nbins,
            max_n=args.max_n,
            sep_units="arcmin",
            bin_type="LogMultipole",
            bin_slop=args.bin_slop,
            num_threads=args.threads,
        )

        t0 = time.perf_counter()
        if i == j == k:
            ggg.process(cats[i])
        else:
            ggg.process(cats[i], cats[j], cats[k])
        proc_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        sas = ggg.toSAS(nphi_bins=nphi)
        tosas_s = time.perf_counter() - t1

        t2 = time.perf_counter()
        (
            map3_raw,
            mapmapmx_raw,
            mapmxmap_raw,
            mxmapmap_raw,
            mxmxmap_raw,
            mxmapmx_raw,
            mapmxmx_raw,
            mx3_raw,
            var_raw,
        ) = sas.calculateMap3(R=R_arr)
        map3_s = time.perf_counter() - t2

        m_factor = 1.0 / ((1.0 + M_GOLD[i - 1]) * (1.0 + M_GOLD[j - 1]) * (1.0 + M_GOLD[k - 1]))
        map3_cal = np.asarray(map3_raw, dtype=np.float64) * m_factor
        mx3_cal = np.asarray(mx3_raw, dtype=np.float64) * m_factor
        var_cal = np.asarray(var_raw, dtype=np.float64) * (m_factor ** 2)

        # True LogMultipole triangle count lives in the m=0 slot (index max_n)
        ntri_sum = int(round(float(np.sum(ggg.ntri[:, :, ggg.max_n]))))

        np.savez(
            npz_out,
            R_arcmin=R_arr,
            m_factor=np.float64(m_factor),
            map3_raw=np.asarray(map3_raw, dtype=np.float64),
            map3=map3_cal,
            mapmapmx=np.asarray(mapmapmx_raw, dtype=np.float64) * m_factor,
            mapmxmap=np.asarray(mapmxmap_raw, dtype=np.float64) * m_factor,
            mxmapmap=np.asarray(mxmapmap_raw, dtype=np.float64) * m_factor,
            mxmxmap=np.asarray(mxmxmap_raw, dtype=np.float64) * m_factor,
            mxmapmx=np.asarray(mxmapmx_raw, dtype=np.float64) * m_factor,
            mapmxmx=np.asarray(mapmxmx_raw, dtype=np.float64) * m_factor,
            mx3_raw=np.asarray(mx3_raw, dtype=np.float64),
            mx3=mx3_cal,
            var_map3_raw=np.asarray(var_raw, dtype=np.float64),
            var_map3=var_cal,
            gam0=np.asarray(ggg.gam0),
            gam1=np.asarray(ggg.gam1),
            gam2=np.asarray(ggg.gam2),
            gam3=np.asarray(ggg.gam3),
            weight=np.asarray(ggg.weight),
            ntri=np.asarray(ggg.ntri, dtype=np.float64),
            meand1=np.asarray(ggg.meand1, dtype=np.float64),
            meand2=np.asarray(ggg.meand2, dtype=np.float64),
            meand3=np.asarray(ggg.meand3, dtype=np.float64),
            sas_gam0=np.asarray(sas.gam0),
            sas_gam1=np.asarray(sas.gam1),
            sas_gam2=np.asarray(sas.gam2),
            sas_gam3=np.asarray(sas.gam3),
            sas_weight=np.asarray(sas.weight),
            sas_ntri=np.asarray(sas.ntri, dtype=np.float64),
        )

        sigma_map3 = np.sqrt(np.maximum(var_cal, 0.0))
        rec: dict[str, Any] = {
            "bin1": i,
            "bin2": j,
            "bin3": k,
            "n_gal_1": ngals[i],
            "n_gal_2": ngals[j],
            "n_gal_3": ngals[k],
            "backend": args.backend,
            "compiler": args.compiler if args.backend == "cpu" else None,
            "precision": args.precision if args.backend == "gpu" else "fp64",
            "deterministic": bool(args.deterministic) if args.backend == "gpu" else True,
            "num_threads": args.threads,
            "nbins": args.nbins,
            "max_n": args.max_n,
            "nphi_bins": nphi,
            "min_sep_arcmin": args.min_sep,
            "max_sep_arcmin": args.max_sep,
            "bin_slop": args.bin_slop,
            "subsample": args.subsample,
            "m_factor": round(m_factor, 8),
            "load_s": round(load_s, 3),
            "process_s": round(proc_s, 3),
            "tosas_s": round(tosas_s, 3),
            "map3_s": round(map3_s, 3),
            "ntri_sum": ntri_sum,
            "R_arcmin": [float(x) for x in R_arr],
            "map3": [float(x) for x in map3_cal],
            "mx3": [float(x) for x in mx3_cal],
            "sigma_map3": [float(x) for x in sigma_map3],
        }
        if args.backend == "gpu" and lib is not None:
            rec.update(read_gpu_stats(lib))

        json_out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        metrics_list.append(rec)

        gpu_str = (
            f" max_slice={rec['max_slice_ms']:.2f}ms vram={rec['peak_vram_mib']:.1f}MiB"
            if args.backend == "gpu"
            else ""
        )
        print(
            f"[DONE] triplet ({i},{j},{k}) {args.backend}/{rec['precision']} "
            f"proc={proc_s:.2f}s toSAS={tosas_s:.2f}s map3={map3_s:.2f}s ntri={ntri_sum}{gpu_str}",
            flush=True,
        )

        cats.clear()
        del ggg, sas
        gc.collect()

    summary: dict[str, Any] = {
        "config": {
            "backend": args.backend,
            "compiler": args.compiler if args.backend == "cpu" else None,
            "precision": args.precision if args.backend == "gpu" else "fp64",
            "deterministic": bool(args.deterministic) if args.backend == "gpu" else True,
            "threads": args.threads,
            "nbins": args.nbins,
            "max_n": args.max_n,
            "nphi_bins": nphi,
            "min_sep_arcmin": args.min_sep,
            "max_sep_arcmin": args.max_sep,
            "bin_slop": args.bin_slop,
            "R_arcmin": [float(x) for x in R_arr],
            "subsample": args.subsample,
            "m_gold": list(M_GOLD),
        },
        "total_triplets": len(metrics_list),
        "total_ntri": int(sum(m["ntri_sum"] for m in metrics_list)),
        "total_process_s": round(float(sum(m["process_s"] for m in metrics_list)), 3),
        "triplets": metrics_list,
    }
    (args.out_dir / "summary_3pt.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    repo_dir = Path(__file__).resolve().parents[1]
    git_head, git_branch = git_info(repo_dir)

    inputs_manifest = []
    for b in sorted(used_bins):
        p = args.data_dir / f"bin{b - 1}.npz"
        inputs_manifest.append(
            {
                "bin": b,
                "path": str(p),
                "bytes": p.stat().st_size if p.is_file() else None,
                "md5": None if args.no_hash_inputs or not p.is_file() else md5_file(p),
            }
        )

    outputs_manifest = []
    for p in sorted(args.out_dir.iterdir()):
        if p.is_file() and p.name != "MANIFEST_3pt.json":
            outputs_manifest.append(
                {
                    "file": p.name,
                    "bytes": p.stat().st_size,
                    "md5": md5_file(p),
                }
            )

    manifest = {
        "pipeline": "kids_dr5_3pt_map3",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": git_head,
        "git_branch": git_branch,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "config": summary["config"],
        "inputs": inputs_manifest,
        "outputs": outputs_manifest,
    }
    (args.out_dir / "MANIFEST_3pt.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ALL DONE] {summary['total_triplets']} triplets, total_ntri={summary['total_ntri']}, "
        f"total_process_s={summary['total_process_s']:.2f}s -> {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
