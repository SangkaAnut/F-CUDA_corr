#!/usr/bin/env python3
"""KiDS-Legacy (DR5) tomographic 2-point cosmic shear (xi_+, xi_-) production pipeline.

Runs fcorr (GPU or CPU) or native TreeCorr 5.1.4 across all 21 tomographic bin pairs
(1 <= i <= j <= 6) or a requested subset, applies Wright et al. (2025, Table 1)
multiplicative shear calibration 1 / ((1 + m_i)(1 + m_j)), records GPU telemetry and
wall times, and emits reproducible per-pair .npz/.json plus summary_2pt.json and
MANIFEST_2pt.json.

KiDS-Legacy acknowledgement: Wright et al. (2024, A&A 686, A170; 2025, A&A 703, A158),
Reischke et al. (2025, A&A 699, A124).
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

# Wright et al. (2025, A&A 703, A158), Table 1 multiplicative shear bias m_gold (bins 1..6)
M_GOLD: tuple[float, ...] = (-0.023, -0.016, -0.011, 0.020, 0.030, 0.045)
ALL_PAIRS: list[tuple[int, int]] = [(i, j) for i in range(1, 7) for j in range(i, 7)]


def parse_pairs(spec: str) -> list[tuple[int, int]]:
    if spec.strip().lower() == "all":
        return list(ALL_PAIRS)
    if spec.strip().lower() == "auto":
        return [(i, i) for i in range(1, 7)]
    pairs: list[tuple[int, int]] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        parts = tok.split("-")
        if len(parts) != 2:
            raise ValueError(f"Invalid pair token {tok!r}; expected 'i-j'")
        i, j = int(parts[0]), int(parts[1])
        if not (1 <= i <= j <= 6):
            raise ValueError(f"Pair {(i, j)} out of range (expected 1 <= i <= j <= 6)")
        pairs.append((i, j))
    if not pairs:
        raise ValueError("No valid pairs specified")
    return pairs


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
    parser = argparse.ArgumentParser(description="KiDS-DR5 tomographic 2-pt cosmic shear pipeline")
    parser.add_argument("--backend", default="gpu", choices=["gpu", "cpu", "native"])
    parser.add_argument("--compiler", default="gfortran", choices=["gfortran", "nvfortran"])
    parser.add_argument("--precision", default="fp32", choices=["fp64", "fp32"])
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--threads", type=int, default=20)
    parser.add_argument("--data-dir", type=Path, default=Path("/home/anut/kids_dr5_work"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--pairs", default="all", help="'all', 'auto', or comma-separated 'i-j' list")
    parser.add_argument("--nbins", type=int, default=9)
    parser.add_argument("--min-sep", type=float, default=2.0)
    parser.add_argument("--max-sep", type=float, default=300.0)
    parser.add_argument("--bin-slop", type=float, default=0.05)
    parser.add_argument("--subsample", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-hash-inputs", action="store_true")
    args = parser.parse_args()

    pairs = parse_pairs(args.pairs)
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

    # Group pairs by first bin i so we keep cat_i resident across (i, j) for fixed i
    pairs_sorted = sorted(pairs)
    cached_i: int | None = None
    cat_i: Any = None
    n_i: int = 0
    load_i_s: float = 0.0

    metrics_list: list[dict[str, Any]] = []
    used_bins: set[int] = set()

    for i, j in pairs_sorted:
        used_bins.add(i)
        used_bins.add(j)
        npz_out = args.out_dir / f"xi_b{i}_b{j}.npz"
        json_out = args.out_dir / f"metrics_b{i}_b{j}.json"

        if args.resume and npz_out.is_file() and json_out.is_file():
            try:
                with np.load(npz_out) as chk:
                    _ = chk["xip"].shape
                rec = json.loads(json_out.read_text(encoding="utf-8"))
                metrics_list.append(rec)
                print(
                    f"[SKIP/RESUME] pair ({i},{j}) process_s={rec['process_s']:.2f}s npairs={rec['npairs_sum']}",
                    flush=True,
                )
                continue
            except Exception:
                pass

        if cached_i != i:
            cat_i = None
            gc.collect()
            cat_i, n_i, load_i_s = load_catalog(treecorr, args.data_dir, i, args.subsample)
            cached_i = i

        if i == j:
            cat_j = cat_i
            n_j = n_i
            load_s = load_i_s
        else:
            cat_j, n_j, load_j_s = load_catalog(treecorr, args.data_dir, j, args.subsample)
            load_s = load_j_s

        if args.backend == "gpu" and lib is not None and hasattr(lib, "fc_gpu_reset_stats"):
            lib.fc_gpu_reset_stats()

        gg = treecorr.GGCorrelation(
            min_sep=args.min_sep,
            max_sep=args.max_sep,
            nbins=args.nbins,
            sep_units="arcmin",
            bin_slop=args.bin_slop,
            num_threads=args.threads,
        )

        t0 = time.perf_counter()
        if i == j:
            gg.process(cat_i)
        else:
            gg.process(cat_i, cat_j)
        proc_s = time.perf_counter() - t0

        m_factor = 1.0 / ((1.0 + M_GOLD[i - 1]) * (1.0 + M_GOLD[j - 1]))

        xip_raw = np.asarray(gg.xip, dtype=np.float64)
        xim_raw = np.asarray(gg.xim, dtype=np.float64)
        xip_im_raw = np.asarray(gg.xip_im, dtype=np.float64)
        xim_im_raw = np.asarray(gg.xim_im, dtype=np.float64)

        np.savez(
            npz_out,
            rnom=np.asarray(gg.rnom, dtype=np.float64),
            meanr=np.asarray(gg.meanr, dtype=np.float64),
            meanlogr=np.asarray(gg.meanlogr, dtype=np.float64),
            xip_raw=xip_raw,
            xim_raw=xim_raw,
            xip_im_raw=xip_im_raw,
            xim_im_raw=xim_im_raw,
            xip=xip_raw * m_factor,
            xim=xim_raw * m_factor,
            xip_im=xip_im_raw * m_factor,
            xim_im=xim_im_raw * m_factor,
            varxip=np.asarray(gg.varxip, dtype=np.float64),
            varxim=np.asarray(gg.varxim, dtype=np.float64),
            weight=np.asarray(gg.weight, dtype=np.float64),
            npairs=np.asarray(gg.npairs, dtype=np.float64),
            m_factor=np.float64(m_factor),
        )

        rec: dict[str, Any] = {
            "bin1": i,
            "bin2": j,
            "n_gal_1": n_i,
            "n_gal_2": n_j,
            "backend": args.backend,
            "compiler": args.compiler if args.backend == "cpu" else None,
            "precision": args.precision if args.backend == "gpu" else "fp64",
            "deterministic": bool(args.deterministic) if args.backend == "gpu" else True,
            "num_threads": args.threads,
            "nbins": args.nbins,
            "min_sep_arcmin": args.min_sep,
            "max_sep_arcmin": args.max_sep,
            "bin_slop": args.bin_slop,
            "subsample": args.subsample,
            "m_factor": round(m_factor, 8),
            "load_s": round(load_s, 3),
            "process_s": round(proc_s, 3),
            "npairs_sum": int(round(float(np.sum(gg.npairs)))),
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
            f"[DONE] pair ({i},{j}) {args.backend}/{rec['precision']} "
            f"proc={proc_s:.2f}s npairs={rec['npairs_sum']}{gpu_str}",
            flush=True,
        )

        if i != j:
            del cat_j
        del gg
        gc.collect()

    cat_i = None
    gc.collect()

    summary: dict[str, Any] = {
        "config": {
            "backend": args.backend,
            "compiler": args.compiler if args.backend == "cpu" else None,
            "precision": args.precision if args.backend == "gpu" else "fp64",
            "deterministic": bool(args.deterministic) if args.backend == "gpu" else True,
            "threads": args.threads,
            "nbins": args.nbins,
            "min_sep_arcmin": args.min_sep,
            "max_sep_arcmin": args.max_sep,
            "bin_slop": args.bin_slop,
            "subsample": args.subsample,
            "m_gold": list(M_GOLD),
        },
        "total_pairs": len(metrics_list),
        "total_npairs": int(sum(m["npairs_sum"] for m in metrics_list)),
        "total_process_s": round(float(sum(m["process_s"] for m in metrics_list)), 3),
        "max_slice_ms_overall": (
            round(max(m["max_slice_ms"] for m in metrics_list), 3)
            if args.backend == "gpu" and metrics_list
            else None
        ),
        "peak_vram_mib_overall": (
            round(max(m["peak_vram_mib"] for m in metrics_list), 3)
            if args.backend == "gpu" and metrics_list
            else None
        ),
        "pairs": metrics_list,
    }
    summary_path = args.out_dir / "summary_2pt.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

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
        if p.is_file() and p.name != "MANIFEST_2pt.json":
            outputs_manifest.append(
                {
                    "file": p.name,
                    "bytes": p.stat().st_size,
                    "md5": md5_file(p),
                }
            )

    manifest = {
        "pipeline": "kids_dr5_2pt_tomo",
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
    (args.out_dir / "MANIFEST_2pt.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ALL DONE] {summary['total_pairs']} pairs, total_npairs={summary['total_npairs']}, "
        f"total_process_s={summary['total_process_s']:.2f}s -> {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
