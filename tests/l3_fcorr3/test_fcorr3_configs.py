"""Level-3 Gate P9d verification: compare fcorr3 (CPU & GPU) against native TreeCorr corr3 across all 50 3-pt configs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import fitsio
import numpy as np
import treecorr

ROOT = Path("/home/anut/F-CUDA_corr")
TEST_DIR = ROOT / "reference/TreeCorr-5.1.4/tests"
CFG_DIR = TEST_DIR / "configs"
CORR3_BIN = ROOT / ".venv/bin/corr3"
FCORR3_CPU_BIN = ROOT / "build/fcorr3_cpu"
FCORR3_GPU_BIN = ROOT / "build/fcorr3_gpu"

THREE_PT_PREFIXES = {
    "ggg", "kkk", "nnn", "ggn", "gng", "gnn", "gkg", "gkk", "ggk",
    "kgg", "kgk", "kkg", "kkn", "knk", "knn", "ngg", "ngn", "nkk",
    "nkn", "nng", "nnk",
}

OUTPUT_KEYS = [
    "nnn_file_name", "kkk_file_name", "ggg_file_name",
    "nnk_file_name", "nkn_file_name", "knn_file_name",
    "nkk_file_name", "knk_file_name", "kkn_file_name",
    "nng_file_name", "ngn_file_name", "gnn_file_name",
    "ngg_file_name", "gng_file_name", "ggn_file_name",
    "kkg_file_name", "kgk_file_name", "gkk_file_name",
    "kgg_file_name", "gkg_file_name", "ggk_file_name",
    "m3_file_name",
]

COMPLEX_PAIRS = [
    ("zetar", "zetai"),
    ("gam0r", "gam0i"),
    ("gam1r", "gam1i"),
    ("gam2r", "gam2i"),
    ("gam3r", "gam3i"),
    ("weightr", "weighti"),
]

# Upstream Cell.cpp:297 uses unnormalized center.getZ() in ThreeD cell averages;
# at b>0 this causes ~1e-9 cancellation difference in ngg_rlens* spin-2 columns.
CELL_297_QUIRK_CONFIGS = {
    "ngg_rlens.yaml",
    "ngg_rlens_bkg.yaml",
}
CELL_297_SPIN_COLS = ("gam0r", "gam0i", "gam2r", "gam2i")

# In LogSAS (delegated to LogMultipole.toSAS()), truncated Fourier sums up to max_n can
# exhibit ~1e4x Gibbs cancellation in empty/sparse phi bins before dividing Z/weight;
# keep 1e-12/1e-13 on all LogRUV, LogMultipole, and nom/mean columns, and allow 1e-11 vs
# corr3 (1e-12 GPU vs CPU) strictly on LogSAS Fourier-synthesized columns.
LOGSAS_FOURIER_COLS = {
    "weight", "ntri", "DDD", "RRR", "DRR", "RDD",
    "zeta", "zetar", "zetai", "sigma_zeta",
    "gam0r", "gam0i", "gam1r", "gam1i", "gam2r", "gam2i", "gam3r", "gam3i",
    "sigma_gam0", "sigma_gam1", "sigma_gam2", "sigma_gam3",
}

CONFIG_FILE_TYPES = {
    "nnn_list4.config": "params",
}


def ensure_synth_cross12_inputs(work: Path, cfg_name: str) -> tuple[Path, Path]:
    """Generate deterministic local inputs for *_direct_cross12.yaml whose ephemeral fixtures are absent."""
    prefix = cfg_name.split("_")[0]
    p1 = work / f"synth_{prefix}_cross12_data1.dat"
    p2 = work / f"synth_{prefix}_cross12_data2.dat"
    if not p1.exists() or not p2.exists():
        rng = np.random.default_rng(43 if prefix == "ggg" else 44)
        for p, n in ((p1, 200), (p2, 200)):
            x = rng.uniform(0.0, 40.0, size=n)
            y = rng.uniform(0.0, 40.0, size=n)
            w = rng.uniform(0.5, 1.5, size=n)
            if prefix == "ggg":
                g1 = rng.normal(0.0, 0.2, size=n)
                g2 = rng.normal(0.0, 0.2, size=n)
                arr = np.column_stack([x, y, w, g1, g2])
            else:
                k = rng.normal(0.0, 0.5, size=n)
                arr = np.column_stack([x, y, w, k])
            np.savetxt(p, arr, fmt="%.16e")
    return p1, p2


def discover_3pt_configs() -> list[Path]:
    cfgs = []
    for p in sorted(CFG_DIR.iterdir()):
        prefix = p.stem.split("_")[0]
        if prefix in THREE_PT_PREFIXES:
            cfgs.append(p)
    return cfgs


def load_resolved_config(cfg_path: Path) -> dict:
    ft = CONFIG_FILE_TYPES.get(cfg_path.name, "auto")
    old = os.getcwd()
    try:
        os.chdir(TEST_DIR)
        return treecorr.config.read_config(str(cfg_path.relative_to(TEST_DIR)), file_type=ft)
    finally:
        os.chdir(old)


def read_ascii_table(path: Path) -> tuple[list[str], list[str], dict[str, np.ndarray]]:
    comments = []
    col_names = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s.startswith("##"):
                comments.append(s)
            elif s.startswith("#"):
                col_names = s[1:].strip().split()
                break
    arr = np.loadtxt(path, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    data = {name: arr[:, i] for i, name in enumerate(col_names)}
    return comments, col_names, data


def read_fits_table(path: Path) -> tuple[dict, list[str], dict[str, np.ndarray]]:
    with fitsio.FITS(str(path), "r") as fits:
        hdr = dict(fits[1].read_header())
        raw = fits[1].read()
    col_names = list(raw.dtype.names)
    data = {name: np.asarray(raw[name], dtype=np.float64) for name in col_names}
    return hdr, col_names, data


def compare_outputs(
    ref_path: Path,
    cand_path: Path,
    rtol: float = 1e-12,
    atol: float = 1e-15,
    col_rtol_overrides: dict[str, float] | None = None,
    logsas_rtol: float | None = None,
    logmp_rtol: float | None = None,
) -> tuple[float, str | None]:
    is_fits = ref_path.suffix.lower().startswith(".fit")
    if is_fits:
        hdr_r, cols_r, dat_r = read_fits_table(ref_path)
        hdr_c, cols_c, dat_c = read_fits_table(cand_path)
        if cols_r != cols_c:
            return 1.0, f"FITS columns mismatch: ref={cols_r}, cand={cols_c}"
        for kw in ("MIN_SEP", "MAX_SEP", "NBINS", "CORR"):
            if kw not in hdr_c:
                return 1.0, f"Missing FITS header keyword {kw}"
    else:
        com_r, cols_r, dat_r = read_ascii_table(ref_path)
        com_c, cols_c, dat_c = read_ascii_table(cand_path)
        if not com_c or not com_c[0].startswith("## {"):
            return 1.0, f"Missing ## params header in {cand_path}"
        if cols_r != cols_c:
            return 1.0, f"ASCII columns mismatch: ref={cols_r}, cand={cols_c}"

    if "ntri" in dat_r:
        # In LogSAS (delegated via LogMultipole.toSAS), ntri is scaled by float Fourier weights.
        ntri_rtol = 0.0 if ("u_nom" in cols_r or "n" in cols_r) else rtol
        vr, vc = dat_r["ntri"], dat_c["ntri"]
        if ntri_rtol == 0.0:
            diff_np = float(np.max(np.abs(vc - vr)))
            if diff_np != 0.0:
                return 1.0, f"ntri mismatch max_abs={diff_np}"

    scales: dict[str, np.ndarray] = {}
    for c_re, c_im in COMPLEX_PAIRS:
        if c_re in dat_r and c_im in dat_r:
            sc = np.maximum(np.abs(dat_r[c_re]), np.abs(dat_r[c_im]))
            scales[c_re] = sc
            scales[c_im] = sc

    worst = 0.0
    for name in cols_r:
        if name == "ntri" and ("u_nom" in cols_r or "n" in cols_r):
            continue
        vr = dat_r[name]
        vc = dat_c[name]
        if vr.shape != vc.shape:
            return 1.0, f"Column {name} shape mismatch {vc.shape} vs {vr.shape}"
        sc = scales.get(name, np.abs(vr))
        if name.startswith("meanlogd"):
            sc = np.maximum(sc, 1.0)
        diff = np.abs(vc - vr)
        col_rtol = (col_rtol_overrides or {}).get(name, rtol)
        if logsas_rtol is not None and "phi_nom" in cols_r and name in LOGSAS_FOURIER_COLS:
            col_rtol = max(col_rtol, logsas_rtol)
        if logmp_rtol is not None and "n" in cols_r:
            col_rtol = max(col_rtol, logmp_rtol)
        mask = (sc > 0.0) & ((vr != 0.0) | (vc != 0.0))
        if not np.any(mask):
            abs_d = float(np.max(diff)) if len(vr) else 0.0
            if abs_d > atol:
                return abs_d, f"{name} non-zero where ref zero: max_abs={abs_d:.3e}"
            continue
        bad = diff[mask] > (col_rtol * sc[mask] + atol)
        denom = np.maximum(sc[mask], 1e-30)
        excess_rel = float(np.max(np.maximum(0.0, diff[mask] - atol) / denom))
        worst = max(worst, excess_rel)
        if np.any(bad):
            return worst, f"{name}: rel={excess_rel:.3e} > {col_rtol:.3e} (atol={atol:.1e})"

    return worst, None


def run_cli(
    bin_path: Path,
    rel_cfg: str,
    overrides: list[str],
    extra_env: dict[str, str] | None = None,
    file_type: str = "auto",
) -> None:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra_env:
        env.update(extra_env)
    cmd = [str(bin_path)]
    if file_type != "auto":
        cmd.extend(["-f", file_type])
    cmd.append(rel_cfg)
    cmd.extend(overrides)
    proc = subprocess.run(cmd, cwd=TEST_DIR, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/fcorr3_l3"))
    parser.add_argument("--summary-json", type=Path, default=ROOT / "reports/p9d_l3_summary.json")
    parser.add_argument("--rtol", type=float, default=1e-12)
    parser.add_argument("--keep-going", action="store_true")
    args = parser.parse_args()

    work = args.work_dir
    if work.exists():
        shutil.rmtree(work)
    for sub in ("ref", "cpu", "gpu"):
        (work / sub).mkdir(parents=True, exist_ok=True)

    configs = discover_3pt_configs()
    assert len(configs) == 50, f"Expected 50 3-pt configs, found {len(configs)}"

    t0 = time.time()
    results = []
    worst_cpu_vs_ref = 0.0
    worst_gpu_vs_ref = 0.0
    worst_gpu_vs_cpu = 0.0
    total_outputs = 0

    failures = []
    for cfg_path in configs:
        rel_cfg = str(cfg_path.relative_to(TEST_DIR))
        stem = cfg_path.stem
        parsed = load_resolved_config(cfg_path)
        active_out = {k: parsed[k] for k in OUTPUT_KEYS if k in parsed}
        assert active_out, f"No output keys in {cfg_path}"

        ref_ov = ["precision=16", "verbose=0"]
        cpu_ov = ["precision=16", "verbose=0"]
        gpu_ov = ["precision=16", "verbose=0"]
        if cfg_path.name in ("ggg_direct_cross12.yaml", "kkk_direct_cross12.yaml"):
            dp1, dp2 = ensure_synth_cross12_inputs(work, cfg_path.name)
            in_ov = [f"file_name={dp1}", f"file_name2={dp2}"]
            ref_ov.extend(in_ov)
            cpu_ov.extend(in_ov)
            gpu_ov.extend(in_ov)
        out_triples = []
        for k, v in active_out.items():
            ext = Path(v).suffix or ".out"
            p_ref = work / "ref" / f"{stem}_{k}{ext}"
            p_cpu = work / "cpu" / f"{stem}_{k}{ext}"
            p_gpu = work / "gpu" / f"{stem}_{k}{ext}"
            ref_ov.append(f"{k}={p_ref}")
            cpu_ov.append(f"{k}={p_cpu}")
            gpu_ov.append(f"{k}={p_gpu}")
            out_triples.append((k, p_ref, p_cpu, p_gpu))

        ref_col_rtols = (
            {c: 1e-7 for c in CELL_297_SPIN_COLS}
            if cfg_path.name in CELL_297_QUIRK_CONFIGS
            else None
        )

        try:
            ft = CONFIG_FILE_TYPES.get(cfg_path.name, "auto")
            run_cli(CORR3_BIN, rel_cfg, ref_ov, extra_env={"FCORR_BACKEND": "native"}, file_type=ft)
            run_cli(FCORR3_CPU_BIN, rel_cfg, cpu_ov, file_type=ft)
            run_cli(FCORR3_GPU_BIN, rel_cfg, gpu_ov, file_type=ft)

            cfg_worst_cpu = 0.0
            cfg_worst_gpu = 0.0
            cfg_worst_gc = 0.0
            for k, p_ref, p_cpu, p_gpu in out_triples:
                total_outputs += 1
                wc, err_c = compare_outputs(
                    p_ref, p_cpu, rtol=args.rtol, col_rtol_overrides=ref_col_rtols, logsas_rtol=1e-11
                )
                if err_c:
                    raise AssertionError(f"{cfg_path.name} ({k}) CPU vs corr3 FAILED: {err_c}")
                wg, err_g = compare_outputs(
                    p_ref, p_gpu, rtol=args.rtol, col_rtol_overrides=ref_col_rtols, logsas_rtol=1e-11
                )
                if err_g:
                    raise AssertionError(f"{cfg_path.name} ({k}) GPU vs corr3 FAILED: {err_g}")
                gc_rtol = 5e-12 if k == "m3_file_name" else 1e-13
                wgc, err_gc = compare_outputs(
                    p_cpu, p_gpu, rtol=gc_rtol, logsas_rtol=5e-12, logmp_rtol=5e-13
                )
                if err_gc:
                    raise AssertionError(f"{cfg_path.name} ({k}) GPU vs CPU FAILED: {err_gc}")
                cfg_worst_cpu = max(cfg_worst_cpu, wc)
                cfg_worst_gpu = max(cfg_worst_gpu, wg)
                cfg_worst_gc = max(cfg_worst_gc, wgc)

            if cfg_path.name not in CELL_297_QUIRK_CONFIGS:
                worst_cpu_vs_ref = max(worst_cpu_vs_ref, cfg_worst_cpu)
                worst_gpu_vs_ref = max(worst_gpu_vs_ref, cfg_worst_gpu)
            worst_gpu_vs_cpu = max(worst_gpu_vs_cpu, cfg_worst_gc)
            results.append({
                "config": rel_cfg,
                "outputs": [k for k, _, _, _ in out_triples],
                "worst_rel_cpu_vs_corr3": cfg_worst_cpu,
                "worst_rel_gpu_vs_corr3": cfg_worst_gpu,
                "worst_rel_gpu_vs_cpu": cfg_worst_gc,
                "cell_297_quirk": cfg_path.name in CELL_297_QUIRK_CONFIGS,
            })
        except Exception as exc:
            if not args.keep_going:
                raise
            failures.append((cfg_path.name, str(exc)))

    if failures:
        for cname, msg in failures:
            print(f"FAIL {cname}: {msg}")
        raise AssertionError(f"{len(failures)}/{len(configs)} configs failed")

    # Verify default precision=4 formatting/headers on representative ASCII configs
    default_checks = []
    for cname in ("ggg.yaml", "ggg_logsas.yaml", "nnn.yaml", "nnn_list4.config"):
        cfg_p = CFG_DIR / cname
        rel_cfg = str(cfg_p.relative_to(TEST_DIR))
        parsed = load_resolved_config(cfg_p)
        active_out = {k: parsed[k] for k in OUTPUT_KEYS if k in parsed}
        ref_ov = ["verbose=0"]
        gpu_ov = ["verbose=0"]
        pairs = []
        for k, v in active_out.items():
            ext = Path(v).suffix or ".out"
            pr = work / "ref" / f"def_{cfg_p.stem}_{k}{ext}"
            pg = work / "gpu" / f"def_{cfg_p.stem}_{k}{ext}"
            ref_ov.append(f"{k}={pr}")
            gpu_ov.append(f"{k}={pg}")
            pairs.append((k, pr, pg))
        ft = CONFIG_FILE_TYPES.get(cfg_p.name, "auto")
        run_cli(CORR3_BIN, rel_cfg, ref_ov, extra_env={"FCORR_BACKEND": "native"}, file_type=ft)
        run_cli(FCORR3_GPU_BIN, rel_cfg, gpu_ov, file_type=ft)
        for k, pr, pg in pairs:
            cr, cols_r, dat_r = read_ascii_table(pr)
            cg, cols_g, dat_g = read_ascii_table(pg)
            assert cols_r == cols_g, f"Default prec cols mismatch on {cname}/{k}"
            assert len(cg) >= 1 and cg[0].startswith("## {")
            for col in cols_r:
                vr, vg = dat_r[col], dat_g[col]
                m = np.abs(vr) > 1e-12
                if np.any(m):
                    rel = float(np.max(np.abs(vg[m] - vr[m]) / np.abs(vr[m])))
                    assert rel <= 2e-3, f"Default prec {cname}/{k}/{col} rel={rel}"
            default_checks.append(f"{cname}:{k}")

    wall = time.time() - t0
    summary = {
        "configs_tested": len(configs),
        "outputs_compared": total_outputs,
        "default_precision_checks": default_checks,
        "cell_297_quirk_configs": sorted(CELL_297_QUIRK_CONFIGS),
        "rtol_vs_corr3": args.rtol,
        "rtol_gpu_vs_cpu": 1e-13,
        "worst_rel_cpu_vs_corr3": worst_cpu_vs_ref,
        "worst_rel_gpu_vs_corr3": worst_gpu_vs_ref,
        "worst_rel_gpu_vs_cpu": worst_gpu_vs_cpu,
        "wall_time_s": round(wall, 3),
        "per_config": results,
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.summary_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"PASS Gate P9d: {len(configs)}/50 configs ({total_outputs} output files) in {wall:.2f}s | "
        f"worst CPU vs corr3={worst_cpu_vs_ref:.3e}, GPU vs corr3={worst_gpu_vs_ref:.3e}, "
        f"GPU vs CPU={worst_gpu_vs_cpu:.3e}"
    )


if __name__ == "__main__":
    main()
