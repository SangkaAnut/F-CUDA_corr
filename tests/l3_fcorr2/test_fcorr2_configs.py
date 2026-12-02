"""Level-3 Gate P7 verification: compare fcorr2 (CPU & GPU) against native TreeCorr corr2 across all 96 2-pt configs."""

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
CORR2_BIN = ROOT / ".venv/bin/corr2"
FCORR2_CPU_BIN = ROOT / "build/fcorr2_cpu"
FCORR2_GPU_BIN = ROOT / "build/fcorr2_gpu"

THREE_PT_PREFIXES = {
    "ggg", "kkk", "nnn", "ggn", "gng", "gnn", "gkg", "gkk", "ggk",
    "kgg", "kgk", "kkg", "kkn", "knk", "knn", "ngg", "ngn", "nkk",
    "nkn", "nng", "nnk",
}

OUTPUT_KEYS = [
    "nn_file_name", "nk_file_name", "kk_file_name",
    "ng_file_name", "kg_file_name", "gg_file_name",
    "nz_file_name", "kz_file_name", "zz_file_name",
    "nv_file_name", "kv_file_name", "vv_file_name",
    "nt_file_name", "kt_file_name", "tt_file_name",
    "nq_file_name", "kq_file_name", "qq_file_name",
    "m2_file_name", "nm_file_name", "norm_file_name",
]

COMPLEX_PAIRS = [
    ("gamT", "gamX"),
    ("kgamT", "kgamX"),
    ("z_real", "z_imag"),
    ("vR", "vT"),
    ("tR", "tR_im"),
    ("qR", "qR_im"),
    ("xi", "xi_im"),
    ("xip", "xip_im"),
    ("xim", "xim_im"),
    ("NMap", "NMx"),
    ("Mapsq", "MMxa"),
    ("Mxsq", "MMxb"),
]


def discover_2pt_configs() -> list[Path]:
    cfgs = []
    for p in sorted(CFG_DIR.iterdir()):
        prefix = p.stem.split("_")[0]
        if prefix in THREE_PT_PREFIXES:
            continue
        cfgs.append(p)
    return cfgs


CONFIG_FILE_TYPES = {
    "nn_list4.config": "yaml",
    "nn_list5.config": "json",
    "nn_list6.config": "params",
}

# Upstream TreeCorr Cell.cpp:297 ParallelTransportSum uses unnormalized center.getZ()
# in ThreeD cell averages (documented in tests/l2_treecorr/allowlist_2pt.json); at b>0
# with z>>r_perp this causes 1e-10..5e-9 cancellation difference in spin-2 correlations,
# while brute=true matches <= 1e-12 and npairs/meanr/meanlogr/sigma/weight match <= 1e-12.
CELL_297_QUIRK_CONFIGS = {
    "gg_rperp.yaml",
    "gg_rlens.yaml",
    "gg_oldrperp.yaml",
    "gg_oldrperp_local.yaml",
    "ng_rlens.yaml",
    "ng_rlens_bkg.yaml",
}
CELL_297_SPIN_COLS = ("xip", "xim", "xip_im", "xim_im", "gamT", "gamX")


def ensure_synth_nn_rperp_inputs(work: Path) -> tuple[Path, Path]:
    """Generate deterministic local (ra, dec, r) inputs for nn_rperp.yaml whose wiki fixture is absent."""
    d_path = work / "synth_nn_perp_data.dat"
    r_path = work / "synth_nn_perp_rand.dat"
    if not d_path.exists() or not r_path.exists():
        rng = np.random.default_rng(42)
        for p, n in ((d_path, 2000), (r_path, 2000)):
            ra = rng.uniform(0.0, 20.0, size=n)
            dec = rng.uniform(-10.0, 10.0, size=n)
            r = rng.uniform(800.0, 1000.0, size=n)
            np.savetxt(p, np.column_stack([ra, dec, r]), fmt="%.16e")
    return d_path, r_path


def load_resolved_config(cfg_path: Path) -> dict:
    # Run read_config from TEST_DIR because +configs/... includes are relative to TEST_DIR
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

    # Check npairs exact
    if "npairs" in dat_r:
        diff_np = np.max(np.abs(dat_c["npairs"] - dat_r["npairs"]))
        if diff_np != 0.0:
            return 1.0, f"npairs mismatch max_abs={diff_np}"

    # Build paired scale lookup
    scales: dict[str, np.ndarray] = {}
    for c_re, c_im in COMPLEX_PAIRS:
        if c_re in dat_r and c_im in dat_r:
            sc = np.maximum(np.abs(dat_r[c_re]), np.abs(dat_r[c_im]))
            scales[c_re] = sc
            scales[c_im] = sc

    worst = 0.0
    for name in cols_r:
        if name == "npairs":
            continue
        vr = dat_r[name]
        vc = dat_c[name]
        if vr.shape != vc.shape:
            return 1.0, f"Column {name} shape mismatch {vc.shape} vs {vr.shape}"
        sc = scales.get(name, np.abs(vr))
        if name == "meanlogr":
            # Additive log(r) scale near r = 1 (where log(r) crosses 0)
            sc = np.maximum(sc, 1.0)
        diff = np.abs(vc - vr)
        col_rtol = (col_rtol_overrides or {}).get(name, rtol)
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
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/fcorr2_l3"))
    parser.add_argument("--summary-json", type=Path, default=ROOT / "reports/p7_l3_summary.json")
    parser.add_argument("--rtol", type=float, default=1e-12)
    parser.add_argument("--keep-going", action="store_true")
    args = parser.parse_args()

    work = args.work_dir
    if work.exists():
        shutil.rmtree(work)
    for sub in ("ref", "cpu", "gpu"):
        (work / sub).mkdir(parents=True, exist_ok=True)

    configs = discover_2pt_configs()
    assert len(configs) == 96, f"Expected 96 2-pt configs, found {len(configs)}"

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
        if cfg_path.name == "nn_rperp.yaml":
            dp, rp = ensure_synth_nn_rperp_inputs(work)
            in_ov = [f"file_name={dp}", f"rand_file_name={rp}"]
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
            # Run native corr2 (ensure FCORR_BACKEND unset / native!)
            ft = CONFIG_FILE_TYPES.get(cfg_path.name, "auto")
            run_cli(CORR2_BIN, rel_cfg, ref_ov, extra_env={"FCORR_BACKEND": "native"}, file_type=ft)
            run_cli(FCORR2_CPU_BIN, rel_cfg, cpu_ov, file_type=ft)
            run_cli(FCORR2_GPU_BIN, rel_cfg, gpu_ov, file_type=ft)

            cfg_worst_cpu = 0.0
            cfg_worst_gpu = 0.0
            cfg_worst_gc = 0.0
            for k, p_ref, p_cpu, p_gpu in out_triples:
                total_outputs += 1
                wc, err_c = compare_outputs(
                    p_ref, p_cpu, rtol=args.rtol, col_rtol_overrides=ref_col_rtols
                )
                if err_c:
                    raise AssertionError(f"{cfg_path.name} ({k}) CPU vs corr2 FAILED: {err_c}")
                wg, err_g = compare_outputs(
                    p_ref, p_gpu, rtol=args.rtol, col_rtol_overrides=ref_col_rtols
                )
                if err_g:
                    raise AssertionError(f"{cfg_path.name} ({k}) GPU vs corr2 FAILED: {err_g}")
                # Direct correlator outputs match GPU vs CPU to 1e-13; derived aperture-mass
                # integrals (m2/nm/norm) sum signed Tp/Tm weights over bins and can amplify 1e-14 by ~30x near zero crossings.
                gc_rtol = 5e-12 if k in ("m2_file_name", "nm_file_name", "norm_file_name") else 1e-13
                wgc, err_gc = compare_outputs(p_cpu, p_gpu, rtol=gc_rtol)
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
                "worst_rel_cpu_vs_corr2": cfg_worst_cpu,
                "worst_rel_gpu_vs_corr2": cfg_worst_gpu,
                "worst_rel_gpu_vs_cpu": cfg_worst_gc,
                "cell_297_quirk": cfg_path.name in CELL_297_QUIRK_CONFIGS,
                "synthetic_missing_fixture": cfg_path.name == "nn_rperp.yaml",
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
    for cname in ("gg.yaml", "nn.yaml", "ng_nmap.yaml", "nn_list6.config"):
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
        run_cli(CORR2_BIN, rel_cfg, ref_ov, extra_env={"FCORR_BACKEND": "native"}, file_type=ft)
        run_cli(FCORR2_GPU_BIN, rel_cfg, gpu_ov, file_type=ft)
        for k, pr, pg in pairs:
            cr, cols_r, dat_r = read_ascii_table(pr)
            cg, cols_g, dat_g = read_ascii_table(pg)
            assert cols_r == cols_g, f"Default prec cols mismatch on {cname}/{k}"
            assert len(cg) >= 1 and cg[0].startswith("## {")
            # Default precision=4 gives ~1e-4 rounding tolerance (2e-3 conservative check; Fortran/IEEE tie rounding can differ by 1 ULP)
            for col in cols_r:
                vr, vg = dat_r[col], dat_g[col]
                m = np.abs(vr) > 1e-12
                if np.any(m):
                    rel = float(np.max(np.abs(vg[m] - vr[m]) / np.abs(vr[m])))
                    assert rel <= 2e-3, f"Default prec {cname}/{k}/{col} rel={rel}"
            default_checks.append(f"{cname}:{k}")

    # Verify gg_rlens.yaml and ng_rlens.yaml match <= 1e-12 vs corr2 when Cell.cpp:297 cell averages are bypassed via brute=true
    brute_checks = {}
    for cname, out_key in (("gg_rlens.yaml", "gg_file_name"), ("ng_rlens.yaml", "ng_file_name")):
        rel_cfg = str((CFG_DIR / cname).relative_to(TEST_DIR))
        pr = work / "ref" / f"brute_{cname}.out"
        pc = work / "cpu" / f"brute_{cname}.out"
        pg = work / "gpu" / f"brute_{cname}.out"
        base_ov = ["precision=16", "verbose=0", "brute=true"]
        run_cli(CORR2_BIN, rel_cfg, base_ov + [f"{out_key}={pr}"], extra_env={"FCORR_BACKEND": "native"})
        run_cli(FCORR2_CPU_BIN, rel_cfg, base_ov + [f"{out_key}={pc}"])
        run_cli(FCORR2_GPU_BIN, rel_cfg, base_ov + [f"{out_key}={pg}"])
        wc, err_c = compare_outputs(pr, pc, rtol=args.rtol)
        wg, err_g = compare_outputs(pr, pg, rtol=args.rtol)
        assert not err_c, f"Brute bypass CPU failed on {cname}: {err_c}"
        assert not err_g, f"Brute bypass GPU failed on {cname}: {err_g}"
        brute_checks[cname] = {"cpu_vs_corr2": wc, "gpu_vs_corr2": wg}

    wall = time.time() - t0
    summary = {
        "configs_tested": len(configs),
        "outputs_compared": total_outputs,
        "default_precision_checks": default_checks,
        "brute_cell_297_bypass_checks": brute_checks,
        "cell_297_quirk_configs": sorted(CELL_297_QUIRK_CONFIGS),
        "rtol_vs_corr2": args.rtol,
        "rtol_gpu_vs_cpu": 1e-13,
        "worst_rel_cpu_vs_corr2": worst_cpu_vs_ref,
        "worst_rel_gpu_vs_corr2": worst_gpu_vs_ref,
        "worst_rel_gpu_vs_cpu": worst_gpu_vs_cpu,
        "wall_time_s": round(wall, 3),
        "per_config": results,
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.summary_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"PASS Gate P7: {len(configs)}/96 configs ({total_outputs} output files) in {wall:.2f}s | "
        f"worst CPU vs corr2={worst_cpu_vs_ref:.3e}, GPU vs corr2={worst_gpu_vs_ref:.3e}, "
        f"GPU vs CPU={worst_gpu_vs_cpu:.3e}"
    )


if __name__ == "__main__":
    main()
