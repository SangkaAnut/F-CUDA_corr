#!/usr/bin/env python3
"""Parity verification and publication-quality plotting for KiDS-DR5 P13 science runs.

Run with /home/anut/anaconda3/envs/cosmo/bin/python (numpy, scipy, astropy, matplotlib).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits


PAIR_RE = re.compile(r"^xi_b(\d+)_b(\d+)\.npz$")
TRIPLET_RE = re.compile(r"^ggg_b(\d+)_b(\d+)_b(\d+)\.npz$")


def peak_rel_err(val: np.ndarray, ref: np.ndarray, alt_ref: np.ndarray | None = None) -> float:
    denom = float(np.max(np.abs(ref)))
    if alt_ref is not None:
        denom = max(denom, float(np.max(np.abs(alt_ref))))
    if denom == 0.0:
        return 0.0
    return float(np.max(np.abs(val - ref))) / denom


def parse_labeled_dirs(items: list[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected LABEL=PATH, got {item!r}")
        label, p = item.split("=", 1)
        out.append((label.strip(), Path(p.strip())))
    return out


def discover_2pt(run_dir: Path) -> dict[tuple[int, int], Path]:
    found: dict[tuple[int, int], Path] = {}
    for p in sorted(run_dir.glob("xi_b*_b*.npz")):
        m = PAIR_RE.match(p.name)
        if m:
            found[(int(m.group(1)), int(m.group(2)))] = p
    return found


def discover_3pt(run_dir: Path) -> dict[tuple[int, int, int], Path]:
    found: dict[tuple[int, int, int], Path] = {}
    for p in sorted(run_dir.glob("ggg_b*_b*_b*.npz")):
        m = TRIPLET_RE.match(p.name)
        if m:
            found[(int(m.group(1)), int(m.group(2)), int(m.group(3)))] = p
    return found


def compare_2pt_vs_official(run_dir: Path, official_fits: Path) -> dict[str, Any]:
    pairs_map = discover_2pt(run_dir)
    with fits.open(official_fits) as hdul:
        cov = np.asarray(hdul["COVMAT"].data, dtype=np.float64)
        xip_tab = hdul["xiP"].data
        xim_tab = hdul["xiM"].data

    n_p = len(xip_tab)
    sigma_all = np.sqrt(np.diag(cov))

    matched_indices: list[int] = []
    delta_vec: list[float] = []
    per_pair: dict[str, Any] = {}
    xip_sigmas_all: list[float] = []
    xim_sigmas_all: list[float] = []

    for (i, j), npz_path in sorted(pairs_map.items()):
        with np.load(npz_path) as d:
            xip_got = np.asarray(d["xip"], dtype=np.float64)
            xim_got = np.asarray(d["xim"], dtype=np.float64)
            meanr_got = np.asarray(d["meanr"], dtype=np.float64)

        idx_p = np.where((xip_tab["BIN1"] == i) & (xip_tab["BIN2"] == j))[0]
        idx_m = np.where((xim_tab["BIN1"] == i) & (xim_tab["BIN2"] == j))[0]
        idx_p = idx_p[np.argsort(xip_tab["ANGBIN"][idx_p])]
        idx_m = idx_m[np.argsort(xim_tab["ANGBIN"][idx_m])]

        if len(idx_p) != len(xip_got) or len(idx_m) != len(xim_got):
            continue

        xip_off = np.asarray(xip_tab["VALUE"][idx_p], dtype=np.float64)
        xim_off = np.asarray(xim_tab["VALUE"][idx_m], dtype=np.float64)
        ang_off = np.asarray(xip_tab["ANG"][idx_p], dtype=np.float64)
        sig_p = sigma_all[idx_p]
        sig_m = sigma_all[n_p + idx_m]

        dp = xip_got - xip_off
        dm = xim_got - xim_off
        sp = dp / sig_p
        sm = dm / sig_m

        xip_sigmas_all.extend(sp.tolist())
        xim_sigmas_all.extend(sm.tolist())
        matched_indices.extend(idx_p.tolist())
        delta_vec.extend(dp.tolist())
        matched_indices.extend((n_p + idx_m).tolist())
        delta_vec.extend(dm.tolist())

        per_pair[f"{i}-{j}"] = {
            "bin1": i,
            "bin2": j,
            "max_abs_sigma_xip": round(float(np.max(np.abs(sp))), 4),
            "max_abs_sigma_xim": round(float(np.max(np.abs(sm))), 4),
            "rms_sigma_xip": round(float(np.sqrt(np.mean(sp ** 2))), 4),
            "rms_sigma_xim": round(float(np.sqrt(np.mean(sm ** 2))), 4),
            "max_ang_diff_arcmin": round(float(np.max(np.abs(meanr_got - ang_off))), 4),
        }

    chi2_val = None
    ndof = len(matched_indices)
    if ndof > 0:
        idx_arr = np.array(matched_indices, dtype=int)
        sub_cov = cov[np.ix_(idx_arr, idx_arr)]
        d_arr = np.array(delta_vec, dtype=np.float64)
        chi2_val = float(d_arr @ np.linalg.solve(sub_cov, d_arr))

    return {
        "official_fits": str(official_fits),
        "matched_pairs": len(per_pair),
        "ndof": ndof,
        "chi2": None if chi2_val is None else round(chi2_val, 4),
        "chi2_per_dof": None if chi2_val is None or ndof == 0 else round(chi2_val / ndof, 5),
        "max_abs_sigma_xip": round(float(np.max(np.abs(xip_sigmas_all))), 4) if xip_sigmas_all else None,
        "max_abs_sigma_xim": round(float(np.max(np.abs(xim_sigmas_all))), 4) if xim_sigmas_all else None,
        "rms_sigma_xip": round(float(np.sqrt(np.mean(np.square(xip_sigmas_all)))), 4) if xip_sigmas_all else None,
        "rms_sigma_xim": round(float(np.sqrt(np.mean(np.square(xim_sigmas_all)))), 4) if xim_sigmas_all else None,
        "xip_sigmas": xip_sigmas_all,
        "xim_sigmas": xim_sigmas_all,
        "per_pair": per_pair,
    }


def compare_two_2pt_runs(dir_a: Path, dir_b: Path) -> dict[str, Any]:
    map_a = discover_2pt(dir_a)
    map_b = discover_2pt(dir_b)
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    per_pair: dict[str, Any] = {}
    worst_rel = 0.0
    total_npairs_mismatch = 0

    for i, j in common:
        with np.load(map_a[(i, j)]) as a, np.load(map_b[(i, j)]) as b:
            np_a = np.asarray(a["npairs"], dtype=np.float64)
            np_b = np.asarray(b["npairs"], dtype=np.float64)
            mismatch = int(round(float(np.sum(np.abs(np_a - np_b))) / 2.0))
            bins_diff = int(np.sum(np_a != np_b))
            rec = {
                "npairs_mismatch": mismatch,
                "bins_differing": bins_diff,
                "xip_rel": peak_rel_err(a["xip"], b["xip"], b["xip_im"]),
                "xim_rel": peak_rel_err(a["xim"], b["xim"], b["xim_im"]),
                "meanr_rel": peak_rel_err(a["meanr"], b["meanr"]),
                "weight_rel": peak_rel_err(a["weight"], b["weight"]),
                "varxip_rel": peak_rel_err(a["varxip"], b["varxip"]),
            }
            rec["worst_rel"] = max(rec["xip_rel"], rec["xim_rel"], rec["meanr_rel"], rec["weight_rel"], rec["varxip_rel"])
            worst_rel = max(worst_rel, rec["worst_rel"])
            total_npairs_mismatch += mismatch
            per_pair[f"{i}-{j}"] = rec

    return {
        "dir_a": str(dir_a),
        "dir_b": str(dir_b),
        "overlapping_pairs": len(common),
        "total_npairs_mismatch": total_npairs_mismatch,
        "worst_rel": worst_rel,
        "per_pair": per_pair,
    }


def compare_two_3pt_runs(dir_a: Path, dir_b: Path) -> dict[str, Any]:
    map_a = discover_3pt(dir_a)
    map_b = discover_3pt(dir_b)
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    per_triplet: dict[str, Any] = {}
    worst_rel = 0.0
    total_ntri_mismatch = 0

    for t in common:
        with np.load(map_a[t]) as a, np.load(map_b[t]) as b:
            nt_a = np.asarray(a["ntri"], dtype=np.float64)
            nt_b = np.asarray(b["ntri"], dtype=np.float64)
            m0 = (nt_a.shape[2] - 1) // 2
            mismatch = int(round(float(np.sum(np.abs(nt_a[:, :, m0] - nt_b[:, :, m0])))))
            rec = {
                "ntri_mismatch": mismatch,
                "map3_rel": peak_rel_err(a["map3"], b["map3"]),
                "mx3_rel": peak_rel_err(a["mx3"], b["mx3"], b["map3"]),
                "gam0_rel": peak_rel_err(a["gam0"], b["gam0"]),
                "gam1_rel": peak_rel_err(a["gam1"], b["gam1"]),
                "gam2_rel": peak_rel_err(a["gam2"], b["gam2"]),
                "gam3_rel": peak_rel_err(a["gam3"], b["gam3"]),
            }
            rec["worst_rel"] = max(
                rec["map3_rel"], rec["mx3_rel"], rec["gam0_rel"], rec["gam1_rel"], rec["gam2_rel"], rec["gam3_rel"]
            )
            worst_rel = max(worst_rel, rec["worst_rel"])
            total_ntri_mismatch += mismatch
            per_triplet[f"{t[0]}-{t[1]}-{t[2]}"] = rec

    return {
        "dir_a": str(dir_a),
        "dir_b": str(dir_b),
        "overlapping_triplets": len(common),
        "total_ntri_mismatch": total_ntri_mismatch,
        "worst_rel": worst_rel,
        "per_triplet": per_triplet,
    }


def plot_2pt_triangle(
    run_dir: Path,
    official_fits: Path,
    off_stats: dict[str, Any],
    kind: str,
    fig_dir: Path,
) -> None:
    pairs_map = discover_2pt(run_dir)
    with fits.open(official_fits) as hdul:
        cov = np.asarray(hdul["COVMAT"].data, dtype=np.float64)
        tab = hdul["xiP" if kind == "xip" else "xiM"].data
        n_p = len(hdul["xiP"].data)
    sigma_all = np.sqrt(np.diag(cov))
    offset = 0 if kind == "xip" else n_p

    fig, axes = plt.subplots(6, 6, figsize=(15, 13), sharex=True)
    ylabel = r"$\theta\,\xi_+(\theta)\,[10^{-4}\,\mathrm{arcmin}]$" if kind == "xip" else r"$\theta\,\xi_-(\theta)\,[10^{-4}\,\mathrm{arcmin}]$"
    title = (
        "KiDS-Legacy (DR5) Tomographic Cosmic Shear: "
        + (r"$\xi_+(\theta)$" if kind == "xip" else r"$\xi_-(\theta)$")
        + " — fcorr GPU vs Official Release (21 Pairs)"
    )

    for row in range(6):
        for col in range(6):
            ax = axes[row, col]
            i, j = col + 1, row + 1  # lower triangle: row >= col => i <= j
            if col > row:
                ax.axis("off")
                continue
            idx = np.where((tab["BIN1"] == i) & (tab["BIN2"] == j))[0]
            idx = idx[np.argsort(tab["ANGBIN"][idx])]
            ang_off = np.asarray(tab["ANG"][idx], dtype=np.float64)
            val_off = np.asarray(tab["VALUE"][idx], dtype=np.float64)
            sig_off = sigma_all[offset + idx]

            ax.axhline(0.0, color="#888888", lw=0.7, ls="--", zorder=1)
            ax.errorbar(
                ang_off,
                ang_off * val_off * 1e4,
                yerr=ang_off * sig_off * 1e4,
                fmt="s",
                ms=3.5,
                color="#0072B2",
                ecolor="#56B4E9",
                elinewidth=1.0,
                capsize=2.0,
                label="Official KiDS-Legacy" if (row == 5 and col == 0) else None,
                zorder=2,
            )
            if (i, j) in pairs_map:
                with np.load(pairs_map[(i, j)]) as d:
                    th = np.asarray(d["meanr"], dtype=np.float64)
                    val = np.asarray(d[kind], dtype=np.float64)
                ax.plot(
                    th,
                    th * val * 1e4,
                    "o-",
                    ms=3.0,
                    lw=1.1,
                    color="#D55E00",
                    label="fcorr GPU" if (row == 5 and col == 0) else None,
                    zorder=3,
                )
            ax.set_xscale("log")
            ax.set_xlim(1.8, 340.0)
            ax.tick_params(labelsize=7)
            key = f"{i}-{j}"
            msig = off_stats["per_pair"].get(key, {}).get(f"max_abs_sigma_{kind}")
            tag = f"({i},{j})" + (f"\nmax {msig:.2f}$\\sigma$" if msig is not None else "")
            ax.text(0.05, 0.92, tag, transform=ax.transAxes, va="top", ha="left", fontsize=7.5)
            if row == 5:
                ax.set_xlabel(r"$\theta$ [arcmin]", fontsize=8)
            if col == 0 and row == 2:
                ax.set_ylabel(ylabel, fontsize=10)

    handles, labels = axes[5, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.95, 0.93), fontsize=11, frameon=True)
    fig.suptitle(title, fontsize=13, y=0.98)
    fig.tight_layout(rect=[0.02, 0.01, 0.99, 0.96])

    stem = fig_dir / f"kids_dr5_2pt_{kind}_tomo_21pairs"
    fig.savefig(f"{stem}.png", dpi=200)
    fig.savefig(f"{stem}.pdf")
    plt.close(fig)


def plot_2pt_residuals_and_parity(
    off_stats: dict[str, Any],
    parity_2pt: dict[str, Any],
    fig_dir: Path,
) -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    sp = np.asarray(off_stats.get("xip_sigmas", []), dtype=np.float64)
    sm = np.asarray(off_stats.get("xim_sigmas", []), dtype=np.float64)
    bins = np.linspace(-1.0, 1.0, 25)
    if len(sp):
        ax0.hist(sp, bins=bins, alpha=0.65, color="#0072B2", label=rf"$\xi_+$ (max {np.max(np.abs(sp)):.2f}$\sigma$)")
    if len(sm):
        ax0.hist(sm, bins=bins, alpha=0.65, color="#D55E00", label=rf"$\xi_-$ (max {np.max(np.abs(sm)):.2f}$\sigma$)")
    ax0.axvline(0.0, color="k", lw=0.8, ls="--")
    ax0.set_xlabel(r"$(\xi_{\mathrm{fcorr}} - \xi_{\mathrm{official}}) / \sigma_{\mathrm{COVMAT}}$")
    ax0.set_ylabel("Bin count")
    ax0.set_title(
        f"Residuals vs Official KiDS-Legacy ({off_stats['ndof']} pts, "
        + (f"$\\chi^2$/dof={off_stats['chi2_per_dof']:.3f}" if off_stats["chi2_per_dof"] is not None else "n/a")
        + ")"
    )
    ax0.legend(fontsize=9)
    ax0.grid(alpha=0.25)

    if parity_2pt:
        labels = []
        vals = []
        for name, res in parity_2pt.items():
            labels.append(name.replace("_vs_", "\nvs\n"))
            vals.append(max(res["worst_rel"], 1e-16))
        x = np.arange(len(labels))
        colors = ["#009E73" if v <= 1e-11 else "#E69F00" for v in vals]
        ax1.bar(x, vals, color=colors, width=0.55)
        ax1.set_yscale("log")
        ax1.set_ylim(1e-16, 1e-4)
        ax1.axhline(1e-12, color="#009E73", ls="--", lw=1.0, label=r"FP64 gate ($10^{-12}$)")
        ax1.axhline(1e-5, color="#E69F00", ls=":", lw=1.0, label=r"FP32 gate ($10^{-5}$)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=8.5)
        ax1.set_ylabel("Worst peak relative error")
        ax1.set_title("2-pt Backend / TreeCorr 5.1.4 Parity")
        ax1.legend(fontsize=8.5, loc="upper left")
        ax1.grid(alpha=0.25, axis="y")
    else:
        ax1.text(0.5, 0.5, "No parity runs supplied", ha="center", va="center", transform=ax1.transAxes)
        ax1.set_axis_off()

    fig.tight_layout()
    stem = fig_dir / "kids_dr5_2pt_residuals_and_parity"
    fig.savefig(f"{stem}.png", dpi=200)
    fig.savefig(f"{stem}.pdf")
    plt.close(fig)


def plot_3pt_map3(run_3pt_dir: Path, parity_3pt: dict[str, Any], fig_dir: Path) -> None:
    tmap = discover_3pt(run_3pt_dir)
    if not tmap:
        return
    ncols = 3 if parity_3pt else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.4 * ncols, 4.6))
    if ncols == 2:
        ax_e, ax_b = axes
        ax_p = None
    else:
        ax_e, ax_b, ax_p = axes

    palette = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#000000"]
    for idx, (t, p) in enumerate(sorted(tmap.items())):
        col = palette[idx % len(palette)]
        with np.load(p) as d:
            R = np.asarray(d["R_arcmin"], dtype=np.float64)
            m3 = np.asarray(d["map3"], dtype=np.float64)
            mx3 = np.asarray(d["mx3"], dtype=np.float64)
            sig = np.sqrt(np.maximum(np.asarray(d["var_map3"], dtype=np.float64), 0.0))
        jitter = 1.0 + (idx - len(tmap) / 2.0) * 0.03
        lbl = f"({t[0]},{t[1]},{t[2]})"
        ax_e.errorbar(R * jitter, m3 * 1e9, yerr=sig * 1e9, fmt="o-", ms=4.5, lw=1.2, color=col, capsize=2.5, label=lbl)
        ax_b.errorbar(R * jitter, mx3 * 1e9, yerr=sig * 1e9, fmt="s--", ms=4.0, lw=1.0, color=col, capsize=2.5, label=lbl)

    for ax, ttl, ylab in [
        (ax_e, r"KiDS-DR5 Aperture-Mass Skewness $\langle M_{\mathrm{ap}}^3 \rangle$", r"$\langle M_{\mathrm{ap}}^3(R) \rangle\,[10^{-9}]$"),
        (ax_b, r"B-Mode Null Test $\langle M_\times^3 \rangle$", r"$\langle M_\times^3(R) \rangle\,[10^{-9}]$"),
    ]:
        ax.axhline(0.0, color="#888888", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel(r"Aperture radius $R$ [arcmin]")
        ax.set_ylabel(ylab)
        ax.set_title(ttl)
        ax.legend(fontsize=8, ncol=2)
        ax.grid(alpha=0.25)

    if ax_p is not None:
        labels = []
        vals = []
        for name, res in parity_3pt.items():
            labels.append(name.replace("_vs_", "\nvs\n"))
            vals.append(max(res["worst_rel"], 1e-16))
        x = np.arange(len(labels))
        ax_p.bar(x, vals, color="#009E73", width=0.5)
        ax_p.set_yscale("log")
        ax_p.set_ylim(1e-16, 1e-4)
        ax_p.axhline(1e-12, color="#009E73", ls="--", lw=1.0, label=r"FP64 gate ($10^{-12}$)")
        ax_p.set_xticks(x)
        ax_p.set_xticklabels(labels, fontsize=8.5)
        ax_p.set_ylabel("Worst peak relative error")
        ax_p.set_title("3-pt GGG / Map3 Parity vs TreeCorr 5.1.4")
        ax_p.legend(fontsize=8.5)
        ax_p.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    stem = fig_dir / "kids_dr5_3pt_map3_tomo"
    fig.savefig(f"{stem}.png", dpi=200)
    fig.savefig(f"{stem}.pdf")
    plt.close(fig)


def plot_3pt_gamma_vs_theta(
    run_3pt_dir: Path,
    parity_3pt_dirs: list[tuple[str, Path]],
    fig_dir: Path,
) -> None:
    """Plot equilateral-triangle natural 3-pt shear components Re(Gamma_0..3) vs theta."""
    tmap = discover_3pt(run_3pt_dir)
    if not tmap:
        return

    summary_path = run_3pt_dir / "summary_3pt.json"
    min_sep, max_sep, nbins, nphi = 2.0, 120.0, 10, 10
    if summary_path.is_file():
        cfg = json.loads(summary_path.read_text(encoding="utf-8")).get("config", {})
        min_sep = float(cfg.get("min_sep_arcmin", min_sep))
        max_sep = float(cfg.get("max_sep_arcmin", max_sep))
        nbins = int(cfg.get("nbins", nbins))
        nphi = int(cfg.get("nphi_bins", nphi))

    log_edges = np.linspace(np.log(min_sep), np.log(max_sep), nbins + 1)
    theta_centers = np.exp(0.5 * (log_edges[:-1] + log_edges[1:]))
    phi_centers = (np.arange(nphi) + 0.5) * (np.pi / nphi)
    phi_eq_idx = int(np.argmin(np.abs(phi_centers - np.pi / 3.0)))
    phi_eq_deg = float(np.degrees(phi_centers[phi_eq_idx]))

    native_map: dict[tuple[int, int, int], Path] = {}
    for label, pdir in parity_3pt_dirs:
        if "native" in label.lower():
            native_map = discover_3pt(pdir)
            break

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0), sharex=True)
    palette = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]
    comps = [
        ("sas_gam0", r"$\mathrm{Re}\,\Gamma_0(\theta)\,[10^{-7}]$", r"$\Gamma_0$ (equilateral, $\phi \approx " + f"{phi_eq_deg:.0f}" + r"^\circ$)"),
        ("sas_gam1", r"$\mathrm{Re}\,\Gamma_1(\theta)\,[10^{-7}]$", r"$\Gamma_1$ (equilateral, $\phi \approx " + f"{phi_eq_deg:.0f}" + r"^\circ$)"),
        ("sas_gam2", r"$\mathrm{Re}\,\Gamma_2(\theta)\,[10^{-7}]$", r"$\Gamma_2$ (equilateral, $\phi \approx " + f"{phi_eq_deg:.0f}" + r"^\circ$)"),
        ("sas_gam3", r"$\mathrm{Re}\,\Gamma_3(\theta)\,[10^{-7}]$", r"$\Gamma_3$ (equilateral, $\phi \approx " + f"{phi_eq_deg:.0f}" + r"^\circ$)"),
    ]

    diag_idx = np.arange(nbins)
    for ax, (key, ylab, title) in zip(axes.ravel(), comps):
        ax.axhline(0.0, color="#888888", lw=0.8, ls="--", zorder=1)
        for idx, (t, p) in enumerate(sorted(tmap.items())):
            col = palette[idx % len(palette)]
            with np.load(p) as d:
                m_fac = float(d["m_factor"]) if "m_factor" in d else 1.0
                arr = np.asarray(d[key])[diag_idx, diag_idx, phi_eq_idx].real * m_fac * 1e7
            ax.plot(
                theta_centers,
                arr,
                "o-",
                ms=4.0,
                lw=1.3,
                color=col,
                label=f"fcorr ({t[0]},{t[1]},{t[2]})",
                zorder=2,
            )
            if t in native_map:
                with np.load(native_map[t]) as dn:
                    m_fac_n = float(dn["m_factor"]) if "m_factor" in dn else 1.0
                    arr_n = np.asarray(dn[key])[diag_idx, diag_idx, phi_eq_idx].real * m_fac_n * 1e7
                ax.plot(
                    theta_centers,
                    arr_n,
                    "x",
                    ms=6.5,
                    mew=1.5,
                    color="black",
                    label=f"TreeCorr 5.1.4 ({t[0]},{t[1]},{t[2]})",
                    zorder=4,
                )
        ax.set_xscale("log")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(alpha=0.25)

    for ax in axes[1, :]:
        ax.set_xlabel(r"Equilateral triangle side $\theta = d_2 = d_3$ [arcmin]")
    axes[0, 0].legend(fontsize=8, ncol=2, loc="best")
    fig.suptitle(
        r"KiDS-Legacy (DR5) 3-Point Cosmic Shear Natural Components $\Gamma_\mu(\theta)$ (6 Tomographic Bins)",
        fontsize=13,
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])

    stem = fig_dir / "kids_dr5_3pt_gamma_vs_theta"
    fig.savefig(f"{stem}.png", dpi=200)
    fig.savefig(f"{stem}.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="KiDS-DR5 P13 parity verification and plotting")
    parser.add_argument("--run-2pt-dir", type=Path, default=None)
    parser.add_argument("--parity-2pt-dirs", nargs="*", default=[])
    parser.add_argument("--run-3pt-dir", type=Path, default=None)
    parser.add_argument("--parity-3pt-dirs", nargs="*", default=[])
    parser.add_argument("--official-fits", type=Path, default=Path("/home/anut/kidspipe/data/kids_legacy/KiDS_Legacy_xipm.fits"))
    parser.add_argument("--fig-dir", type=Path, default=Path("reports/p13_kids_dr5/figures"))
    parser.add_argument("--out-json", type=Path, default=Path("reports/p13_kids_dr5/parity_summary.json"))
    args = parser.parse_args()

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {}

    if args.run_2pt_dir is not None:
        off_stats = compare_2pt_vs_official(args.run_2pt_dir, args.official_fits)
        parity_2pt: dict[str, Any] = {}
        labeled_2pt = parse_labeled_dirs(args.parity_2pt_dirs)
        for label, pdir in labeled_2pt:
            parity_2pt[f"primary_vs_{label}"] = compare_two_2pt_runs(args.run_2pt_dir, pdir)
        for i in range(len(labeled_2pt)):
            for j in range(i + 1, len(labeled_2pt)):
                la, pa = labeled_2pt[i]
                lb, pb = labeled_2pt[j]
                parity_2pt[f"{la}_vs_{lb}"] = compare_two_2pt_runs(pa, pb)

        plot_2pt_triangle(args.run_2pt_dir, args.official_fits, off_stats, "xip", args.fig_dir)
        plot_2pt_triangle(args.run_2pt_dir, args.official_fits, off_stats, "xim", args.fig_dir)
        plot_2pt_residuals_and_parity(off_stats, parity_2pt, args.fig_dir)

        off_summary = {k: v for k, v in off_stats.items() if k not in ("xip_sigmas", "xim_sigmas")}
        result["two_point_vs_official"] = off_summary
        result["two_point_parity"] = parity_2pt

    if args.run_3pt_dir is not None:
        parity_3pt: dict[str, Any] = {}
        labeled_3pt = parse_labeled_dirs(args.parity_3pt_dirs)
        for label, pdir in labeled_3pt:
            parity_3pt[f"primary_vs_{label}"] = compare_two_3pt_runs(args.run_3pt_dir, pdir)
        for i in range(len(labeled_3pt)):
            for j in range(i + 1, len(labeled_3pt)):
                la, pa = labeled_3pt[i]
                lb, pb = labeled_3pt[j]
                parity_3pt[f"{la}_vs_{lb}"] = compare_two_3pt_runs(pa, pb)

        plot_3pt_map3(args.run_3pt_dir, parity_3pt, args.fig_dir)
        plot_3pt_gamma_vs_theta(args.run_3pt_dir, labeled_3pt, args.fig_dir)
        result["three_point_parity"] = parity_3pt

    args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {args.out_json} and figures in {args.fig_dir}", flush=True)


if __name__ == "__main__":
    main()
