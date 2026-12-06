#!/usr/bin/env python3
"""Create KiDS-Legacy (DR5) 3-point Map3 & B-mode null-test comparison plot vs. Linke et al. (2026).

Uses our already-computed fcorr GPU fp32 (all 6 auto-triplets) and native TreeCorr 5.1.4
(bin 6 spot-check) outputs under reports/p13_kids_dr5/ to plot:
  - Top row (6 panels, (1,1,1)..(6,6,6)): Equal-scale <Map^3(R)> on the Linke et al. (2026, Fig. 3)
    log-y amplitude scale (1e-12 to 1e-7) over R = [4, 8, 16, 32] arcmin, with native TreeCorr 5.1.4
    overlaid on (6,6,6) and Linke et al. (2026) high-z amplitude regime annotated.
  - Bottom row (3 panels): Standardized third-order B-mode null tests
    <Mx^3>/sigma, <Map Mx^2>/sigma, and <Map^2 Mx>/sigma across all 6 bins with diagonal
    chi2_B and p-values compared directly against Linke et al. (2026, Appendix D: p=1.0, 0.96, 0.99).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy.stats import chi2 as chi2_dist


def main() -> None:
    root = Path("/home/anut/F-CUDA_corr")
    run_3pt = root / "reports/p13_kids_dr5/3pt_gpu_fp32"
    native_3pt = root / "reports/p13_kids_dr5/3pt_native_spot"
    fig_dir = root / "reports/p13_kids_dr5/figures"
    docs_fig_dir = root / "docs/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    bins = [1, 2, 3, 4, 5, 6]
    palette = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]

    data = {}
    for b in bins:
        with np.load(run_3pt / f"ggg_b{b}_b{b}_b{b}.npz") as d:
            data[b] = {
                "R": np.asarray(d["R_arcmin"], dtype=np.float64),
                "map3": np.asarray(d["map3"], dtype=np.float64),
                "map2mx": np.asarray(d["mapmapmx"], dtype=np.float64),
                "mapmx2": np.asarray(d["mapmxmx"], dtype=np.float64),
                "mx3": np.asarray(d["mx3"], dtype=np.float64),
                "sigma": np.sqrt(np.maximum(np.asarray(d["var_map3"], dtype=np.float64), 0.0)),
            }

    with np.load(native_3pt / "ggg_b6_b6_b6.npz") as dn:
        native_b6 = {
            "R": np.asarray(dn["R_arcmin"], dtype=np.float64),
            "map3": np.asarray(dn["map3"], dtype=np.float64),
        }

    # Compute diagonal chi2_B and p-values across all 6 bins x 4 scales = 24 dof
    bmode_stats = {}
    for key, label, linke_p in [
        ("mx3", r"$\langle M_\times^3 \rangle$", "1.00"),
        ("mapmx2", r"$\langle M_{\mathrm{ap}} M_\times^2 \rangle$", "0.96"),
        ("map2mx", r"$\langle M_{\mathrm{ap}}^2 M_\times \rangle$", "0.99"),
    ]:
        z_all = np.concatenate([data[b][key] / data[b]["sigma"] for b in bins])
        c2 = float(np.sum(z_all ** 2))
        dof = int(len(z_all))
        pval = float(1.0 - chi2_dist.cdf(c2, dof))
        bmode_stats[key] = {
            "label": label,
            "chi2_diag": round(c2, 3),
            "dof": dof,
            "p_value_diag": round(pval, 4),
            "linke2026_appD_p_value": float(linke_p),
            "max_abs_z": round(float(np.max(np.abs(z_all))), 3),
        }

    fig = plt.figure(figsize=(16.0, 8.8))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.36)
    gs_top = gs_outer[0].subgridspec(1, 6, wspace=0.12)
    gs_bot = gs_outer[1].subgridspec(1, 3, wspace=0.28)

    # Top row: 6 panels matching Linke et al. (2026) Fig. 3 log-y regime (1e-12 to 1e-7)
    for idx, b in enumerate(bins):
        ax = fig.add_subplot(gs_top[0, idx])
        R = data[b]["R"]
        y = data[b]["map3"]
        s = data[b]["sigma"]
        pos = y > 0
        neg = ~pos

        # Shaded Linke et al. (2026) Fig. 3 typical high-z signal band (1e-10 to 3e-8)
        ax.axhspan(1e-10, 3e-8, color="#eeeeee", zorder=0)

        if np.any(pos):
            ax.errorbar(
                R[pos],
                y[pos],
                yerr=np.minimum(s[pos], 0.92 * y[pos]),
                fmt="o-",
                ms=5.0,
                lw=1.3,
                color="#0072B2",
                ecolor="#56B4E9",
                capsize=2.5,
                label=r"$\langle M_{\mathrm{ap}}^3 \rangle > 0$ (fcorr)" if idx == 0 else None,
                zorder=3,
            )
        if np.any(neg):
            ax.errorbar(
                R[neg],
                np.abs(y[neg]),
                yerr=np.minimum(s[neg], 0.92 * np.abs(y[neg])),
                fmt="o",
                mfc="white",
                mec="#D55E00",
                ecolor="#D55E00",
                ms=5.0,
                capsize=2.5,
                label=r"$|\langle M_{\mathrm{ap}}^3 \rangle|$ ($<0$, noise)" if idx == 0 else None,
                zorder=3,
            )
        if b == 6:
            ax.plot(
                native_b6["R"],
                native_b6["map3"],
                "x",
                ms=7.0,
                mew=1.6,
                color="black",
                label="TreeCorr 5.1.4",
                zorder=5,
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(3.0, 44.0)
        ax.set_ylim(3e-11, 1.2e-7)
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_xticks([4, 8, 16, 32])
        ax.set_xticklabels(["4'", "8'", "16'", "32'"], fontsize=8.5)
        ax.set_title(f"({b}, {b}, {b})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel(r"$R$ [arcmin]", fontsize=8.5)
        if idx == 0:
            ax.set_ylabel(r"$\langle M_{\mathrm{ap}}^3(R) \rangle$", fontsize=11)
        else:
            ax.set_yticklabels([])
        ax.grid(alpha=0.25, which="both")

        # Annotate max SNR in high-z bins
        snr_max = float(np.max(y / s))
        ax.text(
            0.06,
            0.07,
            f"max S/N = {snr_max:.1f}$\\sigma$",
            transform=ax.transAxes,
            fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", alpha=0.85),
        )
        if idx == 0:
            ax.legend(fontsize=7.2, loc="upper right", frameon=True)
        elif idx == 5:
            ax.legend(fontsize=7.8, loc="upper right", frameon=True)

    # Bottom row: 3 B-mode null-test panels (Appendix D of Linke et al. 2026)
    bmode_specs = [
        ("mx3", r"$\langle M_\times^3 \rangle$", r"$\langle M_\times^3(R) \rangle / \sigma$", "1.00"),
        ("mapmx2", r"$\langle M_{\mathrm{ap}} M_\times^2 \rangle$", r"$\langle M_{\mathrm{ap}} M_\times^2(R) \rangle / \sigma$", "0.96"),
        ("map2mx", r"$\langle M_{\mathrm{ap}}^2 M_\times \rangle$", r"$\langle M_{\mathrm{ap}}^2 M_\times(R) \rangle / \sigma$", "0.99"),
    ]
    for p_idx, (key, short_lbl, ylab, linke_p) in enumerate(bmode_specs):
        ax = fig.add_subplot(gs_bot[0, p_idx])
        ax.axhspan(-1.0, 1.0, color="#e8f4f8", zorder=0)
        ax.axhspan(-2.0, 2.0, color="#f4f8fa", zorder=0)
        ax.axhline(0.0, color="black", lw=0.9, ls="--", zorder=1)
        for b_idx, b in enumerate(bins):
            jitter = 1.0 + (b_idx - 2.5) * 0.035
            z = data[b][key] / data[b]["sigma"]
            ax.plot(
                data[b]["R"] * jitter,
                z,
                "o-",
                ms=4.5,
                lw=1.1,
                color=palette[b_idx],
                label=f"({b},{b},{b})",
                zorder=3,
            )
        st = bmode_stats[key]
        ax.set_xscale("log")
        ax.set_xlim(3.0, 44.0)
        ax.set_ylim(-3.2, 3.2)
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_xticks([4, 8, 16, 32])
        ax.set_xticklabels(["4'", "8'", "16'", "32'"], fontsize=9)
        ax.set_xlabel(r"Aperture radius $R$ [arcmin]", fontsize=9.5)
        ax.set_ylabel(ylab, fontsize=10)
        ax.set_title(
            f"{short_lbl}: fcorr $p_{{\\mathrm{{diag}}}}={st['p_value_diag']:.2f}$ (Linke+26: $p={linke_p}$)",
            fontsize=9.8,
        )
        ax.grid(alpha=0.25)
        if p_idx == 0:
            ax.legend(fontsize=7.8, ncol=3, loc="lower right", frameon=True)

    fig.suptitle(
        r"KiDS-Legacy (DR5) 3-Point $\langle M_{\mathrm{ap}}^3(R) \rangle$ & B-Mode Null Tests — "
        r"fcorr GPU vs. Linke et al. (2026, arXiv:2606.12389) Regime",
        fontsize=13,
        y=0.98,
    )

    stem = fig_dir / "kids_dr5_3pt_vs_linke2026_comparison"
    fig.savefig(f"{stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(docs_fig_dir / "kids_dr5_3pt_vs_linke2026_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    out_json = root / "reports/p13_kids_dr5/linke2026_bmode_comparison.json"
    out_json.write_text(json.dumps(bmode_stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(bmode_stats, indent=2))
    print(f"[OK] Saved {stem}.{{png,pdf}} and {docs_fig_dir / 'kids_dr5_3pt_vs_linke2026_comparison.png'}")


if __name__ == "__main__":
    main()
