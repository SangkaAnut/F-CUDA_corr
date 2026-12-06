# Phase P13 Report — KiDS-Legacy (DR5) Production Science Runs (2-pt $\xi_\pm$ & 3-pt `GGG` / `Map3`)

## Executive Summary

On branch `phase/P13-kids-dr5-science`, `fcorr` executed full-catalog (**40,894,394 galaxies**, 6 tomographic redshift bins) **2-point** ($\xi_+$, $\xi_-$ across all **21 tomographic pairs**) and **3-point** (`GGG` `LogMultipole` $\to$ `LogSAS` $\to$ aperture-mass skewness $\langle M_{\mathrm{ap}}^3 \rangle$ across all **6 tomographic auto-triplets**) production cosmic shear pipelines on an **NVIDIA GeForce RTX 4060 Laptop GPU** (`8188 MiB` VRAM, WSL2 `/dev/dxg`) + **Intel Core Ultra 9 185H** (`20` threads), with full-catalog **native TreeCorr 5.1.4** and **`fcorr` GPU `fp64`** parity spot-checks:

- **Full 21-pair 2-pt `GG` (`fcorr` GPU `fp32`):** **`36.96 trillion` galaxy pairs** (`36,957,078,125,136`) completed in **`667.63 s` (`11m 08s`)**, `max_slice = 11.26 ms` (`< 500 ms` WDDM budget), `peak_vram = 1989.7 MiB`.
- **Agreement vs. official `KiDS_Legacy_xipm.fits` (full `378×378` `COVMAT`):**
  - **$\chi^2 = 10.0238$ / `378` dof ($\chi^2/\mathrm{dof} = 0.0265$)** across all `21/21` pairs (`189` $\xi_+$ + `189` $\xi_-$ bins).
  - **`max |Δ|/σ`:** `0.3675σ` ($\xi_+$, RMS `0.1236σ`) and `0.5264σ` ($\xi_-$, RMS `0.1742σ`).
- **Full 6-bin 3-pt `GGG` / `Map3` (`fcorr` GPU `fp32`):** **`1.581 × 10^{17}` (`158.1 quadrillion`) triangles** completed in **`857.89 s` (`14m 18s`)**, `max_slice = 126.73 ms`, `peak_vram = 2426.3 MiB`.
  - Clear tomographic growth of $\langle M_{\mathrm{ap}}^3(R) \rangle$ with redshift, reaching **$>5\sigma$ E-mode skewness** in bin 6 at $R = 16'$ (`+5.46 ± 1.07 × 10^{-9}`, `5.1σ`) and $R = 32'$ (`+1.50 ± 0.29 × 10^{-9}`, `5.2σ`), with parity-violating B-mode $\langle M_\times^3 \rangle$ consistent with zero.
- **Full-Catalog Parity Verification (vs. native TreeCorr 5.1.4):**
  - **2-pt `fcorr` GPU `fp64` vs. native TreeCorr 5.1.4 (`1-1`, `1-6`, `6-6`; `3.98T` pairs):** **`0`** pair-count mismatches, **`worst_rel = 7.74 × 10^{-12}`** (`xip_rel <= 3.26e-12`, `xim_rel <= 7.74e-12`, `meanr_rel <= 8.45e-14`).
  - **2-pt `fcorr` GPU `fp32` vs. native TreeCorr 5.1.4:** **`worst_rel = 7.82 × 10^{-6}`** (`xip_rel <= 1.65e-6`, `xim_rel <= 7.82e-6`, `< 1e-5` gate, $>10^5\times$ below survey noise).
  - **3-pt `fcorr` GPU `fp64` vs. native TreeCorr 5.1.4 (`6-6-6`; `1.85 × 10^{16}` triangles):** **`0`** triangle-count mismatches, **`map3_rel = 7.78 × 10^{-12}`**, **`mx3_rel = 3.09 × 10^{-12}`**, **`worst_rel = 9.59 × 10^{-12}`**.
  - **3-pt `fcorr` GPU `fp32` vs. native TreeCorr 5.1.4 (`6-6-6`):** **`0`** triangle-count mismatches, **`map3_rel = 1.39 × 10^{-8}`**, **`mx3_rel = 1.63 × 10^{-8}`**, **`worst_rel = 1.32 × 10^{-7}`**.

---

## 1. Pipeline Configuration & Shear Calibration

All runs use the 6 KiDS-Legacy (DR5) tomographic catalogs (`40,894,394` galaxies total: bin 1 `7,416,371`; bin 2 `7,359,911`; bin 3 `6,799,681`; bin 4 `6,880,432`; bin 5 `6,477,538`; bin 6 `5,960,461`) with multiplicative shear calibration from Wright et al. (2025, A&A 703, A158, Table 1):

$$m_{\mathrm{gold}} = [-0.023,\ -0.016,\ -0.011,\ +0.020,\ +0.030,\ +0.045]$$

- **2-pt calibration:** $\xi_{\pm,\mathrm{cal}}^{(ij)} = \xi_{\pm,\mathrm{raw}}^{(ij)} / ((1 + m_i)(1 + m_j))$, 9 official log-spaced angular bins over `2.0–300.0 arcmin`, `bin_slop = 0.05`.
- **3-pt calibration:** $\langle M_{\mathrm{ap}}^3 \rangle_{\mathrm{cal}}^{(ijk)} = \langle M_{\mathrm{ap}}^3 \rangle_{\mathrm{raw}}^{(ijk)} / ((1 + m_i)(1 + m_j)(1 + m_k))$, `LogMultipole` (`min_sep = 2.0`, `max_sep = 120.0 arcmin`, `nbins = 10`, `max_n = 10`, `bin_slop = 0.2`) $\to$ `toSAS(nphi_bins=10)` $\to$ `calculateMap3(R=[4, 8, 16, 32] arcmin)`.

Scripts created:
- [scripts/kids_dr5_2pt_tomo.py](../scripts/kids_dr5_2pt_tomo.py)
- [scripts/kids_dr5_3pt_map3.py](../scripts/kids_dr5_3pt_map3.py)
- [scripts/kids_dr5_parity_and_plots.py](../scripts/kids_dr5_parity_and_plots.py)

---

## 2. Full-Catalog Parity Matrix (2-pt & 3-pt)

| Pipeline | Comparison | Scope | Count Mismatch | `xip`/`map3` Peak Rel. Err | `xim`/`mx3` Peak Rel. Err | Worst Peak Rel. Err |
|---|---|---|---:|---:|---:|---:|
| **2-pt `GG`** | `fcorr` GPU `fp64` vs. Native TreeCorr 5.1.4 | `(1,1)`, `(1,6)`, `(6,6)` (`3.98T` pairs) | **`0`** | `3.26e-12` | `7.74e-12` | **`7.74e-12`** |
| **2-pt `GG`** | `fcorr` GPU `fp32` vs. Native TreeCorr 5.1.4 | `(1,1)`, `(1,6)`, `(6,6)` (`3.98T` pairs) | `261` (`6.6e-11` frac.) | `1.65e-06` | `7.82e-06` | **`7.82e-06`** |
| **3-pt `GGG`/`Map3`** | `fcorr` GPU `fp64` vs. Native TreeCorr 5.1.4 | `(6,6,6)` (`1.85e16` tri.) | **`0`** | `7.78e-12` | `3.09e-12` | **`9.59e-12`** |
| **3-pt `GGG`/`Map3`** | `fcorr` GPU `fp32` vs. Native TreeCorr 5.1.4 | `(6,6,6)` (`1.85e16` tri.) | **`0`** | `1.39e-08` | `1.63e-08` | **`1.32e-07`** |

### Spot-Check Wall Times (Full-Catalog)

| Workload | Native TreeCorr 5.1.4 (`20t` CPU) | `fcorr` GPU `fp64` | `fcorr` GPU `fp32` | GPU `max_slice_ms` (`fp32` / `fp64`) |
|---|---:|---:|---:|---:|
| 2-pt `(1,1)` + `(1,6)` + `(6,6)` (`3.98T` pairs) | `74.50 s` | `119.26 s` | `75.79 s` | `9.17 ms` / `15.46 ms` |
| 3-pt `(6,6,6)` (`1.85 × 10^{16}` triangles) | `88.70 s` | `147.76 s` | `136.92 s` | `62.00 ms` / `95.16 ms` |

---

## 3. Tomographic 3-Point Aperture-Mass Skewness ($\langle M_{\mathrm{ap}}^3 \rangle$ & $\langle M_\times^3 \rangle$)

Measured across all 6 full-catalog KiDS-Legacy tomographic auto-triplets (`fcorr` GPU `fp32`, calibrated by $1/(1+m_i)^3$; values in units of $10^{-9}$):

| Triplet | $N_{\mathrm{gal}}$ | $N_{\mathrm{tri}}$ | Process Time | $R = 8'$ $\langle M_{\mathrm{ap}}^3 \rangle$ | $R = 16'$ $\langle M_{\mathrm{ap}}^3 \rangle$ | $R = 32'$ $\langle M_{\mathrm{ap}}^3 \rangle$ | $R = 16'$ $\langle M_\times^3 \rangle$ (B-mode) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `(1,1,1)` | `7,416,371` | `3.30 × 10^{16}` | `154.47 s` | `+1.11 ± 1.68` | `+1.38 ± 0.44` (`3.2σ`) | `+0.16 ± 0.11` | `-0.60 ± 0.44` |
| `(2,2,2)` | `7,359,911` | `3.19 × 10^{16}` | `156.31 s` | `-2.41 ± 1.73` | `-0.40 ± 0.45` | `+0.07 ± 0.12` | `+0.49 ± 0.45` |
| `(3,3,3)` | `6,799,681` | `2.53 × 10^{16}` | `138.06 s` | `-2.46 ± 2.44` | `+0.78 ± 0.64` | `+0.45 ± 0.17` (`2.7σ`) | `+0.77 ± 0.64` |
| `(4,4,4)` | `6,880,432` | `2.67 × 10^{16}` | `139.01 s` | `+1.41 ± 1.83` | `+1.56 ± 0.48` (`3.2σ`) | `+0.42 ± 0.13` (`3.3σ`) | `+0.60 ± 0.48` |
| `(5,5,5)` | `6,477,538` | `2.28 × 10^{16}` | `133.11 s` | `+8.69 ± 2.46` (`3.5σ`) | `+1.72 ± 0.65` (`2.6σ`) | `+0.53 ± 0.17` (`3.1σ`) | `-0.03 ± 0.65` |
| `(6,6,6)` | `5,960,461` | `1.85 × 10^{16}` | `136.92 s` | `+16.47 ± 3.87` (`4.3σ`) | `+5.46 ± 1.07` (`5.1σ`) | `+1.50 ± 0.29` (`5.2σ`) | `-1.04 ± 1.07` |

---

## 4. Deliverables & Reproducible Artifacts

- **Figures (`reports/p13_kids_dr5/figures/`):**
  - [kids_dr5_2pt_xip_tomo_21pairs.png](p13_kids_dr5/figures/kids_dr5_2pt_xip_tomo_21pairs.png) (`.pdf` also generated)
  - [kids_dr5_2pt_xim_tomo_21pairs.png](p13_kids_dr5/figures/kids_dr5_2pt_xim_tomo_21pairs.png) (`.pdf` also generated)
  - [kids_dr5_2pt_residuals_and_parity.png](p13_kids_dr5/figures/kids_dr5_2pt_residuals_and_parity.png) (`.pdf` also generated)
  - [kids_dr5_3pt_map3_tomo.png](p13_kids_dr5/figures/kids_dr5_3pt_map3_tomo.png) (`.pdf` also generated)
  - [kids_dr5_3pt_gamma_vs_theta.png](p13_kids_dr5/figures/kids_dr5_3pt_gamma_vs_theta.png) (equilateral $\mathrm{Re}\,\Gamma_0$–$\Gamma_3(\theta)$ across all 6 bins + TreeCorr 5.1.4 overlay on bin 6; `.pdf` also generated)
  - [kids_dr5_3pt_vs_linke2026_comparison.png](p13_kids_dr5/figures/kids_dr5_3pt_vs_linke2026_comparison.png) ($\langle M_{\mathrm{ap}}^3(R) \rangle$ on Linke et al. 2026 Fig. 3 log-y scale + all 3 third-order B-mode null tests vs. Linke et al. 2026 Appendix D; `.pdf` also generated)
- **Machine-Readable Summaries & MD5 Manifests:**
  - [reports/p13_kids_dr5/parity_summary.json](p13_kids_dr5/parity_summary.json)
  - [reports/p13_kids_dr5/2pt_gpu_fp32/summary_2pt.json](p13_kids_dr5/2pt_gpu_fp32/summary_2pt.json) & [MANIFEST_2pt.json](p13_kids_dr5/2pt_gpu_fp32/MANIFEST_2pt.json)
  - [reports/p13_kids_dr5/3pt_gpu_fp32/summary_3pt.json](p13_kids_dr5/3pt_gpu_fp32/summary_3pt.json) & [MANIFEST_3pt.json](p13_kids_dr5/3pt_gpu_fp32/MANIFEST_3pt.json)
  - [reports/REPORT_P13_kids_dr5_science.json](REPORT_P13_kids_dr5_science.json)
- **Operational Note (Colab `tpu:v5e1` evaluation):** A `tpu:v5e1` session (`fcorr_p13`) was evaluated via `colab-longrun` for potential high-RAM CPU offloading, but repeatedly dropped its Jupyter websocket immediately on connect (`WebSocketConnectionClosedException`) and was terminated cleanly (`0.0` CCU/hr burn, `0` orphans). Tightening `LogMultipole` to standard `Map3` scales (`min_sep=2.0`, `bin_slop=0.2`, `nbins=10`, `max_n=10`) reduced local host memory by ~10×, allowing all 2-pt and 3-pt production runs and parity spot-checks to complete locally on the RTX 4060 GPU with zero OOMs.

---

*KiDS-Legacy data citation: Wright et al. (2024, A&A 686, A170; 2025, A&A 703, A158), Reischke et al. (2025, A&A 699, A124). Based on observations made with ESO Telescopes at the La Silla Paranal Observatory under programme IDs 179.A-2004, 177.A-3016, 177.A-3017, 177.A-3018, 298.A-5015.*
