# Benchmark Note — KiDS-Legacy (DR5) Exact (`bin_slop = 0.0`, `fp64`) 2-pt & 3-pt Runs on Google Colab `v5e-1` Runtime

## 1. Runtime & Build Environment

- **Platform:** Google Colab `v5e-1` TPU runtime (`COLAB_IMAGE_TYPE=tpu`, `TPU_ACCELERATOR_TYPE=v5e-1`, no NVIDIA GPU)
- **Host CPU:** AMD EPYC 7B13 (`12` physical cores / `24` hardware threads, `x86_64`)
- **Host Memory:** `47 GiB` RAM (peak RSS during 3-pt `GGG`: `~2.75 GiB`)
- **Compiler & Backend:** `fcorr 1.1.0` + `TreeCorr 5.1.4`, OpenMP `gfortran` (`GNU Fortran 13.3.0`), `-O3 -std=f2018 -flto=auto -ffp-contract=off -fopenmp`, `precision=fp64`, `deterministic=True`, `threads=24`
- **Dataset:** Full KiDS-Legacy (DR5) 6-bin tomographic catalog (`40,894,394` galaxies, Wright et al. 2024/2025, Reischke et al. 2025) with multiplicative shear bias $m_{\mathrm{gold}} = [-0.023, -0.016, -0.011, +0.020, +0.030, +0.045]$.

---

## 2. Executive Summary

| Pipeline | Mode | Scope | Total Pairs / Triangles | Total Compute Time | Mean Throughput |
|---|---|---|---:|---:|---:|
| **2-pt `GG` ($\xi_\pm$)** | `cpu/gfortran` `fp64`, `bin_slop=0.0` | All 21 tomographic pairs (`2.0–300.0'`, 9 bins) | `36,944,608,462,435` (`36.94 T`) | `3,412.53 s` (`56m 53s`) | `10.83 B pairs/s` |
| **3-pt `GGG` / `Map3`** | `cpu/gfortran` `fp64`, `bin_slop=0.0` | All 6 auto-triplets (`2.0–120.0'`, `nbins=10`, `max_n=10`) | `157,468,933,129,093,672` (`157.47 Q`) | `4,678.47 s` (`1h 17m 58s`) | `33.66 T tri/s` |
| **Combined** | Exact leaf-level (`bin_slop=0.0`, `fp64`) | Full KiDS DR5 2-pt + 3-pt | `36.94 T` pairs + `157.47 Q` triangles | **`8,091.00 s` (`2h 14m 51s`)** | — |

### Comparison vs. P13 GPU Reference (`REPORT_P13_kids_dr5_science.md`)
- **2-pt `GG`:** P13 RTX 4060 GPU (`fp32`, `bin_slop=0.05`) completed 21 pairs in `667.63 s` (`11m 08s`). On `v5e-1` CPU (`24t`, `fp64`, **exact `bin_slop=0.0`**), all 21 pairs completed in `3,412.53 s` (`56m 53s`) — `5.11×` wall time while upgrading from `fp32` tree-approximated (`bin_slop=0.05`) to exact `fp64` (`bin_slop=0.0`).
- **3-pt `GGG` / `Map3`:** P13 RTX 4060 GPU (`fp32`, `bin_slop=0.2`) completed 6 auto-triplets in `857.89 s` (`14m 18s`). On `v5e-1` CPU (`24t`, `fp64`, **exact `bin_slop=0.0`**), all 6 auto-triplets completed in `4,678.47 s` (`1h 17m 58s`) — `5.45×` wall time while upgrading from `fp32` `bin_slop=0.2` to exact `fp64` `bin_slop=0.0`.
- **Note on `v5e-1` Hardware:** Because `v5e-1` is a Cloud TPU runtime with no NVIDIA GPU, CUDA Fortran (`nvfortran`) is unavailable; however, the 24-thread AMD EPYC 7B13 host with `47 GiB` RAM cleanly ran the entire exact `fp64` pipeline with zero OOMs (~2.75 GiB peak RSS).

---

## 3. Per-Pair 2-Point `GG` Timings (`bin_slop = 0.0`, `fp64`, 24 Threads)

| Pair | Pairs (`npairs`) | Process Time (`s`) | Throughput (`B pairs/s`) |
|---|---:|---:|---:|
| `(1,1)` | `1,208,785,353,916` | `104.54` | `11.56` |
| `(1,2)` | `2,389,102,803,271` | `208.05` | `11.48` |
| `(1,3)` | `2,210,934,174,920` | `197.30` | `11.21` |
| `(1,4)` | `2,248,348,930,346` | `199.54` | `11.27` |
| `(1,5)` | `2,125,710,717,588` | `192.32` | `11.05` |
| `(1,6)` | `1,966,744,125,447` | `183.24` | `10.73` |
| `(2,2)` | `1,183,038,792,141` | `104.20` | `11.35` |
| `(2,3)` | `2,188,468,677,772` | `197.39` | `11.09` |
| `(2,4)` | `2,221,918,115,020` | `199.54` | `11.14` |
| `(2,5)` | `2,099,129,271,960` | `192.38` | `10.91` |
| `(2,6)` | `1,941,114,076,928` | `183.16` | `10.60` |
| `(3,3)` | `1,012,763,586,622` | `94.67` | `10.70` |
| `(3,4)` | `2,057,595,362,661` | `191.12` | `10.77` |
| `(3,5)` | `1,944,163,263,090` | `183.64` | `10.59` |
| `(3,6)` | `1,798,435,174,693` | `175.09` | `10.27` |
| `(4,4)` | `1,047,626,522,213` | `96.97` | `10.80` |
| `(4,5)` | `1,981,912,012,152` | `186.26` | `10.64` |
| `(4,6)` | `1,834,731,554,973` | `177.38` | `10.34` |
| `(5,5)` | `938,468,755,197` | `90.43` | `10.38` |
| `(5,6)` | `1,738,819,414,020` | `172.00` | `10.11` |
| `(6,6)` | `806,797,777,505` | `83.30` | `9.69` |
| **Total** | **`36,944,608,462,435`** | **`3,412.53`** | **`10.83`** |

---

## 4. Per-Triplet 3-Point `GGG` / `Map3` Timings & Science Results (`bin_slop = 0.0`, `fp64`, 24 Threads)

Calibrated by $1/(1 + m_i)^3$; $\langle M_{\mathrm{ap}}^3 \rangle$ and $\langle M_\times^3 \rangle$ in units of $10^{-9}$:

| Triplet | $N_{\mathrm{gal}}$ | Triangles (`ntri`) | Process Time (`s`) | $R = 8'$ $\langle M_{\mathrm{ap}}^3 \rangle$ | $R = 16'$ $\langle M_{\mathrm{ap}}^3 \rangle$ | $R = 32'$ $\langle M_{\mathrm{ap}}^3 \rangle$ | $R = 16'$ $\langle M_\times^3 \rangle$ (B-mode) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `(1,1,1)` | `7,416,371` | `3.28 × 10^16` | `892.41` | `+1.16 ± 1.68` | `+1.46 ± 0.44` (`3.3σ`) | `+0.19 ± 0.11` | `-0.43 ± 0.44` |
| `(2,2,2)` | `7,359,911` | `3.18 × 10^16` | `868.49` | `-2.35 ± 1.73` | `-0.42 ± 0.45` | `+0.07 ± 0.12` | `+0.47 ± 0.45` |
| `(3,3,3)` | `6,799,681` | `2.52 × 10^16` | `767.89` | `-2.57 ± 2.44` | `+0.86 ± 0.64` | `+0.39 ± 0.17` (`2.4σ`) | `+0.71 ± 0.64` |
| `(4,4,4)` | `6,880,432` | `2.66 × 10^16` | `790.05` | `+1.68 ± 1.83` | `+1.63 ± 0.48` (`3.4σ`) | `+0.46 ± 0.13` (`3.6σ`) | `+0.43 ± 0.48` |
| `(5,5,5)` | `6,477,538` | `2.27 × 10^16` | `716.97` | `+7.03 ± 2.46` (`2.9σ`) | `+1.46 ± 0.65` (`2.2σ`) | `+0.56 ± 0.17` (`3.3σ`) | `-0.23 ± 0.65` |
| `(6,6,6)` | `5,960,461` | `1.84 × 10^16` | `642.66` | `+15.93 ± 3.87` (`4.1σ`) | `+5.20 ± 1.07` (`4.9σ`) | `+1.65 ± 0.29` (`5.8σ`) | `-0.97 ± 1.07` |
| **Total** | `40,894,394` | **`1.575 × 10^17`** | **`4,678.47`** | — | — | — | — |
