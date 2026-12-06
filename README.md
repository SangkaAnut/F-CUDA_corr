# `fcorr` (`F-CUDA_corr`)

[![CPU CI](https://github.com/SangkaAnut/F-CUDA_corr/actions/workflows/ci-cpu.yml/badge.svg)](https://github.com/SangkaAnut/F-CUDA_corr/actions/workflows/ci-cpu.yml)
[![License: BSD-2-Clause](https://img.shields.io/badge/License-BSD--2--Clause-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![TreeCorr 5.1.4 parity <= 1e-12](https://img.shields.io/badge/TreeCorr-5.1.4%20parity%20%E2%89%A4%201e--12-brightgreen.svg)

A native **Fortran 2018 + CUDA Fortran** drop-in replacement for [TreeCorr](https://github.com/rmjarvis/TreeCorr) `v5.1.4` delivering **$\le 10^{-12}$ numerical parity** (zero boundary-tie mismatches) across all 2-point and 3-point weak-lensing and clustering correlation functions, on both CPU and NVIDIA GPUs.

---

## Quick Start (30 Seconds)

### 1. Build & Install

```bash
git clone https://github.com/SangkaAnut/F-CUDA_corr.git
cd F-CUDA_corr

# CPU-only (requires gfortran):
make -j 4 gfortran fcorr2_cpu fcorr3_cpu

# Or full GPU + CPU build (requires NVIDIA HPC SDK / nvfortran):
# source env/fcorr_env.sh && make -j 4 all gpu stdpar fcorr2 fcorr3

pip install -e .
```

### 2. Drop-In Python Usage

Call `fcorr.install()` once before creating TreeCorr correlation objects — your existing `treecorr` code runs unchanged:

```python
import fcorr
fcorr.install(device="gpu", precision="fp32")  # or device="cpu" (no GPU required)

import treecorr
gg = treecorr.GGCorrelation(nbins=20, min_sep=1.0, max_sep=100.0, sep_units="arcmin")
# Works identically for GGGCorrelation (LogRUV, LogSAS, LogMultipole) and all other correlators
```

### 3. Zero-Code Activation & Diagnostics

Activate `fcorr` without editing your scripts, and verify your active backend and library paths with `fcorr-info`:

```bash
FCORR_BACKEND=gpu FCORR_GPU_PRECISION=fp32 python your_script.py

# Bitwise-reproducible GPU mode (2-pt and 3-pt):
FCORR_BACKEND=gpu FCORR_GPU_DETERMINISTIC=1 python your_script.py

# Inspect detected libraries, backend, and GPU status:
fcorr-info
```

> **Standalone CLIs (zero `libpython` dependency):** `./build/fcorr2 my_2pt.yaml precision=16`, `./build/fcorr3 my_3pt.yaml precision=16`, or `./build/fcorr2_cpu my_2pt.config -v 2` (matching `corr2`/`corr3`).
> **Runtime controls:** switch modes anytime with `fcorr.set_gpu_precision("fp32" | "fp64")`, `fcorr.set_gpu_deterministic(True | False)`, and `fcorr.release_gpu_scratch()`. All `fc_*` C-API calls are serialized by a process-wide mutex for thread safety.

---

## Which Backend / Mode Should I Use?

| Mode | Activation | Precision & Parity | Best For |
|---|---|---|---|
| **CPU** (`gfortran` / `nvfortran`) | `device="cpu"` (`FCORR_BACKEND=cpu`) | `fp64`, $\le 10^{-12}$ vs TreeCorr | Workstations & clusters without a GPU; tracks native `22t` TreeCorr closely (`0.95–1.28x` on 2-pt spherical). |
| **GPU `fp32`** (fast mixed-precision) | `device="gpu", precision="fp32"` | $\le 10^{-5}$ (`4.6e-7` worst on 23-case gate) | **Fastest mode on consumer Ada GPUs** (e.g. RTX 4060) for large tree 2-pt (`4M` up to **`1.40x`** faster than `22t` CPU) and large `LogMultipole` (`n=100`); ran all 21 KiDS-Legacy pairs (`36.96 × 10¹²` pairs) in **`668 s`**. |
| **GPU `fp64`** (`deterministic=False\|True`) | `device="gpu"` (`precision="fp64"`) | `fp64`, $\le 10^{-12}$ (exact `npairs`/`ntri`; bitwise `c1 == c2` when `deterministic=True`) | Strict machine-precision GPU parity and bitwise reproducibility. *Note:* on `1:64` FP64:FP32 consumer GPUs (like RTX 4060), `fp64` GPU is a **parity mode rather than a speed mode**. |
| **`stdpar`** (ISO Fortran 2018 `do concurrent`) | `device="stdpar"` (`FCORR_BACKEND=stdpar`) | `fp64`, $\le 10^{-12}$ (atomic-free staged reduction) | Portable ISO Fortran `do concurrent` GPU exact-mode 2-pt core-cosmology subset (`make -j 4 stdpar`). |

---

## What's Supported

- **18 two-point (`2-pt`) correlators** (`NN`, `NK`, `KK`, `NG`, `KG`, `GG`, `NZ`, `KZ`, `ZZ`, `NV`, `KV`, `VV`, `NT`, `KT`, `TT`, `NQ`, `KQ`, `QQ`) **+ 3 aperture-mass statistics** (`NM`, `Norm`, `MapSq`).
- **21 three-point (`3-pt`) correlators** (`NNN`, `KKK`, `GGG`, `NNK`/`NKN`/`KNN`, `NKK`/`KNK`/`KKN`, `NNG`/`NGN`/`GNN`, `NGG`/`GNG`/`GGN`, `KKG`/`KGK`/`GKK`, `KGG`/`GKG`/`GGK`) **+ `Map3` aperture-mass skewness** (JBJ/SKL), across `LogRUV`, `LogSAS`, and `LogMultipole` binnings.
- **All 3 coordinate systems** (`Flat`, `ThreeD`, `Sphere`) and **all 6 metrics** (`Euclidean`, `Rperp`/`FisherRperp`, `OldRperp`, `Rlens`, `Arc`, `Periodic`).
- **Dual-compiler CPU & GPU builds:** `libfcorr_cpu_gfortran.so` (`gfortran`), `libfcorr_cpu_nvfortran.so` (`nvfortran`), `libfcorr_gpu.so` (chunked CUDA Fortran with `< 500 ms` WDDM/WSL slice budgeting and GPU tree frontier traversal), and `libfcorr_stdpar.so`.
- **Standalone pure-Fortran CLIs:** `fcorr2` / `fcorr2_cpu` / `fcorr2_gpu` and `fcorr3` / `fcorr3_cpu` / `fcorr3_gpu` matching `corr2` and `corr3` with zero `libpython` dependency.

---

## Real-Data Science Showcase: KiDS-Legacy (DR5) Cosmic Shear (2-pt & 3-pt)

End-to-end validation on all six KiDS-Legacy (DR5) tomographic shear catalogs (**40.9M galaxies**, multiplicative shear calibration from Wright et al. 2025, Table 1), compared against the official KiDS-Legacy release (`KiDS_Legacy_xipm.fits`, Wright et al. 2025, A&A 703, A158) with its `378×378` `COVMAT` uncertainties and native TreeCorr 5.1.4 (`20t` CPU). Full write-up: [REPORT_P13_kids_dr5_science.md](reports/REPORT_P13_kids_dr5_science.md).

### 2-Point Cosmic Shear ($\xi_+$, $\xi_-$ — All 21 Tomographic Pairs)

- **Full 21-pair `fcorr` GPU `fp32` run (`36.96 × 10¹²` pairs, 9 official log bins `2–300 arcmin`, `bin_slop=0.05`):** **`667.6 s` (`11m 08s`)** (`max_slice = 11.26 ms`, `peak_vram = 1.94 GiB`), matching the official KiDS-Legacy release across all `378` data points with full-covariance **$\chi^2 = 10.02 / 378$ dof ($\chi^2/\mathrm{dof} = 0.0265$)**, `max |Δ|/σ = 0.37σ` ($\xi_+$, RMS `0.12σ`) and `0.53σ` ($\xi_-$, RMS `0.17σ`).
- **Parity vs. native TreeCorr 5.1.4:** `0` pair-count mismatches across all 6 auto bins (`6.20 × 10¹²` pairs) and cross spot-checks (`1-1`, `1-6`, `6-6`; `3.98 × 10¹²` pairs) in `fp64` GPU (`worst_rel = 7.74 × 10⁻¹²`), and `worst_rel = 7.82 × 10⁻⁶` in `fp32` GPU ($>10^5\times$ below survey noise).

![KiDS-Legacy DR5 21-Pair Tomographic xi+](docs/figures/kids_dr5_2pt_xip_tomo_21pairs.png)
*All 21 tomographic bin pairs for $\xi_+(\theta)$ compared against the official KiDS-Legacy DR5 release.*

![KiDS-Legacy DR5 21-Pair Tomographic xi-](docs/figures/kids_dr5_2pt_xim_tomo_21pairs.png)
*All 21 tomographic bin pairs for $\xi_-(\theta)$ compared against the official KiDS-Legacy DR5 release.*

<details>
<summary>6-bin tomographic auto-correlation parity plots (xi+ and xi-)</summary>

![KiDS-Legacy DR5 Auto-Correlation xi+](docs/figures/kids_legacy_auto_xip.png)
*Auto-correlation $\xi_+(\theta)$ across the 6 KiDS-Legacy tomographic bins (`fcorr` GPU vs. native TreeCorr 5.1.4).*

![KiDS-Legacy DR5 Auto-Correlation xi-](docs/figures/kids_legacy_auto_xim.png)
*Auto-correlation $\xi_-(\theta)$ across the 6 KiDS-Legacy tomographic bins (`fcorr` GPU vs. native TreeCorr 5.1.4).*

</details>

### 3-Point Cosmic Shear (`GGG` `LogMultipole` $\to$ `LogSAS` $\to$ $\langle M_{\mathrm{ap}}^3 \rangle$)

- **Full 6-bin tomographic auto-triplets (`1.581 × 10¹⁷` triangles, `2–120 arcmin`, `nbins=10`, `max_n=10`, `bin_slop=0.2`):** **`857.9 s` (`14m 18s`)** on GPU (`max_slice = 126.73 ms`, `peak_vram = 2.37 GiB`), showing clear tomographic redshift growth of $\langle M_{\mathrm{ap}}^3(R) \rangle$ (`>5σ` E-mode skewness in bin 6 at $R = 16'$ and $32'$) with parity-violating B-mode $\langle M_\times^3 \rangle$ consistent with zero.
- **Full-catalog parity vs. native TreeCorr 5.1.4 (`(6,6,6)`, `1.85 × 10¹⁶` triangles):** **`0`** triangle-count mismatches in both `fp64` GPU (`map3_rel = 7.78 × 10⁻¹²`, `mx3_rel = 3.09 × 10⁻¹²`) and `fp32` GPU (`map3_rel = 1.39 × 10⁻⁸`, `mx3_rel = 1.63 × 10⁻⁸`).

![KiDS-Legacy DR5 3-Point Aperture-Mass Skewness Map3](docs/figures/kids_dr5_3pt_map3_tomo.png)
*Tomographic aperture-mass skewness $\langle M_{\mathrm{ap}}^3(R) \rangle$ across all 6 KiDS-Legacy redshift bins.*

![KiDS-Legacy DR5 3-Point Natural Components Gamma vs theta](docs/figures/kids_dr5_3pt_gamma_vs_theta.png)
*Equilateral three-point shear natural components $\Gamma_{0..3}(\theta)$ measured with `fcorr` GPU.*

![KiDS-Legacy DR5 3-Point Map3 and B-Mode Null Tests vs Linke et al. 2026](docs/figures/kids_dr5_3pt_vs_linke2026_comparison.png)
*Comparison of $\langle M_{\mathrm{ap}}^3 \rangle$ and parity-violating B-mode null tests against Linke et al. (2026).*

*KiDS-Legacy data citation: Wright et al. (2024, A&A 686, A170; 2025, A&A 703, A158), Reischke et al. (2025, A&A 699, A124), Linke et al. (2026, arXiv:2606.12389). Based on observations made with ESO Telescopes at the La Silla Paranal Observatory under programme IDs 179.A-2004, 177.A-3016, 177.A-3017, 177.A-3018, 298.A-5015.*

---

## Benchmarks & Verification

### Headline Summary

- **Verification parity (vs. unmodified upstream TreeCorr 5.1.4, commit `bc49781e1b5318deb5a067f0604eba8fe07c2510`):**
  - **L1 matrices:** `181/181` 2-pt (`worst = 3.739e-13`) and `121/121` 3-pt (`worst = 1.775e-14`) PASS, `0` boundary ties.
  - **L2 TreeCorr Python suites (GPU, `FCORR_GPU_DETERMINISTIC=1`):** `215/221` 2-pt (`6` allowlisted offline-network, `0` unallowlisted) + `128/130` 3-pt (`2` upstream baseline failures, `0` unallowlisted) + `5/5` mixed 3-pt + 2-rank MPI+GPU PASS.
  - **L3 standalone CLIs:** `96/96` `fcorr2` (`worst <= 4.374e-13`) and `50/50` `fcorr3` (`worst <= 4.811e-12`) PASS.
  - **Unit & core tests:** Fortran core `6/6` PASS; Python `tests/unit/` `52/52` PASS; GPU `fp32` `23/23` PASS (`worst = 4.629e-7`); `stdpar` `33/33` PASS (`<= 3.718e-13`).
- **Performance highlights** (Intel Core Ultra 9 185H `22t` + NVIDIA RTX 4060 Laptop GPU `sm_89`, `8188 MiB` VRAM, WSL2 `/dev/dxg`, [bench_p12_gpu.py](bench/bench_p12_gpu.py), [p12_gpu_bench.json](bench/p12_gpu_bench.json)):
  - **2-pt spherical (`12` rows):** `fcorr` GPU `fp32` wins **`6/12`** — fastest on `100k tree NN` (`0.0964 s` vs `0.0983 s` native), `1M tree NG`/`NN` (`1.11x`), and all three `4M` tree runs (`1.16–1.40x`, e.g. `4M NN`: `7.99 s` vs `11.22 s`). Native `22t` wins `4/12` (the three `100k exact` rows + `1M tree GG` by `6.7%`), and `fcorr` CPU `22t` wins `2/12` (`100k tree GG`/`NG`).
  - **3-pt `LogRUV`/`LogSAS`/`LogMultipole` (`10` rows):** `fcorr` GPU `fp32` wins **`3/10`** (`logruv_ggg_flat_euc` and both large `LogMultipole` `n=100` runs, up to `2.17x` on `5k n=100`), native `22t` wins `6/10`, and `fcorr` CPU `22t` wins `1/10`.
  - **Honest `fp64` GPU caveat:** On this `1:64` FP64:FP32 consumer Ada GPU, `fp64` GPU is a strict `1e-12` parity mode rather than a speed mode (slower than native `22t` on `12/12` 2-pt and `9/10` 3-pt rows, beating native only on `logmp_ggg_5k_n100`: `3.48 s` vs `6.31 s`).

<details>
<summary>Detailed 2-Point & 3-Point Benchmark Tables (warm wall time, seconds)</summary>

All `npairs`/`ntri` counts match between `native`, `fcorr` CPU, and `fcorr` GPU `fp64`, and every GPU slice stays under the 500 ms WDDM watchdog. In every table below, **only the fastest measured warm wall time in each row is bold**.

#### 2-Point Spherical (`{GG, NG, NN}`)

On 2-pt spherical workloads, `fcorr` CPU (`22t`) runs at **`0.95–1.28x`** of native TreeCorr 5.1.4 (`22t`). Opt-in `fp32` GPU is the fastest option on `100k tree NN` (`0.0964 s` vs `0.0983 s` native, an essentially tied ~2% margin within run-to-run noise), on `1M tree NG` (`4.30 s` vs `4.78 s`, `1.11x`) and `1M tree NN` (`1.70 s` vs `1.89 s`, `1.11x`), and on all three `4M` tree runs (`12.36 s` vs `14.38 s` `GG`, `20.26 s` vs `25.90 s` `NG`, `7.99 s` vs `11.22 s` `NN`, i.e. `1.16–1.40x`). It is `6.7%` slower than native on `1M tree GG` (`2.64 s` vs `2.48 s`).

| Case (`npairs`) | Native `22t` | `fcorr` CPU `22t` | `fcorr` GPU `fp64` | `fcorr` GPU `fp32` |
|---|---:|---:|---:|---:|
| `100k exact GG` (`102,059,543`) | **0.2738** | 0.2792 | 0.7167 | 0.4776 |
| `100k exact NG` (`204,301,209`) | **0.4660** | 0.5104 | 1.1011 | 0.7906 |
| `100k exact NN` (`102,059,543`) | **0.1976** | 0.2528 | 0.4935 | 0.3122 |
| `100k tree GG` (`102,075,793`) | 0.1170 | **0.1115** | 0.2664 | 0.1408 |
| `100k tree NG` (`204,330,606`) | 0.2082 | **0.2056** | 0.4315 | 0.2162 |
| `100k tree NN` (`102,075,793`) | 0.0983 | 0.1000 | 0.1944 | **0.0964** |
| `1M tree GG` (`10,204,255,261`) | **2.4779** | 2.9976 | 4.7522 | 2.6438 |
| `1M tree NG` (`20,413,034,799`) | 4.7775 | 5.3988 | 7.7086 | **4.2962** |
| `1M tree NN` (`10,204,255,261`) | 1.8876 | 2.0832 | 3.3749 | **1.7033** |
| `4M tree GG` (`163,268,303,751`) | 14.3778 | 13.8504 | 22.2435 | **12.3610** |
| `4M tree NG` (`326,563,519,532`) | 25.8955 | 25.2203 | 36.4366 | **20.2627** |
| `4M tree NN` (`163,268,303,751`) | 11.2186 | 11.6152 | 15.3927 | **7.9915** |

#### 3-Point `LogRUV` / `LogSAS` Triangle & `LogMultipole`

| Benchmark (`ntri`) | Native `22t` | `fcorr` CPU `22t` | `fcorr` GPU `fp64` | `fcorr` GPU `fp32` |
|---|---:|---:|---:|---:|
| `logsas_nnn_3d_euc` (`119,837,655`) | **1.4031** | 2.0141 | 3.2755 | 1.8009 |
| `logsas_ggg_flat_euc` (`498,075,496`) | **3.3798** | 3.8662 | 11.8967 | 4.0634 |
| `logsas_ggg_sph_arc` (`68,834,419`) | **1.2316** | 1.8026 | 3.1612 | 1.4670 |
| `logruv_ggg_flat_euc` (`134,564,286`) | 1.5420 | 1.5066 | 6.0652 | **1.3154** |
| `logruv_kgg_cross_flat_euc` (`110,391,709`) | **1.4670** | 1.6776 | 8.1361 | 2.6957 |
| `logruv_nnn_sph_arc` (`18,455,605`) | **0.5911** | 0.8535 | 1.1099 | 0.7083 |
| `logmp_nnn_5k_n10` (`32,609,946,602`) | 0.0171 | **0.0161** | 0.2051 | 0.1996 |
| `logmp_ggg_5k_n10` (`32,609,946,602`) | **0.0307** | 0.0345 | 0.3077 | 0.2838 |
| `logmp_ggg_5k_n100` (`32,585,714,726`) | 6.3102 | 6.3427 | 3.4792 | **2.9036** |
| `logmp_ggg_20k_n100` (`2,025,313,009,850`) | 26.0947 | 24.9743 | 27.9123 | **20.4212** |

The `ntri` column above is the **true triangle count** `np.sum(ntri[:, :, max_n])` (TreeCorr's `LogMultipole` broadcasts `ntri[:, :, max_n]` across all `2 * max_n + 1` multipole slots; the per-slot sum is preserved as `ntri_slot_sum` in [p12_gpu_bench.json](bench/p12_gpu_bench.json)). `fcorr` CPU `22t` tracks native closely on 2-pt spherical (`0.95–1.28x`) and `LogMultipole` (`0.94–1.12x`), while on `LogRUV`/`LogSAS` it runs at `0.98–1.46x` of native `22t` (slower in `5/6` rows).

</details>

<details>
<summary>Full L1 / L2 / L3 Verification Ledger & Raw Artifact Links</summary>

All verification gates passed against unmodified upstream TreeCorr 5.1.4; full methodology and detailed ledgers are recorded in [EQUIVALENCE.md](docs/EQUIVALENCE.md) and `reports/`:

- **2-pt L1 Matrix (181 cases):** `181/181 PASS` (`worst = 3.739e-13` GPU vs TreeCorr, `<= 4.28e-13` CPU vs TreeCorr, `<= 4.93e-14` GPU vs CPU, `0` boundary ties, `max_slice = 61.87 ms`, `peak_vram = 177.652 MiB`, [p12r_l1_2pt_gpu.json](reports/p12r_l1_2pt_gpu.json)).
- **3-pt L1 Matrix (121 cases):** `121/121 PASS` (`worst = 1.775e-14` GPU vs TreeCorr, `<= 1.86e-14` CPU vs TreeCorr, `<= 5.90e-15` GPU vs CPU, `0` boundary ties, `0` `ntri` mismatch bins, [p12r_l1_3pt_gpu.json](reports/p12r_l1_3pt_gpu.json)).
- **Fortran core & Python unit tests:** Fortran core `6/6 PASS` (`0` errors); `tests/unit/` **`52/52 PASS`** (`0` failed, `0` skipped).
- **L2 TreeCorr Python Suite, 2-pt GPU (27 non-MPI files = `221` tests + 2-rank MPI+GPU):**
  - `FCORR_GPU_DETERMINISTIC=1` ([p12r_treecorr_2pt_gpu_det.xml](reports/p12r_treecorr_2pt_gpu_det.xml)): **`215/221 PASS`**, `6` allowlisted offline-network (`offline_wiki_403`) failures (`test_catalog.py::test_hdf5`, `test_catalog.py::test_parquet`, `test_kmeans.py::test_dessv`, `test_reader.py::test_hdf_reader`, `test_reader.py::test_parquet_reader`, `test_rperp.py::test_rperp_minmax`), **`0` unallowlisted**; all `18` `==` repeatability tests pass, plus `test_gpu_mpi_patches.py` 2-rank MPI+GPU **PASS**.
  - Default `FCORR_GPU_DETERMINISTIC=0` (`atomicAdd`, [p12r_treecorr_2pt_gpu_default.xml](reports/p12r_treecorr_2pt_gpu_default.xml)): **`197/221 PASS`**, `24` allowlisted failures (`6` `offline_wiki_403` + `18` `gpu_atomic_nondeterminism_eq`), `0` unallowlisted.
- **L2 TreeCorr Python Suite, 3-pt GPU (10 non-MPI files = `130` tests + `5` mixed tests + 2-rank MPI+GPU):**
  - `FCORR_GPU_DETERMINISTIC=1` ([p12r_treecorr_3pt_gpu_det.xml](reports/p12r_treecorr_3pt_gpu_det.xml)): **`128/130 PASS`**, `0` unallowlisted against `tests/l2_treecorr/allowlist_3pt_gpu.json` (only the 2 upstream baseline failures `test_ggg.py::test_map3_logmultipole` [`offline_wiki_403`] and `test_kgg.py::test_kgg_logsas_jk` [`upstream_stochastic_seed`]), plus `5/5` mixed 3-pt tests and `test_gpu_mpi_patches_3pt.py` 2-rank MPI+GPU **PASS**.
  - Default `FCORR_GPU_DETERMINISTIC=0` (`atomicAdd`, [p12r_treecorr_3pt_gpu_default.xml](reports/p12r_treecorr_3pt_gpu_default.xml)): **`125/130 PASS`**, `5` failures — the `2` upstream baseline failures above plus `3` `c1 == c2` repeatability assertions (`test_nnn.py::test_nnn_logruv`, `test_kkk.py::test_kkk_logruv`, `test_ggg.py::test_ggg_logruv`) that all pass under `FCORR_GPU_DETERMINISTIC=1`.
- **L3 Standalone CLIs:** `fcorr2` `96/96` configs (`98` outputs, `worst <= 4.374e-13`, [p12r_l3_2pt_summary.json](reports/p12r_l3_2pt_summary.json)) and `fcorr3` `50/50` configs (`52` outputs, `worst <= 4.811e-12`, [p12r_l3_3pt_summary.json](reports/p12r_l3_3pt_summary.json)) PASS vs `corr2`/`corr3`.
- **Real-Data KiDS-DR5 Shear Acceptance (`Bin6_Bin6`):** `c00_00` (`85.86B` ordered pairs, `<= 1.008e-13`) and `c00_01` (`15.04B`, `<= 1.050e-13`, `0` boundary ties across 1000 bins).
- **Opt-In GPU `fp32` (`precision="fp32"`):** `23/23` workloads PASS within `rtol <= 1e-5` (worst `4.629e-7`, `max_slice = 69.96 ms`, `fp64` restore `1.092e-14` 2-pt / `3.417e-15` 3-pt, [p12r_fp32_gate.json](reports/p12r_fp32_gate.json)).
- **`stdpar` exact engine:** `33/33` exact-mode cases `<= 3.718e-13` vs TreeCorr.

</details>

---

## Documentation & Repository Map

- [docs/USAGE.md](docs/USAGE.md) — full build options, Python & CLI usage, MPI + GPU setup, and telemetry APIs
- [docs/EQUIVALENCE.md](docs/EQUIVALENCE.md) — verification methodology and numerical parity ledgers
- [docs/UPSTREAM_QUIRKS.md](docs/UPSTREAM_QUIRKS.md) — documented TreeCorr 5.1.4 quirks and edge cases
- [reports/REPORT_P13_kids_dr5_science.md](reports/REPORT_P13_kids_dr5_science.md) — full KiDS-Legacy (DR5) 2-pt & 3-pt cosmic shear science report
- [LICENSE](LICENSE) — 2-Clause BSD licence + verbatim TreeCorr 2-Clause BSD notice

<details>
<summary>Repository directory layout</summary>

| Directory / File | Contents |
|---|---|
| `src/core/` | Fortran 2018 CPU reference core & shared dual CPU/GPU (`FC_PURE_HD`) math/metric/binning/projection modules |
| `src/cuda/` | CUDA Fortran GPU memory/slice manager (`fcd_device.cuf`), exact/frontier 2-pt kernels (`fcd_exact2.cuf`, `fcd_frontier2.cuf`), 3-pt triangle/DFS and `LogMultipole` kernels (`fcd_corr3_tri.cuf`, `fcd_corr3_mp.cuf`, shared `fcd_corr3.cuf`), and opt-in mixed-precision engine (`fcd_fast_fp32.cuf`) |
| `src/stdpar/` | Pure ISO Fortran 2018 `do concurrent` (`stdpar`) GPU exact engine (`fc_stdpar_exact2.f90`, `make stdpar` -> `build/libfcorr_stdpar.so`) |
| `src/capi/`, `include/fcorr.h` | C ABI shared library interface (`fc_*`) and GPU telemetry symbols |
| `src/cli/` | Standalone pure-Fortran config parser, ASCII/FITS reader/writer, `fcorr2` and `fcorr3` mains |
| `python/fcorr/` | Drop-in `treecorr._treecorr` adapter (`_treecorr.py`, `backend.py`, `__init__.py`) and `fcorr-info` CLI |
| `python/sitecustomize.py` | Zero-code auto-activation hook (installs `fcorr` when `FCORR_BACKEND` is set) |
| `tests/`, `oracle/` | Fortran core tests (`tests/fortran/`), Python unit tests (`tests/unit/`), L1 181-case 2-pt & 121-case 3-pt matrices, L2 TreeCorr suites + MPI+GPU patch tests, L3 96 `corr2` + 50 `corr3` CLI suites |
| `bench/` | Interleaved benchmark harnesses and recorded machine-readable results (`bench_p12_gpu.py`, `p12_gpu_bench.json`, `bench_p11.py`, `bench_p8_kidspipe.py`) |
| `reports/` | Full verification reports, development history, and raw JSON/XML test artifacts |
| `docs/` | [USAGE.md](docs/USAGE.md), [EQUIVALENCE.md](docs/EQUIVALENCE.md), [UPSTREAM_QUIRKS.md](docs/UPSTREAM_QUIRKS.md), and validation figures (`docs/figures/`) |
| `reference/TreeCorr-5.1.4/` | Read-only upstream TreeCorr 5.1.4 source of truth (unmodified) |
| `LICENSE` | `fcorr` 2-Clause BSD licence, with the TreeCorr 2-Clause BSD notice reproduced verbatim |

</details>

---

## Contributors

- **SangkaAnut** — project author, project manager & maintainer
- **Google Antigravity (Gemini)** — AI engineering contributor (Fortran 2018 / CUDA Fortran implementation, verification suites, benchmarking, and documentation)

## Acknowledgements & Licence Notice

`fcorr` is an independent Fortran / CUDA Fortran reimplementation of the algorithms, data structures, binning rules, metrics, projections, and CLI conventions of **TreeCorr 5.1.4** (`reference/TreeCorr-5.1.4/`).

`fcorr` itself is distributed under the 2-Clause BSD licence (see [LICENSE](LICENSE), Copyright (c) 2026, fcorr contributors).

TreeCorr is Copyright (c) 2003–2024 by Mike Jarvis and contributors and is licensed under the 2-Clause BSD licence. The full TreeCorr 5.1.4 licence text is distributed with the upstream reference clone (`reference/TreeCorr-5.1.4/TreeCorr_LICENSE`, not part of this repository) and is reproduced verbatim in the third-party notice section of [LICENSE](LICENSE), which is the canonical copy carried in this repository. Redistributions of source code must retain the TreeCorr copyright notice, the list of conditions and the disclaimer; redistributions in binary form must reproduce them in the documentation and/or other materials provided with the distribution.
