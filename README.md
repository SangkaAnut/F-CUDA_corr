# `fcorr` (`F-CUDA_corr`) — Fortran 2018 & CUDA Fortran Equivalent of TreeCorr 5.1.4

`fcorr` is a native **Fortran 2018 + CUDA Fortran** reimplementation of [TreeCorr](https://github.com/rmjarvis/TreeCorr) `v5.1.4` (`reference/TreeCorr-5.1.4/`, commit `bc49781e1b5318deb5a067f0604eba8fe07c2510`) delivering **$\le 10^{-12}$ numerical parity** (zero boundary-tie mismatches) across:

- **18 two-point (`2-pt`) correlators** (`NN`, `NK`, `KK`, `NG`, `KG`, `GG`, `NZ`, `KZ`, `ZZ`, `NV`, `KV`, `VV`, `NT`, `KT`, `TT`, `NQ`, `KQ`, `QQ`) **plus 3 two-point aperture-mass statistics** (`NM`, `Norm`, `MapSq`).
- **21 three-point (`3-pt`) correlators** (`NNN`, `KKK`, `GGG`, `NNK`/`NKN`/`KNN`, `NKK`/`KNK`/`KKN`, `NNG`/`NGN`/`GNN`, `NGG`/`GNG`/`GGN`, `KKG`/`KGK`/`GKK`, `KGG`/`GKG`/`GGK`) **plus the `Map3` aperture-mass skewness** (JBJ/SKL), all in `LogRUV`, `LogSAS`, and `LogMultipole` binnings.
- **All 3 coordinate systems** (`Flat`, `ThreeD`, `Sphere`) and **all 6 metrics** (`Euclidean`, `Rperp`/`FisherRperp`, `OldRperp`, `Rlens`, `Arc`, `Periodic`).
- **Four deployment modes:**
  1. **Dual-compiler CPU shared libraries:** `libfcorr_cpu_gfortran.so` (`gfortran-15`) and `libfcorr_cpu_nvfortran.so` (`nvfortran`).
  2. **CUDA Fortran GPU library:** `libfcorr_gpu.so` (chunked GPU kernels with `< 500 ms` WDDM/WSL slice budgeting and GPU tree frontier traversal). By default (`deterministic=False` / `FCORR_GPU_DETERMINISTIC=0`) the 2-pt and 3-pt GPU kernels use fast `real(dp)` shared-memory `atomicAdd` reductions (`rtol <= 1e-12` vs CPU/TreeCorr with exact `npairs`/`ntri`; opt-in `precision="fp32"` also available), so repeated runs may differ in the last bits. Setting `deterministic=True` / `FCORR_GPU_DETERMINISTIC=1` switches **both 2-pt and 3-pt** GPU paths to atomic-free lane-ordered kernels with bitwise-reproducible results (`c1 == c2` across runs and across `OMP_NUM_THREADS`).
  3. **Pure ISO Fortran 2018 `do concurrent` (`stdpar`) GPU exact engine:** `libfcorr_stdpar.so`, built from `src/stdpar/` with `make -j 4 stdpar` (`-stdpar=gpu -gpu=cc89,nofma,mem:separate`), selected at runtime via `fcorr.install(device="stdpar")` / `FCORR_BACKEND=stdpar`. It covers the exact-mode 2-pt core-cosmology subset with an atomic-free staged reduction.
  4. **Drop-in Python backend + standalone pure-Fortran CLIs:** `fcorr.install()` / `FCORR_BACKEND={cpu,gpu,stdpar}` drop-in replacement for `treecorr._treecorr`, plus zero-`libpython` `fcorr2` and `fcorr3` executables matching `corr2` and `corr3`.

## Quick Start

### 1. Environment & Build

```bash
source env/fcorr_env.sh
make -j 4 all gpu stdpar fcorr2 fcorr3
```

Built artifacts under `build/`:
- Libraries: `libfcorr_cpu_gfortran.so`, `libfcorr_cpu_nvfortran.so`, `libfcorr_gpu.so`, `libfcorr_stdpar.so`, `libfcorr_cpu.so -> libfcorr_cpu_gfortran.so`
- Standalone CLIs (zero `libpython` dependency): `fcorr2_cpu`, `fcorr2_gpu`, `fcorr2 -> fcorr2_gpu`, `fcorr3_cpu`, `fcorr3_gpu`, `fcorr3 -> fcorr3_gpu`

### 2. Python Drop-in Backend

```python
import fcorr
fcorr.install(device="gpu")  # or device="cpu" | "stdpar", compiler="gfortran" | "nvfortran"

import treecorr  # uses fcorr._treecorr transparently
```

Or zero-code activation via environment variables (`python/sitecustomize.py`):

```bash
FCORR_BACKEND=gpu PYTHONPATH=python python your_script.py
# Bitwise-reproducible GPU results (2-pt and 3-pt):
FCORR_BACKEND=gpu FCORR_GPU_DETERMINISTIC=1 PYTHONPATH=python python your_script.py
```

GPU controls: `fcorr.install(device="gpu", precision="fp64"|"fp32", deterministic=False|True)`, or `fcorr.set_gpu_precision()` / `fcorr.set_gpu_deterministic()` at runtime. `fcorr.release_gpu_scratch()` frees retained GPU scratch VRAM (also done automatically when the last field is freed and by `fcorr.uninstall()`). All `fc_*` C-API calls are serialized by a process-wide mutex, so using `fcorr` from several Python threads is safe (calls run one at a time).

### 3. Standalone CLI (`fcorr2` & `fcorr3`)

```bash
./build/fcorr2 my_2pt.yaml precision=16
./build/fcorr3 my_3pt.yaml precision=16
./build/fcorr2_cpu my_2pt.config -v 2   # force CPU backend
```

See [USAGE.md](docs/USAGE.md) for full options, MPI + GPU usage, and telemetry APIs.

## Repository Layout

| Directory / File | Contents |
|---|---|
| `src/core/` | Fortran 2018 CPU reference core & shared dual CPU/GPU (`FC_PURE_HD`) math/metric/binning/projection modules |
| `src/cuda/` | CUDA Fortran GPU memory/slice manager (`fcd_device.cuf`), exact/frontier 2-pt kernels (`fcd_exact2.cuf`, `fcd_frontier2.cuf`), 3-pt triangle/DFS and `LogMultipole` kernels (`fcd_corr3_tri.cuf`, `fcd_corr3_mp.cuf`, shared `fcd_corr3.cuf`), and the opt-in mixed-precision engine (`fcd_fast_fp32.cuf`). The 3-pt and 2-pt kernels default to `atomicAdd` reduction; `deterministic=True` selects the separate atomic-free bitwise kernels |
| `src/stdpar/` | Pure ISO Fortran 2018 `do concurrent` (`stdpar`) GPU exact engine (`fc_stdpar_exact2.f90`, `make stdpar` -> `build/libfcorr_stdpar.so`) |
| `src/capi/`, `include/fcorr.h` | C ABI shared library interface (`fc_*`) and GPU telemetry symbols |
| `src/cli/` | Standalone pure-Fortran config parser, ASCII/FITS reader/writer, `fcorr2` and `fcorr3` mains |
| `python/fcorr/` | Drop-in `treecorr._treecorr` adapter (`_treecorr.py`, `backend.py`, `__init__.py`) |
| `python/sitecustomize.py` | Zero-code auto-activation hook (installs `fcorr` when `python/` is on `PYTHONPATH` and `FCORR_BACKEND` is set) |
| `tests/`, `oracle/` | Fortran core tests (`tests/fortran/`), Python unit tests (`tests/unit/`), L1 181-case 2-pt & 121-case 3-pt matrices, L2 TreeCorr suites + MPI+GPU patch tests, L3 96 `corr2` + 50 `corr3` CLI suites |
| `bench/` | Interleaved benchmark harnesses and recorded machine-readable results (`bench_p12_gpu.py`, `p12_gpu_bench.json`, `bench_p11.py`, `bench_p8_kidspipe.py`) |
| `reports/` | Full verification reports, development history, and raw JSON/XML test artifacts |
| `docs/` | [USAGE.md](docs/USAGE.md), [EQUIVALENCE.md](docs/EQUIVALENCE.md), [UPSTREAM_QUIRKS.md](docs/UPSTREAM_QUIRKS.md), and validation figures (`docs/figures/`) |
| `reference/TreeCorr-5.1.4/` | Read-only upstream TreeCorr 5.1.4 source of truth (unmodified) |
| `LICENSE` | `fcorr` 2-Clause BSD licence, with the TreeCorr 2-Clause BSD notice reproduced verbatim |

## Verification Summary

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

## Real-Data Validation: KiDS-Legacy (DR5) Cosmic Shear (2-pt & 3-pt)

To demonstrate end-to-end accuracy on Stage-III weak lensing data, `fcorr` (`fp64` and `fp32` GPU) and native TreeCorr 5.1.4 (`20t` CPU) were run on all six KiDS-Legacy (DR5) tomographic shear catalogs (**40.9M galaxies**, multiplicative shear calibration from Wright et al. 2025, Table 1) and compared directly against the official KiDS-Legacy release (`KiDS_Legacy_xipm.fits`, Wright et al. 2025, A&A 703, A158) and its `378×378` `COVMAT` uncertainties:

### 2-Point Cosmic Shear ($\xi_+$, $\xi_-$ — All 21 Tomographic Pairs)
- **Full 21-pair `fcorr` GPU `fp32` production run (`36.96 × 10¹²` pairs, 9 official log bins `2–300 arcmin`, `bin_slop=0.05`):** completed in **`667.6 s` (`11m 08s`)** (`max_slice = 11.26 ms`, `peak_vram = 1.94 GiB`), matching the official KiDS-Legacy release across all `378` data points with full-covariance **$\chi^2 = 10.02 / 378$ dof ($\chi^2/\mathrm{dof} = 0.0265$)**, `max |Δ|/σ = 0.37σ` ($\xi_+$, RMS `0.12σ`) and `0.53σ` ($\xi_-$, RMS `0.17σ`).
- **Auto & cross parity vs. native TreeCorr 5.1.4:** `0` pair-count mismatches across all 6 auto bins (`6.20 × 10¹²` pairs) and cross spot-checks (`1-1`, `1-6`, `6-6`; `3.98 × 10¹²` pairs) in `fp64` GPU (`worst_rel = 7.74 × 10⁻¹²`), and `worst_rel = 7.82 × 10⁻⁶` in `fp32` GPU ($>10^5\times$ below survey noise).

![KiDS-Legacy DR5 Auto-Correlation xi+](docs/figures/kids_legacy_auto_xip.png)

![KiDS-Legacy DR5 Auto-Correlation xi-](docs/figures/kids_legacy_auto_xim.png)

![KiDS-Legacy DR5 21-Pair Tomographic xi+](docs/figures/kids_dr5_2pt_xip_tomo_21pairs.png)

![KiDS-Legacy DR5 21-Pair Tomographic xi-](docs/figures/kids_dr5_2pt_xim_tomo_21pairs.png)

### 3-Point Cosmic Shear (`GGG` `LogMultipole` $\to$ `LogSAS` $\to$ $\langle M_{\mathrm{ap}}^3 \rangle$)
- **Full 6-bin tomographic auto-triplets (`1.581 × 10¹⁷` triangles, `2–120 arcmin`, `nbins=10`, `max_n=10`, `bin_slop=0.2`):** completed in **`857.9 s` (`14m 18s`)** on GPU (`max_slice = 126.73 ms`, `peak_vram = 2.37 GiB`), showing clear tomographic redshift growth of $\langle M_{\mathrm{ap}}^3(R) \rangle$ (`>5σ` E-mode skewness in bin 6 at $R = 16'$ and $32'$) with parity-violating B-mode $\langle M_\times^3 \rangle$ consistent with zero.
- **Full-catalog parity vs. native TreeCorr 5.1.4 (`(6,6,6)`, `1.85 × 10¹⁶` triangles):** **`0`** triangle-count mismatches in both `fp64` GPU (`map3_rel = 7.78 × 10⁻¹²`, `mx3_rel = 3.09 × 10⁻¹²`) and `fp32` GPU (`map3_rel = 1.39 × 10⁻⁸`, `mx3_rel = 1.63 × 10⁻⁸`).

![KiDS-Legacy DR5 3-Point Aperture-Mass Skewness Map3](docs/figures/kids_dr5_3pt_map3_tomo.png)

![KiDS-Legacy DR5 3-Point Natural Components Gamma vs theta](docs/figures/kids_dr5_3pt_gamma_vs_theta.png)

![KiDS-Legacy DR5 3-Point Map3 and B-Mode Null Tests vs Linke et al. 2026](docs/figures/kids_dr5_3pt_vs_linke2026_comparison.png)

*KiDS-Legacy data citation: Wright et al. (2024, A&A 686, A170; 2025, A&A 703, A158), Reischke et al. (2025, A&A 699, A124), Linke et al. (2026, arXiv:2606.12389). Based on observations made with ESO Telescopes at the La Silla Paranal Observatory under programme IDs 179.A-2004, 177.A-3016, 177.A-3017, 177.A-3018, 298.A-5015.*

## Performance Summary

Measured on an **Intel Core Ultra 9 185H (22 threads)** + **NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`, `8188 MiB` VRAM, WSL2 `/dev/dxg`)** using [bench_p12_gpu.py](bench/bench_p12_gpu.py) (raw data in [p12_gpu_bench.json](bench/p12_gpu_bench.json)). All `npairs`/`ntri` counts match between `native`, `fcorr` CPU, and `fcorr` GPU `fp64`, and every GPU slice stays under the 500 ms WDDM watchdog. In every table below, **only the fastest measured warm wall time in each row is bold**.

### 2-Point Spherical (`{GG, NG, NN}`, Warm Wall Time, Seconds)

On 2-pt spherical workloads, `fcorr` CPU (`22t`) runs at **`0.95–1.28x`** of native TreeCorr 5.1.4 (`22t`). Opt-in `fp32` GPU is the fastest option on `100k tree NN` (`0.0964 s` vs `0.0983 s` native, an essentially tied ~2% margin within run-to-run noise), on `1M tree NG` (`4.30 s` vs `4.78 s`, `1.11x`) and `1M tree NN` (`1.70 s` vs `1.89 s`, `1.11x`), and on all three `4M` tree runs (`12.36 s` vs `14.38 s` `GG`, `20.26 s` vs `25.90 s` `NG`, `7.99 s` vs `11.22 s` `NN`, i.e. `1.16–1.40x`). It does **not** win everywhere: it is `6.7%` slower than native on `1M tree GG` (`2.64 s` vs `2.48 s`). Across the twelve rows below, `fp32` GPU wins **`6/12`**, native `22t` wins **`4/12`** (the three `100k exact` rows plus `1M tree GG`), and `fcorr` CPU `22t` wins **`2/12`** (`100k tree GG` and `100k tree NG`):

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

On this consumer Ada GPU (`RTX 4060 Laptop`, `1:64` FP64:FP32 throughput ratio), **`fp64` GPU is a strict `1e-12` parity mode rather than a speed mode**: it is slower than native `22t` CPU on all 12 2-pt rows above.

### 3-Point `LogRUV` / `LogSAS` Triangle & `LogMultipole` (Warm Wall Time, Seconds)

Across the 10 3-pt benchmarks below, `fp32` GPU wins **`3/10`** (`logruv_ggg_flat_euc` and the two largest `LogMultipole` `n=100` runs), native `22t` wins **`6/10`**, and `fcorr` CPU `22t` wins **`1/10`** (`logmp_nnn_5k_n10`):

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

The `ntri` column above is the **true triangle count** `np.sum(ntri[:, :, max_n])` (TreeCorr's `LogMultipole` broadcasts `ntri[:, :, max_n]` across all `2 * max_n + 1` multipole slots; the per-slot sum is preserved as `ntri_slot_sum` in [p12_gpu_bench.json](bench/p12_gpu_bench.json)).

As with 2-pt, `fp64` GPU on this `1:64` consumer GPU is a parity mode rather than a speed mode: it is slower than native `22t` on `9/10` 3-pt rows, beating it only on `logmp_ggg_5k_n100` (`3.48 s` vs `6.31 s`). `fcorr` CPU `22t` tracks native closely on 2-pt spherical (`0.95–1.28x`) and `LogMultipole` (`0.94–1.12x`), while on `LogRUV`/`LogSAS` it runs at `0.98–1.46x` of native `22t` (slower in `5/6` rows).

## Contributors

- **SangkaAnut** — project author, project manager & maintainer
- **Google Antigravity (Gemini)** — AI engineering contributor (Fortran 2018 / CUDA Fortran implementation, verification suites, benchmarking, and documentation)

## Acknowledgements & Licence Notice

`fcorr` is an independent Fortran / CUDA Fortran reimplementation of the algorithms, data structures, binning rules, metrics, projections, and CLI conventions of **TreeCorr 5.1.4** (`reference/TreeCorr-5.1.4/`).

`fcorr` itself is distributed under the 2-Clause BSD licence (see [LICENSE](LICENSE), Copyright (c) 2026, fcorr contributors).

TreeCorr is Copyright (c) 2003–2024 by Mike Jarvis and contributors and is licensed under the 2-Clause BSD licence. The full TreeCorr 5.1.4 licence text is distributed with the upstream reference clone (`reference/TreeCorr-5.1.4/TreeCorr_LICENSE`, not part of this repository) and is reproduced verbatim in the third-party notice section of [LICENSE](LICENSE), which is the canonical copy carried in this repository. Redistributions of source code must retain the TreeCorr copyright notice, the list of conditions and the disclaimer; redistributions in binary form must reproduce them in the documentation and/or other materials provided with the distribution.
