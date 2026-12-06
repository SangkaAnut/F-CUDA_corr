# Numerical Equivalence & Gate Summary (`fcorr` vs TreeCorr 5.1.4)

This document records the quantitative equivalence gates achieved across Phases P0–P12, the verified hardware/toolchain environment, upstream TreeCorr 5.1.4 quirks reproduced under default parity mode (`fc_fix_upstream_quirks = .false.`), and documented tolerance policies.

## 1. Hardware & Toolchain Environment

- **Host OS:** Ubuntu 26.04 under WSL2 (`glibc 2.43`, `15 GiB` RAM + `4.0 GiB` swap)
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`, `8188 MiB` VRAM, driver KMD `610.91`, CUDA UMD `13.3`)
- **Fortran Compilers & Parity Flags:**
  - `gfortran-15` (`GNU Fortran 15.2.0`): `-O2 -ffp-contract=off -fopenmp -fPIC -cpp`
  - `nvfortran` (`NVIDIA HPC SDK 26.9-0`): `-O2 -Kieee -Mnofma -mp -fPIC -Mpreprocess` (CPU) and `-O2 -Kieee -Mnofma -mp -cuda -gpu=cc89,nofma,rdc -fPIC -Mpreprocess -D_CUDA` (GPU)
- **Python Reference Environment (`.venv`):** Python `3.12.16`, `TreeCorr 5.1.4` (reference commit `bc49781e1b5318deb5a067f0604eba8fe07c2510`, compiled natively with `-O3 -ffast-math`), `NumPy 2.5.5`, `SciPy`, `fitsio`, `mpi4py`

## 2. Phase Gate Ledger (P0–P12)

| Phase | Gate Scope | Exact Result | Worst Relative Residual | Boundary Ties | Report |
|---|---|---|---|---|---|
| **P0** | Toolchain, NVHPC CUDA Fortran smokes, offline TreeCorr baseline | `5/5` smokes PASS; baseline XML recorded | — | — | [REPORT_P0](../reports/REPORT_P0_toolchain_and_env.md) |
| **P1** | 2-pt oracle harness & 181-case L1 matrix (all 806 `(corr, coord, metric, bin)` pairs) | `181/181` TreeCorr 1t vs 8t self-parity (`rtol=5e-13`, User Gate P1 Option 1) | `<= 5e-13` | `0` | [REPORT_P1](../reports/REPORT_P1_oracle_harness.md) |
| **P2** | 2-pt Fortran CPU core (`gfortran-15` 1t/8t, `nvfortran` 8t), `test_fortran` | `181/181` PASS (`rtol=1e-12`, User Gate P2 Option 2); `4/4` Fortran suites | `4.28e-13` | `0` | [REPORT_P2](../reports/REPORT_P2_cpu_core.md) |
| **P3** | Drop-in Python `_treecorr` 2-pt backend on CPU (User Gate U1 approved) | `206/221` PASS across 27 L2 files (`15` allowlisted); `12/12` unit; `31/31` spot-checks | — | — | [REPORT_P3](../reports/REPORT_P3_python_backend.md) |
| **P4** | 2-pt GPU exact mode (`33` core-cosmology cases, `fcd_exact2.cuf`) | `33/33` PASS vs TreeCorr (`1e-12`) & CPU (`1e-13`); max slice `48.17 ms` (`12.29 MiB` VRAM) | `3.747e-13` (vs TC), `4.599e-14` (vs CPU) | `0` | [REPORT_P4](../reports/REPORT_P4_gpu_exact.md) |
| **P5** | 2-pt GPU tree frontier (`57` cases, `fcd_frontier2.cuf`) + U2 perf review | `57/57` PASS (`0` ties); `33/33` exact regression; `1.66–2.16x` vs 22t `fcorr` CPU (`1M–4M` tree); `13.23 ms` max slice | `2.710e-13` (vs TC), `9.733e-14` (vs CPU) | `0` | [REPORT_P5](../reports/REPORT_P5_gpu_tree_and_perf.md) |
| **P6** | Full 2-pt GPU coverage (`181/181` L1, 27-file L2 GPU, 2-rank MPI+GPU) | `181/181` L1 PASS (`11.24 ms` max slice); `188/221` GPU L2 (`15` U1 + `18` `atomicAdd ==` repeatability `<= 8.578e-14`, `0` unallowlisted); MPI+GPU PASS | `3.757e-13` (vs TC), `4.928e-14` (vs CPU) | `0` | [REPORT_P6](../reports/REPORT_P6_gpu_full_2pt.md) |
| **P7** | Standalone `fcorr2` CLI (`96` configs / `98` outputs, zero `libpython`) | `96/96` PASS (`0` `npairs` diffs; `6` `ThreeD` `Cell.cpp:297` spin quirk configs verified `<= 6.43e-15` under `brute=true`) | `4.374e-13` (vs `corr2`), `1.299e-13` (GPU vs CPU) | `0` | [REPORT_P7](../reports/REPORT_P7_fcorr2.md) |
| **P8** | Real-data KiDS-DR5 `Bin6_Bin6` (`5.96M` galaxies, `nbins=1000`, `bin_slop=0`) | `c00_00` (`85.86B` ordered pairs) PASS; `c00_01` (`15.04B`) GPU `2.26x` vs 22t `fcorr` CPU | `1.008e-13` (`c00_00`), `1.050e-13` (`c00_01`) | `0` (`0/1000` bins) | [REPORT_P8](../reports/REPORT_P8_kidspipe.md) |
| **P9** | 3-pt CPU/GPU/Python/`fcorr3` (121 L1, 130+5 L2, MPI+GPU, 50 L3 configs) | `121/121` L1; `128/130` CPU & GPU L2 (`0` GPU non-determinism, atomic-free P9 kernels) + `5/5` mixed + MPI+GPU PASS; `50/50` `fcorr3` (`96/96` `fcorr2` regression); `16/16` unit | `1.860e-14` CPU L1, `1.826e-14` GPU L1, `5.901e-15` GPU/CPU | `0` | [REPORT_P9](../reports/REPORT_P9_three_point.md) |
| **P10** | Documentation, equivalence ledger, and final release checks | `make all gpu fcorr2 fcorr3 test_fortran` + `16/16` unit PASS; Reviewer PASS | — | — | [REPORT_P10](../reports/REPORT_P10_docs_and_release.md) |
| **P11** | Strict F2018, CPU Phase-2 AoS+stack speedup, and `do concurrent` (`stdpar`) GPU exact engine | `181/181` CPU L1 (`NATIVE=0/1`); `33/33` `stdpar` exact; `2.8–4.2x` CPU speedup vs P5; `17/17` unit | `4.404e-13` CPU L1, `3.718e-13` `stdpar` vs TC | `0` | [REPORT_P11](../reports/REPORT_P11_f2018_cpu_stdpar.md) |
| **P12** | GPU perf overhaul (64B AoS, on-device 3-pt DFS, arena `LogMultipole`, opt-in `fp32`, P12.5 hardening) | `6/6` Fortran core; `52/52` unit; `181/181` 2-pt L1 (`61.87 ms` max slice); `121/121` 3-pt L1; `23/23` `fp32` (`<= 4.629e-7`); L2 GPU 2-pt `215/221` det / `197/221` default, 3-pt `128/130` det / `125/130` default; `96/96` `fcorr2` & `50/50` `fcorr3` L3 | `3.739e-13` 2-pt GPU L1, `1.775e-14` 3-pt GPU L1 | `0` | [REPORT_P12](../reports/REPORT_P12_gpu_optimization.md) |

## 3. Upstream TreeCorr 5.1.4 Quirks (#1–#8)

With `fc_fix_upstream_quirks = .false.` (default), `fcorr` matches upstream TreeCorr 5.1.4 including all 8 quirks catalogued in [UPSTREAM_QUIRKS.md](UPSTREAM_QUIRKS.md):

1. `TwoD::singleBin` omits assigning `r = sqrt(rsq)` on `s1ps2 > b` cells (`include/BinType.h:370-373`).
2. `ParallelTransportSum` uses unnormalized `center.getZ()` in `ThreeD` cell averages (`src/Cell.cpp:297`), causing `~1e-9`–`1.8e-8` cancellation in `bin_slop > 0` `ThreeD` `Rperp`/`Rlens`/`OldRperp` spin columns (`gg_{rperp,rlens,oldrperp,oldrperp_local}`, `ng_rlens*`, `ngg_rlens*`); `brute=true` bypasses this cleanly (`<= 6.43e-15`).
3. `Rlens::TripleDistSq` scales `d1sq` by `p1.normSq() / p2.normSq()` (`include/Metric.h:650-665`).
4. Dual-`mp` `calculateZeta` `ordered=1` `meanlogd3` typo (`src/Corr3.cpp:2036-2037`).
5. `LogSAS::stop111` signed-square `maxcosphisq` check (`include/BinType.h:1091`).
6. Unclamped `k == nbins` multipole index (`src/Corr3.cpp:1519-1525`); `fcorr` clamps `k` into `[0, nbins-1]` and increments `fc_mp_k_clamp_count` to preserve memory safety without altering valid indices.
7. `-O3 -ffast-math` `sizesq == 0.0` rounding discontinuity on exact spherical duplicates (`edge_duplicates_sph_gg` standardized under P2 Option 2 to `mode: tree_0.1_0.1`, `split_method: middle` avoiding `std::nth_element` duplicate tie-breaking).
8. `splitC2Cells` / `splitC2CellsOrCalculateGn` hoists `double s1 = c1.getSize()` outside the `c2` loop (`src/Corr3.cpp:1335, 1466`) where metric distance updates mutate `s1`.

## 4. Documented L2 & L3 Exceptions / Tolerances

- **2-pt L2 Allowlists:**
  - CPU ([allowlist_2pt.json](../tests/l2_treecorr/allowlist_2pt.json)): `15` failures (`10` offline wiki HTTP 403 + `5` mixed 3-pt tests which now **pass `5/5`** after Phase 9) + `test_mpi.py` ignored offline deadlock.
  - GPU ([allowlist_2pt_gpu.json](../tests/l2_treecorr/allowlist_2pt_gpu.json)): inherits U1 + `18` TreeCorr `assert corr2 == corr` exact bitwise equality checks affected by GPU 2-pt `atomicAdd` scheduling (`0` `npairs` diffs, repeatability `<= 8.578e-14`) in the default GPU mode. Live post-P12 re-measurement: `FCORR_GPU_DETERMINISTIC=1` gives **`215/221 PASS`** with only `6` `offline_wiki_403` failures and `0` unallowlisted (all `18` `atomicAdd ==` tests and all `5` mixed 3-pt tests pass) + 2-rank MPI+GPU PASS ([p12r_treecorr_2pt_gpu_det.xml](../reports/p12r_treecorr_2pt_gpu_det.xml)); default `FCORR_GPU_DETERMINISTIC=0` gives **`197/221 PASS`** with `24` allowlisted failures (`6` `offline_wiki_403` + `18` `gpu_atomic_nondeterminism_eq`) and `0` unallowlisted ([p12r_treecorr_2pt_gpu_default.xml](../reports/p12r_treecorr_2pt_gpu_default.xml)).
- **3-pt L2 Allowlists:**
  - CPU ([allowlist_3pt.json](../tests/l2_treecorr/allowlist_3pt.json)) & GPU ([allowlist_3pt_gpu.json](../tests/l2_treecorr/allowlist_3pt_gpu.json)): `2` P0-baseline failures (`test_ggg.py::test_map3_logmultipole` HTTP 403 offline and `test_kgg.py::test_kgg_logsas_jk` stochastic jackknife seed) + `test_mpi3pt.py` offline mock_mpiexec ignore (offline 2-rank MPI+GPU 3-pt patch parity passes independently via `test_gpu_mpi_patches_3pt.py`). Live post-P12 re-measurement: `FCORR_GPU_DETERMINISTIC=1` gives **`128/130 PASS`** with only those `2` allowlisted failures (`0` unallowlisted) plus `5/5` mixed 3-pt tests and 2-rank MPI+GPU PASS ([p12r_treecorr_3pt_gpu_det.xml](../reports/p12r_treecorr_3pt_gpu_det.xml)); default `FCORR_GPU_DETERMINISTIC=0` gives **`125/130 PASS`** — the same `2` allowlisted failures plus `3` `c1 == c2` repeatability assertions (`test_nnn.py::test_nnn_logruv`, `test_kkk.py::test_kkk_logruv`, `test_ggg.py::test_ggg_logruv`) that all pass under `FCORR_GPU_DETERMINISTIC=1` ([p12r_treecorr_3pt_gpu_default.xml](../reports/p12r_treecorr_3pt_gpu_default.xml)).
  - **GPU determinism modes (P12 onward):** the P9 `0` GPU non-determinism count was measured when the 3-pt GPU kernels were atomic-free by construction. Since P12 the GPU default (`deterministic=False` / `FCORR_GPU_DETERMINISTIC=0`) uses fast `real(dp)` shared-memory `atomicAdd` reductions for **both** 2-pt and 3-pt kernels (dynamic OpenMP seed gathering; opt-in `precision="fp32"` available), which keeps `rtol <= 1e-12` parity vs CPU/TreeCorr with exact `npairs`/`ntri` but may change the last bits between runs — in the live post-P12 3-pt suite this surfaces as the `3` `LogRUV` `c1 == c2` repeatability failures above. Setting `deterministic=True` / `FCORR_GPU_DETERMINISTIC=1` selects atomic-free lane-ordered GPU kernels for **both 2-pt and 3-pt** (fp32 is disabled in this mode), giving bitwise reproducibility (`c1 == c2` across repeated runs and across `OMP_NUM_THREADS`). TreeCorr's exact `==` repeatability assertions in the L2 GPU suites are therefore guaranteed only with `FCORR_GPU_DETERMINISTIC=1`.
- **L3 Fourier & Aperture-Integral Tolerance Precedent:**
  - Direct correlators in `fcorr2` and `fcorr3` (`LogRUV` and `LogMultipole` outputs, plus all `*_nom`/`mean*` columns) match `corr2`/`corr3` within `<= 1e-12` (`4.374e-13` max on 2-pt, `6.780e-14` max on 3-pt).
  - Signed derived integrals where terms cancel near zero crossings — 2-pt `m2`/`nm`/`norm` (`5e-12` GPU vs CPU), `fcorr3` `m3` (`5e-12` GPU vs CPU), `LogSAS` `toSAS()` Fourier synthesis up to `max_n=120` where sparse/empty $\phi$ bins exhibit $\sim 10^4\times$ Gibbs cancellation before dividing $Z/W$ (`1e-11` vs `corr3`, `5e-12` GPU vs CPU), and multi-threaded OpenMP `LogMultipole` dynamic reduction order vs GPU (`5e-13`) — are documented in [test_fcorr2_configs.py](../tests/l3_fcorr2/test_fcorr2_configs.py) and [test_fcorr3_configs.py](../tests/l3_fcorr3/test_fcorr3_configs.py).
