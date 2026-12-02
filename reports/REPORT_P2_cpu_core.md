# Phase 2 Report — Fortran CPU Reference Core (`P2`)

- **Status:** PASS (verified independently by P2 Gate Reviewer)
- **User Decision (Gate P2):** Option 2 approved (2026-12-02) — updated `edge_duplicates_sph_gg` to `mode: tree_0.1_0.1` and `split_method: middle` so it tests spherical duplicate `ListLeafInfo` clusters with `weights: some_zero` without depending on TreeCorr's `-O3 -ffast-math` `sizesq == 0.0` rounding or `std::nth_element` (`Median`) equal-key tie-breaking; regenerated its oracle reference and required `181/181` PASS at `rtol = 1e-12, max_ties = 0`.
- **Structured metrics:** [REPORT_P2_cpu_core.json](file:///home/anut/F-CUDA_corr/reports/REPORT_P2_cpu_core.json)
- **Upstream quirks log:** [UPSTREAM_QUIRKS.md](file:///home/anut/F-CUDA_corr/docs/UPSTREAM_QUIRKS.md)

## 1. Architecture & Deliverables Built

- **Dual-compiler build system:** [Makefile](file:///home/anut/F-CUDA_corr/Makefile) building both `build/libfcorr_cpu_gfortran.so` (`gfortran-15 -O2 -ffp-contract=off -fopenmp -fPIC -cpp`) and `build/libfcorr_cpu_nvfortran.so` (`nvfortran -O2 -Kieee -Mnofma -mp -fPIC -Mpreprocess`), plus `build/libfcorr_cpu.so` symlink and `test_fortran` executables.
- **Core Fortran 2018 modules (`src/core/`):**
  - [fc_kinds.f90](file:///home/anut/F-CUDA_corr/src/core/fc_kinds.f90) (verified enum constants matching TreeCorr 5.1.4 + `fc_fix_upstream_quirks` toggle), [fc_libm.f90](file:///home/anut/F-CUDA_corr/src/core/fc_libm.f90) (glibc `libm` and `srand`/`rand` via `iso_c_binding`), [fc_math.F90](file:///home/anut/F-CUDA_corr/src/core/fc_math.F90) (dual host `libm` / device `libdevice` wrappers).
  - [fc_position.F90](file:///home/anut/F-CUDA_corr/src/core/fc_position.F90), [fc_bounds.F90](file:///home/anut/F-CUDA_corr/src/core/fc_bounds.F90), [fc_celldata.F90](file:///home/anut/F-CUDA_corr/src/core/fc_celldata.F90) (`float32` leaf/cell storage for `w`, `wk`, `wz1`, `wz2`, `size`, and `ParallelTransportSum`), [fc_split.F90](file:///home/anut/F-CUDA_corr/src/core/fc_split.F90) (`Middle`, `Median`, `Mean`, `Random`, `CalcSplit`/`CalcSplitSq`), [fc_tree.f90](file:///home/anut/F-CUDA_corr/src/core/fc_tree.f90) (compact SoA tree + single `perm(:)` index array), [fc_field.f90](file:///home/anut/F-CUDA_corr/src/core/fc_field.f90) (`SetupTopLevelCells` + parallel `BuildCell`).
  - [fc_metric.F90](file:///home/anut/F-CUDA_corr/src/core/fc_metric.F90) (`Euclidean`, `Rperp`, `Rlens`, `Arc`, `OldRperp`, `Periodic`, `r_par` bounds), [fc_bintype.F90](file:///home/anut/F-CUDA_corr/src/core/fc_bintype.F90) (`Log`, `Linear`, `TwoD`), [fc_project.F90](file:///home/anut/F-CUDA_corr/src/core/fc_project.F90) (spins `0..4`, `Flat`/`Sphere`/`ThreeD`), [fc_corr2.f90](file:///home/anut/F-CUDA_corr/src/core/fc_corr2.f90) (OpenMP `schedule(dynamic)` auto/cross traversal + ordered thread merge).
  - [fc_near.f90](file:///home/anut/F-CUDA_corr/src/core/fc_near.f90) (`countNear`, `getNear`), [fc_sample.f90](file:///home/anut/F-CUDA_corr/src/core/fc_sample.f90) (`samplePairs`), [fc_kmeans.f90](file:///home/anut/F-CUDA_corr/src/core/fc_kmeans.f90) (`KMeansInitTree/Rand/KMPP`, `KMeansRun` standard & `alt`, `KMeansAssign`, `QuickAssign`, `SelectPatch`).
- **C ABI & Test Harness:** [fcorr.h](file:///home/anut/F-CUDA_corr/include/fcorr.h), [fc_capi.f90](file:///home/anut/F-CUDA_corr/src/capi/fc_capi.f90) (opaque integer handle pool), [test_tree_core.f90](file:///home/anut/F-CUDA_corr/tests/fortran/test_tree_core.f90), [test_corr2_core.f90](file:///home/anut/F-CUDA_corr/tests/fortran/test_corr2_core.f90), [run_fcorr_l1.py](file:///home/anut/F-CUDA_corr/tests/run_fcorr_l1.py), and [test_cpu_utilities.py](file:///home/anut/F-CUDA_corr/tests/unit/test_cpu_utilities.py).

## 2. Upstream Quirks Discovered & Documented

Two previously undocumented TreeCorr 5.1.4 behaviors were identified from `reference/TreeCorr-5.1.4/` and recorded in [UPSTREAM_QUIRKS.md](file:///home/anut/F-CUDA_corr/docs/UPSTREAM_QUIRKS.md):
1. **`TwoD::singleBin` omits `r = sqrt(rsq)`** (`include/BinType.h:370-373`): leaves `r = 0.0` in the `s1ps2 > b` branch so `meanr` receives `0` while `meanlogr` receives `0.5 * ln(rsq)` (replicated in parity mode).
2. **`ParallelTransportSum` uses unnormalized `center.getZ()` in `ThreeD`** (`src/Cell.cpp:297`): replicated in parity mode when `fc_fix_upstream_quirks = .false.`.
3. **TreeCorr `-O3 -ffast-math` `sizesq == 0.0` on exact spherical duplicates** (`setup.py:44`): documented as a compiler-optimization note; resolved for `edge_duplicates_sph_gg` under Option 2.

## 3. Verification Commands & Gate P2 Results

All commands ran in Standard Sandbox Mode (`BypassSandbox: false`) after sourcing [fcorr_env.sh](file:///home/anut/F-CUDA_corr/env/fcorr_env.sh).

### Build, Matrix Validation & Unit Tests

```bash
source /home/anut/F-CUDA_corr/env/fcorr_env.sh && cd /home/anut/F-CUDA_corr && make clean && make -j 4 all && make test_fortran
source /home/anut/F-CUDA_corr/env/fcorr_env.sh && cd /home/anut/F-CUDA_corr && python tests/validate_matrix.py && pytest -v tests/unit/test_compare.py tests/unit/test_cpu_utilities.py
```

- **Fortran unit tests (`make test_fortran`):** `PASS test_tree_core` and `PASS test_corr2_core` on both `gfortran-15` and `nvfortran` (Lead & Reviewer).
- **Matrix validation:** `PASS: matrix valid. total_cases=181, pairwise_covered=806/806, kidspipe=42, core_cosmology=90, stress=3, edge=9`.
- **Python unit tests:** `9 passed` (`5/5` in [test_compare.py](file:///home/anut/F-CUDA_corr/tests/unit/test_compare.py), `4/4` in [test_cpu_utilities.py](file:///home/anut/F-CUDA_corr/tests/unit/test_cpu_utilities.py) across `gfortran` and `nvfortran` in `0.29s`).

### Full 181-Case L1 Gate P2 Comparisons (`--rtol 1e-12 --max-ties 0`)

| Configuration | Runner | Cases Passed | `total_ties` | `worst_rel_err` | Wall Time (s) | Peak RSS | Report JSON |
|---|---|---:|---:|---:|---:|---:|---|
| `gfortran-15` (1 thread) vs Oracle `t1` | Lead | 181 / 181 | 0 | `2.192e-13` | 155.098 | 181.9 MiB | [p2_gfortran_t1.json](file:///home/anut/F-CUDA_corr/reports/p2_gfortran_t1.json) |
| `gfortran-15` (8 threads) vs Oracle `t1` | Lead | 181 / 181 | 0 | `4.233e-13` | 33.409 | 184.1 MiB | [p2_gfortran_t8.json](file:///home/anut/F-CUDA_corr/reports/p2_gfortran_t8.json) |
| `nvfortran` (8 threads) vs Oracle `t1` | Lead | 181 / 181 | 0 | `4.279e-13` | 35.153 | 186.6 MiB | [p2_nvfortran_t8.json](file:///home/anut/F-CUDA_corr/reports/p2_nvfortran_t8.json) |
| `gfortran-15` 8t vs `nvfortran` 8t | Lead | 181 / 181 | 0 | `5.429e-14` | — | — | [p2_gf_vs_nv_t8.json](file:///home/anut/F-CUDA_corr/reports/p2_gf_vs_nv_t8.json) |
| `gfortran-15` (8 threads) vs Oracle `t1` | Reviewer | 181 / 181 | 0 | `3.880e-13` | 33.147 | 183.3 MiB | — |
| `nvfortran` (8 threads) vs Oracle `t1` | Reviewer | 181 / 181 | 0 | `3.445e-13` | 35.761 | 187.8 MiB | — |
| `gfortran-15` 8t vs `nvfortran` 8t | Reviewer | 181 / 181 | 0 | `5.091e-14` | — | — | — |

All 181 cases matched `field1_nobj`, `field2_nobj`, `field1_ntop`, `field2_ntop`, `field1_size`, `field2_size`, `npairs` (`0` ties), `weight`, `meanr`, `meanlogr`, and all `xi0..xi3` arrays within $\le 4.279 \times 10^{-13} < 10^{-12}$.
