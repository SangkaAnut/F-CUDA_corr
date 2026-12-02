# `fcorr` Resume Log

## Current State (2026-12-02)
- **Completed:**
  - Phase 0 (`P0`) — committed on `main` (`d0c315a`), independently verified (`PASS`).
  - Phase 1 (`P1`) — committed on `main` (`0dd6a1f`), independently verified (`PASS`).
  - Phase 2 (`P2`) — Fortran 2018 CPU reference core (`src/core/`) + C ABI (`src/capi/`, `include/fcorr.h`) built with both `gfortran-15` and `nvfortran`, independently verified (`PASS`, `181/181` at `rtol = 1e-12, max_ties = 0`), merged locally into `main`.
- **Next step:** Start Phase 3 (`P3` on branch `phase/P3-python-backend`): implement `python/fcorr/_treecorr.py` + `python/fcorr/backend.py` (`MetaPathFinder` + `FCORR_BACKEND=cpu`), run TreeCorr 5.1.4's own 2-pt test suite from `reference/TreeCorr-5.1.4/tests/` via `conftest.py`, and prepare any proposed allowlist for User Gate U1.

## Decisions Log
- **Gate P1 (2026-12-02):** User approved **Option 1** — accept TreeCorr 1-thread vs 8-thread self-comparison at `rtol = 5e-13` (`0` ties) while keeping `1e-12` for `fcorr` vs TreeCorr.
- **Gate P2 (2026-12-02):** User approved **Option 2** — update `edge_duplicates_sph_gg` to `mode: tree_0.1_0.1` and `split_method: middle` (avoiding TreeCorr's `-O3 -ffast-math` `sizesq == 0.0` rounding and `std::nth_element` equal-key tie-breaking across duplicate coordinates with distinct weights), regenerate its oracle ref, and enforce `181/181` PASS at `rtol = 1e-12, max_ties = 0`. Added `-Kieee` to `nvfortran` parity flags.

## Phase 2 Assets (Merged on `main`)
- [Makefile](file:///home/anut/F-CUDA_corr/Makefile) — dual-compiler parity build (`gfortran-15` and `nvfortran`) + `test_fortran`.
- `src/core/`: `fc_kinds.f90`, `fc_libm.f90`, `fc_math.F90`, `fc_position.F90`, `fc_bounds.F90`, `fc_celldata.F90`, `fc_split.F90`, `fc_tree.f90`, `fc_field.f90`, `fc_metric.F90`, `fc_bintype.F90`, `fc_project.F90`, `fc_corr2.f90`, `fc_near.f90`, `fc_sample.f90`, `fc_kmeans.f90`.
- `src/capi/` & `include/`: [fc_capi.f90](file:///home/anut/F-CUDA_corr/src/capi/fc_capi.f90), [fcorr.h](file:///home/anut/F-CUDA_corr/include/fcorr.h).
- Docs & Tests: [UPSTREAM_QUIRKS.md](file:///home/anut/F-CUDA_corr/docs/UPSTREAM_QUIRKS.md), [test_tree_core.f90](file:///home/anut/F-CUDA_corr/tests/fortran/test_tree_core.f90), [test_corr2_core.f90](file:///home/anut/F-CUDA_corr/tests/fortran/test_corr2_core.f90), [run_fcorr_l1.py](file:///home/anut/F-CUDA_corr/tests/run_fcorr_l1.py), [test_cpu_utilities.py](file:///home/anut/F-CUDA_corr/tests/unit/test_cpu_utilities.py).
- Reports: [REPORT_P2_cpu_core.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P2_cpu_core.md), [REPORT_P2_cpu_core.json](file:///home/anut/F-CUDA_corr/reports/REPORT_P2_cpu_core.json), `reports/p2_*.json`.

## Verified Environment & Memory Optimization Notes
- **Always source [fcorr_env.sh](file:///home/anut/F-CUDA_corr/env/fcorr_env.sh)** in build/test commands.
- **Memory budget:** Host has `15 GiB` RAM + `4 GiB` swap; RTX 4060 Laptop has `8188 MiB` VRAM. Phase 2 full 181-case L1 runner peak RSS stayed at `181.9–187.8 MiB`.
