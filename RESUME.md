# `fcorr` Resume Log

## Current State (2026-12-02)
- **Completed:**
  - Phase 0 (`P0`) — committed on `main` (`d0c315a`), independently verified (`PASS`).
  - Phase 1 (`P1`) — committed on `main` (`0dd6a1f`), independently verified (`PASS`).
  - Phase 2 (`P2`) — Fortran 2018 CPU reference core (`src/core/`) + C ABI (`src/capi/`, `include/fcorr.h`) built with both `gfortran-15` and `nvfortran`, independently verified (`PASS`, `181/181` at `rtol = 1e-12, max_ties = 0`), merged locally into `main`.
  - Phase 3 (`P3`) — Drop-in `treecorr._treecorr` Python backend (`python/fcorr/backend.py`, `python/fcorr/_treecorr.py`, `python/sitecustomize.py`), User Gate U1 approved (`206/221` across 27 2-pt files, `15` allowlisted offline/3-pt + `test_mpi.py` ignored, `12/12` unit tests), independently verified (`PASS` including `31/31` spot-checks on both `gfortran` and `nvfortran`), merged locally into `main`.
  - Phase 4 (`P4`) — CUDA Fortran GPU exact mode (`src/cuda/fcd_{device,reduce,exact2}.cuf`), Gate P4 passed `33/33` core-cosmology exact cases vs TreeCorr (`rtol=1e-12`, worst `3.747e-13`, `0` ties) and vs CPU (`rtol=1e-13`, worst `4.599e-14`, `0` ties), max slice `28.51 ms` (reviewer `48.17 ms`, both `< 500 ms`), peak VRAM `12.29 MiB`, `13/13` unit tests, independently verified (`PASS`), merged locally into `main`.
- **Next step:** Start Phase 5 (`P5` on branch `phase/P5-gpu-tree-subset`): CUDA Fortran breadth-first frontier GPU tree mode (`fcd_frontier2.cuf`) for core cosmology subset + User Gate U2 performance benchmark review (`1e5`, `1e6`, `4e6` points vs TreeCorr at 22 threads).

## Decisions Log
- **Gate P1 (2026-12-02):** User approved **Option 1** — accept TreeCorr 1-thread vs 8-thread self-comparison at `rtol = 5e-13` (`0` ties) while keeping `1e-12` for `fcorr` vs TreeCorr.
- **Gate P2 (2026-12-02):** User approved **Option 2** — update `edge_duplicates_sph_gg` to `mode: tree_0.1_0.1` and `split_method: middle` (avoiding TreeCorr's `-O3 -ffast-math` `sizesq == 0.0` rounding and `std::nth_element` equal-key tie-breaking across duplicate coordinates with distinct weights), regenerate its oracle ref, and enforce `181/181` PASS at `rtol = 1e-12, max_ties = 0`. Added `-Kieee` to `nvfortran` parity flags.
- **Gate U1 (2026-12-02):** User approved **Option 1** — accept the 15-test allowlist (`10` offline `get_from_wiki` HTTP 403 failures + `5` mixed 2-pt/3-pt `NotImplementedError` failures) plus `test_mpi.py` offline Barrier deadlock ignore in [allowlist_2pt.json](file:///home/anut/F-CUDA_corr/tests/l2_treecorr/allowlist_2pt.json).
- **Phase 4 Implementation Notes (2026-12-02):** In NVHPC 26.9 (`fort2`), passing Fortran derived types into CUDA `-gpu=rdc` device kernels/calls triggers an internal `fort2` signal 11; extracted raw scalar `attributes(host,device) pure` metric entry points in [fc_metric.F90](file:///home/anut/F-CUDA_corr/src/core/fc_metric.F90) and kept host-only core `.F90`/`.f90` files compiled with `FFLAGS_NV` cleanly linked into `build/libfcorr_gpu.so`.

## Phase 4 Assets
- CUDA Fortran GPU modules: [src/cuda/fcd_device.cuf](file:///home/anut/F-CUDA_corr/src/cuda/fcd_device.cuf), [src/cuda/fcd_reduce.cuf](file:///home/anut/F-CUDA_corr/src/cuda/fcd_reduce.cuf), [src/cuda/fcd_exact2.cuf](file:///home/anut/F-CUDA_corr/src/cuda/fcd_exact2.cuf).
- Updated build/ABI/backend/runner: [Makefile](file:///home/anut/F-CUDA_corr/Makefile), [include/fcorr.h](file:///home/anut/F-CUDA_corr/include/fcorr.h), [src/capi/fc_capi.F90](file:///home/anut/F-CUDA_corr/src/capi/fc_capi.F90), [python/fcorr/backend.py](file:///home/anut/F-CUDA_corr/python/fcorr/backend.py), [tests/run_fcorr_l1.py](file:///home/anut/F-CUDA_corr/tests/run_fcorr_l1.py), [tests/compare.py](file:///home/anut/F-CUDA_corr/tests/compare.py), [tests/unit/test_backend_install.py](file:///home/anut/F-CUDA_corr/tests/unit/test_backend_install.py).
- Reports: [REPORT_P4_gpu_exact.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P4_gpu_exact.md), [REPORT_P4_gpu_exact.json](file:///home/anut/F-CUDA_corr/reports/REPORT_P4_gpu_exact.json), `reports/p4_gpu_exact_summary.json`.

## Phase 3 Assets
- Python package & hook: [python/fcorr/__init__.py](file:///home/anut/F-CUDA_corr/python/fcorr/__init__.py), [python/fcorr/backend.py](file:///home/anut/F-CUDA_corr/python/fcorr/backend.py), [python/fcorr/_treecorr.py](file:///home/anut/F-CUDA_corr/python/fcorr/_treecorr.py), [python/sitecustomize.py](file:///home/anut/F-CUDA_corr/python/sitecustomize.py), [env/fcorr_env.sh](file:///home/anut/F-CUDA_corr/env/fcorr_env.sh).
- Tests & Allowlist: [test_backend_install.py](file:///home/anut/F-CUDA_corr/tests/unit/test_backend_install.py), [conftest.py](file:///home/anut/F-CUDA_corr/tests/l2_treecorr/conftest.py), [allowlist_2pt.json](file:///home/anut/F-CUDA_corr/tests/l2_treecorr/allowlist_2pt.json).
- Reports: [REPORT_P3_python_backend.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P3_python_backend.md), [REPORT_P3_python_backend.json](file:///home/anut/F-CUDA_corr/reports/REPORT_P3_python_backend.json), `reports/p3_treecorr_2pt.xml`.

## Phase 2 Assets (Merged on `main`)
- [Makefile](file:///home/anut/F-CUDA_corr/Makefile) — dual-compiler parity build (`gfortran-15` and `nvfortran`) + `test_fortran`.
- `src/core/`: `fc_kinds.f90`, `fc_libm.f90`, `fc_math.F90`, `fc_position.F90`, `fc_bounds.F90`, `fc_celldata.F90`, `fc_split.F90`, `fc_tree.f90`, `fc_field.f90`, `fc_metric.F90`, `fc_bintype.F90`, `fc_project.F90`, `fc_corr2.f90`, `fc_near.f90`, `fc_sample.f90`, `fc_kmeans.f90`.
- `src/capi/` & `include/`: [fc_capi.f90](file:///home/anut/F-CUDA_corr/src/capi/fc_capi.f90), [fcorr.h](file:///home/anut/F-CUDA_corr/include/fcorr.h).
- Docs & Tests: [UPSTREAM_QUIRKS.md](file:///home/anut/F-CUDA_corr/docs/UPSTREAM_QUIRKS.md), [test_tree_core.f90](file:///home/anut/F-CUDA_corr/tests/fortran/test_tree_core.f90), [test_corr2_core.f90](file:///home/anut/F-CUDA_corr/tests/fortran/test_corr2_core.f90), [run_fcorr_l1.py](file:///home/anut/F-CUDA_corr/tests/run_fcorr_l1.py), [test_cpu_utilities.py](file:///home/anut/F-CUDA_corr/tests/unit/test_cpu_utilities.py).
- Reports: [REPORT_P2_cpu_core.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P2_cpu_core.md), [REPORT_P2_cpu_core.json](file:///home/anut/F-CUDA_corr/reports/REPORT_P2_cpu_core.json), `reports/p2_*.json`.

## Verified Environment & Memory Optimization Notes
- **Always source [fcorr_env.sh](file:///home/anut/F-CUDA_corr/env/fcorr_env.sh)** in build/test commands.
- **Memory budget:** Host has `15 GiB` RAM + `4 GiB` swap; RTX 4060 Laptop has `8188 MiB` VRAM. Phase 2 full 181-case L1 runner peak RSS stayed at `181.9–187.8 MiB`.
