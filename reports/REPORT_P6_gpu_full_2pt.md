# Phase 6 Report — Complete 2-Point GPU Coverage & L2 Backend Verification

- **Date:** 2026-12-02
- **Branch:** `phase/P6-gpu-full-2pt`
- **Reviewer Verdict:** `PASS` (independent reviewer verified git/reference cleanliness, code/kernel invariants, `make test_fortran`, `14/14` unit tests, `181/181` L1 vs TreeCorr `3.757e-13` & vs CPU `4.928e-14` with `0` ties and `max_slice_ms = 11.244 ms`, `6/6` live L1 GPU spot-checks `<= 7.112e-14`, `221`-test GPU L2 XML reconciliation with `0` unallowlisted failures, `16/16` live `test_twod.py`+`test_rperp.py` GPU spot-checks, and `2`-rank MPI+GPU `test_gpu_mpi_patches.py` PASS)

## Summary

- Extended both CUDA Fortran 2-point engines ([fcd_exact2.cuf](file:///home/anut/F-CUDA_corr/src/cuda/fcd_exact2.cuf), [fcd_frontier2.cuf](file:///home/anut/F-CUDA_corr/src/cuda/fcd_frontier2.cuf)), [fc_metric.F90](file:///home/anut/F-CUDA_corr/src/core/fc_metric.F90), [fcd_device.cuf](file:///home/anut/F-CUDA_corr/src/cuda/fcd_device.cuf), and [fc_capi.F90](file:///home/anut/F-CUDA_corr/src/capi/fc_capi.F90) to cover all **6 metrics** (`Euclidean`, `Arc`, `Periodic`, `Rperp`, `OldRperp`, `Rlens`) and all **3 bin types** (`Log`, `Linear`, `TwoD`) across all **18 2-point correlation types** on GPU.
- Added scalar-argument `attributes(host,device) pure` `fc_metric_too_small_dist_raw` and `fc_metric_too_large_dist_raw` helpers (keeping derived types out of `-cuda` kernels to prevent NVHPC `fort2` signal 11) and reverse-bin (`TwoD` auto) accumulation in both Tier 1 and Tier 2 kernels.
- Fixed exact-vs-tree dispatch in [fc_capi.F90](file:///home/anut/F-CUDA_corr/src/capi/fc_capi.F90) (`fcd_exact2` for `brute=True` only; `fcd_frontier2` for all non-brute calls including `b=0, a=0`), made `bucket_pair_possible` strictly conservative for `FC_RLENS` and origin-straddling `FC_RPERP`/`FC_OLDRPERP` buckets, and aligned cross whole-field early exit with CPU `fc_corr2`.
- Replaced dynamic reallocation in [fcd_device.cuf](file:///home/anut/F-CUDA_corr/src/cuda/fcd_device.cuf) with a non-moving chunked pool (`g_gpu_chunks`, 64 slots/chunk x 1024 chunks = 65,536 live handles) so `device, allocatable` arrays are never `move_alloc`-copied and live handle pointers remain valid past handle `64`.
- Added unit regression test `test_gpu_handle_pool_beyond_64` in [test_backend_install.py](file:///home/anut/F-CUDA_corr/tests/unit/test_backend_install.py) and offline 2-rank MPI + GPU patch parity test [test_gpu_mpi_patches.py](file:///home/anut/F-CUDA_corr/tests/l2_treecorr/test_gpu_mpi_patches.py).
- `reference/TreeCorr-5.1.4/` remains untouched (`git status --short` clean).

## Verification Results

### 1. Build & Unit Tests
- `make -j 4 all gpu && make test_fortran`: `gfortran-15` + `nvfortran` + CUDA Fortran (`libfcorr_gpu.so`) built cleanly; `test_tree_core` and `test_corr2_core` PASS on both compilers.
- `pytest -v tests/unit/`: **14 passed, 0 failed** in 1.45s (including `test_gpu_handle_pool_beyond_64`).

### 2. Level-1 Full 181-Case Parity & Telemetry Matrix on GPU
- Runner: `tests/run_fcorr_l1.py --lib build/libfcorr_gpu.so --out-dir reports/p6_gpu_all --gpu-stats --summary-json reports/p6_gpu_all_summary.json` (`27.44 s`, peak RSS `327.9 MiB`).
- **vs TreeCorr 5.1.4 oracle** (`oracle/refs/t1`, `rtol=1e-12`, `--max-ties 0` with `libtie_check_q128.so`): **181/181 PASS**, `total_ties = 0`, `worst_rel_err = 3.757e-13` ([p6_cmp_tc.json](file:///home/anut/F-CUDA_corr/reports/p6_cmp_tc.json)).
- **vs `fcorr` CPU (`gfortran-15`, 8t)** (`reports/p6_cpu_all`, `rtol=1e-13`, `--max-ties 0`): **181/181 PASS**, `total_ties = 0`, `worst_rel_err = 4.928e-14` ([p6_cmp_cpu.json](file:///home/anut/F-CUDA_corr/reports/p6_cmp_cpu.json)).
- **Spot-check `pw_060_3d_rlens_log_kt` (`brute=True`):** GPU vs CPU `npairs` diff `0.0`, `xi0` max relative error `1.051e-14`.
- **GPU Telemetry:** All `181/181` cases executed on GPU (`gpu_calls >= 1`, `total_slices >= 1`), overall `max_slice_ms = 11.244 ms` (`< 500 ms` WDDM cap), `peak_vram_mb = 201.917 MiB`.

### 3. Level-2 Native TreeCorr 5.1.4 2-pt Suite (`FCORR_BACKEND=gpu`)
- Ran all **27 2-pt test files (221 tests)** (`test_mpi.py` ignored per Gate U1) in `427.26 s` (`reports/p6_treecorr_2pt_gpu.xml`): **188 passed, 33 failed, 0 unallowlisted**.
- All `33` failures partition into:
  - **15 U1-allowlisted tests** (`10` offline `get_from_wiki` HTTP 403 + `5` out-of-scope 3-pt `NotImplementedError`).
  - **18 `gpu_atomic_nondeterminism_eq` tests** (`test_<pair>` per correlator type checking exact bitwise `assert corr2 == corr` across two `.process(..., num_threads=1)` launches; TreeCorr's own comment in `test_gg.py:574` notes exact bitwise `==` only holds for sequential `num_threads=1`, whereas GPU FP64 `atomicAdd` varies across warp schedules). Programmatic repeatability verification across all 18 correlators confirms `npairs_diff = 0` and `worst_rel = 8.578e-14 <= 1e-13` (recorded in [allowlist_2pt_gpu.json](file:///home/anut/F-CUDA_corr/tests/l2_treecorr/allowlist_2pt_gpu.json)).

### 4. Offline 2-Rank MPI + GPU Patch Test
- Command: `OMPI_MCA_btl=self,vader FCORR_BACKEND=gpu mpirun -np 2 .venv/bin/python tests/l2_treecorr/test_gpu_mpi_patches.py`
- Result: **PASS** — `ranks=2`, `gpu_calls_per_rank=[18, 18]`, `max_slice_ms=5.69`, `NN`/`GG`/`NG` matched single-rank CPU to `0` pair diffs and `rtol <= 1e-12`.
