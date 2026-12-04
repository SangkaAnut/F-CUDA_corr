# Phase P11 Report — Strict Fortran 2018, CPU Phase-2 Speedup, and Pure F2018 `do concurrent` (`stdpar`)

- **Date:** 2026-12-04
- **Branch:** `phase/P11-f2018-cpu-stdpar`
- **Reviewer Verdict:** **PASS** (independent reviewer subagent re-verified: `0` lines `> 132` chars, `0` root `*.mod` files, `make clean && make -j8 all gpu stdpar fcorr2 fcorr3 test_fortran` clean, `17/17` pytest, `181/181` CPU L1 `NATIVE=0`/`NATIVE=1`, `78/78` live `stdpar` exact-all L1 vs TreeCorr `<= 3.718e-13`, `0` ties, `max_slice = 240.22 ms`, DFS bit-identity `0.0`, `stdpar` 20k repeatability `0.0`, and full benchmark reconciliation)

## Summary of Implementation

1. **Strict Fortran 2018 Conformance (`-std=f2018`):**
   - Wrapped all 14 lines exceeding 132 characters across [fc_corr3.f90](file:///home/anut/F-CUDA_corr/src/core/fc_corr3.f90), [fc_config.f90](file:///home/anut/F-CUDA_corr/src/cli/fc_config.f90), and [fcorr2_main.f90](file:///home/anut/F-CUDA_corr/src/cli/fcorr2_main.f90).
   - Enforced `-std=f2018` in `FFLAGS_GF` and the `$(LIB_TIE)` rule in [Makefile](file:///home/anut/F-CUDA_corr/Makefile), added opt-in `NATIVE ?= 0` (`-march=native` when `NATIVE=1`, portable x86_64 by default), and ensured all `.mod` outputs go to `build/` rather than the repository root.
2. **CPU Phase-2 Speedup (64-Byte AoS Node + Iterative Stack):**
   - Defined 64-byte cache-line-aligned `fc_node_t` (`512` bits, zero internal padding) in [fc_tree.f90](file:///home/anut/F-CUDA_corr/src/core/fc_tree.f90) and populated `f%nodes` at the end of `fc_field_build_cells` in [fc_field.f90](file:///home/anut/F-CUDA_corr/src/core/fc_field.f90) while preserving all SoA arrays (`cx..cright`).
   - Converted `FC_SPEC_P11` in [fc_corr2_spec.inc](file:///home/anut/F-CUDA_corr/src/core/fc_corr2_spec.inc) to non-recursive AoS `nodes(*)` traversal with hoisted `cfg` scalars and a 1024-entry explicit LIFO stack preserving exact `LL -> LR -> RL -> RR` DFS order (with overflow fallback to generic `process11`), and updated all 24 fast-path call sites in [fc_corr2.f90](file:///home/anut/F-CUDA_corr/src/core/fc_corr2.f90).
3. **Pure ISO Fortran 2018 `do concurrent` GPU/CPU Engine (`build/libfcorr_stdpar.so`):**
   - Implemented [fc_stdpar_exact2.f90](file:///home/anut/F-CUDA_corr/src/stdpar/fc_stdpar_exact2.f90) for exact-mode (`brute` or `b == 0 .and. a == 0`) `{Log, Linear} x {Euclidean, Arc} x {Flat, Sphere} x {NN, NK/KK, NG/KG, GG}` with atomic-free 2-stage fixed-worker-lane deterministic reduction (`Kernel 1` zero, `Kernel 2` strided worker accumulation over conservative DFS-bucket-pruned slices, `Kernel 3` deterministic lane sum) and `stdpar_reset_stats` / `stdpar_get_stats` telemetry.
   - Built with `-stdpar=gpu -gpu=cc89,nofma,mem:separate` (avoiding WSL2 `/dev/dxg` managed-memory PCIe zero-copy thrashing), wired `_STDPAR` dispatch in [fc_capi.F90](file:///home/anut/F-CUDA_corr/src/capi/fc_capi.F90) and `device="stdpar"` / `FCORR_BACKEND=stdpar` in [backend.py](file:///home/anut/F-CUDA_corr/python/fcorr/backend.py) and [sitecustomize.py](file:///home/anut/F-CUDA_corr/python/sitecustomize.py), and added `test_stdpar_backend_install_parity_and_determinism` in [test_backend_install.py](file:///home/anut/F-CUDA_corr/tests/unit/test_backend_install.py).

## Gate P11.1 — Strict F2018 & Clean Build

- **132-column check:** `0` lines `> 132` chars across `src/**/*.{f90,F90,inc}`, `tests/fortran/*.f90`, and `tests/tie_check_q128.f90`.
- **Clean root directory:** `0` stray `*.mod` files in `/home/anut/F-CUDA_corr/`.
- **Build & Fortran tests (`make clean && make -j8 all gpu stdpar fcorr2 fcorr3 test_fortran`):** `0` errors, `0` warnings in modified/added files, `gfortran-15 -std=f2018 -fsyntax-only` passed on [fc_stdpar_exact2.f90](file:///home/anut/F-CUDA_corr/src/stdpar/fc_stdpar_exact2.f90), `nvfortran -Minfo=accel` confirmed NVIDIA GPU kernel generation for all `do concurrent` loops, `storage_size(f_flat%nodes(1)) == 512` bits (`64` bytes), and **6/6** Fortran test binaries passed.
- **Python unit suite (`.venv/bin/pytest -v tests/unit/`):** **17/17 PASS** (`1.88 s` / `2.08 s`).

## Gate P11.2 — CPU L1 Parity & Bitwise DFS Order Check

| Run | Cases Passed | Total Ties | Worst `max|Delta| / max|ref|` | Artifact |
|---|---:|---:|---:|---|
| `NATIVE=0` (`1t`) vs `oracle/refs/t1` (`rtol=1e-12`) | **181 / 181** | 0 | `2.192e-13` | [p11_l1_gf_t1.json](file:///home/anut/F-CUDA_corr/reports/p11_l1_gf_t1.json) |
| `NATIVE=0` (`8t`) vs `oracle/refs/t1` (`rtol=1e-12`) | **181 / 181** | 0 | `4.158e-13` | [p11_l1_gf_t8.json](file:///home/anut/F-CUDA_corr/reports/p11_l1_gf_t8.json) |
| `NATIVE=1` (`8t`) vs `oracle/refs/t1` (`rtol=1e-12`) | **181 / 181** | 0 | `4.404e-13` | [p11_l1_gf_native_t8.json](file:///home/anut/F-CUDA_corr/reports/p11_l1_gf_native_t8.json) |

- **1-thread spherical `GG` (`N = 10,000`) DFS bit-identity check (`p2_log_es_3`/`p11_log_es_3` vs generic `process2`/`process11`):**
  - `tree` (`npairs = 35,822,244`): `max|Delta| == 0.0` across all 8 arrays (`xi0..xi3, meanr, meanlogr, weight, npairs`).
  - `exact` (`npairs = 35,808,720`): `max|Delta| == 0.0` across all 8 arrays.

## Gate P11.3 — `stdpar` Exact Parity, Telemetry & Determinism

- **`process2` leaf self-pairing check:** Verified in [fc_corr2.f90](file:///home/anut/F-CUDA_corr/src/core/fc_corr2.f90#L349) that `process2` returns immediately when `real(f%csize(c12), dp) <= cfg%halfminsep`. Because every leaf node has `csize == 0.0_sp` (including multi-point zero-size duplicate leaves), `0.0 <= halfminsep` is always true, so leaves never self-pair. Iterating over distinct active leaf pairs `1 <= l1 < l2 <= nleaves` (auto) and all `(l1, l2)` (cross) is therefore exact.
- **33-case `core_cosmology --exact-only` (`20` GPU-dispatched `stdpar`, `13` clean CPU fallback for `3d` / higher-spin `Z,V,T,Q`):**
  - Total wall time: **`7.98 s`** (`stress_100k_1000bin_sph_euc_gg_exact` in **`4.874 s`**, `26` slices, `37.71 MiB` VRAM, peak RSS `246.9 MiB`).
  - Max single GPU slice: **`265.21 ms`** (`< 500 ms` WDDM budget).
  - **`stdpar` vs `oracle/refs/t1` (`rtol=1e-12`):** **33 / 33 PASS**, `0` ties, worst relative error **`3.718e-13`** ([p11_stdpar_vs_tc.json](file:///home/anut/F-CUDA_corr/reports/p11_stdpar_vs_tc.json)).
  - **`stdpar` vs `fcorr` CPU `8t` (`rtol=1e-13`, matching Phase 4 `8t` CPU baseline):** **33 / 33 PASS**, `0` ties, worst relative error **`8.266e-14`** ([p11_stdpar_vs_cpu_t8.json](file:///home/anut/F-CUDA_corr/reports/p11_stdpar_vs_cpu_t8.json)).
  - *Serial-vs-parallel rounding note (`stdpar` vs `cpu_1t`):* Comparing against `cpu_1t` passes **32 / 33** at `1e-13` with one outlier, `kp_arc_ng_cross_exact_zero_slop` (`xi0` rel = `3.749e-13`), where random zero-mean tangential shear summed across ~600k pairs per bin shifts the `1t` serial DFS accumulator by `3.78e-13` relative to both `p4_gpu` (`0.0` bit-identical to `stdpar` on bin 11 `xi0`) and `cpu_8t` (`4.11e-14` vs `stdpar`).
- **Bitwise repeatability (`N = 20,000` spherical `GG` exact, `bin_slop=0, angle_slop=0`):** `npairs = 115,432,372`, `gpu_calls = 2`, `slices = 20`, `max_slice_ms = 72.094 ms`, **`max|run2 - run1| == 0.0`** on all 8 arrays.

## Gate P11.4 — Interleaved Performance Benchmark ([bench_p11.py](file:///home/anut/F-CUDA_corr/bench/bench_p11.py), [p11_bench.json](file:///home/anut/F-CUDA_corr/bench/p11_bench.json))

- **Host `uptime` load:** `23:45:33 up  1:41,  0 users,  load average: 0.32, 0.70, 0.63` -> `23:52:28 up  1:48,  0 users,  load average: 20.79, 10.20, 4.41`.
- **Geometry:** ~20 deg x 20 deg spherical catalog, `Log` binning `0.5–100 arcmin`, `20` bins, `Euclidean`, interleaved minima (`npairs` exact match across every backend).

### CPU Phase-2 Speedup vs Native TreeCorr 5.1.4 (and Phase 5 Baseline)

| `N` | Mode | Threads | Type | `npairs` | Native (cold / warm) | `fcorr` `NATIVE=0` (cold / warm) | `fcorr` `NATIVE=1` (cold / warm) | `NATIVE=1` vs Native (warm) |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| 100,000 | tree | 1 | GG | 102,075,793 | 1.233s / 1.182s | 1.284s / 1.236s | 1.149s / 1.112s | **1.06x** |
| 100,000 | tree | 1 | NG | 204,330,606 | 2.296s / 2.212s | 2.473s / 2.409s | 2.052s / 2.030s | **1.09x** |
| 100,000 | tree | 1 | NN | 102,075,793 | 0.949s / 0.926s | 1.088s / 1.054s | 0.899s / 0.872s | **1.06x** |
| 100,000 | tree | 22 | GG | 102,075,793 | 0.144s / 0.112s | 0.135s / 0.114s | 0.132s / 0.105s | **1.07x** (Phase 5: 0.44s -> **4.2x** faster) |
| 100,000 | tree | 22 | NG | 204,330,606 | 0.252s / 0.205s | 0.260s / 0.205s | 0.256s / 0.192s | **1.07x** (Phase 5: 0.78s -> **4.1x** faster) |
| 100,000 | tree | 22 | NN | 102,075,793 | 0.117s / 0.092s | 0.123s / 0.111s | 0.104s / 0.086s | **1.07x** (Phase 5: 0.31s -> **3.6x** faster) |
| 100,000 | exact | 1 | GG | 102,059,543 | 2.726s / 2.674s | 3.251s / 3.178s | 2.843s / 2.825s | 0.95x |
| 100,000 | exact | 1 | NG | 204,301,209 | 4.742s / 4.652s | 5.759s / 5.827s | 4.560s / 4.509s | **1.03x** |
| 100,000 | exact | 1 | NN | 102,059,543 | 1.959s / 1.985s | 2.599s / 2.541s | 2.052s / 1.997s | 0.99x |
| 100,000 | exact | 22 | GG | 102,059,543 | 0.316s / 0.283s | 0.320s / 0.292s | 0.309s / 0.287s | 0.99x (Phase 5: 1.07s -> **3.7x** faster) |
| 100,000 | exact | 22 | NG | 204,301,209 | 0.559s / 0.486s | 0.615s / 0.584s | 0.690s / 0.676s | 0.72x (Phase 5: 2.58s -> **3.8x** faster) |
| 100,000 | exact | 22 | NN | 102,059,543 | 0.265s / 0.235s | 0.308s / 0.282s | 0.262s / 0.251s | 0.94x (Phase 5: 1.05s -> **4.2x** faster) |
| 1,000,000 | tree | 22 | GG | 10,204,255,261 | 3.618s / 2.938s | 3.404s / 3.066s | 3.193s / 2.996s | 0.98x (Phase 5: 9.08s -> **3.0x** faster) |
| 1,000,000 | tree | 22 | NG | 20,413,034,799 | 7.116s / 5.983s | 6.514s / 6.305s | 6.354s / 6.155s | 0.97x (Phase 5: 17.31s -> **2.8x** faster) |
| 1,000,000 | tree | 22 | NN | 10,204,255,261 | 2.962s / 2.516s | 2.965s / 2.700s | 2.551s / 2.342s | **1.07x** (Phase 5: 6.94s -> **3.0x** faster) |

### Pure F2018 `stdpar` GPU vs CUDA Fortran GPU (`N = 100,000` Exact)

| Type | `npairs` | `fcorr` `stdpar` (cold / warm) | `fcorr` CUDA GPU (cold / warm) | `stdpar` Slices / Max Slice | CUDA GPU Slices / Max Slice | `stdpar` vs CUDA Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| GG | 102,059,543 | 1.176s / 1.108s | 1.076s / 0.886s | 23 / 69.05 ms | 196 / 10.70 ms | **8.16 MiB** vs 139.25 MiB |
| NG | 204,301,209 | 1.651s / 1.561s | 1.452s / 1.362s | 45 / 41.98 ms | 473 / 8.49 ms | **12.95 MiB** vs 148.21 MiB |
| NN | 102,059,543 | 0.563s / 0.508s | 0.564s / 0.516s | 23 / 36.78 ms | 196 / 6.45 ms | **6.91 MiB** vs 137.42 MiB |
