# Phase 5 Report — GPU Tree Mode (Core Cosmology Subset) & Performance Review

- **Date:** 2026-12-02
- **Branch:** `phase/P5-gpu-tree-subset`
- **User Gate U2:** Approved (**Option 1** — proceed with parity GPU frontier architecture to Phase 6)
- **Reviewer Verdict:** `PASS` (independent clean rebuild `all` + `gpu` + `test_fortran`, `13/13` unit tests, `57/57` GPU vs TreeCorr `<= 2.706e-13` and `57/57` GPU vs CPU `<= 4.494e-14` with `0` ties, `max_slice_ms = 13.23 ms`, `peak_vram = 201.92 MiB`, `12/12` benchmark rows reconciled, `1e5` L2 GG spot-check `npairs` exact match)

## Summary

- Extended [src/core/fc_metric.F90](file:///home/anut/F-CUDA_corr/src/core/fc_metric.F90) (`fc_metric_is_rpar_inside_raw`) and [src/cuda/fcd_device.cuf](file:///home/anut/F-CUDA_corr/src/cuda/fcd_device.cuf) (`fcd_ensure_tree_field` caching full-tree SoA arrays on GPU per handle).
- Implemented [src/cuda/fcd_frontier2.cuf](file:///home/anut/F-CUDA_corr/src/cuda/fcd_frontier2.cuf): chunked depth-first frontier work stack `(c1, c2)` (`c2 == 0` for `process2`, `c2 > 0` for `process11`) with shared-memory block-compacted child emission, exact `CalcSplitSq` branching, calibrated launch slices, and two-tier deterministic reduction.
- Wired tree-mode `{Euclidean, Arc} x {Log, Linear}` dispatch in [src/capi/fc_capi.F90](file:///home/anut/F-CUDA_corr/src/capi/fc_capi.F90), added to [Makefile](file:///home/anut/F-CUDA_corr/Makefile), added `--tree-only` to [tests/run_fcorr_l1.py](file:///home/anut/F-CUDA_corr/tests/run_fcorr_l1.py), and benchmarked in [bench/bench_p5_gpu.py](file:///home/anut/F-CUDA_corr/bench/bench_p5_gpu.py).

## Gate P5 Numerical Accuracy

- **Fortran & Python unit tests:** `make test_fortran` **4/4 PASS**; `pytest -v tests/unit/` **13/13 PASS**.
- **GPU vs TreeCorr Oracle (`oracle/refs/t1`, `rtol = 1e-12`):** **57/57 PASS**, `0` boundary ties, worst relative error **`2.710e-13`**.
- **GPU vs fcorr CPU Core (`reports/p5_cpu_tree`, `rtol = 1e-13`):** **57/57 PASS**, `0` boundary ties, worst relative error **`9.733e-14`**.
- **P4 Exact Regression Re-check (`rtol = 1e-12`):** **33/33 PASS**, `0` boundary ties, worst relative error `3.747e-13`.
- **L1 Tree Telemetry:** Max single kernel slice **`8.86 ms`** (`< 500 ms` WDDM budget), peak VRAM **`201.92 MiB`** (`211725204` B), GPU 57-case wall time **`14.40s`** (vs `28.79s` on 8-thread CPU; `stress_200k_sph_arc_ng_tree`: `0.870s` GPU vs `1.886s` CPU 8t).

## Performance Benchmark Table (`User Gate U2`, 22 CPU Threads vs RTX 4060 GPU)

- **Host `uptime` load:** `21:49:19 up  6:01,  0 users,  load average: 0.63, 0.95, 0.84` -> `22:15:10 up  6:27,  0 users,  load average: 12.54, 14.87, 12.63`
- **Geometry:** Spherical catalog (`~20 deg x 20 deg`), `Log` binning `0.5–100 arcmin`, `20` bins, `bin_slop=angle_slop=0.1` (`tree`) or `0.0` (`exact`), interleaved minima; all backends produced bit-identical `npairs`.

| `N` | Mode | Type | `npairs` | Native 22t (cold / warm) | `fcorr` CPU 22t (cold / warm) | `fcorr` GPU (cold / warm) | GPU vs CPU 22t (warm) | GPU vs Native (warm) | Slices | Max Slice | Peak VRAM |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100,000 | exact | GG | 102,059,543 | 0.33s / 0.29s | 1.09s / 1.07s | 0.90s / 0.82s | 1.31x | 0.35x | 13 | 88.2 ms | 5.0 MiB |
| 100,000 | exact | NG | 204,301,209 | 0.61s / 0.57s | 2.32s / 2.58s | 1.34s / 0.95s | 2.71x | 0.60x | 25 | 247.0 ms | 8.3 MiB |
| 100,000 | exact | NN | 102,059,543 | 0.26s / 0.22s | 0.98s / 1.05s | 0.74s / 0.37s | 2.83x | 0.60x | 13 | 190.6 ms | 4.0 MiB |
| 100,000 | tree | GG | 102,075,793 | 0.16s / 0.12s | 0.43s / 0.44s | 0.39s / 0.31s | 1.45x | 0.40x | 52 | 12.7 ms | 139.3 MiB |
| 100,000 | tree | NG | 204,330,606 | 0.26s / 0.22s | 0.79s / 0.78s | 0.75s / 0.46s | 1.68x | 0.48x | 119 | 16.8 ms | 148.2 MiB |
| 100,000 | tree | NN | 102,075,793 | 0.12s / 0.10s | 0.30s / 0.31s | 0.26s / 0.21s | 1.48x | 0.45x | 53 | 9.5 ms | 137.4 MiB |
| 1,000,000 | tree | GG | 10,204,255,261 | 3.51s / 2.75s | 9.58s / 9.08s | 6.23s / 5.46s | 1.66x | 0.50x | 479 | 56.0 ms | 659.3 MiB |
| 1,000,000 | tree | NG | 20,413,034,799 | 5.66s / 5.91s | 17.19s / 17.31s | 10.70s / 9.95s | 1.74x | 0.59x | 947 | 48.7 ms | 750.7 MiB |
| 1,000,000 | tree | NN | 10,204,255,261 | 2.44s / 2.10s | 7.13s / 6.94s | 3.90s / 3.32s | 2.09x | 0.63x | 479 | 37.6 ms | 643.8 MiB |
| 4,000,000 | tree | GG | 163,268,303,751 | 15.63s / 14.87s | 43.45s / 42.20s | 25.93s / 24.34s | 1.73x | 0.61x | 2165 | 17.7 ms | 1003.6 MiB |
| 4,000,000 | tree | NG | 326,563,519,532 | 29.20s / 26.79s | 81.11s / 80.36s | 43.27s / 40.19s | 2.00x | 0.67x | 4314 | 22.4 ms | 1369.4 MiB |
| 4,000,000 | tree | NN | 163,268,303,751 | 12.25s / 12.35s | 34.49s / 33.80s | 16.95s / 15.66s | 2.16x | 0.79x | 2164 | 29.0 ms | 942.3 MiB |
