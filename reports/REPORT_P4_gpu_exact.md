# Phase 4 Report — GPU Exact Mode (Core Cosmology Subset, 2-pt)

- **Date:** 2026-12-02
- **Branch:** `phase/P4-gpu-exact-subset`
- **GPU Target:** NVIDIA GeForce RTX 4060 Laptop (`sm_89`, `-cuda -gpu=cc89,nofma,rdc`)
- **Reviewer Verdict:** `PASS` (independent clean rebuild `all` + `gpu` + `test_fortran`, `13/13` unit tests, `33/33` GPU vs TreeCorr `<= 3.747e-13` and `33/33` GPU vs CPU `<= 4.006e-14` with `0` ties, `max_slice_ms = 48.17 ms`, `peak_vram = 12.29 MiB`)

## Summary

- Implemented CUDA Fortran device cache & exact-mode bucket builder in [src/cuda/fcd_device.cuf](file:///home/anut/F-CUDA_corr/src/cuda/fcd_device.cuf), deterministic two-tier reduction (Tier 1 per-block shared histograms <= 32 KiB, Tier 2 persistent-block global workspace <= 64 MiB + ordered reduction kernel) in [src/cuda/fcd_reduce.cuf](file:///home/anut/F-CUDA_corr/src/cuda/fcd_reduce.cuf), and streaming bucket-pair GPU exact engine in [src/cuda/fcd_exact2.cuf](file:///home/anut/F-CUDA_corr/src/cuda/fcd_exact2.cuf).
- Refactored metric inner helpers to raw scalar `attributes(host,device) pure` entry points in [src/core/fc_metric.F90](file:///home/anut/F-CUDA_corr/src/core/fc_metric.F90), added `pure` to `FC_PURE_HD` across dual `.F90` modules while preserving host `libm` `c_sincos` in [src/core/fc_position.F90](file:///home/anut/F-CUDA_corr/src/core/fc_position.F90), renamed C ABI source to [src/capi/fc_capi.F90](file:///home/anut/F-CUDA_corr/src/capi/fc_capi.F90) with `#ifdef _CUDA` exact-subset dispatch (`{Euclidean, Arc} x {Log, Linear}`) and `fc_gpu_reset_stats`/`fc_gpu_get_stats` ([include/fcorr.h](file:///home/anut/F-CUDA_corr/include/fcorr.h)), and added `gpu` target to [Makefile](file:///home/anut/F-CUDA_corr/Makefile).
- Updated [python/fcorr/backend.py](file:///home/anut/F-CUDA_corr/python/fcorr/backend.py) (`device='gpu'` -> `build/libfcorr_gpu.so`) and [tests/run_fcorr_l1.py](file:///home/anut/F-CUDA_corr/tests/run_fcorr_l1.py) (`--exact-only`, `--gpu-stats`, `--summary-json`).

## Gate P4 Verification

- **Unit tests (`pytest -v tests/unit/`):** **13 passed, 0 failed** (including `test_gpu_backend_install_and_exact_parity`).
- **GPU vs TreeCorr Oracle (`oracle/refs/t1`, `--cand-subset --rtol 1e-12`):** **33/33 PASS**, `0` boundary ties (`npairs` bit-identical), worst relative error **`3.747e-13`**.
- **GPU vs fcorr CPU Core (`reports/p4_cpu_exact`, `--rtol 1e-13`):** **33/33 PASS**, `0` boundary ties, worst relative error **`4.599e-14`**.
- **Launch Slicing & Memory:** Every case executed on GPU (`gpu_calls = 1`). Total GPU 33-case wall time **`3.46s`** (vs `2.99s` on 8-thread CPU), max single kernel slice **`28.51 ms`** (`< 500 ms` WDDM budget), peak device VRAM **`12.29 MiB`** (`12885380` B on `stress_100k_1000bin_sph_euc_gg_exact`, which ran in `0.521s` on GPU vs `1.989s` on 8-thread CPU).

### Telemetry Highlight Cases

| Case | `npairs` | GPU Wall (s) | Slices | Max Slice (ms) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|
| `kp_euclidean_gg_auto_exact_zero_slop` | 1,070,266 | 0.702 | 12 | 4.92 | 0.65 |
| `kp_arc_gg_auto_exact_zero_slop` | 1,070,767 | 0.059 | 12 | 3.44 | 0.65 |
| `pw_007_3d_arc_linear_gg` | 541,145 | 0.090 | 15 | 4.17 | 0.62 |
| `edge_spherical_poles_antipodal_rawrap` | 961,048 | 0.059 | 14 | 4.25 | 0.65 |
| `stress_100k_1000bin_sph_euc_gg_exact` | 144,158,701 | 0.521 | 17 | 28.51 | 12.29 |
