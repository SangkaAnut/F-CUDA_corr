# Phase 8 Report — Real-Data Acceptance (kidspipe DR5) & Performance

- **Date:** 2026-12-03
- **Branch:** `phase/P8-kidspipe`
- **Reviewer Verdict:** `PASS` (independent `P8 Gate Reviewer` verified untouched `kidspipe`/`kidspipe_sync`/`reference/TreeCorr-5.1.4/`, clean git, `make test_fortran`, `14/14` unit tests, report/JSON consistency, and live `c00_01` GPU spot-check: `0` ties, `0/1000` bins differing, `worst_rel = 1.045e-13`, `process_s = 90.759 s`, `max_slice_ms = 13.989 ms`, `peak_vram_mb = 332.994`)

## Summary

- Reproduced `kidspipe`'s exact quantile RA strip chunking (`chunk_masks(ra, 16)`) from read-only `<kidspipe>/dr5_work/bin5.npz` (`5,960,461` galaxies; `c0 = 372,529`, `c1 = 372,529`) and validated `fcorr` against TreeCorr 5.1.4's saved DR5 reference chunks `Bin6_Bin6/c00_00.npz` (self-cross `gg.process(cat0, cat0)`, `85,863,517,312` ordered pairs) and `Bin6_Bin6/c00_01.npz` (cross `gg.process(cat0, cat1)`, `15,041,076,529` pairs) using `GG`, `spherical`, `Euclidean` chord metric, `bin_slop=0.0`, `angle_slop=0.0`, and `nbins=1000` log bins over `2–300 arcmin` (exercising GPU Tier-2 `64`-block persistent global reduction).
- Neither `<kidspipe>/` (the `kidspipe` checkout) nor `<kidspipe-sync>/` (the synced DR5 work tree, `kidspipe_sync`) nor `reference/TreeCorr-5.1.4/` was modified.

## Gate P8 Parity Results (`<= 1e-12` §2 Peak-Normalized Tolerance, `0` Boundary Ties)

| Chunk | Backend | Ordered Pairs | Ties (`sum\|dn\|/2`) | Bins Diff | `r_nom` rel | `meanr` rel | `weight` rel | `xip` rel | `xim` rel | `xip_im` | `xim_im` rel | `varxi` rel | §2 Worst Rel | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `c00_00` (`cat0 x cat0`) | `fcorr` GPU | `85,863,517,312` | `0` | `0/1000` | `0.0` | `9.969e-14` | `1.008e-13` | `7.165e-15` | `6.460e-14` | `7.666e-18` (abs) | `7.203e-14` | `1.441e-15` | `1.008e-13` | **PASS** |
| `c00_01` (`cat0 x cat1`) | `fcorr` GPU | `15,041,076,529` | `0` | `0/1000` | `0.0` | `6.760e-14` | `3.862e-14` | `5.728e-16` | `1.050e-13` | `6.682e-16` (rel) | `7.736e-14` | `3.957e-16` | `1.050e-13` | **PASS** |
| `c00_01` (`cat0 x cat1`) | `fcorr` CPU (22t) | `15,041,076,529` | `0` | `0/1000` | `0.0` | `6.969e-14` | `3.910e-14` | `4.296e-16` | `1.049e-13` | `5.728e-16` (rel) | `7.736e-14` | `2.968e-16` | `1.049e-13` | **PASS** |
| `c00_01` (`cat0 x cat1`) | Native TreeCorr (22t) | `15,041,076,529` | `0` | `0/1000` | `0.0` | `3.931e-14` | `3.016e-14` | `3.819e-16` | `3.285e-16` | `4.773e-16` (rel) | `4.106e-16` | `1.979e-16` | `3.931e-14` | **PASS** |

*(Note: Individual narrow `nbins=1000` bins cross zero down to `9.675e-7` vs peak `3.544e-2`, so per-bin ratio noise against the saved `.npz` is `5.714e-12` even for native TreeCorr 22t re-run vs `2.280e-12` GPU and `2.081e-12` `fcorr` CPU.)*

## Honest Performance & Telemetry Comparison

| Benchmark | Backend | Wall Time (`process_s`) | Throughput (pairs/s) | Slices | Max Slice (ms) | Peak VRAM (MiB) | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| `c00_01` (`15.04B`) | `fcorr` CPU (22t) | `207.179 s` | `7.260e7` | — | — | — | Measured live (`bench_p8_kidspipe.py`) |
| `c00_01` (`15.04B`) | `fcorr` GPU | `91.796 s` | `1.639e8` | `13,709` | `11.149` | `332.994` | `2.26x` faster than `fcorr` CPU 22t |
| `c00_01` (`15.04B`) | Native TreeCorr (22t) | `45.714 s` | `3.290e8` | — | — | — | Measured live on same host (faster than `REPORT_02` `58.517 s`) |
| `c00_01` (`15.04B`) | Prompt 02 Numba GPU (warm) | `18.162 s` | `8.282e8` | — | — | — | From `REPORT_02` (`13.7k` launches avoided by Dec-banded grid) |
| `c00_00` (`85.86B`, `cat0 x cat0`) | `fcorr` GPU | `480.257 s` | `1.788e8` | `83,800` | `13.711` | `293.258` | Exact `kidspipe` 2-arg self-cross call |
| `c00_00` (`42.93B`, 1-arg auto) | `fcorr` GPU | `262.969 s` | `1.633e8` | `39,803` | `11.992` | `293.258` | Explored before 2-arg match: `xip 7.165e-15`, `xim 6.531e-14`, `meanr 1.041e-13` (`1.19x` faster than `REPORT_02` TreeCorr 22t `313.701 s`) |
| `c00_00` (`85.86B`) | `REPORT_02` TreeCorr (22t) | `313.701 s` | `2.737e8` | — | — | — | From `REPORT_02_gpu-exact-correlator-and-sharding.md` |
| `c00_00` (`85.86B`) | `REPORT_02` Numba GPU (warm) | `47.787 s` | `1.797e9` | — | — | — | From `REPORT_02` (`exact_gpu.py` specialized tiled grid) |

- **Why `fcorr` GPU is slower than Prompt 02's specialized Dec-banded grid on `bin_slop=0, angle_slop=0` (`nbins=1000`):** As documented in [fcd_frontier2.cuf](../src/cuda/fcd_frontier2.cuf), `bin_slop=0` routes through the general binary-tree frontier engine to maintain strict tree-cell-pair parity for all 6 metrics and 3 bin types, issuing `13,709` host-synchronized slice launches on `c00_01` and `83,800` on `c00_00` (`~5.7–6.7 ms` per slice launch cycle, zero WDDM risk, `max_slice_ms <= 13.71 ms`). In contrast, `REPORT_02`'s `exact_gpu.py` is a single-purpose Dec-banded exact `GG` grid kernel launching ~200 tile batches.

## Regression Verification
- `make test_fortran`: `test_tree_core` and `test_corr2_core` PASS on both `gfortran-15` and `nvfortran`.
- `pytest -v tests/unit/`: **14 passed, 0 failed** in `1.92 s`.
