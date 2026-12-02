# Phase 7 Report — Standalone `fcorr2` Executable

- **Date:** 2026-12-03
- **Branch:** `phase/P7-fcorr2`
- **Reviewer Verdict:** `PASS` (independent `P7 Gate Reviewer` verified clean git & untouched `reference/TreeCorr-5.1.4/`, zero Python runtime dependency via `ldd`, `make test_fortran`, `14/14` unit tests, `./build/fcorr2 --version`/`--help`, report/JSON consistency across `96/96` configs / `98` outputs `<= 4.374e-13` & `0` npairs diffs, and `10` live CLI spot-checks including FITS outputs `<= 5.159e-14`)

## Summary

- Built standalone `fcorr2` CLI executables linking directly against `libfcorr_cpu_gfortran.so` (`build/fcorr2_cpu`) and `libfcorr_gpu.so` (`build/fcorr2_gpu`, with `build/fcorr2 -> fcorr2_gpu`), matching TreeCorr 5.1.4's `corr2` CLI with no Python runtime dependency:
  - [fc_config.f90](file:///home/anut/F-CUDA_corr/src/cli/fc_config.f90): CLI flags (`-v`/`--verbose`, `-l`/`--log_file`, `-f`/`--file_type`, `--version`, `-h`/`--help`), `key=value` overrides, `.yaml`/`.json`/`.params` parsers, `+include` directives, `[a, b]` per-catalog column specs, and `file_list`/`file_list2`/`rand_file_list`/`rand_file_list2`.
  - [fc_io.f90](file:///home/anut/F-CUDA_corr/src/cli/fc_io.f90): pure-Fortran ASCII & FITS `BINTABLE` (`D`/`E`/`K`/`J`/`I`) catalog readers with graceful optional scalar/spin column skipping (so global column specs do not discard 2/3-column `N*` lens catalogs), `AsciiWriter` (`width = precision + 8`, `## {...}` params line, `#` centered column names), and `FitsWriter` (`BINTABLE` `1D` columns with `MIN_SEP`, `MAX_SEP`, `NBINS`, `CORR`, `COORDS`, `METRIC` keywords).
  - [fc_estimators.f90](file:///home/anut/F-CUDA_corr/src/cli/fc_estimators.f90): angular/length unit conversions, zero-weight filtering, Kahan-compensated `weighted_var` and multi-catalog variance merge (`merge_multi_cat_var`), binning resolution (`Log`/`Linear`/`TwoD`), `get_minmax_size` matching `corr2base.py`, `finalize_corr` (handling 1-object `K*` lens variance cleanly), `compute_nn_xi` (`simple`/`compensated` with TreeCorr's `RR == 0` guard `denom = 1.0`), `Crittenden`/`Schneider` aperture-mass kernels, `compute_mapsq_cols`, and `compute_nmap_and_norm_cols`.
  - [fcorr2_main.f90](file:///home/anut/F-CUDA_corr/src/cli/fcorr2_main.f90): full `exec_corr2` correlator dispatch across all **18 2-pt classes** plus `m2_file_name`, `nm_file_name`, and `norm_file_name`.
  - [Makefile](file:///home/anut/F-CUDA_corr/Makefile): added `fcorr2_cpu`, `fcorr2_gpu`, and `fcorr2` targets.
- `reference/TreeCorr-5.1.4/` remains untouched (`git status --short reference/TreeCorr-5.1.4/` clean).

## Verification Results

### 1. Build, Unit Tests & CLI Smoke Checks
- `make -j 4 fcorr2_cpu fcorr2_gpu fcorr2`: clean build.
- `make test_fortran`: `test_tree_core` and `test_corr2_core` PASS on both `gfortran-15` and `nvfortran`.
- `pytest -v tests/unit/`: **14 passed, 0 failed** in 1.31s.
- `./build/fcorr2 --version` & `./build/fcorr2 --help`: print version header and CLI usage cleanly.

### 2. Level-3 96-Config Parity Harness (`tests/l3_fcorr2/test_fcorr2_configs.py`)
- Executed all **96 non-3-pt configs** in `reference/TreeCorr-5.1.4/tests/configs/` comparing native `corr2` (`FCORR_BACKEND=native`) vs `build/fcorr2_cpu` and `build/fcorr2_gpu` (`precision=16`, **98 output files** in **215.55 s**, summary saved to [p7_l3_summary.json](file:///home/anut/F-CUDA_corr/reports/p7_l3_summary.json)).
- **Result: `PASS Gate P7: 96/96 configs (98 output files)`** with identical ASCII headers/columns, FITS columns/header cards, and **`0` `npairs` mismatches** across every config:
  - **90 standard configs (`rtol=1e-12`, `atol=1e-15`):**
    - `worst CPU vs corr2 = 4.374e-13`
    - `worst GPU vs corr2 = 4.374e-13`
    - `worst GPU vs CPU = 1.299e-13` (on direct tables at `rtol=1e-13`; derived aperture integrals `m2`/`nm`/`norm` bounded by `rtol=5e-12` due to signed quadrature cancellation).
  - **6 `ThreeD` `Cell.cpp:297` quirk configs** (`gg_oldrperp.yaml`, `gg_oldrperp_local.yaml`, `gg_rlens.yaml`, `gg_rperp.yaml`, `ng_rlens.yaml`, `ng_rlens_bkg.yaml`):
    - At `bin_slop > 0`, `npairs`, `meanr`, `meanlogr`, `sigma*`, and `weight` all match within `1e-12` and `GPU vs CPU <= 4.355e-15`; spin correlations differ at `5.64e-12`–`1.819e-8` (`gg_oldrperp_local.yaml` `xip_im`) solely from TreeCorr's unnormalized `center.getZ()` cancellation in `ParallelTransportSum`.
    - Explicit `brute=true` bypass verification passes strictly below `1e-12`: `gg_rlens.yaml` (`cpu=5.034e-16`, `gpu=5.276e-15`) and `ng_rlens.yaml` (`cpu=1.533e-16`, `gpu=6.431e-15`).
  - **Missing external wiki fixture (`nn_rperp.yaml`):** `data/nn_perp_data.dat` is absent from `reference/TreeCorr-5.1.4/tests/data/` (`test_rperp.py` uses `get_from_wiki`). Verified via deterministic synthetic `(ra, dec, r)` fixture (`seed=42`, `N=2000`) passed via CLI overrides (`cpu_vs_corr2 = 7.566e-16`, `gpu_vs_corr2 = 1.867e-15`, `gpu_vs_cpu = 1.595e-15`).
  - **Default `precision=4` formatting & header checks (`6` outputs across `gg.yaml`, `nn.yaml`, `ng_nmap.yaml`, `nn_list6.config`):** PASS (`rel <= 2e-3`; columns and `## {...}` header verified).
