# Phase 10 Report — Documentation, Final Regression & Release Closeout

- **Date:** 2026-12-04
- **Branch:** `main` (merged `--ff-only` from `phase/P10-docs-and-release`)
- **Reviewer Verdict:** `PASS` — independent `P10 Gate Reviewer` (`fad12770`, zero blocking or minor findings).

## Summary

Completed final release documentation and verification across the entire `fcorr` repository (`P0`–`P10` complete):

1. **[README.md](file:///home/anut/F-CUDA_corr/README.md):** Architecture overview across all 21 2-pt and 21 3-pt correlators, 3 coordinate systems, and 6 metrics; quickstart build/Python/CLI instructions; repository map; P0–P9 gate summary; and TreeCorr 2-clause BSD licence & attribution notice ([TreeCorr_LICENSE](file:///home/anut/F-CUDA_corr/reference/TreeCorr-5.1.4/TreeCorr_LICENSE)).
2. **[USAGE.md](file:///home/anut/F-CUDA_corr/docs/USAGE.md):** Complete developer and user guide covering `env/fcorr_env.sh`, Makefile targets, programmatic `fcorr.install()` and zero-code `FCORR_BACKEND` activation, standalone `fcorr2` / `fcorr3` flags and output formats (ASCII/FITS), MPI + GPU patch workflows, `< 500 ms` WDDM GPU slice budgeting and `fc_gpu_get_stats` telemetry, `fc_fix_upstream_quirks`, and reproducible L1/L3 verification commands.
3. **[EQUIVALENCE.md](file:///home/anut/F-CUDA_corr/docs/EQUIVALENCE.md):** Quantitative gate ledger (`P0`–`P9`), verified host/GPU/compiler toolchain versions and flags, all 8 documented upstream TreeCorr 5.1.4 quirks ([UPSTREAM_QUIRKS.md](file:///home/anut/F-CUDA_corr/docs/UPSTREAM_QUIRKS.md)), approved L2 allowlists, and documented L3 derived-integral / `LogSAS` `toSAS()` Fourier tolerance rules.
4. **Status & Handoff Tracking:** Marked all phases `P0`–`P10` `[x]` in [STATUS.md](file:///home/anut/F-CUDA_corr/STATUS.md) and finalized [RESUME.md](file:///home/anut/F-CUDA_corr/RESUME.md) and [HANDOFF_PROMPT.md](file:///home/anut/F-CUDA_corr/HANDOFF_PROMPT.md).

## Final Regression Smoke Verification

- **`make -j 4 all gpu fcorr2 fcorr3 test_fortran`:** Clean full rebuild & link (`libfcorr_cpu_gfortran.so`, `libfcorr_cpu_nvfortran.so`, `libfcorr_gpu.so`, `fcorr2{,_cpu,_gpu}`, `fcorr3{,_cpu,_gpu}`); all 6 Fortran core test binaries (`test_tree_core`, `test_corr2_core`, `test_corr3_core` across `gfortran-15` and `nvfortran`) PASS.
- **`pytest -v tests/unit/`:** **16 passed, 0 failed** in `1.85 s`.
- **`reference/TreeCorr-5.1.4/`:** Untouched (`git status --short reference/TreeCorr-5.1.4/` clean).
