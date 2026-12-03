# `fcorr` Project Status

Legend: `[ ]` pending, `[~]` in progress, `[x]` gate passed, `[!]` blocked.

| Phase | Scope | Status | Gate Result | Report |
|---|---|---|---|---|
| P0 | Toolchain and environment (User Gate U0 approved) | `[x]` | PASS (all 5 smoke tests + TreeCorr 5.1.4 baseline) | [REPORT_P0_toolchain_and_env.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P0_toolchain_and_env.md) |
| P1 | Oracle harness and 2-pt test matrix | `[x]` | PASS (`181/181` at `rtol = 5e-13`, `0` ties, Option 1 approved; reviewer PASS) | [REPORT_P1_oracle_harness.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P1_oracle_harness.md) |
| P2 | Fortran CPU reference core (2-pt) | `[x]` | PASS (`181/181` on `gfortran-15` 1t/8t and `nvfortran` 8t, `0` ties, `<= 4.28e-13`, Option 2 approved; reviewer PASS) | [REPORT_P2_cpu_core.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P2_cpu_core.md) |
| P3 | `_treecorr` drop-in backend on CPU core (User Gate U1) | `[x]` | PASS (`206/221` 2-pt tests, `15` U1-allowlisted offline/3-pt, `12/12` unit; `31/31` `gfortran`/`nvfortran` spot-checks; reviewer PASS) | [REPORT_P3_python_backend.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P3_python_backend.md) |
| P4 | GPU exact mode, core cosmology subset (2-pt) | `[x]` | PASS (`33/33` GPU vs TreeCorr `<= 3.75e-13`, GPU vs CPU `<= 4.60e-14`, `0` ties, max slice `28.51 ms` / rev `48.17 ms`, `12.29 MiB` VRAM; reviewer PASS) | [REPORT_P4_gpu_exact.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P4_gpu_exact.md) |
| P5 | GPU tree mode, core cosmology subset & perf review (User Gate U2) | `[x]` | PASS (`57/57` GPU vs TreeCorr `<= 2.71e-13`, GPU vs CPU `<= 9.73e-14`, `0` ties; U2 Option 1 approved; `1.7–2.2x` vs CPU 22t; reviewer PASS) | [REPORT_P5_gpu_tree_and_perf.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P5_gpu_tree_and_perf.md) |
| P6 | Complete 2-pt GPU coverage and L2 Python backend on GPU | `[x]` | PASS (`181/181` L1 vs TreeCorr `<= 3.757e-13` & CPU `<= 4.928e-14`, `0` ties, `max_slice 11.24 ms`; `14/14` unit; `188/221` GPU L2 with `15` U1 + `18` `atomicAdd ==` repeatability `<= 8.578e-14`, `0` unallowlisted; 2-rank MPI PASS; reviewer PASS) | [REPORT_P6_gpu_full_2pt.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P6_gpu_full_2pt.md) |
| P7 | `fcorr2` executable | `[x]` | PASS (`96/96` L3 configs / `98` outputs in `215.55s`, `<= 4.374e-13` vs `corr2`, `0` npairs diffs, `14/14` unit + `test_fortran`; reviewer PASS) | [REPORT_P7_fcorr2.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P7_fcorr2.md) |
| P8 | Real-data acceptance (kidspipe DR5) and performance | `[x]` | PASS (`c00_00` `85.86B` `<= 1.008e-13` & `c00_01` `15.04B` `<= 1.050e-13`, `0` boundary ties, `0/1000` bins diff; GPU `2.26x` vs `fcorr` CPU 22t on `c00_01`, `14/14` unit; reviewer PASS) | [REPORT_P8_kidspipe.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P8_kidspipe.md) |
| P9 | 3-point correlations (User Gate U3 approved: Option 1) | `[x]` | PASS (`121/121` L1 `<= 1.86e-14` CPU / `<= 1.83e-14` GPU / `<= 5.90e-15` GPU vs CPU, `0` ties; `128/130` CPU & GPU L2 + `5/5` mixed + 2-rank MPI+GPU; `50/50` `fcorr3` & `96/96` `fcorr2` L3 configs; `16/16` unit; reviewer PASS) | [REPORT_P9_three_point.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P9_three_point.md) |
| P10 | Documentation and release | `[ ]` | — | — |
