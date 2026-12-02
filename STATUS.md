# `fcorr` Project Status

Legend: `[ ]` pending, `[~]` in progress, `[x]` gate passed, `[!]` blocked.

| Phase | Scope | Status | Gate Result | Report |
|---|---|---|---|---|
| P0 | Toolchain and environment (User Gate U0 approved) | `[x]` | PASS (all 5 smoke tests + TreeCorr 5.1.4 baseline) | [REPORT_P0_toolchain_and_env.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P0_toolchain_and_env.md) |
| P1 | Oracle harness and 2-pt test matrix | `[~]` | Stopped at Gate P1 for user decision (`181/181` `npairs` exact / `0` ties; `174/181 <= 1e-13`, `7/181` in `1.01e-13..3.76e-13` on 1 vs 8 threads) | — |
| P2 | Fortran CPU reference core (2-pt) | `[ ]` | — | — |
| P3 | `_treecorr` drop-in backend on CPU core (User Gate U1) | `[ ]` | — | — |
| P4 | GPU exact mode, core cosmology subset (2-pt) | `[ ]` | — | — |
| P5 | GPU tree mode, core cosmology subset & perf review (User Gate U2) | `[ ]` | — | — |
| P6 | Complete 2-pt GPU coverage and L2 Python backend on GPU | `[ ]` | — | — |
| P7 | `fcorr2` executable | `[ ]` | — | — |
| P8 | Real-data acceptance (kidspipe DR5) and performance | `[ ]` | — | — |
| P9 | 3-point correlations (User Gate U3) | `[ ]` | — | — |
| P10 | Documentation and release | `[ ]` | — | — |
