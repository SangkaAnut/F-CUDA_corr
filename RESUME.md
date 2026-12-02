# `fcorr` Resume Log

## Current State (2026-12-02)
- **Completed:** Phase 0 (`P0`) — committed on `main` (`d0c315a`), independently verified (`PASS`).
- **In Progress:** Phase 1 (`P1`) on branch `phase/P1-oracle-harness` — **stopped at Gate P1 awaiting user decision** before running independent P1 reviewer and merging to `main`.
- **Next step:** Resolve Gate P1 per user choice (Option 1: accept `rtol = 5e-13` for TreeCorr 1-vs-8-thread self-comparison while keeping `1e-12` for `fcorr` vs TreeCorr; or Option 2: add spatially correlated signal in [catalogs.py](file:///home/anut/F-CUDA_corr/oracle/catalogs.py) and handle the `2.42e9`-pair stress drift), re-run Gate P1, invoke independent P1 reviewer, write `reports/REPORT_P1_oracle_harness.{md,json}`, merge `phase/P1-oracle-harness` into `main`, and start Phase 2.

## Phase 1 Assets Created on `phase/P1-oracle-harness`
- [catalogs.py](file:///home/anut/F-CUDA_corr/oracle/catalogs.py) — deterministic synthetic catalogue generator (`PCG64`, low-RAM per-case generation)
- [run_treecorr_l1.py](file:///home/anut/F-CUDA_corr/oracle/run_treecorr_l1.py) — direct `treecorr._treecorr` L1 oracle runner (`1`-thread: `78.46 s`, peak RSS `201.2 MiB`; `8`-thread: `14.73 s`, peak RSS `199.9 MiB`)
- [generate_matrix.py](file:///home/anut/F-CUDA_corr/tests/generate_matrix.py) & [validate_matrix.py](file:///home/anut/F-CUDA_corr/tests/validate_matrix.py) -> [matrix.yaml](file:///home/anut/F-CUDA_corr/tests/matrix.yaml) (`181` cases, `806/806` valid pairwise combinations covered, `42` `kidspipe`, `90` `core_cosmology`, `9` `edge`, `3` `stress`)
- [tie_check_q128.f90](file:///home/anut/F-CUDA_corr/tests/tie_check_q128.f90) — `real(16)` `±4 ulp` boundary-tie helper (compiled to `build/libtie_check_q128.so`)
- [compare.py](file:///home/anut/F-CUDA_corr/tests/compare.py) & [test_compare.py](file:///home/anut/F-CUDA_corr/tests/unit/test_compare.py) (`5/5` unit tests pass in `0.16 s`)
- Local untracked oracle outputs: `oracle/refs/t1/` (`1.7 MiB`, 1-thread) and `build/oracle_t8/` (8-thread; rebuildable anytime via `oracle/run_treecorr_l1.py`).

## Gate P1 Measured Numbers (`oracle/refs/t1` vs `build/oracle_t8`, `--rtol 1e-13 --max-ties 0`)
- **`npairs`:** `181/181` exact match (`total_ties = 0`).
- **Float accumulators at `1e-13`:** `174/181` passed; `7/181` exceeded `1e-13` (all `181/181` pass at `<= 3.761e-13 < 1e-12`):
  - `kp_arc_gg_cross_exact_zero_slop` (`2,143,174` pairs): `xi0 rel = 1.867e-13` (`max|weight|=1.256e6`, `max|xi0|=47.60`)
  - `kp_arc_ng_cross_exact_zero_slop` (`2,157,069` pairs): `xi0 rel = 3.761e-13` (`max|weight|=1.279e6`, `max|xi0|=333.4`)
  - `pw_092_flat_periodic_log_ng` (`2,540,184` pairs): `xi0 rel = 1.984e-13` (`max|weight|=1.032e6`, `max|xi0|=433.5`)
  - `pw_095_flat_periodic_log_nt` (`2,538,909` pairs): `xi0 rel = 1.150e-13` (`max|weight|=1.031e6`, `max|xi0|=103.4`)
  - `pw_113_3d_rlens_log_tt` (`3,700,286` pairs): `xi1 rel = 1.013e-13` (`max|weight|=7.788e5`, `max|xi0|=64.70`)
  - `stress_100k_1000bin_sph_euc_gg_exact` (`144,158,701` pairs): `xi0 rel = 1.012e-13` (`max|weight|=1.360e6`, `max|xi0|=226.6`)
  - `stress_100k_1000bin_sph_euc_gg_tree` (`2,424,446,526` pairs): `weight = 2.719e-13`, `meanr = 2.426e-13`, `meanlogr = 2.245e-13`, `xi0 = 1.760e-13`, `xi1 = 1.706e-13`, `xi2 = 1.240e-13`, `xi3 = 2.038e-13`

## Verified Environment & Memory Optimization Notes
- **Always source [fcorr_env.sh](file:///home/anut/F-CUDA_corr/env/fcorr_env.sh)** in build/test commands (places `.toolchain/hpc_sdk/.../compilers/bin` and `.venv/bin` on `PATH`; prepends `/usr/lib/wsl/lib` and `/usr/lib/wsl/drivers/nvhm.inf_amd64_fc65fff9472a8323` to `LD_LIBRARY_PATH` to prevent `/usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.580.178.04` shadowing; sets `OMPI_MCA_btl=self,vader`).
- **NVHPC:** `26.9-0` (`cuda_13.3`) in `.toolchain/hpc_sdk` (`15 GiB`); **Python:** `3.12.16` in `.venv` (`683 MiB`); **Free disk:** `847 GiB` on `/dev/sdd`.
- **Memory budget:** Host has `15 GiB` RAM + `4 GiB` swap; RTX 4060 Laptop has `8188 MiB` VRAM. Keep parallel builds capped (`-j 4`–`8`), free temporary fields between cases, and design P2–P9 with compact SoA `float32` cell storage, bounded chunked GPU frontiers, and explicit device cache eviction.
- **Note after reboot/restart:** Check that `build/libtie_check_q128.so` exists (recompile with `gfortran-15 -O2 -ffp-contract=off -fPIC -shared tests/tie_check_q128.f90 -o build/libtie_check_q128.so` if missing) and regenerate `oracle/refs/t1` / `build/oracle_t8` if `build/` was cleaned.
