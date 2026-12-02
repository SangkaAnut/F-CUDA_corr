# `fcorr` Resume Log

## Current State (2026-12-02)
- **Completed:**
  - Phase 0 (`P0`) — committed on `main` (`d0c315a`), independently verified (`PASS`).
  - Phase 1 (`P1`) — completed on `phase/P1-oracle-harness` and merged locally into `main`, independently verified (`PASS`).
- **Next step:** Start Phase 2 (`P2` on branch `phase/P2-cpu-core`): read `docs/treecorr_spec/00_INDEX.md` and `docs/treecorr_spec/01_*` (2-pt C++ core) and implement `src/core` (Fortran 2018 CPU reference core) + `src/capi`, gated against the 181-case L1 oracle (`oracle/refs/t1` and `tests/compare.py` at `rtol = 1e-12`).

## Decisions Log
- **Gate P1 (2026-12-02):** User approved **Option 1** — accept TreeCorr 1-thread vs 8-thread self-comparison at `rtol = 5e-13` (`0` ties; lead `worst_rel_err = 3.761e-13`, reviewer `worst_rel_err = 3.580e-13`, single-thread determinism `0.000e+00`) while keeping the `1e-12` tolerance for `fcorr` vs TreeCorr unchanged.

## Phase 1 Assets (Merged on `main`)
- [catalogs.py](file:///home/anut/F-CUDA_corr/oracle/catalogs.py) — deterministic synthetic catalogue generator (`PCG64`, low-RAM per-case generation)
- [run_treecorr_l1.py](file:///home/anut/F-CUDA_corr/oracle/run_treecorr_l1.py) — direct `treecorr._treecorr` L1 oracle runner (`1`-thread: `78.46 s`, peak RSS `201.2 MiB`; `8`-thread: `14.73 s`, peak RSS `200.0 MiB`)
- [generate_matrix.py](file:///home/anut/F-CUDA_corr/tests/generate_matrix.py) & [validate_matrix.py](file:///home/anut/F-CUDA_corr/tests/validate_matrix.py) -> [matrix.yaml](file:///home/anut/F-CUDA_corr/tests/matrix.yaml) (`181` cases, `806/806` valid pairwise combinations covered, `42` `kidspipe`, `90` `core_cosmology`, `9` `edge`, `3` `stress`)
- [tie_check_q128.f90](file:///home/anut/F-CUDA_corr/tests/tie_check_q128.f90) — `real(16)` `±4 ulp` boundary-tie helper (compiled to `build/libtie_check_q128.so`)
- [compare.py](file:///home/anut/F-CUDA_corr/tests/compare.py) & [test_compare.py](file:///home/anut/F-CUDA_corr/tests/unit/test_compare.py) (`5/5` unit tests pass)
- Reports: [REPORT_P1_oracle_harness.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P1_oracle_harness.md), [REPORT_P1_oracle_harness.json](file:///home/anut/F-CUDA_corr/reports/REPORT_P1_oracle_harness.json), [p1_self_compare.json](file:///home/anut/F-CUDA_corr/reports/p1_self_compare.json)
- Local untracked oracle outputs: `oracle/refs/t1/` (`1.7 MiB`, 1-thread) and `build/oracle_t8/` (8-thread; rebuildable anytime via `oracle/run_treecorr_l1.py`).

## Verified Environment & Memory Optimization Notes
- **Always source [fcorr_env.sh](file:///home/anut/F-CUDA_corr/env/fcorr_env.sh)** in build/test commands (places `.toolchain/hpc_sdk/.../compilers/bin` and `.venv/bin` on `PATH`; prepends `/usr/lib/wsl/lib` and `/usr/lib/wsl/drivers/nvhm.inf_amd64_fc65fff9472a8323` to `LD_LIBRARY_PATH` to prevent `/usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.580.178.04` shadowing; sets `OMPI_MCA_btl=self,vader`).
- **NVHPC:** `26.9-0` (`cuda_13.3`) in `.toolchain/hpc_sdk` (`15 GiB`); **Python:** `3.12.16` in `.venv` (`683 MiB`); **Free disk:** `847 GiB` on `/dev/sdd`.
- **Memory budget:** Host has `15 GiB` RAM + `4 GiB` swap; RTX 4060 Laptop has `8188 MiB` VRAM. Keep parallel builds capped (`-j 4`–`8`), free temporary fields between cases, and design P2–P9 with compact SoA `float32` cell storage, bounded chunked GPU frontiers, and explicit device cache eviction.
- **Note after reboot/restart:** Check that `build/libtie_check_q128.so` exists (recompile with `gfortran-15 -O2 -ffp-contract=off -fPIC -shared tests/tie_check_q128.f90 -o build/libtie_check_q128.so` if missing) and regenerate `oracle/refs/t1` / `build/oracle_t8` if `build/` was cleaned.
