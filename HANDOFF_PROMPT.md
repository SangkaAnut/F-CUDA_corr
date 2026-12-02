# `fcorr` Session Review & Handoff Prompt

## 1. Session Review (2026-12-02)

### Completed: Phase 0 (`P0`) — Merged on `main` (`d0c315a`)
- **Toolchain & Environment:** Installed NVIDIA HPC SDK `26.9-0` (`cuda_13.3`) workspace-locally into `.toolchain/hpc_sdk` (`15 GiB`, staging tarball deleted) and provisioned standalone Python `3.12.16` + `.venv` (`683 MiB`) with `treecorr==5.1.4`, `numpy==2.5.5`, `scipy==1.18.1`, `fitsio==1.4.2`, `pandas==3.1.2`, `mockmpi==0.8.3`, `pyarrow==26.0.1`, `h5py==3.16.0`, `halotools==0.9.5`, `mpi4py==4.1.2`, and `pytest==9.2.0`. Remaining disk space on `/dev/sdd`: `847 GiB` of `1007 GiB`.
- **WSL2 JIT Shadowing Fix:** Diagnosed a `SIGSEGV` in `cudaGetDeviceCount` caused by `/usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.1` (`580.178.04`) shadowing the `610.91` library in `/usr/lib/wsl/drivers/nvhm.inf_amd64_fc65fff9472a8323/`. Fixed in [env/fcorr_env.sh](file:///home/anut/F-CUDA_corr/env/fcorr_env.sh).
- **Smoke Tests & TreeCorr Baseline:** All 5 sandboxed smoke tests in [tests/smoke/run_smoke.sh](file:///home/anut/F-CUDA_corr/tests/smoke/run_smoke.sh) passed (including the `3.3–3.4 s` WDDM watchdog probe completing with `istat=0`, bit-identical `gfortran-15`/`nvfortran` dual-compiler math, `ctypes` shared library, and 2-rank `mpirun`). TreeCorr 5.1.4 native `pytest` baseline recorded (`339/351` passing with `fcorr_env.sh`; `11` offline `get_from_wiki` HTTP 403 failures; `1` stochastic 3-pt jackknife variance fluctuation; `test_mpi.py`/`test_mpi3pt.py` excluded due to offline `mock_mpiexec` barrier deadlock before `Aardvark.fit`). Independent P0 reviewer returned **PASS**. See [REPORT_P0_toolchain_and_env.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P0_toolchain_and_env.md).

### In Progress: Phase 1 (`P1`) — WIP Checkpoint on `phase/P1-oracle-harness`
- **Built & Validated:**
  - [oracle/catalogs.py](file:///home/anut/F-CUDA_corr/oracle/catalogs.py), [oracle/run_treecorr_l1.py](file:///home/anut/F-CUDA_corr/oracle/run_treecorr_l1.py)
  - [tests/generate_matrix.py](file:///home/anut/F-CUDA_corr/tests/generate_matrix.py), [tests/validate_matrix.py](file:///home/anut/F-CUDA_corr/tests/validate_matrix.py), [tests/matrix.yaml](file:///home/anut/F-CUDA_corr/tests/matrix.yaml) (`181` cases, `806/806` valid pairwise combinations, `42` `kidspipe`, `90` `core_cosmology`, `9` `edge`, `3` `stress`)
  - [tests/tie_check_q128.f90](file:///home/anut/F-CUDA_corr/tests/tie_check_q128.f90), [tests/compare.py](file:///home/anut/F-CUDA_corr/tests/compare.py), [tests/unit/test_compare.py](file:///home/anut/F-CUDA_corr/tests/unit/test_compare.py) (`5/5` unit tests pass)
- **Measured Gate P1 (`1`-thread `78.46 s` / `201.2 MiB` RSS vs `8`-thread `14.73 s` / `199.9 MiB` RSS):**
  - `npairs`: `181/181` exact match (`0` ties).
  - Float accumulators: `174/181 <= 1e-13`, `7/181` between `1.012e-13` and `3.761e-13` (all `181/181 <= 3.761e-13 < 1e-12`):
    - 6 cases from zero-mean uncorrelated noise cancellation in `xi0`/`xi1` (`kp_arc_gg_cross_exact_zero_slop`, `kp_arc_ng_cross_exact_zero_slop`, `pw_092_flat_periodic_log_ng`, `pw_095_flat_periodic_log_nt`, `pw_113_3d_rlens_log_tt`, `stress_100k_1000bin_sph_euc_gg_exact`).
    - 1 stress case (`stress_100k_1000bin_sph_euc_gg_tree`, `2.42e9` pairs) with `weight` rel diff `2.719e-13` due to OpenMP summation order.
- **Open Decision Before Closing P1:**
  - Option 1: Accept Gate P1 at `rtol = 5e-13` (keeping `0` ties and keeping `1e-12` for `fcorr` vs TreeCorr).
  - Option 2: Add a spatially correlated signal component to [oracle/catalogs.py](file:///home/anut/F-CUDA_corr/oracle/catalogs.py) and handle the `2.42e9`-pair `stress` OpenMP drift separately.

---

## 2. Paste-Ready Handoff Prompt (Next Session)

````text
You are the lead engineering agent for `fcorr` in `/home/anut/F-CUDA_corr/`, continuing from a saved WIP checkpoint. Read `MASTER_PLAN_PROMPT.md`, `STATUS.md`, `RESUME.md`, and `HANDOFF_PROMPT.md` first, and verify `git branch` and `git status --short`.

User standing requirement: **optimise memory usage** throughout (15 GiB host RAM + 4 GiB swap; 8188 MiB GPU VRAM on RTX 4060 Laptop):
- Cap parallel builds (`-j 4`–`8`), release temporary arrays/fields between cases, use compact SoA `float32` cell storage and a single index permutation array in the Fortran CPU core, and use bounded chunked GPU frontiers + two-tier shared/global workspace reductions + VRAM-budgeted per-handle device caching with eviction in CUDA Fortran.

Immediate tasks to resume Phase 1 (currently on branch `phase/P1-oracle-harness`, stopped at Gate P1):
1. Ask the user to confirm Gate P1's choice (unless they already stated it in the opening message):
   - Option 1 (recommended): accept Gate P1 self-comparison (`TreeCorr 1 vs 8 threads`) at `rtol = 5e-13` with `0` ties (keeping `1e-12` for `fcorr` vs TreeCorr unchanged); or
   - Option 2: add a spatially correlated signal component in `oracle/catalogs.py` to eliminate zero-mean spin cancellation and address `stress_100k_1000bin_sph_euc_gg_tree` (`2.719e-13` on `2.42e9` pairs).
2. Recompile `build/libtie_check_q128.so` if missing (`source env/fcorr_env.sh` first in all build/test commands), re-run Gate P1 (`oracle/run_treecorr_l1.py` 1 vs 8 threads + `tests/compare.py`), have an independent reviewer subagent (`TypeName: "self"`, `Model: "inherit"`) verify Gate P1 from scratch, write `reports/REPORT_P1_oracle_harness.{md,json}`, update `STATUS.md` (`P1 [x]`) and `RESUME.md`, and merge `phase/P1-oracle-harness` into `main` locally.
3. Proceed through `MASTER_PLAN_PROMPT.md` Phase 2 (`src/core` CPU reference core) and onward, stopping at user gates (`U1`, `U2`, `U3`) and any hard numerical gate miss.
````
