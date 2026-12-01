# `fcorr` Resume Log

## Current State (2026-12-02)
- **Completed:** Phase 0 (`P0`) — Toolchain, environment, sandboxed smoke tests, and TreeCorr 5.1.4 baseline.
- **Branch:** `main` (clean local commit after P0).
- **Next step:** Phase 1 (`P1`) — Create `phase/P1-oracle-harness` branch from `main`, read [01_core_2pt.md](file:///home/anut/F-CUDA_corr/docs/treecorr_spec/01_core_2pt.md), build `tests/matrix.yaml`, `oracle/run_treecorr_l1.py`, and `tests/compare.py`, and run Gate P1 (TreeCorr 1 vs 8 threads self-comparison).

## Verified Environment Details
- **NVHPC:** `26.9-0` (`cuda_13.3`) installed in `.toolchain/hpc_sdk` (`15 GiB`). Native `localrc` uses `GCC 15.2.0` + `glibc 2.43` cleanly.
- **Python:** `3.12.16` in `.toolchain/uv-python` + `.venv` (`683 MiB`) with `treecorr==5.1.4`, `numpy==2.5.5`, `scipy==1.18.1`, `fitsio==1.4.2`, `pandas==3.1.2`, `mockmpi==0.8.3`, `pyarrow==26.0.1`, `h5py==3.16.0`, `halotools==0.9.5`, `mpi4py==4.1.2`, `pytest==9.2.0`.
- **Always source [fcorr_env.sh](file:///home/anut/F-CUDA_corr/env/fcorr_env.sh)** in build/test commands:
  - Prepends `.toolchain/hpc_sdk/Linux_x86_64/26.9/compilers/bin` and `.venv/bin` to `PATH`.
  - Prepends `/usr/lib/wsl/lib` and `/usr/lib/wsl/drivers/nvhm.inf_amd64_fc65fff9472a8323` (detected dynamically) to `LD_LIBRARY_PATH` so the 610.91 `libnvidia-ptxjitcompiler.so.1` takes precedence over `/usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.580.178.04`.
  - Sets `OMPI_MCA_btl=self,vader`.

## Decisions & Notes Log
- **2026-12-02 (P0):** Selected NVHPC 26.9 (`cuda_13.3`) matching host CUDA UMD `13.3` (KMD `610.91`).
- **2026-12-02 (P0):** TreeCorr native test suite must be invoked with working directory `reference/TreeCorr-5.1.4/tests` and `env/fcorr_env.sh` sourced (so `corr2`/`corr3` are on `PATH`). Offline `get_from_wiki(...)` fails with HTTP 403 in the sandbox (`11` tests), and `test_mpi.py` / `test_mpi3pt.py` deadlock offline on `mock_mpiexec` barrier before `Aardvark.fit` download; in P3/P6 `conftest.py` should skip/allowlist wiki-dependent tests and MPI mock tests needing `Aardvark.fit` (or test MPI directly via `mpirun` + synthetic data).
- **2026-12-02 (P0):** WDDM watchdog probe (`3.402 s`) completed with `istat=0`, confirming compute preemption works on RTX 4060 WSL2, while `Execution Timeout: Yes` remains active; keep GPU kernel slices `< 0.3–0.5 s` with stream syncs.
