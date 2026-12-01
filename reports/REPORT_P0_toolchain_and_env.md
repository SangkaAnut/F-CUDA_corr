# Phase 0 Report — Toolchain and Environment (`P0`)

- **Status:** PASS (verified independently by P0 Gate Reviewer)
- **User Gate U0:** Approved (2026-12-02)
- **Structured metrics:** [REPORT_P0_toolchain_and_env.json](file:///home/anut/F-CUDA_corr/reports/REPORT_P0_toolchain_and_env.json)
- **Environment script:** [fcorr_env.sh](file:///home/anut/F-CUDA_corr/env/fcorr_env.sh)
- **Smoke runner:** [run_smoke.sh](file:///home/anut/F-CUDA_corr/tests/smoke/run_smoke.sh)

## 1. Host & Workspace-Local Toolchain

| Component | Measured Value / Path |
|---|---|
| OS / C library | Ubuntu 26.04 (WSL2), `glibc 2.43` |
| GPU / Driver / UMD | NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`, `8188 MiB`), KMD `610.91`, CUDA UMD `13.3` |
| Host RAM / Swap | `15 GiB` RAM + `4.0 GiB` swap |
| NVIDIA HPC SDK | `26.9-0` (`nvhpc_2026_269_Linux_x86_64_cuda_13.3.tar.gz`, `6.5 GiB` compressed; `15 GiB` installed at `.toolchain/hpc_sdk`; staging tarball deleted) |
| NVHPC `localrc` | Native `GCC 15.2.0` + `glibc 2.43` + CUDA `13.3` (no `gcc-13` override required) |
| Host GNU Fortran | `GNU Fortran 15.2.0` (`/usr/bin/gfortran-15`) |
| Standalone Python | `3.12.16` via `uv` in `.toolchain/uv-python`; venv `.venv/` (`683 MiB`, `uv-cache` cleaned) |
| Disk space remaining | `847 GiB` available of `1007 GiB` on `/dev/sdd` (`12%` used) |
| Python packages | `treecorr==5.1.4`, `numpy==2.5.5`, `scipy==1.18.1`, `fitsio==1.4.2`, `pandas==3.1.2`, `mockmpi==0.8.3`, `pyarrow==26.0.1`, `h5py==3.16.0`, `halotools==0.9.5`, `mpi4py==4.1.2`, `pytest==9.2.0` |

### WSL2 Dynamic-Library Shadowing Fix (`LD_LIBRARY_PATH`)

During the initial CUDA Fortran smoke run inside the sandbox, `cudaGetDeviceCount` segfaulted (`SIGSEGV`) inside `/usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.1` (an older `580.178.04` system package), which shadowed the matching `610.91` library at `/usr/lib/wsl/drivers/nvhm.inf_amd64_fc65fff9472a8323/libnvidia-ptxjitcompiler.so.1`. Updating [fcorr_env.sh](file:///home/anut/F-CUDA_corr/env/fcorr_env.sh) to prepend `/usr/lib/wsl/lib` and the `/usr/lib/wsl/drivers/*` directory containing `libnvidia-ptxjitcompiler.so.1` to `LD_LIBRARY_PATH` resolved CUDA initialization cleanly inside Standard Sandbox Mode.

## 2. Sandboxed Smoke Tests ([run_smoke.sh](file:///home/anut/F-CUDA_corr/tests/smoke/run_smoke.sh))

Command run (in Standard Sandbox Mode, `BypassSandbox: false`):
```bash
/home/anut/F-CUDA_corr/tests/smoke/run_smoke.sh
```

| Smoke Test | Source | Observed Result (Lead / Reviewer) |
|---|---|---|
| (a) CUDA Fortran `real(8)` `atomicAdd` (`-cuda -gpu=cc89,nofma -Mnofma`) | [smoke_cuda_atomic.cuf](file:///home/anut/F-CUDA_corr/tests/smoke/smoke_cuda_atomic.cuf) | `PASS`, `REL_ERR = 4.2609e-15` / `6.9055e-15` (RTX 4060, CC `8.9`) |
| (b) WDDM watchdog probe (~3.3 s kernel + ~0.08 s check) | [smoke_wddm_watchdog.cuf](file:///home/anut/F-CUDA_corr/tests/smoke/smoke_wddm_watchdog.cuf) | Long: `3.402 s` / `3.302 s`, `istat=0` (`no error`), `long_kernel_exit_code=0`; Short: `0.092 s` / `0.075 s`, `istat=0` |
| (c) Dual-compiler `.F90` (`FC_PURE_HD` + `iso_c_binding` `libm`) | [smoke_dual_mod.F90](file:///home/anut/F-CUDA_corr/tests/smoke/smoke_dual_mod.F90), [smoke_dual_main.f90](file:///home/anut/F-CUDA_corr/tests/smoke/smoke_dual_main.f90) | `PASS`, bit-identical 64-bit IEEE hex words (`3FD2F35826C8E459 ...`) between `gfortran-15 -ffp-contract=off` and `nvfortran -Mnofma` |
| (d) `nvfortran` shared library via Python `ctypes` | [smoke_ctypes.f90](file:///home/anut/F-CUDA_corr/tests/smoke/smoke_ctypes.f90), [test_ctypes.py](file:///home/anut/F-CUDA_corr/tests/smoke/test_ctypes.py) | `PASS`, `[3.5, 7.25, -6.5, 11.625]` |
| (e) 2-rank `mpirun` (`OMPI_MCA_btl=self,vader`) | [smoke_mpi.py](file:///home/anut/F-CUDA_corr/tests/smoke/smoke_mpi.py) | `PASS`, `size=2 allreduce=3` |

Note on (b): Although the `3.3–3.4 s` single-warp kernel completed cleanly (`Preemption Supported: Yes`), `nvaccelinfo` reports `Execution Timeout: Yes`, so Phase 4–9 GPU kernels will still cap launch slices at `< 0.3–0.5 s` with `cudaStreamSynchronize` between slices per [MASTER_PLAN_PROMPT.md](file:///home/anut/F-CUDA_corr/MASTER_PLAN_PROMPT.md).

## 3. TreeCorr 5.1.4 Native Baseline in `.venv`

Bulk command (sandboxed, run from [reference/TreeCorr-5.1.4/tests](file:///home/anut/F-CUDA_corr/reference/TreeCorr-5.1.4/tests)):
```bash
cd /home/anut/F-CUDA_corr/reference/TreeCorr-5.1.4/tests && \
  /home/anut/F-CUDA_corr/.venv/bin/pytest -v --ignore=test_mpi.py --ignore=test_mpi3pt.py \
  --junitxml=/home/anut/F-CUDA_corr/reports/treecorr_baseline.xml .
```

- **Bulk result:** `336 passed, 15 failed, 0 skipped` out of `351` tests across `37` files in `1429.71 s` (`23m 50s`).
- **Targeted `PATH` re-run with `source env/fcorr_env.sh`:**
  - `pytest -v test_nn.py -k "test_direct_count or test_list"` -> **`2 passed`** (`4.24 s`)
  - `pytest -v test_nnn.py -k test_direct_logruv_auto` -> **`1 passed`** (`34.60 s`)
  - Corrected offline-runnable total: **`339 passed / 351` (`100%` of offline-runnable 2-pt tests pass)**.
- **Failure breakdown (15 bulk failures):**
  - `11` tests failed with `urllib.error.HTTPError: HTTP Error 403: Forbidden` inside `get_from_wiki(...)` because the sandbox blocks external downloads (`test_catalog.py::{test_fits, test_hdf5, test_parquet}`, `test_gg.py::test_aardvark`, `test_ggg.py::test_map3_logmultipole`, `test_kmeans.py::test_dessv`, `test_patch.py::test_config`, `test_reader.py::{test_fits_reader, test_hdf_reader, test_parquet_reader}`, `test_rperp.py::test_rperp_minmax`).
  - `3` CLI tests failed in the bulk run solely because `.venv/bin` was not on `PATH` (`corr2`/`corr3` not found); all `3` pass when `env/fcorr_env.sh` is sourced.
  - `1` 3-pt test (`test_kgg.py::test_kgg_logsas_jk`) failed on bin 7 (`7.307e-5` vs `2.753e-5`, `rtol=1.654 > 1.6`), reproduced standalone (`2.83 s`).
- **Excluded MPI files:** [test_mpi.py](file:///home/anut/F-CUDA_corr/reference/TreeCorr-5.1.4/tests/test_mpi.py) and [test_mpi3pt.py](file:///home/anut/F-CUDA_corr/reference/TreeCorr-5.1.4/tests/test_mpi3pt.py) were excluded because `mock_mpiexec(4, ...)` invokes `get_from_wiki('Aardvark.fit')` on rank 0 before `comm.Barrier()`, causing ranks 1–3 to hang indefinitely at the barrier when rank 0 errors offline.

### Per-File Baseline Summary

| File | Pass | Fail | Skip | Time (s) | Notes |
|---|---:|---:|---:|---:|---|
| `test_catalog.py` | 12 | 3 | 0 | 32.69 | 3x `get_from_wiki` HTTP 403 |
| `test_config.py` | 12 | 0 | 0 | 0.03 | |
| `test_gg.py` | 9 | 1 | 0 | 17.46 | `test_aardvark`: `get_from_wiki` HTTP 403 |
| `test_ggg.py` | 20 | 1 | 0 | 66.47 | `test_map3_logmultipole`: `get_from_wiki` HTTP 403 |
| `test_index.py` | 3 | 0 | 0 | 6.80 | |
| `test_kg.py` | 6 | 0 | 0 | 1.62 | |
| `test_kgg.py` | 9 | 1 | 0 | 28.83 | `test_kgg_logsas_jk`: `AssertionError` (`rtol=1.654`) |
| `test_kk.py` | 6 | 0 | 0 | 8.87 | |
| `test_kkg.py` | 10 | 0 | 0 | 22.57 | |
| `test_kkk.py` | 17 | 0 | 0 | 31.00 | |
| `test_kmeans.py` | 8 | 1 | 0 | 72.15 | `test_dessv`: `get_from_wiki` HTTP 403 |
| `test_kq.py` | 6 | 0 | 0 | 16.14 | |
| `test_kt.py` | 6 | 0 | 0 | 15.79 | |
| `test_kv.py` | 6 | 0 | 0 | 12.83 | |
| `test_kz.py` | 6 | 0 | 0 | 11.72 | |
| `test_ng.py` | 11 | 0 | 0 | 12.06 | |
| `test_ngg.py` | 12 | 0 | 0 | 65.06 | |
| `test_nk.py` | 5 | 0 | 0 | 2.86 | |
| `test_nkk.py` | 10 | 0 | 0 | 32.65 | |
| `test_nn.py` | 14 | 2 | 0 | 7.58 | Both `corr2` PATH tests pass with `fcorr_env.sh` |
| `test_nng.py` | 10 | 0 | 0 | 76.70 | |
| `test_nnk.py` | 10 | 0 | 0 | 60.19 | |
| `test_nnn.py` | 20 | 1 | 0 | 164.14 | `corr3` PATH test passes with `fcorr_env.sh` |
| `test_nq.py` | 9 | 0 | 0 | 28.59 | |
| `test_nt.py` | 8 | 0 | 0 | 36.94 | |
| `test_nv.py` | 8 | 0 | 0 | 29.75 | |
| `test_nz.py` | 7 | 0 | 0 | 23.92 | |
| `test_patch.py` | 14 | 1 | 0 | 160.65 | `test_config`: `get_from_wiki` HTTP 403 |
| `test_patch3pt.py` | 9 | 0 | 0 | 257.99 | |
| `test_periodic.py` | 8 | 0 | 0 | 4.18 | |
| `test_qq.py` | 7 | 0 | 0 | 22.38 | |
| `test_reader.py` | 2 | 3 | 0 | 30.07 | 3x `get_from_wiki` HTTP 403 |
| `test_rperp.py` | 13 | 1 | 0 | 23.32 | `test_rperp_minmax`: `get_from_wiki` HTTP 403 |
| `test_tt.py` | 7 | 0 | 0 | 21.64 | |
| `test_twod.py` | 3 | 0 | 0 | 1.50 | |
| `test_vv.py` | 7 | 0 | 0 | 11.34 | |
| `test_zz.py` | 6 | 0 | 0 | 9.55 | |
