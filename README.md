# `fcorr` (`F-CUDA_corr`) — Fortran 2018 & CUDA Fortran Equivalent of TreeCorr 5.1.4

`fcorr` is a native **Fortran 2018 + CUDA Fortran** reimplementation of [TreeCorr](https://github.com/rmjarvis/TreeCorr) `v5.1.4` (`reference/TreeCorr-5.1.4/`, commit `bc49781e1b5318deb5a067f0604eba8fe07c2510`) delivering **$\le 10^{-12}$ numerical parity** (zero boundary-tie mismatches) across:

- **All 21 two-point (`2-pt`) correlators** (`NN`, `NK`, `KK`, `NG`, `KG`, `GG`, `NZ`, `KZ`, `ZZ`, `NV`, `KV`, `VV`, `NT`, `KT`, `TT`, `NQ`, `KQ`, `QQ`, plus `NM`, `Norm`, `MapSq` aperture masses).
- **All 21 three-point (`3-pt`) correlators** (`NNN`, `KKK`, `GGG`, `NNK`/`NKN`/`KNN`, `NKK`/`KNK`/`KKN`, `NNG`/`NGN`/`GNN`, `NGG`/`GNG`/`GGN`, `KKG`/`KGK`/`GKK`, `KGG`/`GKG`/`GGK`, plus `Map3` JBJ/SKL aperture-mass skewness) in `LogRUV`, `LogSAS`, and `LogMultipole` binnings.
- **All 3 coordinate systems** (`Flat`, `ThreeD`, `Sphere`) and **all 6 metrics** (`Euclidean`, `Rperp`/`FisherRperp`, `OldRperp`, `Rlens`, `Arc`, `Periodic`).
- **Three deployment modes:**
  1. **Dual-compiler CPU shared libraries:** `libfcorr_cpu_gfortran.so` (`gfortran-15`) and `libfcorr_cpu_nvfortran.so` (`nvfortran`).
  2. **CUDA Fortran GPU library:** `libfcorr_gpu.so` (chunked GPU kernels with `< 500 ms` WDDM/WSL slice budgeting and GPU tree frontier traversal). By default (`deterministic=False` / `FCORR_GPU_DETERMINISTIC=0`) the 2-pt and 3-pt GPU kernels use fast `real(dp)` shared-memory `atomicAdd` reductions (`rtol <= 1e-12` vs CPU/TreeCorr with exact `npairs`/`ntri`; opt-in `precision="fp32"` also available), so repeated runs may differ in the last bits. Setting `deterministic=True` / `FCORR_GPU_DETERMINISTIC=1` switches **both 2-pt and 3-pt** GPU paths to atomic-free lane-ordered kernels with bitwise-reproducible results (`c1 == c2` across runs and across `OMP_NUM_THREADS`).
  3. **Drop-in Python backend + standalone pure-Fortran CLIs:** `fcorr.install()` / `FCORR_BACKEND={cpu,gpu}` drop-in replacement for `treecorr._treecorr`, plus zero-`libpython` `fcorr2` and `fcorr3` executables matching `corr2` and `corr3`.

## Quick Start

### 1. Environment & Build

```bash
source /home/anut/F-CUDA_corr/env/fcorr_env.sh
make -j 4 all gpu fcorr2 fcorr3
```

Built artifacts under `build/`:
- Libraries: `libfcorr_cpu_gfortran.so`, `libfcorr_cpu_nvfortran.so`, `libfcorr_gpu.so`, `libfcorr_cpu.so -> libfcorr_cpu_gfortran.so`
- Standalone CLIs (zero `libpython` dependency): `fcorr2_cpu`, `fcorr2_gpu`, `fcorr2 -> fcorr2_gpu`, `fcorr3_cpu`, `fcorr3_gpu`, `fcorr3 -> fcorr3_gpu`

### 2. Python Drop-in Backend

```python
import fcorr
fcorr.install(device="gpu")  # or device="cpu", compiler="gfortran" | "nvfortran"

import treecorr  # uses fcorr._treecorr transparently
```

Or zero-code activation via environment variables (`python/sitecustomize.py`):

```bash
FCORR_BACKEND=gpu PYTHONPATH=/home/anut/F-CUDA_corr/python python your_script.py
# Bitwise-reproducible GPU results (2-pt and 3-pt):
FCORR_BACKEND=gpu FCORR_GPU_DETERMINISTIC=1 PYTHONPATH=/home/anut/F-CUDA_corr/python python your_script.py
```

GPU controls: `fcorr.install(device="gpu", precision="fp64"|"fp32", deterministic=False|True)`, or `fcorr.set_gpu_precision()` / `fcorr.set_gpu_deterministic()` at runtime. `fcorr.release_gpu_scratch()` frees retained GPU scratch VRAM (also done automatically when the last field is freed and by `fcorr.uninstall()`). All `fc_*` C-API calls are serialized by a process-wide mutex, so using `fcorr` from several Python threads is safe (calls run one at a time).

### 3. Standalone CLI (`fcorr2` & `fcorr3`)

```bash
./build/fcorr2 my_2pt.yaml precision=16
./build/fcorr3 my_3pt.yaml precision=16
./build/fcorr2_cpu my_2pt.config -v 2   # force CPU backend
```

See [USAGE.md](file:///home/anut/F-CUDA_corr/docs/USAGE.md) for full options, MPI + GPU usage, and telemetry APIs.

## Repository Layout

| Directory / File | Contents |
|---|---|
| `src/core/` | Fortran 2018 CPU reference core & shared dual CPU/GPU (`FC_PURE_HD`) math/metric/binning/projection modules |
| `src/cuda/` | CUDA Fortran GPU memory/slice manager (`fcd_device.cuf`), exact/frontier 2-pt kernels, deterministic 3-pt kernels (`fcd_corr3.cuf`) |
| `src/capi/`, `include/fcorr.h` | C ABI shared library interface (`fc_*`) and GPU telemetry symbols |
| `src/cli/` | Standalone pure-Fortran config parser, ASCII/FITS reader/writer, `fcorr2` and `fcorr3` mains |
| `python/fcorr/` | Drop-in `treecorr._treecorr` adapter and `sitecustomize.py` auto-activation hook |
| `tests/`, `oracle/` | Fortran core tests (`tests/fortran/`), Python unit tests (`tests/unit/`), L1 181-case 2-pt & 121-case 3-pt matrices, L2 TreeCorr suites + MPI+GPU patch tests, L3 96 `corr2` + 50 `corr3` CLI suites |
| `reports/` | Signed-off phase gate reports (`REPORT_P0`–`REPORT_P10`) and raw JSON/XML verification artifacts |
| `docs/` | [USAGE.md](file:///home/anut/F-CUDA_corr/docs/USAGE.md), [EQUIVALENCE.md](file:///home/anut/F-CUDA_corr/docs/EQUIVALENCE.md), [UPSTREAM_QUIRKS.md](file:///home/anut/F-CUDA_corr/docs/UPSTREAM_QUIRKS.md) |
| `reference/TreeCorr-5.1.4/` | Read-only upstream TreeCorr 5.1.4 source of truth (unmodified) |

## Verification Summary (Phases P0–P9)

All verification gates passed with `reference/TreeCorr-5.1.4/` unmodified; full numbers and methodology are recorded in [EQUIVALENCE.md](file:///home/anut/F-CUDA_corr/docs/EQUIVALENCE.md):
- **2-pt L1 Matrix (181 cases):** `181/181 PASS` (`<= 4.28e-13` CPU / `<= 3.76e-13` GPU vs TreeCorr, `<= 4.93e-14` GPU vs CPU, `0` boundary ties).
- **3-pt L1 Matrix (121 cases):** `121/121 PASS` (`<= 1.86e-14` CPU / `<= 1.83e-14` GPU vs TreeCorr, `<= 5.90e-15` GPU vs CPU, `0` boundary ties; bitwise GPU determinism measured in P9 with the then atomic-free kernels, now available via `deterministic=True`).
- **L2 TreeCorr Python Suite:** 2-pt CPU `206/221` (15 U1-allowlisted) & GPU `188/221` (15 U1 + 18 `atomicAdd ==` repeatability `<= 8.578e-14`, `0` unallowlisted) + 2-rank MPI+GPU PASS; 3-pt CPU & GPU `128/130` (2 P0-baseline failures allowlisted, `0` GPU non-determinism in P9) + `5/5` mixed + 2-rank MPI+GPU PASS. Since P12 the GPU default uses `atomicAdd`; TreeCorr's exact `==` repeatability assertions are guaranteed only with `FCORR_GPU_DETERMINISTIC=1`.
- **L3 Standalone CLIs:** `fcorr2` `96/96` configs (`98` outputs) and `fcorr3` `50/50` configs (`52` outputs) PASS vs `corr2`/`corr3`.
- **Real-Data KiDS-DR5 Shear Acceptance (`Bin6_Bin6`):** `c00_00` (`85.86B` ordered pairs, `<= 1.008e-13`) and `c00_01` (`15.04B`, `<= 1.050e-13`, `0` boundary ties across 1000 bins).

## Acknowledgements & Licence Notice

`fcorr` is an independent Fortran / CUDA Fortran reimplementation of the algorithms, data structures, binning rules, metrics, projections, and CLI conventions of **TreeCorr 5.1.4** (`reference/TreeCorr-5.1.4/`).

TreeCorr is Copyright (c) 2003–2024 by Mike Jarvis and contributors, licensed under the 2-clause BSD licence in [TreeCorr_LICENSE](file:///home/anut/F-CUDA_corr/reference/TreeCorr-5.1.4/TreeCorr_LICENSE). Redistribution and use of `fcorr` outputs, interfaces, and derivative works derived from TreeCorr's specification retain the TreeCorr copyright notice and BSD disclaimer conditions.
