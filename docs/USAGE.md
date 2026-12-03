# `fcorr` Usage Guide

This guide covers building, configuring, and running `fcorr` in Python, via the standalone `fcorr2` / `fcorr3` executables, and in multi-rank MPI + GPU workflows.

## 1. Environment & Building

Always source the toolchain environment script before compiling or running NVIDIA HPC SDK / CUDA Fortran binaries:

```bash
source /home/anut/F-CUDA_corr/env/fcorr_env.sh
```

`fcorr_env.sh` puts `.venv/bin` and NVHPC 26.9 (`nvfortran`) on `PATH`, configures `LD_LIBRARY_PATH` for WSL2 GPU JIT/driver libs (`/usr/lib/wsl/lib` + NVHPC runtime), sets `OMPI_MCA_btl=self,vader`, and exports `PYTHONPATH`.

### Makefile Targets

```bash
make -j 4 all          # CPU shared libs (gfortran-15 + nvfortran) + tie_check_q128 helper
make -j 4 gpu          # GPU shared lib (build/libfcorr_gpu.so)
make -j 4 fcorr2       # build/fcorr2_cpu, build/fcorr2_gpu, symlink build/fcorr2 -> fcorr2_gpu
make -j 4 fcorr3       # build/fcorr3_cpu, build/fcorr3_gpu, symlink build/fcorr3 -> fcorr3_gpu
make test_fortran      # Compile and run Fortran core suites (gfortran + nvfortran)
make clean             # Remove build object/module/library artifacts
```

## 2. Python Drop-in Backend (`treecorr._treecorr`)

`fcorr` replaces TreeCorr's C++ pybind11 extension (`treecorr._treecorr`) in memory while using TreeCorr's Python API (`Catalog`, `Field`, `Corr2`, `Corr3`, `corr2`, `corr3`, patch jackknife/bootstrap covariances, MPI communication).

### Programmatic Activation

Call `fcorr.install()` **before** `import treecorr` (or call it again to hot-swap compilers/devices — previously constructed fields stay bound to the old library, so construct catalogs/correlators after switching):

```python
import fcorr

# Options:
#   device="cpu" | "gpu"
#   compiler="gfortran" | "nvfortran"  (for device="cpu")
#   lib_path="/custom/path/to/libfcorr_*.so"
info = fcorr.install(device="gpu")
print(info)  # {'device': 'gpu', 'compiler': 'nvfortran', 'lib_path': '...'}

import treecorr
```

Useful helpers in `fcorr`:
- `fcorr.active_backend()` — returns the active backend dict or `None`.
- `fcorr.get_lib()` — returns the loaded `ctypes.CDLL` handle (raises if not installed).
- `fcorr.uninstall()` — restores the native TreeCorr `_treecorr` module and reloads `treecorr`.

### Zero-Code Environment Activation

`python/sitecustomize.py` automatically calls `fcorr.install(...)` when `python/` is on `PYTHONPATH` and `FCORR_BACKEND` is set:

| Variable | Values | Default | Effect |
|---|---|---|---|
| `FCORR_BACKEND` | `cpu`, `gpu`, `native` | unset (`native`) | `cpu` or `gpu` activates `fcorr`; `native` or unset uses upstream TreeCorr C++ |
| `FCORR_COMPILER` | `gfortran`, `nvfortran` | `gfortran` | Selects CPU library when `FCORR_BACKEND=cpu` |
| `FCORR_LIB_PATH` | path to `.so` | auto | Overrides shared library path |

Example:

```bash
source /home/anut/F-CUDA_corr/env/fcorr_env.sh
FCORR_BACKEND=gpu python my_treecorr_script.py
```

## 3. Standalone Pure-Fortran Executables (`fcorr2` & `fcorr3`)

`build/fcorr2` (`-> fcorr2_gpu`) and `build/fcorr3` (`-> fcorr3_gpu`) plus CPU builds `build/fcorr2_cpu` and `build/fcorr3_cpu` run TreeCorr configuration files directly with zero Python or `libpython` dependency (`ldd` clean).

### Invocation

```bash
./build/fcorr2 config_file [key=value ...] [-v 0..3] [-l log_file] [-f auto|yaml|json|params]
./build/fcorr3 config_file [key=value ...] [-v 0..3] [-l log_file] [-f auto|yaml|json|params]
./build/fcorr2_cpu --version
./build/fcorr3_gpu --help
```

- Supported config formats: `.yaml`/`.yml`, `.json`, `.params`/`.config` (including `+include` directives and `[a, b]` / `[a, b, c]` multi-catalog column specifications). Use `-f params` if an extensionless or `.config` file uses `key = value` syntax.
- Supported catalog inputs/outputs: ASCII tables and FITS binary tables (`BINTABLE` with `D`/`E`/`K`/`J`/`I` columns).
- **2-pt outputs (`fcorr2`):** all 18 correlators (`nn`, `nk`, `kk`, `ng`, `kg`, `gg`, `nz`, `kz`, `zz`, `nv`, `kv`, `vv`, `nt`, `kt`, `tt`, `nq`, `kq`, `qq` via `*_file_name`) plus `m2_file_name`, `nm_file_name`, and `norm_file_name` (`Crittenden` and `Schneider`).
- **3-pt outputs (`fcorr3`):** all 21 correlators (`nnn`, `kkk`, `ggg`, `nnk`/`nkn`/`knn`, `nkk`/`knk`/`kkn`, `nng`/`ngn`/`gnn`, `ngg`/`gng`/`ggn`, `kkg`/`kgk`/`gkk`, `kgg`/`gkg`/`ggk` via `*_file_name`) plus `m3_file_name` (JBJ/SKL `Map3` skewness) and `nnn_statistic: simple | compensated` with `rand_file_name` / `rand_file_list`.

## 4. MPI + GPU Patch Workflows

`fcorr` integrates cleanly with TreeCorr's `mpi4py` patch distribution: each MPI rank builds its assigned patch fields on its GPU/CPU backend and reduces via `comm`:

```python
from mpi4py import MPI
import fcorr
fcorr.install(device="gpu")
import treecorr

comm = MPI.COMM_WORLD
# Assign distinct GPUs in multi-GPU nodes if desired via cudaSetDevice(local_rank)
# ... construct patch_centers on rank 0, broadcast, run process(..., comm=comm) ...
```

Verified 2-rank offline scripts:
- 2-pt: [test_gpu_mpi_patches.py](file:///home/anut/F-CUDA_corr/tests/l2_treecorr/test_gpu_mpi_patches.py)
- 3-pt: [test_gpu_mpi_patches_3pt.py](file:///home/anut/F-CUDA_corr/tests/l2_treecorr/test_gpu_mpi_patches_3pt.py)

## 5. GPU Architecture Notes, Slice Budget & Telemetry

On Windows WDDM / WSL2 (`RTX 4060 Laptop`, `8188 MiB` VRAM), long-running GPU kernels exceeding Windows TDR (~2 s) are terminated by the driver. `fcorr` therefore uses **chunked host-pruned frontier traversal** (`fcd_frontier2.cuf`, `fcd_corr3.cuf`) that splits work into small slices (`< 20–60 ms` typical, enforced `< 500 ms` gate).

Inspect GPU telemetry from C/Python:

```python
import ctypes, fcorr
lib = fcorr.get_lib()
peak_vram, max_slice, total_slices, gpu_calls = (
    ctypes.c_int64(), ctypes.c_double(), ctypes.c_int64(), ctypes.c_int64()
)
lib.fc_gpu_get_stats(
    ctypes.byref(peak_vram), ctypes.byref(max_slice),
    ctypes.byref(total_slices), ctypes.byref(gpu_calls),
)
print(f"Peak VRAM: {peak_vram.value / 1048576:.2f} MiB, max slice: {max_slice.value:.2f} ms")
lib.fc_gpu_reset_stats()
```

### Upstream Quirk Switch (`fc_fix_upstream_quirks`)

By default (`fc_fix_upstream_quirks = .false.`), `fcorr` reproduces all documented upstream TreeCorr 5.1.4 quirks (#1–#8 in [UPSTREAM_QUIRKS.md](file:///home/anut/F-CUDA_corr/docs/UPSTREAM_QUIRKS.md)) for strict numerical parity. Setting `fc_set_fix_upstream_quirks(1)` via the C ABI enables the mathematical fixes (e.g., normalized `center.getZ()` in `ThreeD` parallel transport, clean `Rlens` `TripleDistSq`, exact `LogSAS::stop111`, non-hoisted `s1` in `Multipole`).

## 6. Running the Verification Suites

```bash
source /home/anut/F-CUDA_corr/env/fcorr_env.sh
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/unit/
make test_fortran

# L1 Matrices (181 2-pt, 121 3-pt)
PYTHONDONTWRITEBYTECODE=1 python tests/run_fcorr_l1.py --lib build/libfcorr_gpu.so --out-dir /tmp/l1_2pt_gpu --threads 8
PYTHONDONTWRITEBYTECODE=1 python tests/compare.py oracle/refs/t1 /tmp/l1_2pt_gpu --rtol 1e-12
PYTHONDONTWRITEBYTECODE=1 python tests/run_fcorr_l1_3pt.py --lib build/libfcorr_gpu.so --out-dir /tmp/l1_3pt_gpu --threads 8
PYTHONDONTWRITEBYTECODE=1 python tests/compare_3pt.py --ref-dir oracle/ref_l1_3pt_t1 --cand-dir /tmp/l1_3pt_gpu --rtol 1e-12

# L3 Standalone CLI Parity (96 corr2 + 50 corr3 configs)
PYTHONDONTWRITEBYTECODE=1 python tests/l3_fcorr2/test_fcorr2_configs.py
PYTHONDONTWRITEBYTECODE=1 python tests/l3_fcorr3/test_fcorr3_configs.py
```
