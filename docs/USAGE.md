# `fcorr` Usage Guide

This guide covers building, configuring, and running `fcorr` in Python, via the standalone `fcorr2` / `fcorr3` executables, and in multi-rank MPI + GPU workflows.

## 1. Environment & Building

Always source the toolchain environment script before compiling or running NVIDIA HPC SDK / CUDA Fortran binaries:

```bash
source env/fcorr_env.sh
```

`fcorr_env.sh` puts `.venv/bin` and NVHPC 26.9 (`nvfortran`) on `PATH`, configures `LD_LIBRARY_PATH` for WSL2 GPU JIT/driver libs (`/usr/lib/wsl/lib` + NVHPC runtime), sets `OMPI_MCA_btl=self,vader`, and exports `PYTHONPATH`.

### Makefile Targets

```bash
make -j 4 all          # CPU shared libs (gfortran-15 + nvfortran) + tie_check_q128 helper
make -j 4 gpu          # GPU shared lib (build/libfcorr_gpu.so)
make -j 4 stdpar       # Pure ISO F2018 do concurrent GPU exact engine (build/libfcorr_stdpar.so)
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
- `fcorr.uninstall()` — restores the native TreeCorr `_treecorr` module and reloads `treecorr`; also releases the loaded library's retained GPU scratch VRAM and CUDA events. Fields still alive keep a reference to the library that created them and free their handles (host + GPU memory) when garbage-collected, even after `uninstall()` or a backend switch.
- `fcorr.set_gpu_precision("fp64"|"fp32")`, `fcorr.get_gpu_precision()`, `fcorr.set_gpu_deterministic(bool)`, `fcorr.get_gpu_deterministic()` — runtime GPU controls (see below). They raise `RuntimeError` if the loaded library predates these symbols.
- `fcorr.release_gpu_scratch()` — frees retained GPU scratch VRAM (no-op returning `False` if not installed or on libraries without `fc_gpu_release_scratch`; CPU/stdpar builds export it as a no-op). Freeing the last live field does this automatically, while warm loops with live catalogs keep reusing the scratch arena.

Mixing fields created by different loaded libraries in one correlation (e.g. catalogs built before switching `device`) raises `RuntimeError`; rebuild catalogs after switching backends.

### GPU Precision & Determinism

| Mode | How to select | Behaviour |
|---|---|---|
| Default fast fp64 | `deterministic=False` (default), `FCORR_GPU_DETERMINISTIC=0` | 2-pt and 3-pt GPU kernels accumulate with `real(dp)` shared-memory `atomicAdd`; `rtol <= 1e-12` vs CPU/TreeCorr with exact `npairs`/`ntri`, but the last bits can vary between runs. |
| Opt-in fp32 | `precision="fp32"`, `FCORR_GPU_PRECISION=fp32` | Fast fp32 kernels (`rtol <= 1e-5` vs fp64) where supported; ignored when deterministic mode is on. |
| Deterministic | `deterministic=True`, `FCORR_GPU_DETERMINISTIC=1` | Atomic-free lane-ordered GPU kernels for **both 2-pt and 3-pt**: bitwise-reproducible results (`c1 == c2`) across repeated runs and across `OMP_NUM_THREADS`. |

Explicit invalid arguments (`install(precision="bad")`, `set_gpu_precision("bad")`, `install(deterministic="maybe")`, `set_gpu_deterministic("maybe")`) raise `ValueError`. When `precision` / `deterministic` are not passed, `install()` reads `FCORR_GPU_PRECISION` / `FCORR_GPU_DETERMINISTIC`; invalid environment values emit a `RuntimeWarning` and fall back to `fp64` / `False`, so the backend is still installed. Boolean strings accept `1/true/yes/on/t` and `0/false/no/off/f` (case-insensitive).

### Thread Safety

Every stateful `fc_*` C-API entry point (field create/free/inspection, k-means, `process*`, `sample_pairs`, GPU controls and telemetry) is serialized by one process-wide POSIX mutex, and the Python wrapper additionally serializes field creation/destruction with a re-entrant lock. Running TreeCorr correlations from a `ThreadPoolExecutor` is therefore safe; the calls execute one at a time (OpenMP/GPU parallelism inside each call is unchanged).

### Zero-Code Environment Activation

`python/sitecustomize.py` automatically calls `fcorr.install(...)` when `python/` is on `PYTHONPATH` and `FCORR_BACKEND` is set:

| Variable | Values | Default | Effect |
|---|---|---|---|
| `FCORR_BACKEND` | `cpu`, `gpu`, `stdpar`, `native` | unset (`native`) | `cpu`, `gpu` or `stdpar` (pure F2018 `do concurrent` exact engine) activates `fcorr`; `native` or unset uses upstream TreeCorr C++ |
| `FCORR_COMPILER` | `gfortran`, `nvfortran` | `gfortran` | Selects CPU library when `FCORR_BACKEND=cpu` |
| `FCORR_LIB_PATH` | path to `.so` | auto | Overrides shared library path |
| `FCORR_GPU_PRECISION` | `fp64`, `fp32` | `fp64` | GPU precision mode; invalid values warn and fall back to `fp64` |
| `FCORR_GPU_DETERMINISTIC` | `1/true/yes/on/t`, `0/false/no/off/f` | `0` | `1` selects atomic-free bitwise-reproducible 2-pt and 3-pt GPU kernels; invalid values warn and fall back to `0` |

An unknown `FCORR_BACKEND` value, an invalid `FCORR_COMPILER`, or a failed installation (e.g. missing library) is reported as a `RuntimeWarning` naming the fallback, never silently.

Example:

```bash
source env/fcorr_env.sh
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
- **2-pt outputs (`fcorr2`):** all 18 two-point correlators (`nn`, `nk`, `kk`, `ng`, `kg`, `gg`, `nz`, `kz`, `zz`, `nv`, `kv`, `vv`, `nt`, `kt`, `tt`, `nq`, `kq`, `qq` via `*_file_name`) plus the 3 two-point aperture-mass statistics: `m2_file_name` (aperture-mass `MapSq`), `nm_file_name` (`NM`) and `norm_file_name` (`Norm`) with `Crittenden`/`Schneider` `m2_uform` variants.
- **GPU controls:** config/`key=value` keys `gpu_precision: fp64 | fp32` and `gpu_deterministic: 1/true/yes/on/t | 0/false/no/off/f` override `FCORR_GPU_PRECISION` / `FCORR_GPU_DETERMINISTIC`. An invalid explicit key prints an error to stderr and exits with status `1`; an invalid environment value prints a warning to stderr and falls back to `fp64` / `0` (same policy as Python).
- **Error handling:** if `fc_field_create` returns an invalid handle or any `fc_corr2_process_*` / `fc_corr3_process_*` call returns a negative error code (e.g. GPU out-of-memory or CUDA errors), `fcorr2` / `fcorr3` print the failing call and code to stderr and exit with status `1` before writing that correlation's output file.
- **3-pt outputs (`fcorr3`):** all 21 three-point correlators (`nnn`, `kkk`, `ggg`, `nnk`/`nkn`/`knn`, `nkk`/`knk`/`kkn`, `nng`/`ngn`/`gnn`, `ngg`/`gng`/`ggn`, `kkg`/`kgk`/`gkk`, `kgg`/`gkg`/`ggk` via `*_file_name`) plus `m3_file_name` (the `Map3` JBJ/SKL aperture-mass skewness statistic, not a separate correlator) and `nnn_statistic: simple | compensated` with `rand_file_name` / `rand_file_list`.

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
- 2-pt: [test_gpu_mpi_patches.py](../tests/l2_treecorr/test_gpu_mpi_patches.py)
- 3-pt: [test_gpu_mpi_patches_3pt.py](../tests/l2_treecorr/test_gpu_mpi_patches_3pt.py)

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
lib.fc_gpu_release_scratch()   # or fcorr.release_gpu_scratch(): drop retained scratch VRAM
```

### Upstream Quirk Switch (`fc_fix_upstream_quirks`)

By default (`fc_fix_upstream_quirks = .false.`), `fcorr` reproduces all documented upstream TreeCorr 5.1.4 quirks (#1–#8 in [UPSTREAM_QUIRKS.md](UPSTREAM_QUIRKS.md)) for strict numerical parity. Setting `fc_set_fix_upstream_quirks(1)` via the C ABI enables the mathematical fixes (e.g., normalized `center.getZ()` in `ThreeD` parallel transport, clean `Rlens` `TripleDistSq`, exact `LogSAS::stop111`, non-hoisted `s1` in `Multipole`).

## 6. Running the Verification Suites

```bash
source env/fcorr_env.sh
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
