# Phase 3 Report — `_treecorr` Drop-in Python Backend on CPU Core

- **Date:** 2026-12-02
- **Branch:** `phase/P3-python-backend`
- **User Gate U1:** Approved (`15` allowlisted tests + `test_mpi.py` offline deadlock ignore; `0` unallowlisted failures)
- **Reviewer Verdict:** `PASS` (independent verification of `12/12` unit tests, `31/31` spot-checks on both `gfortran` and `nvfortran`, `206/221` XML reconciliation with `15/15` allowlist match and `0` unallowlisted failures, clean git / untouched reference TreeCorr)

## Summary

- Implemented [python/fcorr/backend.py](file:///home/anut/F-CUDA_corr/python/fcorr/backend.py) (`MetaPathFinder` intercepting `treecorr._treecorr`, `install(device="cpu", compiler="gfortran"|"nvfortran")`, `uninstall()`, `active_backend()`, `get_lib()`, runtime rebinding, and `importlib.reload` support).
- Implemented [python/fcorr/_treecorr.py](file:///home/anut/F-CUDA_corr/python/fcorr/_treecorr.py) matching TreeCorr 5.1.4 `pybind11` `_treecorr` API (`BinType`/`Coord`/`Metric`/`SplitMethod` `IntEnum`s and top-level constants, `SetOMPThreads`/`GetOMPThreads`/`QuickAssign`/`SelectPatch`/`GenerateXYZ`, 21 `{N,K,Z,V,G,T,Q}Field{Flat,Sphere,ThreeD}` classes with `__del__` C handle cleanup, 18 2-pt `*Corr` classes with zero-copy in-place numpy writes + strided fallback, and 21 3-pt `*Corr` `NotImplementedError` placeholders).
- Implemented [python/fcorr/__init__.py](file:///home/anut/F-CUDA_corr/python/fcorr/__init__.py), [python/sitecustomize.py](file:///home/anut/F-CUDA_corr/python/sitecustomize.py) (`FCORR_BACKEND=cpu|gpu`), updated [env/fcorr_env.sh](file:///home/anut/F-CUDA_corr/env/fcorr_env.sh) `PYTHONPATH`, and added [tests/l2_treecorr/conftest.py](file:///home/anut/F-CUDA_corr/tests/l2_treecorr/conftest.py) + [tests/l2_treecorr/allowlist_2pt.json](file:///home/anut/F-CUDA_corr/tests/l2_treecorr/allowlist_2pt.json).
- `reference/TreeCorr-5.1.4/` remains completely untouched.

## Verification

### Unit Tests (`pytest -v tests/unit/`)
- **12 passed, 0 failed** in 1.24s (`test_backend_install.py` [3/3 across `gfortran` and `nvfortran`], `test_compare.py` [5/5], `test_cpu_utilities.py` [4/4]).

### Native TreeCorr 5.1.4 2-Point Test Suite (`FCORR_BACKEND=cpu`)
- Ran **27 test files (221 tests)** in **542.46s** (`--junitxml=reports/p3_treecorr_2pt.xml`): **206 passed, 15 failed** (`0` unallowlisted failures).
- Compared against P0 native TreeCorr baseline on the same 27 files (209 passed / 12 failed; note `test_nn.py` improved from `14/2` in P0 bulk to `16/0` with `fcorr_env.sh` PATH).
- Ignored: `test_mpi.py` (offline `get_from_wiki("Aardvark.fit")` HTTP 403 on rank 0 before `comm.Barrier()`, identical to P0).

| File | P0 Pass/Fail | P3 Pass/Fail | Allowlisted Failures |
|---|---:|---:|---|
| `test_catalog.py` | 12/3 | 12/3 | `test_fits` (offline_wiki_403), `test_hdf5` (offline_wiki_403), `test_parquet` (offline_wiki_403) |
| `test_config.py` | 12/0 | 12/0 | — |
| `test_gg.py` | 9/1 | 9/1 | `test_aardvark` (offline_wiki_403) |
| `test_index.py` | 3/0 | 3/0 | — |
| `test_kg.py` | 6/0 | 6/0 | — |
| `test_kk.py` | 6/0 | 6/0 | — |
| `test_kmeans.py` | 8/1 | 8/1 | `test_dessv` (offline_wiki_403) |
| `test_kq.py` | 6/0 | 6/0 | — |
| `test_kt.py` | 6/0 | 6/0 | — |
| `test_kv.py` | 6/0 | 6/0 | — |
| `test_kz.py` | 6/0 | 6/0 | — |
| `test_ng.py` | 11/0 | 11/0 | — |
| `test_nk.py` | 5/0 | 5/0 | — |
| `test_nn.py` | 14/2 | 16/0 | — |
| `test_nq.py` | 9/0 | 9/0 | — |
| `test_nt.py` | 8/0 | 8/0 | — |
| `test_nv.py` | 8/0 | 8/0 | — |
| `test_nz.py` | 7/0 | 7/0 | — |
| `test_patch.py` | 14/1 | 13/2 | `test_config` (offline_wiki_403), `test_empty_patches` (out_of_scope_3pt) |
| `test_periodic.py` | 8/0 | 4/4 | `test_periodic_logmultipole` (out_of_scope_3pt), `test_periodic_projection` (out_of_scope_3pt), `test_periodic_projection_3d` (out_of_scope_3pt), `test_3pt` (out_of_scope_3pt) |
| `test_qq.py` | 7/0 | 7/0 | — |
| `test_reader.py` | 2/3 | 2/3 | `test_fits_reader` (offline_wiki_403), `test_hdf_reader` (offline_wiki_403), `test_parquet_reader` (offline_wiki_403) |
| `test_rperp.py` | 13/1 | 13/1 | `test_rperp_minmax` (offline_wiki_403) |
| `test_tt.py` | 7/0 | 7/0 | — |
| `test_twod.py` | 3/0 | 3/0 | — |
| `test_vv.py` | 7/0 | 7/0 | — |
| `test_zz.py` | 6/0 | 6/0 | — |
| **Total (27 files)** | **209/12** | **206/15** | **15 allowlisted (`0` unallowlisted)** |
