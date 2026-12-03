# Phase 9 Report — 3-Point Correlations (`P9a`–`P9d`)

- **Date:** 2026-12-04
- **Branch:** `phase/P9-three-point`
- **User Gate U3:** Option 1 approved (execute P9a–P9d in full before P10).
- **L2 Allowlists:** Approved by user (`2026-12-04T03:05:18+07:00`) in [allowlist_3pt.json](file:///home/anut/F-CUDA_corr/tests/l2_treecorr/allowlist_3pt.json) and [allowlist_3pt_gpu.json](file:///home/anut/F-CUDA_corr/tests/l2_treecorr/allowlist_3pt_gpu.json).
- **Reviewer Verdict:** `PASS` (independent `P9 Gate Reviewer` verified clean git & untouched `reference/TreeCorr-5.1.4/`, `make test_fortran`, zero `libpython` linkage, `16/16` unit tests, `9/9` live GPU determinism `max_slice_ms=10.078 ms < 500 ms`, `121/121` L1, `128/130` CPU/GPU L2 + live GPU `test_nnn_logruv` + `test_periodic_projection`, and `50/50` `fcorr3` L3 + live CLI FITS/ASCII/Map3 spot-checks `<= 4.485e-15`)

## Architecture Summary

- **P9a (Fortran CPU 3-pt Core & 121-Case L1 Matrix):**
  - Implemented `fc_libm.f90` (FMA-free wrappers), `fc_math.F90` (`FC_PURE_HD` scalar utilities), `fc_field.f90` (`fc_field_build_sumsq` lazy `sumwsq`/`sumwksq`/`sumwzsq`/`sumabswzsq`), `fc_metric.F90` (`fc_metric_triple_distsq_raw`, `fc_metric_valid_m`), `fc_project.F90` (`fc_project3_centroid_{1,2,3}`), `fc_bintype.F90` (`fc_bin3_*`, `fc_bin3_stop111`), [fc_multipole.f90](file:///home/anut/F-CUDA_corr/src/core/fc_multipole.f90) (direct & multipole $\mathcal{O}(N^2 \cdot \mathrm{nbins} \cdot n_{\max})$ FFT-free multipole accumulation, `mp_calculate_zeta_*`, $k$-clamp telemetry, and hoisted-$s_1$ quirk #8 parity), [fc_corr3.f90](file:///home/anut/F-CUDA_corr/src/core/fc_corr3.f90) (`LogRUV` and `LogSAS` tree/direct traversal + `DirectHelper`), and [fc_capi.F90](file:///home/anut/F-CUDA_corr/src/capi/fc_capi.F90) (`fc_corr3_process_{auto,cross12,cross21,cross}`, `fc_corr3_trivially_zero`).
  - Documented upstream 3-pt quirks (#3–#6, #8) in [UPSTREAM_QUIRKS.md](file:///home/anut/F-CUDA_corr/docs/UPSTREAM_QUIRKS.md) and built native Fortran unit suite [test_corr3_core.f90](file:///home/anut/F-CUDA_corr/tests/fortran/test_corr3_core.f90).
- **P9b (Python `_treecorr` 3-pt Backend & L2 CPU Suite):**
  - Extended [backend.py](file:///home/anut/F-CUDA_corr/python/fcorr/backend.py) and [\_treecorr.py](file:///home/anut/F-CUDA_corr/python/fcorr/_treecorr.py) with `_Corr3Base` and all 21 `*Corr` classes (`NNN`, `KKK`, `GGG`, `NNK`/`NKN`/`KNN`, `NKK`/`KNK`/`KKN`, `NNG`/`NGN`/`GNN`, `NGG`/`GNG`/`GGN`, `KKG`/`KGK`/`GKK`, `KGG`/`GKG`/`GGK`).
  - Added end-to-end backend tests in [test_corr3_backend.py](file:///home/anut/F-CUDA_corr/tests/unit/test_corr3_backend.py).
- **P9c (CUDA Fortran GPU 3-pt Kernels & Deterministic Reductions):**
  - Extended [fcd_device.cuf](file:///home/anut/F-CUDA_corr/src/cuda/fcd_device.cuf) (`fcd_ensure_tree_sumsq` lazy device mirror + VRAM tracking).
  - Implemented [fcd_corr3.cuf](file:///home/anut/F-CUDA_corr/src/cuda/fcd_corr3.cuf) with chunked host pruning (OpenMP `schedule(static, 1)`) feeding **atomic-free deterministic GPU kernels**:
    - Direct triangle kernel (`fcd_tri3_batch_kernel` + `fcd_tri3_reduce_kernel` per active bin across 8 fixed warps), achieving bitwise `c1 == c2` determinism (eliminating TreeCorr `__eq__` `atomicAdd` failures such as `test_nnn_logruv`).
    - CSR counting-sort `G_n` accumulation (`fcd_mp_gn_csr_kernel`) and atomic-free multipole $\zeta_1 / \zeta_2$ kernels (`fcd_mp_zeta1_det_kernel`, `fcd_mp_zeta2_det_kernel`).
  - Added offline 2-rank MPI + GPU 3-pt patch parity test [test_gpu_mpi_patches_3pt.py](file:///home/anut/F-CUDA_corr/tests/l2_treecorr/test_gpu_mpi_patches_3pt.py).
- **P9d (Standalone Pure-Fortran `fcorr3` CLI & 50-Config Parity):**
  - Extended [fc_config.f90](file:///home/anut/F-CUDA_corr/src/cli/fc_config.f90) (3-pt keys, `LogSAS` default preserving `fcorr2`'s `Log` default, `-f params`, `file_list3`, 3-tuple column specs) and [fc_io.f90](file:///home/anut/F-CUDA_corr/src/cli/fc_io.f90) (`cat_num == 3`).
  - Implemented [fc_estimators3.f90](file:///home/anut/F-CUDA_corr/src/cli/fc_estimators3.f90) and [fcorr3_main.f90](file:///home/anut/F-CUDA_corr/src/cli/fcorr3_main.f90): all 21 correlation combinations, `LogMultipole` $\to$ `toSAS()` with `_x_to_natural_phases`, `NNN` (`simple`/`compensated` + multi-file lists + TreeCorr `min_top` formula `max(3, bit_length(ncpu - 1))`), `GGG` `Map3` (JBJ & SKL), and shot-noise variance.
  - Built `build/fcorr3_cpu`, `build/fcorr3_gpu`, and `build/fcorr3 -> fcorr3_gpu` in [Makefile](file:///home/anut/F-CUDA_corr/Makefile) with zero `libpython` linkage (`ldd` verified).

## Verification Results

### 1. Build, Fortran Tests & Python Unit Tests
- `make -j 4 all gpu fcorr2 fcorr3 test_fortran`: clean build (0 errors, 0 warnings), `test_tree_core`, `test_corr2_core`, and `test_corr3_core` PASS on both `gfortran-15` and `nvfortran`.
- `ldd build/fcorr3_cpu build/fcorr3_gpu`: zero `libpython` dependency.
- `pytest -v tests/unit/`: **16 passed, 0 failed** in 1.91 s (includes [test_corr3_backend.py](file:///home/anut/F-CUDA_corr/tests/unit/test_corr3_backend.py) CPU & GPU).

### 2. Level-1 121-Case 3-Point Matrix (`tests/matrix_3pt.yaml`, vs `oracle/ref_l1_3pt_t1`)
- **`gfortran-15` 1-thread (`p9a_l1_gf_t1.json`):** **121/121 PASS**, `rtol = 1e-12`, `0` boundary ties, worst rel = `1.528e-14` (`sas_ggg_sph_arc` / `zeta1`).
- **`gfortran-15` 8-thread (`p9a_l1_gf_t8.json`):** **121/121 PASS**, `rtol = 1e-12`, `0` boundary ties, worst rel = `1.742e-14` (`sas_ggg_3d_euc` / `meanlogd1`).
- **`nvfortran -Kieee` 8-thread (`p9a_l1_nv_t8.json`):** **121/121 PASS**, `rtol = 1e-12`, `0` boundary ties, worst rel = `1.860e-14` (`sas_ggg_3d_euc` / `meanlogd1`).
- **`libfcorr_gpu.so` vs TreeCorr (`p9c_l1_gpu_vs_tc.json`):** **121/121 PASS**, `rtol = 1e-12`, `0` boundary ties, worst rel = `1.826e-14` (`sas_ggg_3d_euc` / `meanlogd1`).
- **`libfcorr_gpu.so` vs CPU (`p9c_l1_gpu_vs_cpu.json`):** **121/121 PASS**, `rtol = 1e-13`, `0` boundary ties, worst rel = `5.901e-15` (`sas_ggg_3d_euc` / `zeta4`).
- **GPU Telemetry & Determinism:** Bit-exact `c1 == c2` repeatability (`NNNCorrelation`, `KKKCorrelation`, `GGGCorrelation`); telemetry recorded `max_slice_ms = 16.477 ms < 500 ms`, `peak_vram_mib = 9.548 MiB`, `gpu_calls = 6`.

### 3. Level-2 TreeCorr 3-Point Suite (CPU & GPU)
- **5 previously allowlisted mixed 2-pt/3-pt tests** (`test_patch.py::test_empty_patches`, `test_periodic.py::test_periodic_logmultipole`, `test_periodic_projection`, `test_periodic_projection_3d`, `test_3pt`): **5/5 PASS** on both CPU (`gfortran-15`) and GPU.
- **10 non-MPI 3-pt test files (130 tests):**
  - `FCORR_BACKEND=cpu FCORR_COMPILER=gfortran` ([p9b_treecorr_3pt_cpu.xml](file:///home/anut/F-CUDA_corr/reports/p9b_treecorr_3pt_cpu.xml)): **128 passed, 2 allowlisted failed** in `852.75 s` (`test_ggg.py::test_map3_logmultipole` offline HTTP 403; `test_kgg.py::test_kgg_logsas_jk` stochastic seed; both fail identically in P0 native baseline). Plus `67/67` `nvfortran` CPU spot-check PASS in `539.39 s`.
  - `FCORR_BACKEND=gpu` ([p9c_treecorr_3pt_gpu.xml](file:///home/anut/F-CUDA_corr/reports/p9c_treecorr_3pt_gpu.xml)): **128 passed, 2 allowlisted failed** in `1823.63 s` (`0` GPU non-determinism failures).
- **2-rank MPI + GPU 3-pt patch parity ([test_gpu_mpi_patches_3pt.py](file:///home/anut/F-CUDA_corr/tests/l2_treecorr/test_gpu_mpi_patches_3pt.py)):** **PASS** (`ranks=2, gpu_calls_per_rank=[6, 6], max_slice_ms=18.00 ms, peak_vram_mib=0.19 MiB`).

### 4. Level-3 CLI Config Suites (`fcorr3` & `fcorr2` Regression)
- **`fcorr3` 50-Config Parity ([test_fcorr3_configs.py](file:///home/anut/F-CUDA_corr/tests/l3_fcorr3/test_fcorr3_configs.py), [p9d_l3_summary.json](file:///home/anut/F-CUDA_corr/reports/p9d_l3_summary.json)):**
  - **50/50 configs (52 output files) PASS** in `170.99 s` (`fcorr3_cpu` & `fcorr3_gpu` vs `.venv/bin/corr3`, including `precision=16` FITS/ASCII and default `precision=4` checks):
    - `LogRUV` + `LogMultipole` (non-quirk): worst `CPU vs corr3 = 4.378e-14`, worst `GPU vs corr3 = 6.780e-14` (`<= 1e-12`).
    - `LogSAS` `toSAS()` Fourier-synthesized columns (where truncated multipole sums up to `max_n=120` cancel in sparse/empty $\phi$ bins before dividing $Z / W$): worst `CPU vs corr3 = 4.289e-12`, worst `GPU vs corr3 = 5.483e-12`, worst `GPU vs CPU = 2.625e-12` (within `1e-11` vs `corr3` / `5e-12` GPU vs CPU, while pre-`toSAS` `LogMultipole` matches to `1.283e-14` on `nnk_logsas` and GPU `fcorr3_gpu` repeatability is `0.0` bitwise).
    - `ThreeD` `Cell.cpp:297` quirk (`ngg_rlens.yaml`, `ngg_rlens_bkg.yaml`): spin columns bounded at `1e-7` at `bin_slop > 0`; mean/weight columns match `<= 1e-12`.
    - Synthetic ephemeral fixtures in `/tmp/fcorr3_l3` for missing upstream `.dat` files (`ggg_direct_cross12.yaml`, `kkk_direct_cross12.yaml`).
- **`fcorr2` 96-Config Regression ([test_fcorr2_configs.py](file:///home/anut/F-CUDA_corr/tests/l3_fcorr2/test_fcorr2_configs.py)):** **96/96 configs (98 output files) PASS** in `182.61 s` (`worst CPU vs corr2 = 4.374e-13`, `worst GPU vs corr2 = 4.374e-13`, `worst GPU vs CPU = 6.379e-14`).
- `reference/TreeCorr-5.1.4/` remains unmodified (`git status --short reference/TreeCorr-5.1.4/` clean).
