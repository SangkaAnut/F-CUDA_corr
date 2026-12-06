# Phase P12 Report — CUDA Fortran GPU Performance Overhaul, Mixed-Precision Fast Mode & GPU Safety Hardening

- **Date:** 2026-12-05 (all gates re-executed 2026-12-06, Stage 3B)
- **Branch:** `phase/P12-gpu-optimization` (branched from `main` @ `39721aa`)
- **Host / Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (`cc=8.9`, `sm_89`, `8188 MiB` VRAM), 22-thread x86_64 CPU (15 GiB RAM), WSL2 `/dev/dxg` (WDDM 500 ms slice watchdog), `nvfortran 26.9` + `gfortran-15`
- **Reviewer Verdict:** `PASS` on the pre-Stage-3B tree (independent `P12 Independent Gate Verifier`; conversation `25bfa9d2-1bf7-4383-bde0-9e036251d9e9`). Stage 3B re-executed every gate after fixing 5 failing F10 unit tests (§6); the numbers below are the re-executed measurements. **P12.5 post-fix independent gate verification returned `PASS` on 2026-12-06** (clean-build audit, all 15 review findings + the extra `fix_upstream_quirks` 2-pt bug re-inspected at source level, every gate re-executed live; see §6.4).

---

## 1. Architecture & Safety Summary (Tasks 1–5)

- **Task 1 — 64-Byte `fc_node_t` Device AoS, Persistent Scratch Arena & Runtime Controls ([fcd_device.cuf](../src/cuda/fcd_device.cuf), [fc_capi.F90](../src/capi/fc_capi.F90), [fcorr.h](../include/fcorr.h)):**
  - Added `fcd_ensure_tree_nodes` uploading `fc_node_t` (`64` bytes/node) once per field, eliminating `merge()` OOB placeholder device array loads (`S4-06`).
  - Added persistent high-water-mark device scratch buffers (`g_scr_i32`, `g_scr_dp`) and explicit `cudaMemcpy` slice helpers (`fcd_h2d_i32`, `fcd_d2h_i32`, `fcd_h2d_dp`, `fcd_d2h_dp`, `fcd_set_i32_1`, `fcd_get_i32_1`), eliminating `nvfortran 26.9` `pgf90_dev_copy` full-arena host-device roundtrips (`0` calls across all 5 GPU `.o` files).
  - Resolved `S4-01` (checked CUDA/allocator statuses and `cudaGetLastError()`/`cudaPeekAtLastError()`, negative `rc` propagation through C-API to Python `RuntimeError`, zero-bin/zero-grid launch guards) and `S4-19` (dynamic GPU field handle table growth beyond `65,536` handles).
  - Added runtime GPU execution controls `fc_{set,get}_gpu_precision` (`0=fp64` default, `1=fp32` opt-in) and `fc_{set,get}_gpu_deterministic` (`0=default`, `1=bitwise`), wired into [backend.py](../python/fcorr/backend.py), [\_\_init\_\_.py](../python/fcorr/__init__.py), [sitecustomize.py](../python/sitecustomize.py), [fc_config.f90](../src/cli/fc_config.f90), [fcorr2_main.f90](../src/cli/fcorr2_main.f90), and [fcorr3_main.f90](../src/cli/fcorr3_main.f90).
- **Task 2 — On-Device 3-Point `LogRUV` / `LogSAS` Subtree-DFS ([fcd_corr3_tri.cuf](../src/cuda/fcd_corr3_tri.cuf), [fcd_corr3_tri_spec.inc](../src/cuda/fcd_corr3_tri_spec.inc), [fcd_corr3.cuf](../src/cuda/fcd_corr3.cuf)):**
  - Replaced host triangle collection (`gpu_tri_collect*`) and 65,536-triangle PCIe streaming (`C4`) with OpenMP coarse node-triple seeding (including CSR neighbor-list pre-filtering for `LogSAS` `Arc` where `max_size = 0.0`, `integer(i64)` capacities fixing `S4-05`, and adaptive slice sizing) plus on-device iterative subtree-DFS across 6 specialized kernels and a generic fallback kernel (`S4-22` `i32` shadowing fixed).
  - Supports both shared/striped `atomicAdd` default mode and opt-in lane-ordered bitwise `deterministic=True` mode.
- **Task 3 — Zero-Churn Arena-Backed `LogMultipole` ([fcd_corr3_mp.cuf](../src/cuda/fcd_corr3_mp.cuf)):**
  - Removed all in-loop `cudaMalloc`/`cudaFree` allocations, fixed `fcd_mp_inherit_level_kernel` `grid.y > 65535` silent failure (`S4-01`) via 1D `grid.x` indexing, enforced work-bounded sub-DAG slicing (`S4-04`), and accelerated `split1` pruning via `f%nodes` AoS iterative traversal.
- **Task 4 — 2-Point Lockstep Frontier Specialization & Exact Slice Tuning ([fcd_frontier2.cuf](../src/cuda/fcd_frontier2.cuf), [fcd_frontier2_spec.inc](../src/cuda/fcd_frontier2_spec.inc), [fcd_exact2.cuf](../src/cuda/fcd_exact2.cuf)):**
  - Migrated `fcd_frontier2` to `d_nodes` AoS (`S4-06`), instantiated 18 lockstep specialized kernels (`0` `.local` stack bytes, `0` `call.uni`), and fixed `S4-03` (`n_seed > stack_cap` wave streaming + `avail >= 4` host spill guard).
  - Tuned `fcd_exact2.cuf` (`FCD_SLICE_PAIR_CAP = 131072`, `FCD_MAX_OPS_PER_SLICE = 32000000`, `24000000` for `GG`/`tier2`, OpenMP parallel bucket pruning `S4-20`).
- **Task 5 — Opt-In Mixed-Precision Fast Mode ([fcd_fast_fp32.cuf](../src/cuda/fcd_fast_fp32.cuf)):**
  - Compiled separately with `FFLAGS_GPU_FAST := -O3 -mp -cuda -gpu=cc89,fastmath,rdc -fPIC -Mpreprocess -D_CUDA` alongside IEEE FP64 parity modules (`-O2 -Kieee -Mnofma -gpu=cc89,nofma,rdc`).
  - Computes coordinate displacements in `real(dp)` (`sub.f64` + `cvt.f32.f64`), inner geometry/projections in `real(sp)` with inline FP64 boundary tie-breakers (`split_near` / `near_edge`), and accumulates into `real(dp)` histograms.

---

## 2. Gate P12.1 — Clean Build, F2018 Conformance, PTX & Safety Checks

- **Build (`make -j8 gfortran nvfortran gpu stdpar fcorr2_cpu fcorr2_gpu fcorr3_cpu fcorr3_gpu tie_lib test_fortran`, re-run by Stage 3B after the fixes; the original P12.1 gate used `make clean && make -j8 ...`):** `0` errors, `0` warnings across all `src/cuda/*.cuf`, `src/capi/fc_capi.F90`, `src/core/*`, and P12-modified/added lines (only pre-existing warnings remain: 8 `NVFORTRAN-W-0468` on unmodified lines `175–182` of `src/cli/fcorr2_main.f90`, 2 `-Wstringop-overread` at `src/cli/fc_config.f90:214`, and 2 `-Wstringop-overread` at `src/cli/fc_io.f90:712`; the `fcorr2_main`/`fc_config` line numbers moved down by the P12 edits and were re-confirmed in the P12.5 clean build).
- **Fortran Unit Tests (`test_fortran`):** `6/6 PASS` (`test_tree_core`, `test_corr2_core`, `test_corr3_core` on both `gfortran-15` and `nvfortran`).
- **Hygiene & F2018 Conformance:** `0` root `*.mod` files; `0` host Fortran lines `> 132` chars across `src/{core,capi,cli,stdpar}/**/*.{f90,F90,inc}`; `reference/TreeCorr-5.1.4/` completely git-clean (`0` modified and `0` untracked files).
- **PTX & Object Audits (`cuobjdump -ptx` / `cuobjdump -res-usage` / `objdump -dr`):**
  - `build/obj_gpu/cuda/fcd_fast_fp32.o`: `fma.rn.ftz.f32 = 618`, `sqrt.approx.ftz.f32 = 43`, `lg2.approx.ftz.f32 = 10`.
  - Local-memory traffic (`ld.local` / `st.local`): `fcd_frontier2.o = 93 / 173`, `fcd_exact2.o = 63 / 108`, `fcd_corr3_tri.o = 1287 / 4359`, `fcd_corr3_mp.o = 129 / 709`, `fcd_fast_fp32.o = 218 / 501`. `cuobjdump -res-usage` reports `LOCAL:0` for every specialized kernel (no local arrays); the non-zero `STACK` (`800 B` `frontier2_gen_tier1`, `2248 B` `tri3_t1_sas_ef`, `4896 B` `tri3_dfs_det`) is the out-of-line device-call ABI under `-rdc`, not register spilling (these per-thread frames are resolved only in the linked `build/libfcorr_gpu.so`: the individual `-rdc` `.o` files report `STACK:0`, P12.5). The earlier "`0` `.local` depot bytes, `0` `call.uni`" claim was not reproducible and is replaced by these measurements.
  - `merge()` placeholder device loads (`S4-06`): `0` across `fcd_frontier2` and `fcd_corr3_*`.
  - `pgf90_dev_copy` host-stub copies: `0` across `fcd_frontier2.o`, `fcd_exact2.o`, `fcd_corr3_tri.o`, `fcd_corr3_mp.o`, and `fcd_fast_fp32.o`.

---

## 3. Gate P12.2 — Full FP64 Parity, Safety, Determinism, L1 & L3 Suites

- **Python Unit & Safety Suite (`pytest -v tests/unit/`):** **`52/52 PASS`** (`0` failed, `0` skipped, `51.29 s`) on the post-repair final build — the `47` tests recorded in Stage 3B plus `5` in [test_p12_verdict_fixes.py](../tests/unit/test_p12_verdict_fixes.py), which cover the `C1`–`C4` code-review findings. The pre-existing suite contains [test_p12_memleak_compat_fixes.py](../tests/unit/test_p12_memleak_compat_fixes.py) (all 15 findings of `CODE_REVIEW_MEMLEAK_COMPAT.md`) plus `test_p12_gpu_safety_and_fp32.py`, covering `S4-01a` `nbins=0` `rc < 0` + `cudaPeekAtLastError()==0`, `S4-01b` `LogMultipole` `N=150,000, max_top=0` `grid.y > 65535`, `S4-03` `98.67M`-seed 2-pt frontier, bitwise+OMP `1 vs 8` invariance under `deterministic=True` across `LogRUV`/`LogSAS_tri`/`LogSAS_mp`/`LogMultipole`, and `fp32` -> `fp64` restore.
- **2-Point GPU L1 (`181/181` vs `oracle/refs/t1`, post-repair `OMP_NUM_THREADS=8`):** **181/181 PASS**, `0` boundary ties, `worst_max_rel_err = 3.739e-13 <= 1e-12`, `max_slice_ms = 61.87 ms < 500 ms`, `peak_vram_mib = 177.652 MiB` ([p12r_l1_2pt_gpu.json](p12r_l1_2pt_gpu.json)).
- **3-Point GPU L1 (`121/121` vs `oracle/ref_l1_3pt_t1`, post-repair `OMP_NUM_THREADS=8`):** **121/121 PASS**, `0` `ntri` mismatch bins, `worst_rel = 1.775e-14 <= 1e-12` ([p12r_l1_3pt_gpu.json](p12r_l1_3pt_gpu.json)).
- **Upstream TreeCorr GPU determinism:** `test_gg.py::test_gg` **1 PASSED** in `4.62 s` and `test_nnn.py::test_nnn_logruv` **1 PASSED** in `50.37 s`, both under `FCORR_BACKEND=gpu FCORR_GPU_DETERMINISTIC=1` with `PYTHONPATH=python` (the `gg` test must run from `reference/TreeCorr-5.1.4/tests`, which is where its `configs/gg.yaml` lives; superseded by the full L2 GPU runs in §3.1).
- **Level-3 `fcorr2` CLI (`unset OMP_NUM_THREADS`, post-repair):** **96/96 configs (98 output files) PASS** in `188.105 s` (`worst_rel_cpu_vs_corr2 = 4.374e-13`, `worst_rel_gpu_vs_corr2 = 4.374e-13`, `worst_rel_gpu_vs_cpu = 7.342e-14`, [p12r_l3_2pt_summary.json](p12r_l3_2pt_summary.json)).
- **Level-3 `fcorr3` CLI (`unset OMP_NUM_THREADS`, post-repair):** **50/50 configs (52 output files) PASS** in `116.67 s` (`worst_rel_cpu_vs_corr3 = 4.811e-12`, `worst_rel_gpu_vs_corr3 = 4.491e-12`, `worst_rel_gpu_vs_cpu = 1.863e-12`, [p12r_l3_3pt_summary.json](p12r_l3_3pt_summary.json); LogSAS rows use the gate's `logsas_rtol = 1e-11` override).

### 3.1 Live Post-P12 L2 GPU TreeCorr Suite (both determinism modes)

The full upstream TreeCorr 5.1.4 L2 suites were re-run on the post-`C1`–`C4` (Milestone 2 remediation) tree for **both** determinism modes and for both 2-pt and 3-pt. This supersedes the P9-only 3-pt GPU figure; full method and the linking remediation record are in [REPORT_P12_VERDICT_REMEDIATION.md](REPORT_P12_VERDICT_REMEDIATION.md). All runs used `OMP_NUM_THREADS=8`.

| Suite | Mode | Result | Failures | Artifact |
|---|---|---|---|---|
| 2-pt GPU (27 non-MPI files, `221` tests) | `FCORR_GPU_DETERMINISTIC=1` | **`215/221 PASS`** | `6` allowlisted `offline_wiki_403`, `0` unallowlisted (all `18` `atomicAdd ==` + all `5` mixed 3-pt pass) + 2-rank MPI+GPU PASS | [p12r_treecorr_2pt_gpu_det.xml](p12r_treecorr_2pt_gpu_det.xml) |
| 2-pt GPU (27 non-MPI files, `221` tests) | default `FCORR_GPU_DETERMINISTIC=0` (`atomicAdd`) | **`197/221 PASS`** | `24` allowlisted (`6` `offline_wiki_403` + `18` `gpu_atomic_nondeterminism_eq`), `0` unallowlisted | [p12r_treecorr_2pt_gpu_default.xml](p12r_treecorr_2pt_gpu_default.xml) |
| 3-pt GPU (10 non-MPI files, `130` tests) | `FCORR_GPU_DETERMINISTIC=1` | **`128/130 PASS`** | `2` P0-baseline (`test_ggg.py::test_map3_logmultipole` `offline_wiki_403`, `test_kgg.py::test_kgg_logsas_jk` `upstream_stochastic_seed`), `0` unallowlisted; `5/5` mixed 3-pt + 2-rank MPI+GPU PASS | [p12r_treecorr_3pt_gpu_det.xml](p12r_treecorr_3pt_gpu_det.xml) |
| 3-pt GPU (10 non-MPI files, `130` tests) | default `FCORR_GPU_DETERMINISTIC=0` (`atomicAdd`) | **`125/130 PASS`** | the `2` P0-baseline failures above + `3` `c1 == c2` repeatability assertions (`test_nnn.py::test_nnn_logruv`, `test_kkk.py::test_kkk_logruv`, `test_ggg.py::test_ggg_logruv`) that all pass under `FCORR_GPU_DETERMINISTIC=1` | [p12r_treecorr_3pt_gpu_default.xml](p12r_treecorr_3pt_gpu_default.xml) |

The earlier P9 `128/130` / `0` GPU-non-determinism 3-pt figure is therefore **not** presented as the current P12 result: under the P12 default `atomicAdd` mode the three `LogRUV`/`KKK`/`GGG` `c1 == c2` repeatability assertions diverge (`125/130`), and bitwise repeatability requires `FCORR_GPU_DETERMINISTIC=1`.

---

## 4. Gate P12.3 — Opt-In Mixed-Precision (`precision="fp32"`) Accuracy Gate

All **23/23** workloads in [run_p12_fp32_gate.py](../tests/run_p12_fp32_gate.py) passed within `rtol <= 1e-5` (worst observed `4.629e-7`, `logsas_mp_ggg_sph_arc`). The table below records the **Stage 3B run** (`max_slice_ms = 82.27 ms < 500 ms`, `restore_2pt_rel = 1.410e-14`, `restore_3pt_rel = 2.874e-15`); the **P12.5 audit run** (§6.4) measured `68.05 ms` and `1.230e-14` / `3.029e-15`, and the **post-remediation final-build run** in [p12r_fp32_gate.json](p12r_fp32_gate.json) measured `69.96 ms` and `1.092e-14` / `3.417e-15` (same `23/23 PASS` and `worst_rel = 4.629e-7`). `Peak VRAM (MiB)` is the uninflated per-workload high-water mark (finding #15: the scratch arena and global events are released and no longer counted in the peak), so the column no longer grows monotonically with workload order:

| Workload | Worst Rel Err vs FP64 | Max Slice (ms) | Slices | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|
| `2pt_sph_NN_tree_100k` | `7.808e-08` | 4.16 | 50 | 140.46 |
| `2pt_sph_NN_exact_20k` | `7.954e-08` | 11.59 | 1 | 14.16 |
| `2pt_sph_NG_tree_100k` | `8.494e-08` | 0.07 | 17 | 36.30 |
| `2pt_sph_NG_exact_20k` | `1.533e-07` | 5.90 | 1 | 29.55 |
| `2pt_sph_GG_tree_100k` | `1.636e-07` | 5.91 | 48 | 168.85 |
| `2pt_sph_GG_exact_20k` | `2.629e-07` | 17.59 | 1 | 42.71 |
| `2pt_flat_NN_tree_100k` | `6.446e-08` | 3.12 | 95 | 181.54 |
| `2pt_flat_NN_exact_20k` | `6.490e-08` | 22.41 | 1 | 55.09 |
| `2pt_flat_NG_tree_100k` | `6.337e-08` | 0.11 | 14 | 75.40 |
| `2pt_flat_NG_exact_20k` | `6.573e-08` | 14.03 | 1 | 69.22 |
| `2pt_flat_GG_tree_100k` | `1.383e-07` | 5.67 | 95 | 208.52 |
| `2pt_flat_GG_exact_20k` | `1.443e-07` | 35.42 | 1 | 82.22 |
| `logsas_nnn_3d_euc` (`triangle`) | `1.118e-08` | 15.98 | 7 | 214.72 |
| `logsas_ggg_flat_euc` (`triangle`) | `2.988e-07` | 82.27 | 3 | 216.30 |
| `logsas_ggg_sph_arc` (`triangle`) | `2.436e-07` | 8.50 | 5 | 216.34 |
| `logsas_mp_ggg_flat_euc` (`triangle`) | `2.290e-07` | 2.30 | 16 | 81.58 |
| `logsas_mp_ggg_sph_arc` (`triangle`) | `4.629e-07` | 1.26 | 42 | 81.05 |
| `logruv_ggg_flat_euc` | `1.613e-07` | 30.79 | 2 | 174.02 |
| `logruv_kgg_cross_flat_euc` | `1.707e-07` | 24.20 | 3 | 216.64 |
| `logruv_nnn_sph_arc` | `1.495e-08` | 0.70 | 5 | 215.68 |
| `logmp_nnn_3k_n10` | `2.238e-10` | 2.03 | 58 | 82.35 |
| `logmp_ggg_3k_n10` | `1.238e-07` | 1.51 | 58 | 83.76 |
| `logmp_ggg_3k_n50` | `3.471e-07` | 5.90 | 64 | 87.34 |

---

## 5. Gate P12.4 — Quiet-Machine Interleaved Benchmark ([bench_p12_gpu.py](../bench/bench_p12_gpu.py))

Recorded in [p12_gpu_bench.json](../bench/p12_gpu_bench.json) (`load_before`: `13:55:38 up 15:52, 0 users, load average: 2.46, 2.20, 4.01`; `load_after`: `14:23:48 up 16:20, 0 users, load average: 3.16, 5.99, 7.23`). All `ntri`/`npairs` counts match exactly between `native`, `fcorr_cpu`, and `fcorr_gpu_fp64`, and every GPU kernel slice is `< 500 ms` (peak `339.724 ms`).

### Suite 1 — 3-Point `LogRUV` / `LogSAS` Triangle Benchmarks (Warm Wall Time, Seconds)

P12 versus pre-P12 GPU on the rows where a pre-P12 measurement exists: P12 `fp64` is `5.8–7.6x` faster (`5.78x` on `logruv_nnn_sph_arc`, `7.58x` on `logsas_nnn_3d_euc`, and `>7.06x` against the `>84 s` pre-P12 timeout on `logsas_ggg_flat_euc`), while `fp32` is `9.05–13.78x` faster and `>20.67x` on that timeout row. For `LogMultipole`, P12 `fp64` is `3.6–5.4x` faster on the three non-timeout rows (`4.74x` `5k_n10` `NNN`, `5.41x` `5k_n10` `GGG`, `3.63x` `5k_n100` `GGG`) and `fp32` is `4.3–5.9x`; `fp32` finishes `logmp_ggg_20k_n100` in `20.42 s` against the `>25 s` pre-P12 timeout while `fp64` takes `27.91 s`, so no measured speedup is quoted for that row.

| Benchmark (`ntri`) | Native `4t` | Native `22t` | `fcorr` CPU `4t` | `fcorr` CPU `22t` | Pre-P12 GPU | P12 GPU `fp64` | P12 GPU `fp32` | `fp32` Max Slice (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `logsas_nnn_3d_euc` (`119,837,655`) | 3.1759 | **1.4031** | 4.3326 | 2.0141 | 24.825 | 3.2755 | 1.8009 | 23.050 |
| `logsas_ggg_flat_euc` (`498,075,496`) | 6.6652 | **3.3798** | 7.8213 | 3.8662 | `>84s` timeout | 11.8967 | 4.0634 | 42.201 |
| `logsas_ggg_sph_arc` (`68,834,419`) | 2.6715 | **1.2316** | 3.5305 | 1.8026 | — | 3.1612 | 1.4670 | 27.092 |
| `logruv_ggg_flat_euc` (`134,564,286`) | 2.8060 | 1.5420 | 3.1710 | 1.5066 | — | 6.0652 | **1.3154** | 39.877 |
| `logruv_kgg_cross_flat_euc` (`110,391,709`) | 2.6536 | **1.4670** | 3.3656 | 1.6776 | — | 8.1361 | 2.6957 | 36.478 |
| `logruv_nnn_sph_arc` (`18,455,605`) | 1.4480 | **0.5911** | 1.5445 | 0.8535 | 6.413 | 1.1099 | 0.7083 | 5.516 |

Only the fastest warm wall time in each row is bold. `fp64` GPU here is a strict `1e-12` parity mode, not a speed mode: on this consumer Ada GPU (`1:64` FP64:FP32) it is slower than native `22t` on all six Suite-1 rows, and it is the fastest column in none of them. Across the whole 3-pt benchmark it beats native `22t` only on `logmp_ggg_5k_n100` (`3.48 s` vs `6.31 s`, Suite 2).

### Suite 2 — 3-Point `LogMultipole` Scaling Benchmarks (Warm Wall Time, Seconds)

`ntri` is the true triangle count `np.sum(ntri[:, :, max_n])`. Upstream TreeCorr `corr3base.py:2392` broadcasts the `ntri[:, :, max_n]` slot over all `2 * max_n + 1` multipole slots, so the earlier per-row values `684,808,878,642` / `6,549,728,659,926` / `407,087,914,979,850` were `21x` / `201x` / `201x` slot sums; the slot sum is preserved as `ntri_slot_sum` in [p12_gpu_bench.json](../bench/p12_gpu_bench.json).

| Benchmark (`ntri`) | Native `22t` | `fcorr` CPU `4t` | `fcorr` CPU `22t` | Pre-P12 GPU | P12 GPU `fp64` | P12 GPU `fp32` | `fp32` Max Slice (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `logmp_nnn_5k_n10` (`32,609,946,602`) | 0.0171 | 0.0303 | **0.0161** | 0.972 | 0.2051 | 0.1996 | 3.859 |
| `logmp_ggg_5k_n10` (`32,609,946,602`) | **0.0307** | 0.0599 | 0.0345 | 1.665 | 0.3077 | 0.2838 | 3.611 |
| `logmp_ggg_5k_n100` (`32,585,714,726`) | 6.3102 | — | 6.3427 | 12.616 | 3.4792 | **2.9036** | 30.708 |
| `logmp_ggg_20k_n100` (`2,025,313,009,850`) | 26.0947 | — | 24.9743 | `>25s` timeout | 27.9123 | **20.4212** | 43.353 |

### Suite 3 — 2-Point Spherical `{GG, NG, NN}` Benchmarks (Warm Wall Time, Seconds)

| Case (`npairs`) | Native `22t` | `fcorr` CPU `22t` | Pre-P12 GPU | P12 GPU `fp64` | P12 GPU `fp32` | `fp32` Max Slice (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `100k exact GG` (`102,059,543`) | **0.2738** | 0.2792 | 0.8176 | 0.7167 | 0.4776 | 5.119 |
| `100k exact NG` (`204,301,209`) | **0.4660** | 0.5104 | 0.9532 | 1.1011 | 0.7906 | 4.093 |
| `100k exact NN` (`102,059,543`) | **0.1976** | 0.2528 | 0.3716 | 0.4935 | 0.3122 | 3.302 |
| `100k tree GG` (`102,075,793`) | 0.1170 | **0.1115** | 0.3057 | 0.2664 | 0.1408 | 5.274 |
| `100k tree NG` (`204,330,606`) | 0.2082 | **0.2056** | 0.4614 | 0.4315 | 0.2162 | 3.892 |
| `100k tree NN` (`102,075,793`) | 0.0983 | 0.1000 | 0.2100 | 0.1944 | **0.0964** | 3.237 |
| `1M tree GG` (`10,204,255,261`) | **2.4779** | 2.9976 | 5.4574 | 4.7522 | 2.6438 | 4.384 |
| `1M tree NG` (`20,413,034,799`) | 4.7775 | 5.3988 | 9.9512 | 7.7086 | **4.2962** | 3.292 |
| `1M tree NN` (`10,204,255,261`) | 1.8876 | 2.0832 | 3.3228 | 3.3749 | **1.7033** | 2.614 |
| `4M tree GG` (`163,268,303,751`) | 14.3778 | 13.8504 | 24.3380 | 22.2435 | **12.3610** | 4.656 |
| `4M tree NG` (`326,563,519,532`) | 25.8955 | 25.2203 | 40.1903 | 36.4366 | **20.2627** | 3.568 |
| `4M tree NN` (`163,268,303,751`) | 11.2186 | 11.6152 | 15.6551 | 15.3927 | **7.9915** | 2.863 |

Only the fastest warm wall time in each row is bold; `fp32` is fastest in `6/12` rows, native `22t` in `4/12` and `fcorr` CPU `22t` in `2/12` (`6/12 + 4/12 + 2/12 = 12/12`; one row, `100k tree NN`, is an effective tie decided by ~2%, within run-to-run noise). **`fp64` GPU is a strict `1e-12` parity mode on this consumer Ada GPU (`1:64` FP64:FP32 ratio), not a speed mode:** it is slower than native `22t` CPU on all 12 rows, and slower than the pre-P12 GPU on `100k exact NN` (`0.4935 s` vs `0.3716 s`, `32.8%` slower), `100k exact NG` (`1.1011 s` vs `0.9532 s`, `15.5%` slower) and `1M tree NN` (`3.3749 s` vs `3.3228 s`, `1.6%` slower).

---

## 6. Stage 3B — Gate Execution & Report Reconciliation

`pytest tests/unit/` initially failed **5/47** (all `F10` spill-cap / pre-expansion tests). All five now pass and every gate above was re-executed on the fixed tree.

### 6.1 Root causes and fixes

1. **`GGG` `LogSAS` `ntri` mismatch (8/80 bins, exact `d2`/`d3` swaps at `kphi=0`).** The `F10` fixture tail was *exactly collinear* (`x = 6 + 1.5·2^-k`, `y = 2 + 0.5·2^-k`, i.e. `y = x/3`). For exactly degenerate triangles the orientation cross product is a knife edge, and the reference itself has no canonical answer: **upstream TreeCorr 5.1.4** (no `fcorr`) reproduces `fcorr`-CPU bit-for-bit for one input order but changes by up to `32` `ntri` counts when the same 30 points are permuted; `fcorr`-GPU likewise moves (`6..60`). Exact `GPU == CPU` `ntri` parity is therefore not well posed on that data. The fixture tail is now a hierarchically spaced (radius halving) spiral: deep and unbalanced as before, but non-degenerate. Upstream, `fcorr`-CPU and `fcorr`-GPU now agree exactly (`3,040,269` `LogSAS` + `1,729,032` `LogRUV` triangles); per-point-triangle cross-checks over the whole 37-point subset (`1,109` candidate triples) were already identical.
2. **Device-only orientation divergence.** The six specialized 3-pt kernels duplicated the cross product inline (`a*b - c*d > 0`); `fcd_fast_fp32.cuf` is compiled with `-gpu=...,fastmath`, and `fcd_corr3_tri.o` carried `1164` `fma.rn.f64` (`179` per `SAS` specialized kernel), so near-degenerate triangles could take the opposite (mirror) branch than the host. All nine inline copies now call the shared `fc_metric_ccw_raw` (one implementation for CPU / fp64-GPU / fp32-GPU) and the fp32 sites compare products instead of subtracting them — algebraically identical, but impossible to contract into an FMA. (`fcd_fast_fp32.o` `fma.rn.ftz.f32`: `621 → 618`.)
3. **The ceiling test could never see the fallback notice.** Spilling begins only once a thread-private DFS stack (`64` entries) is full, which no test-sized catalogue reaches — verified with `spill_cap = 1` and even `2,000`-point catalogues — so `spill_cap == spill_cap_max` never overflowed. Added the `FCORR_TEST_FORCE_CPU_FALLBACK` host hook (alongside the existing `FCORR_TEST_*` hooks) that enters the same production branch (`acc` untouched) and asserts the notice plus exact CPU-fp64 parity for both precisions.

Files touched: `src/cuda/fcd_corr3_tri_spec.inc`, `src/cuda/fcd_fast_fp32.cuf`, `src/cuda/fcd_corr3_tri.cuf`, `tests/unit/test_p12_memleak_compat_fixes.py`. No production behaviour changed outside the degenerate-triangle orientation expression (bit-identical for non-degenerate input) and the test-only hook.

### 6.2 Reconciliation of `CODE_REVIEW_MEMLEAK_COMPAT.md` (15/15 resolved)

| # | Sev | Fix | Verified by |
|---|---|---|---|
| 1 | important | Frontier spill no longer compacts in place: top half is spilled to the host, so odd `stack_top` cannot drop/double a pair | `test_f01_frontier_spill_odd_stack_top_parity[fp64\|fp32]` |
| 2 | important | `fcd_free_all_scratch()` frees arena + events; called on `uninstall()` and on freeing the last live field | `test_f02_f15_*` (2 tests) |
| 3 | important | fp32 kernels honour `fix_upstream_quirks`; fp32 `LogRUV` `v=(d1-d2)/d3` uses an FP64 tie-breaker for tiny `d3` | `test_f03_*` (3 tests) |
| 4 | important | d2h error codes propagated on every path; host accumulators folded only on success | `test_f04_*` |
| 5 | important | CLI checks `rci`/negative handles and exits non-zero without writing output | `test_f05_*` |
| 6 | important | Upload failure paths release partial allocations and leave the handle reusable | `test_f06_*` |
| 7 | important | Process-wide pthread mutex serialises stateful C-API entry points | `test_f07_*` |
| 8 | important | 3-pt `deterministic=True` bitwise again (lane-ordered reductions, ordered seed gathering); docs corrected | `test_f08_f09_*` |
| 9 | important | `deterministic=True` honoured by the fp64 2-pt kernels too | `test_f08_f09_*` |
| 10 | important | Spill overflow regrows/restarts, then falls back to CPU; deep deterministic seeds host-pre-expanded; no `rc=-14` | `test_f10_*` (5 tests) |
| 11 | important | Invalid GPU env under `sitecustomize` warns and still installs; explicit `install()` still raises | `test_f11_*` (2 tests) |
| 12 | important | Post-`uninstall()` `__del__` no longer leaks; cross-library handles raise | `test_f12_*` (2 tests) |
| 13 | nit | P12 symbols bound opportunistically, older/stale `.so` still installs | `test_f13_*` |
| 14 | nit | One env parser for CLI and Python (`yes/on/true/1`, unknown → warning) | `test_f14_*` |
| 15 | nit | `move_alloc` through a `TARGET` temporary; peak VRAM no longer counts retained scratch (§4 table) | `test_f02_f15_*` |

### 6.3 Corrections applied to this report

- Unit-test count `22/22 → 47/47`; every L1/L2/L3 wall time and metric re-measured on the post-fix tree.
- `fcd_fast_fp32.o` `fma.rn.ftz.f32` `621 → 618`.
- The `fcd_frontier2` "`0` `.local` depot bytes, `0` `call.uni`" claim was **not reproducible** and is replaced by measured `ld.local`/`st.local`/`call.uni` counts and `cuobjdump -res-usage` (`LOCAL:0`, `STACK` from the out-of-line-call ABI).
- The Gate P12.3 `Peak VRAM` column was a cumulative high-water mark that grew with workload order (`140 → 351 MiB`); replaced by the uninflated per-workload peaks (`14.16 – 216.64 MiB`).
- The Gate P12.5 verdict was labelled as pre-Stage-3B; the independent re-review of the post-fix tree has since been executed and recorded in §6.4 (`PASS`).

### 6.4 P12.5 — Independent Gate Verification of the Post-Stage-3B Tree (`PASS`)

Auditor: Hermes `P12.5 Independent Gate Verifier` (session `local-61a68bf3df679a4d0f6c184987cbefc648750c02d6c0267c2567cdc7804e55ba`), 2026-12-06. Method: strictly read-only source audit + live re-execution on the current working tree (`phase/P12-gpu-optimization`, `git status` byte-identical to the Stage-3B snapshot: 21 modified + 22 untracked). No source file was changed by this audit.

**Verdict: `PASS`** — all 15 `CODE_REVIEW_MEMLEAK_COMPAT.md` findings plus the extra `fix_upstream_quirks` 2-pt bug in `src/cuda/fcd_frontier2_spec.inc` are implemented as described, and every re-executed gate passes.

Live results re-measured by this audit:

| Gate | Result |
|---|---|
| `make clean && make -j8 gfortran nvfortran gpu stdpar fcorr2_cpu fcorr2_gpu fcorr3_cpu fcorr3_gpu tie_lib test_fortran` | exit `0`, `0` errors, `12` pre-existing warnings only, `6/6` Fortran tests PASS |
| Hygiene | `0` root `*.mod`, `0` host Fortran lines `> 132` chars (`28` files scanned), `0` tracked changes in `reference/TreeCorr-5.1.4` |
| `pytest -v tests/unit/` | **47/47 PASS** in `29.51 s` (`0` skips) |
| `tests/run_p12_fp32_gate.py` (P12.5 audit run) | **23/23 PASS**, worst `4.629e-07` (`logsas_mp_ggg_sph_arc`), max slice `68.05 ms`, fp64 restore `1.230e-14` / `3.029e-15`, per-workload peak VRAM `14.16 – 216.64 MiB` (uninflated; post-remediation run in [p12r_fp32_gate.json](p12r_fp32_gate.json): `69.96 ms`, `1.092e-14` / `3.417e-15`) |
| L1 2-pt GPU (re-run) | `181/181 PASS`, `0` ties, worst `3.763e-13`, `24221` slices, max slice `64.42 ms`, peak VRAM `177.652 MiB` |
| L1 3-pt GPU (re-run) | `121/121 PASS`, `0` `ntri` mismatch bins, worst `1.843e-14`, `gpu_calls = 128`, `611` slices, max slice `8.27 ms`, peak VRAM `111.659 MiB` |
| `FCORR_BACKEND=gpu FCORR_GPU_DETERMINISTIC=1` `test_gg.py::test_gg` + `test_nnn.py::test_nnn_logruv` | **2 PASSED** in `39.23 s` |
| PTX / object audit | `0` `pgf90_dev_copy` in all 5 GPU `.o`; `fma.rn.ftz.f32 = 618`, `sqrt.approx.ftz.f32 = 43`, `lg2.approx.ftz.f32 = 10`; `ld.local`/`st.local` counts reproduce exactly; `LOCAL:0` for all `100` cubin functions; `STACK` `800`/`2248`/`4896` B reproduced on `build/libfcorr_gpu.so` |
| `sitecustomize` live (`FCORR_GPU_PRECISION=float32`, `FCORR_GPU_DETERMINISTIC=bogus`) | `RuntimeWarning` naming the variable, backend still installed as `device=gpu`, `precision=fp64`, `deterministic=False` |

Source-level audit (per finding): **#1** top-half `fcd_d2h_i32_off` spill + `i64 spill_top/spill_cap` in both `fcd_frontier2.cuf:1282-1305` and `fcd_fast_fp32.cuf:951-975` (the remaining `fcd_copy_i32_pair_kernel` writes emitted children at `pop_start`, disjoint from the live stack — no overlap); **#2** `fcd_ensure_events` destroys `g_ev_start` on the second `cudaEventCreate` failure, `fcd_free_all_scratch` frees arena + both events, `fc_gpu_release_scratch` exported in `include/fcorr.h` / `fc_capi.F90:184` / `backend.py:509` / `__init__.py`, auto-release in `c_fc_field_free` when no field is active and in `uninstall()`, `fcd_scr_grow_cap` = 2× ≤ 1 MiB / ×1.25 ≤ 16 MiB / exact above, stacks and spill caps seeded from `n_seed`/`tot_seeds`; **#3** fp32 `thresh_q_s = merge(-minvsq_s, maxvsq_s, fix_q_i32 /= 0)` at `fcd_fast_fp32.cuf:1358/1781` exactly mirroring `fcd_corr3_tri_spec.inc:438-439`, and `fcd_frontier2_spec.inc:117` unconditionally `s1ps2sq / rsq` (matches `BinType.h:144`, `fc_bintype.F90:153`, `fc_corr2_spec.inc:140`); **#4** `copy_mp_acc_to_host` returns `rc` (`stat=` checked, `-11` on alloc failure, no fold on failed d2h) and every `fcd_d2h_dp` site folds into the caller only under `rc == 0`; **#5** `check_cli_rc`/`check_cli_handle` in both CLIs with every `rci` chain and `fc_field_create` guarded (fcorr3 handle checks are `>= 1`); **#6** `cleanup_{nodes,sumsq,exact}_partial` called before allocating and on every error exit, leaving `*_uploaded = .false.` and zero leaks; **#7** 33 locked entry points in `fc_capi.F90`, every path unlocks exactly once before returning (lock/unlock balance verified per procedure), plus `threading.RLock` in `_treecorr.py`; **#8/#9** `fc_gpu_deterministic = 0` default documented consistently in `README.md:10`, `docs/EQUIVALENCE.md:46/49`, `docs/USAGE.md:56-64/80/107`, `include/fcorr.h:18-19`, `tests/l2_treecorr/allowlist_3pt_gpu.json:9/19`, with atomic-free `fcd_exact2_det_kernel` (0 atomics), `fcd_frontier2_det_kernel` (atomics only on the `d_err`/`d_active` control scalars, per-lane accumulation, host pre-expansion at `h1+h2 > 120` for `STK_CAP = 192`) and `fcd_tri3_dfs_det_kernel` (global `seed_base` lane mapping at `fcd_corr3_tri.cuf:688-693`); **#10** `FCD3_DET_HMAX = 75` host pre-expansion, `FCD3_POP_MAX = 32768` sub-slices, `fcd3_spill_regrow` (cap → 32 MiB, slice ÷ 4, restart) and `tri3_cpu_fallback` (`FCD3_RC_CPU_FALLBACK` never surfaced as `rc = -14`); **#11/#14** `_resolve_precision`/`_resolve_deterministic` warn-and-fall-back on env values but raise on explicit arguments, `sitecustomize` delegates to `install()`, `fc_config.f90 parse_bool_strict` + `resolve_gpu_controls` share the `1/true/yes/on/t` grammar; **#12** `_FieldBase` pins `self._lib`, `__del__` frees through it, `_field_lib()` raises `RuntimeError` on mixed `.so` identities; **#13** optional `hasattr` binding with `_require_symbol` for non-default requests; **#15** `type(fcd_chunk_t), allocatable, target :: tmp(:)` in `get_gpu_slot`, `g_field_vram_bytes` + per-slot `win_bytes` with `fcd_reset_stats` seeding `peak = g_field_vram_bytes`.

Reconciliation notes (non-blocking, no implementation defect):
1. The two pre-existing warning line numbers in §2 were stale by the P12 edits (`172–179 → 175–182`, `fc_config.f90:210 → 214`); corrected in place.
2. The `STACK 800/2248/4896 B` frames are only resolved in the linked `.so` (the `-rdc` `.o` files report `STACK:0`); §2 now says so.
3. Gate P12.3 `Slices` for `2pt_sph_NN_tree_100k` / `2pt_flat_NN_tree_100k` / `2pt_flat_GG_tree_100k` re-measured as `49 / 93 / 93` (table: `50 / 95 / 95`) and the 2-pt and `LogMultipole` "Max Slice" columns mix cold and warm values per row; both are adaptive-slicing/run-order artefacts — every `worst_rel` and every `peak_vram_mib` in the table reproduces exactly.
4. `reference/TreeCorr-5.1.4` has `0` tracked modifications; its only untracked entries (`data/gg.dat`, `output/gg_m2.txt`) are written by `test_gg.py` itself when the upstream gate runs.
5. L3 `fcorr2` (`96/96`) and `fcorr3` (`50/50`) were not re-run in this audit (≈ 340 s of CLI suites); their recorded figures are internally consistent between `.md` and `.json` and were re-executed by Stage 3B on this same tree.
