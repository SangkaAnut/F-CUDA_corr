# Phase P12 Code & README Verdict Remediation Report

- **Date:** `2026-12-06`
- **Base Revision:** `main` @ `1158c02` (Phase P12)
- **Triggering Review:** `reports/CODE_REVIEW_P12_VERDICT.md` (`C1`–`C4` code findings, `D1`–`D14` documentation/benchmark findings) + Gate-2 follow-up (`fcd_grow_i32_stage_alloc`) + M4 hostile-audit reconciliation (`D-1`–`D-6`, `E-1`)
- **Overall Gate Status:** **RELEASE_CLEAN / PASS** (Milestone 2 L2 suites + post-repair final-build Gate 1 + Gate 2 `teamwork_reviewer`/`teamwork_challenger` sign-off + final Hermes `xhigh` hostile release audit)

---

## 1. Executive Summary

Following the Phase P12 review in `reports/CODE_REVIEW_P12_VERDICT.md`, all four code findings (`C1`–`C4`, including the Gate-2 `fcd_grow_i32` allocation-status follow-up), all fourteen documentation/licence/benchmark findings (`D1`–`D14`), and all six post-audit reconciliation items (`D-1`–`D-6`) were resolved and verified on the clean final build:

1. **Code (`C1`–`C4`):**
   - `C1`: Eliminated the OpenMP shared-`ctx` data race in `dispatch_exact2_gpu` / `bucket_pair_possible` and added a second-pass `row_cnt(b1)` mismatch guard (`rc = -15`).
   - `C2`: Preserved CUDA allocation/copy `istat` across `deallocate(..., stat=istat2)` cleanup paths in `fcd_ensure_i32`, `fcd_grow_i32`, and `fcd_ensure_dp` (including `fcd_grow_i32_stage_alloc`), resetting `buf%cap = 0_i64` on allocation failure.
   - `C3`: Hardened `fc_field_create` against `has_* /= 0` with `NULL` pointers (`rc = -2`) and validated mandatory output pointers in `fc_corr2_process_{auto,cross}` (`corr2_ptrs_valid`) and `fc_corr3_process_{auto,cross12,cross21,cross}` (`corr3_ptrs_valid`).
   - `C4`: Gated all `FCORR_TEST_*` diagnostic hooks behind opt-in `FCORR_ENABLE_TEST_HOOKS` in `fcd_env_test_i64`.
2. **Documentation, Licence, Benchmark & Reconciliation (`D1`–`D14`, `D-1`–`D-6`):**
   - Corrected `README.md` fp32 claims (`D1`), 3-pt speedup arithmetic (`D2`, `D-4`: `>7.06x`, `9.05–13.78x`, `>20.67x`), live post-P12 L2 GPU suites (`D3`), `fp64` parity framing (`D4`), bold-fastest table convention (`D5`), 2-pt vs 3-pt CPU parity framing (`D6`), and stale/unportable descriptions (`D8`–`D14`) including a standalone 2-Clause BSD [LICENSE](../LICENSE) with the verbatim TreeCorr notice.
   - Fixed `LogMultipole` `ntri` triangle counts vs `(2 * max_n + 1)`-slot sums (`D7`, `D-3`) in [bench_p12_gpu.py](../bench/bench_p12_gpu.py), [p12_gpu_bench.json](../bench/p12_gpu_bench.json), [README.md](../README.md), [REPORT_P12_gpu_optimization.md](REPORT_P12_gpu_optimization.md), and [REPORT_P12_gpu_optimization.json](REPORT_P12_gpu_optimization.json).
   - Reconciled all post-repair final-build Gate-1 numbers across [README.md](../README.md), [STATUS.md](../STATUS.md), [EQUIVALENCE.md](../docs/EQUIVALENCE.md), [REPORT_P12_gpu_optimization.md](REPORT_P12_gpu_optimization.md), and [REPORT_P12_gpu_optimization.json](REPORT_P12_gpu_optimization.json) (`D-2`, `D-5`, `D-6`), and produced this remediation ledger (`D-1`).

---

## 2. Resolved Code Findings (`C1`–`C4`)

| ID | Severity | Location | Root Cause | Remediation | Verification Evidence |
|---|---|---|---|---|---|
| **C1** | Important (P12) | [fcd_exact2.cuf](../src/cuda/fcd_exact2.cuf):`638, 646, 663–728, 752, 809–884` | Both `!$omp parallel do` loops in `dispatch_exact2_gpu` shared `ctx`, while `bucket_pair_possible` called `fc_metric_distsq(ctx, ...)` which mutates `ctx%normLsq` for `Rperp`/`OldRperp`. Concurrent threads could make pass 1 and pass 2 disagree, overflowing or dropping bucket pairs. | Added thread-local `type(fc_metric_ctx_t) :: ctx_loc` (`ctx_loc = ctx`) in `bucket_pair_possible`, added `firstprivate(ctx)` to both OpenMP loops, and added `mismatch_cnt` / `row_end` verification returning `rc = -15` if pass 2 ever disagrees with `row_cnt(b1)`. | `test_c1_gpu_exact_rperp_omp_race_stress` in [test_p12_verdict_fixes.py](../tests/unit/test_p12_verdict_fixes.py) (`NN_auto/cross`, `GG_auto/cross`, `NG_cross` x `Rperp`/`OldRperp` x bounded/unbounded `rpar` at `OMP_NUM_THREADS=1,8,22`: exact `npairs`, `rtol <= 1e-13` vs CPU, bitwise identical across OMP). |
| **C2** | Important (incl. Gate-2 follow-up) | [fcd_device.cuf](../src/cuda/fcd_device.cuf):`311–318, 334–381, 402–409` | `fcd_grow_i32` reused `istat` for `deallocate(tmp, stat=istat)` and `deallocate(buf%d, stat=istat)`, overwriting a failing allocation/copy status with `0`; `fcd_grow_i32_stage_alloc`, `fcd_ensure_i32`, and `fcd_ensure_dp` could also leave `rc >= 0` or stale `buf%cap` if `stat /= 0` without a CUDA sticky error. | Separated `istat2` for every `deallocate(...)` in `fcd_grow_i32`; enforced `if (rc >= 0_i32) rc = -100_i32 - abs(istat)` after `fcd_check_cuda(...)` across `fcd_ensure_i32`, `fcd_grow_i32` (`stage_alloc`, `stage_copy`, `alloc`, `restore`), and `fcd_ensure_dp`; zeroed `buf%cap = 0_i64` on allocation failure. | `test_c2_grow_i32_preserves_alloc_error` in [test_p12_verdict_fixes.py](../tests/unit/test_p12_verdict_fixes.py) (source AST/regex audit across all three routines + live driver OOM abort leg + fresh-process recovery leg + `cudaPeekAtLastError() == 0` after `rc < 0` calls). |
| **C3** | Older than P12 | [fc_capi.F90](../src/capi/fc_capi.F90):`78–132, 320, 350, 394–400, 427, 449–455, 763, 837, 1016, 1078, 1140, 1203` | `fc_field_create` redirected `NULL` optional pointers (`z`, `d1`, `d2`, `wpos`) to a 1-element `dummy` while still forwarding `has_* /= 0` into `fc_field_init`; `fc_corr2_process_*` and `fc_corr3_process_*` did not reject missing mandatory output buffers before executing. | Added explicit rejection (`handle = -2`) in `fc_field_create` whenever `has_* /= 0` and the matching `c_ptr` is `NULL`, plus `.and. c_associated(...)` guards at every read/init site. Added `corr2_ptrs_valid` (`fc_corr2_process_{auto,cross}`) and `corr3_ptrs_valid` (`fc_corr3_process_{auto,cross12,cross21,cross}`) returning `rc = -2` without touching buffers when required slots are `NULL`. | `test_c3_capi_null_pointer_guards` in [test_p12_verdict_fixes.py](../tests/unit/test_p12_verdict_fixes.py) on both `libfcorr_cpu_gfortran.so` and `libfcorr_gpu.so` (sentinel-buffer preservation verified across `fc_field_create`, 2-pt `NN`/`KK`/`NG`/`GG`, and 3-pt `NNN`/`GGG`). |
| **C4** | Nit | [fcd_device.cuf](../src/cuda/fcd_device.cuf):`185–218`; [test_p12_memleak_compat_fixes.py](../tests/unit/test_p12_memleak_compat_fixes.py):`47, 240, 850, 867, 885` | Production GPU builds read `FCORR_TEST_*` hooks (`FORCE_CPU_FALLBACK`, `FR2_STACK_MAX`, `INIT_SPILL_CAP`, `MAX_SPILL_CAP`, `DET_HCAP`) unconditionally on every dispatch. | Gated `fcd_env_test_i64` behind `FCORR_ENABLE_TEST_HOOKS` (`1`/`true`/`yes`/`on`/`t`, case-insensitive); updated `tests/unit/test_p12_memleak_compat_fixes.py` to opt in explicitly when testing spill/fallback hooks. | `test_c4_test_env_hooks_ignored_by_default` in [test_p12_verdict_fixes.py](../tests/unit/test_p12_verdict_fixes.py) (`FCORR_TEST_FORCE_CPU_FALLBACK=1` ignored when gate unset/`=0`, `gpu_calls == 1`, `slices > 0`; active when `FCORR_ENABLE_TEST_HOOKS=1`, `slices == 0`, CPU-parity `rtol <= 1e-12`) + `52/52 PASS` in `tests/unit/`. |

---

## 3. Resolved Documentation, Licence & Benchmark Findings (`D1`–`D14`, `D-1`–`D-6`)

### 3.1 Review Findings `D1`–`D14` (`reports/CODE_REVIEW_P12_VERDICT.md`)

| ID | File(s) & Location | Issue | Resolution |
|---|---|---|---|
| **D1** | [README.md](../README.md):`98` | Overstated `fp32` GPU as beating native 22t on all `1M`/`4M` tree runs. | Reworded accurately: `fp32` wins `6/12` rows (`100k tree NN`, `1M tree NG/NN`, all three `4M` tree rows), native 22t wins `4/12` (including `1M tree GG`: `2.48 s` vs `2.64 s`, `6.7%` faster), `fcorr` CPU 22t wins `2/12`. |
| **D2** | [README.md](../README.md):`119`; [REPORT_P12_gpu_optimization.md](REPORT_P12_gpu_optimization.md):`106` | Unsubstantiated 3-pt speedup ranges (`4–7.6x`, `1.2–4.7x`). | Replaced with exact row-derived ranges (`5.8–7.6x` `fp64` / `9.05–13.78x` `fp32` on measured `LogRUV`/`LogSAS`, `>7.06x` / `>20.67x` on the `>84 s` timeout row; `3.6–5.4x` `fp64` / `4.3–5.9x` `fp32` on non-timeout `LogMultipole`, noting `fp64` `27.91 s` > `25 s` timeout bound on `20k_n100`). |
| **D3** | [README.md](../README.md):`80–86`; [STATUS.md](../STATUS.md):`16, 19–20`; [EQUIVALENCE.md](../docs/EQUIVALENCE.md):`27, 30, 49–52`; [REPORT_P12_gpu_optimization.md](REPORT_P12_gpu_optimization.md):`53–64`; [allowlist_2pt_gpu.json](../tests/l2_treecorr/allowlist_2pt_gpu.json); [allowlist_3pt_gpu.json](../tests/l2_treecorr/allowlist_3pt_gpu.json) | P9 atomic-free 3-pt L2 `128/130` (`0` GPU non-determinism) presented as current P12 default. | Executed full live 2-pt and 3-pt L2 GPU suites in **both** `FCORR_GPU_DETERMINISTIC=1` (`215/221` 2-pt, `128/130` 3-pt + `5/5` mixed + 2-rank MPI+GPU) and default `FCORR_GPU_DETERMINISTIC=0` (`197/221` 2-pt, `125/130` 3-pt), preserving all 4 XMLs under `reports/p12r_treecorr_*.xml` and labeling P9 as historical. |
| **D4** | [README.md](../README.md):`115, 136`; [REPORT_P12_gpu_optimization.md](REPORT_P12_gpu_optimization.md):`117, 147` | Missing context on `fp64` GPU vs native CPU and pre-P12 GPU. | Explicitly stated that on consumer Ada (`RTX 4060 Laptop`, `1:64` FP64:FP32), `fp64` GPU is a strict `1e-12` parity mode, slower than native 22t on `12/12` 2-pt rows and `9/10` 3-pt rows, and slower than pre-P12 GPU on `100k exact NN/NG` and `1M tree NN`. |
| **D5** | [README.md](../README.md):`94, 102–113, 123–132`; [REPORT_P12_gpu_optimization.md](REPORT_P12_gpu_optimization.md):`110–115, 125–128, 134–145` | Bolded `fp32` in every table row. | Bolded **only** the fastest measured warm wall time in each row (`6/12` `fp32`, `4/12` native, `2/12` `fcorr` CPU in 2-pt; `3/10` `fp32`, `6/10` native, `1/10` `fcorr` CPU in 3-pt). |
| **D6** | [README.md](../README.md):`98, 138` | `~1.0x` CPU parity claimed too broadly. | Scoped `~1.0x` CPU parity to 2-pt spherical (`0.95–1.28x`) and `LogMultipole` (`0.94–1.12x`), noting `fcorr` CPU 22t is `0.98–1.46x` of native on `LogRUV`/`LogSAS` (slower in `5/6` rows). |
| **D7** | [bench_p12_gpu.py](../bench/bench_p12_gpu.py):`299–309, 359`; [p12_gpu_bench.json](../bench/p12_gpu_bench.json); [README.md](../README.md):`129–135`; [REPORT_P12_gpu_optimization.md](REPORT_P12_gpu_optimization.md):`121–128`; [REPORT_P12_gpu_optimization.json](REPORT_P12_gpu_optimization.json) | `LogMultipole` `ntri` was summed across all `(2*max_n+1)` slots due to `corr3base.py:2392` broadcasting `ntri[:, :, max_n]`. | Fixed `bench_p12_gpu.py` and `p12_gpu_bench.json` to report `np.sum(ntri[:, :, max_n])` (`32,609,946,602` for both `5k` rows; `2,025,313,009,850` for `20k`) while preserving the `21x`/`201x` slot sums under `ntri_slot_sum` without altering any timing/parity number. |
| **D8** | [README.md](../README.md):`69` | `reports/` table row stopped at `REPORT_P10`. | Updated row to `REPORT_P0`–`REPORT_P12`, `REPORT_P12_VERDICT_REMEDIATION.md`, plus raw JSON/XML artifacts. |
| **D9** | [README.md](../README.md):`61`; [USAGE.md](../docs/USAGE.md):`61–63, 81` | `src/cuda/` described 3-pt kernels as deterministic by default. | Clarified default `atomicAdd` reduction for both 2-pt and 3-pt vs `deterministic=True` / `FCORR_GPU_DETERMINISTIC=1` atomic-free kernels. |
| **D10** | [README.md](../README.md):`65–66` | `sitecustomize.py` listed under `python/fcorr/`. | Moved `python/sitecustomize.py` to its own accurate row. |
| **D11** | [README.md](../README.md):`11, 20, 24, 31, 62, 68, 90` | Missing `stdpar` engine and `bench/` layout entry. | Documented `libfcorr_stdpar.so` (`src/stdpar/`, `make stdpar`, `33/33 <= 3.718e-13`) and added `bench/` to the layout table. |
| **D12** | [README.md](../README.md), [STATUS.md](../STATUS.md), [EQUIVALENCE.md](../docs/EQUIVALENCE.md), [USAGE.md](../docs/USAGE.md), [REPORT_P12_gpu_optimization.md](REPORT_P12_gpu_optimization.md), [REPORT_P12_gpu_optimization.json](REPORT_P12_gpu_optimization.json), [allowlist_2pt_gpu.json](../tests/l2_treecorr/allowlist_2pt_gpu.json), [allowlist_3pt_gpu.json](../tests/l2_treecorr/allowlist_3pt_gpu.json) | Machine-specific absolute `file://` URIs and hardcoded home-directory paths in Quick Start / links. | Replaced all links and Quick Start paths with repository-relative paths (`0` matches in all modified/created files and `docs/{EQUIVALENCE,USAGE,UPSTREAM_QUIRKS}.md`). |
| **D13** | [LICENSE](../LICENSE); [README.md](../README.md):`72, 140–146` | Missing `fcorr` licence file; ambiguous "outputs" wording. | Added [LICENSE](../LICENSE) (2-Clause BSD for `fcorr`, Copyright (c) 2026 `fcorr` contributors + verbatim TreeCorr 2-Clause BSD notice) and updated Acknowledgements. |
| **D14** | [README.md](../README.md):`5–6` | Uneven correlator counts (`21` vs `18 + 3`, `21 + Map3`). | Stated explicitly: `18` 2-pt correlators + `3` aperture-mass statistics; `21` 3-pt correlators + `Map3`. |

### 3.2 Post-Audit Reconciliation Items (`D-1`–`D-6`)

| Item | Target File(s) | Resolution |
|---|---|---|
| **D-1** | [REPORT_P12_VERDICT_REMEDIATION.md](REPORT_P12_VERDICT_REMEDIATION.md), [REPORT_P12_VERDICT_REMEDIATION.json](REPORT_P12_VERDICT_REMEDIATION.json) | Created the canonical remediation report pair linking `C1`–`C4`, `D1`–`D14`, `D-1`–`D-6`, all Hermes `xhigh` session IDs, Milestone-2 + Gate-1 metrics, `reports/p12r_*` links, and git inventory. |
| **D-2** | [README.md](../README.md), [STATUS.md](../STATUS.md), [EQUIVALENCE.md](../docs/EQUIVALENCE.md), [REPORT_P12_gpu_optimization.md](REPORT_P12_gpu_optimization.md), [REPORT_P12_gpu_optimization.json](REPORT_P12_gpu_optimization.json) | Updated all P12 post-repair final-build metrics to match `reports/p12r_*` on disk: `52/52` unit (`51.29s`), 2-pt L1 `3.739e-13` / `61.87 ms` / `177.652 MiB`, 3-pt L1 `1.775e-14`, `fp32` `69.96 ms` / restore `1.092e-14` & `3.417e-15`, `fcorr2` `96/96` in `188.105 s` (`4.374e-13` / `4.374e-13` / `7.342e-14`), `fcorr3` `50/50` in `116.67 s` (`4.811e-12` / `4.491e-12` / `1.863e-12`). |
| **D-3** | [REPORT_P12_gpu_optimization.json](REPORT_P12_gpu_optimization.json) | Fixed `p12_verdict_remediation.d7_ntri_correction` to list all 4 Suite 2 rows accurately (`logmp_nnn_5k_n10` & `logmp_ggg_5k_n10`: `32609946602` / `21` / `684808878642`; `logmp_ggg_5k_n100`: `32585714726` / `201` / `6549728659926`; `logmp_ggg_20k_n100`: `2025313009850` / `201` / `407087914979850`). |
| **D-4** | [README.md](../README.md):`119`; [REPORT_P12_gpu_optimization.md](REPORT_P12_gpu_optimization.md):`106` | Corrected exact table arithmetic: `84 / 11.8967 = >7.06x`, `84 / 4.0634 = >20.67x`, and `fp32` `LogRUV`/`LogSAS` range `6.413/0.7083 .. 24.825/1.8009 = 9.05–13.78x`. |
| **D-5** | [README.md](../README.md):`89`; [REPORT_P12_gpu_optimization.md](REPORT_P12_gpu_optimization.md):`46–51, 70, 204`; [REPORT_P12_gpu_optimization.json](REPORT_P12_gpu_optimization.json) | Reconciled `fp32` restore (`1.092e-14` / `3.417e-15`), `max_slice_ms` (`69.96 ms`), and `fcorr3` worst residual (`4.811e-12`) to [p12r_fp32_gate.json](p12r_fp32_gate.json) and [p12r_l3_3pt_summary.json](p12r_l3_3pt_summary.json). |
| **D-6** | [REPORT_P12_gpu_optimization.md](REPORT_P12_gpu_optimization.md):`70, 204` | Clearly distinguished the three `fp32` gate runs: §4 (`Stage 3B run`: `82.27 ms`, `1.410e-14` / `2.874e-15`), §6.4 (`P12.5 audit run`: `68.05 ms`, `1.230e-14` / `3.029e-15`), and the post-remediation final-build run in [p12r_fp32_gate.json](p12r_fp32_gate.json) (`69.96 ms`, `1.092e-14` / `3.417e-15`). |
| **E-1** | [EQUIVALENCE.md](../docs/EQUIVALENCE.md):`26` | Fixed pre-existing P8 ledger typo: changed `1.041e-13` (`c00_00`) to `1.008e-13` (matching [p8_gpu_c00_00.json](p8_gpu_c00_00.json) `1.00773e-13`, [README.md](../README.md):`88`, and [STATUS.md](../STATUS.md):`15`). |

---

## 4. Hermes `xhigh` Audit & Remediation Session Ledger

| Stage | Purpose | Hermes `xhigh` Session ID | Outcome |
|---|---|---|---|
| **M0** | Preflight verification | `local-412ad9fbb4c5ffffeec630b8619a097cfa58b75ce2465d360e2308e3fd446777` | Completed |
| **M1A** | Code fixes (`C1`–`C4`) & `D7` `ntri` fix | `local-d9506d405cf44c0786cb737c2364601138feb8685025f2e845c9fa4d2674370e` | Completed |
| **M1B** | Runtime failure-mode probe | `local-6e71b1ac182237cd322c6d124728999fd3301a64e82ccefcf647dcad67d73066` | Completed |
| **M1B** | Regression suite (`tests/unit/test_p12_verdict_fixes.py`) | `local-d4266769f14b09ed7a7e94f8bf9f81f6808a6cfb2469bac9b0941c6297eeecac` | Completed |
| **M3** | Documentation, portability & `LICENSE` (`D1`–`D14`) | `local-d6c496446ca35dfdd3f63cea9782045eb1e892554903a4e0a9aae9e1aeb2859d` | Completed |
| **M3** | Documentation fixup | `local-66e0d3f8ab86ffa8c4788fc4eb7bc1ebac2c98077889cf99c9d64ae9a93617d4` | Completed |
| **M4** | Initial hostile audit (`AUDIT_ISSUES_FOUND`) | `local-8a8e0d9cc09bc85cc7426af4aebbe09f22f5de0781888dd467d2f46bab3a14ee` | Identified Gate-2 `C2` follow-up + `D-1`–`D-6` |
| **M4** | Post-reconciliation read-only re-audit | `local-43b5b72928b09316ad2b2b0060926ca67d77aa27769a83142c61ab7222588e34` | **19/19 PASS**; flagged pre-existing `docs/EQUIVALENCE.md:26` `E-1` typo (now fixed) |
| **Final** | Final `RELEASE_CLEAN` hostile release re-audit | `local-d1b3bec3fd1138b9663e329134ec1e2bd67c8ff68d3c353f8c2511ebf632a0ea` | **`RELEASE_CLEAN`** (`0` discrepancies across all 19 check groups: `C1`–`C4`, `D7`, 22/22 bolding, speedup math, live artifacts, `D1`–`D14`, portability, licence, and Fortran hygiene) |

---

## 5. Verified Gate Ledger (Milestone 2 L2, Post-Repair Final-Build Gate 1 & Gate 2 Sign-Off)

### 5.1 Gate 2 Independent Sign-Off Summary (`/teamwork`)

- **`teamwork_reviewer`:** **`PASS`**
- **`teamwork_challenger`:** **`C1 = PASS`**, **`C3 = PASS`**, **`C4 = PASS`** (with the Gate-2 `C2` `fcd_grow_i32_stage_alloc` / `stat /= 0` hardening applied and re-verified on the final build under Gate 1)
- **Final Hermes `xhigh` Hostile Release Audit (`local-d1b3bec3fd1138b9663e329134ec1e2bd67c8ff68d3c353f8c2511ebf632a0ea`):** **`RELEASE_CLEAN`** (`19/19` check groups PASS, `0` discrepancies across `C1`–`C4`, `D7`, 22/22 bolding, speedup math, live artifacts, `D1`–`D14`, portability, licence, and Fortran hygiene)

### 5.2 Gate 1 (Final Build) & Milestone 2 (L2 GPU) Matrix

| Gate | Stage | Scope & Mode | Result | Key Metrics | Artifact |
|---|---|---|---|---|---|
| **Build & Fortran Core** | Gate 1 (Final) | `make clean && make -j8 gfortran nvfortran gpu stdpar fcorr2_cpu fcorr2_gpu fcorr3_cpu fcorr3_gpu tie_lib test_fortran` | **PASS** | Exit `0`; `6/6` Fortran core tests PASS; `0` lines `> 132` chars; `0` stray `*.mod` | — |
| **Unit & Regression** | Gate 1 (Final) | `pytest -v tests/unit/` (`47` P12/P12.5 + `5` `C1`–`C4`) | **52/52 PASS** | `0` failed, `0` skipped (`51.29 s`) | [test_p12_verdict_fixes.py](../tests/unit/test_p12_verdict_fixes.py) |
| **`fp32` Gate** | Gate 1 (Final) | `tests/run_p12_fp32_gate.py` (`precision="fp32"` + `fp64` restore) | **23/23 PASS** | `worst_rel = 4.629e-07`, `max_slice = 69.96 ms`, `restore_2pt_rel = 1.092e-14`, `restore_3pt_rel = 3.417e-15`, `peak_vram = 14.16–216.64 MiB` | [p12r_fp32_gate.json](p12r_fp32_gate.json) |
| **L1 2-pt GPU** | Gate 1 (Final) | `181`-case matrix vs `oracle/refs/t1` | **181/181 PASS** | `0` ties, `worst_max_rel_err = 3.739e-13`, `max_slice = 61.87 ms`, `peak_vram = 177.652 MiB` | [p12r_l1_2pt_gpu.json](p12r_l1_2pt_gpu.json), [p12r_l1_2pt_gpu_summary.json](p12r_l1_2pt_gpu_summary.json) |
| **L1 3-pt GPU** | Gate 1 (Final) | `121`-case matrix vs `oracle/ref_l1_3pt_t1` | **121/121 PASS** | `0` `ntri` mismatch bins, `worst_rel = 1.775e-14` (`sas_ggg_3d_euc`) | [p12r_l1_3pt_gpu.json](p12r_l1_3pt_gpu.json) |
| **L2 2-pt GPU (Det)** | Milestone 2 | `27` non-MPI files (`221` tests) + 2-rank MPI+GPU, `FCORR_GPU_DETERMINISTIC=1` | **215/221 PASS** | `6` allowlisted `offline_wiki_403`, `0` unallowlisted; 2-rank MPI+GPU **PASS** | [p12r_treecorr_2pt_gpu_det.xml](p12r_treecorr_2pt_gpu_det.xml) |
| **L2 2-pt GPU (Default)** | Milestone 2 | `27` non-MPI files (`221` tests), `FCORR_GPU_DETERMINISTIC=0` | **197/221 PASS** | `24` allowlisted (`6` `offline_wiki_403` + `18` `gpu_atomic_nondeterminism_eq`), `0` unallowlisted | [p12r_treecorr_2pt_gpu_default.xml](p12r_treecorr_2pt_gpu_default.xml) |
| **L2 3-pt GPU (Det)** | Milestone 2 | `10` non-MPI files (`130` tests) + `5` mixed + 2-rank MPI+GPU, `FCORR_GPU_DETERMINISTIC=1` | **128/130 PASS** | `2` allowlisted (`offline_wiki_403`, `upstream_stochastic_seed`), `0` unallowlisted; `5/5` mixed + 2-rank MPI+GPU **PASS** | [p12r_treecorr_3pt_gpu_det.xml](p12r_treecorr_3pt_gpu_det.xml) |
| **L2 3-pt GPU (Default)** | Milestone 2 | `10` non-MPI files (`130` tests), `FCORR_GPU_DETERMINISTIC=0` | **125/130 PASS** | `2` allowlisted + `3` `LogRUV` `c1 == c2` repeatability assertions (`test_{nnn,kkk,ggg}_logruv`) | [p12r_treecorr_3pt_gpu_default.xml](p12r_treecorr_3pt_gpu_default.xml) |
| **L3 `fcorr2` CLI** | Gate 1 (Final) | `96` configs (`98` outputs), `unset OMP_NUM_THREADS` | **96/96 PASS** | `188.105 s`, `worst_rel` `4.374e-13` (CPU vs `corr2`) / `4.374e-13` (GPU vs `corr2`) / `7.342e-14` (GPU vs CPU) | [p12r_l3_2pt_summary.json](p12r_l3_2pt_summary.json) |
| **L3 `fcorr3` CLI** | Gate 1 (Final) | `50` configs (`52` outputs), `unset OMP_NUM_THREADS` | **50/50 PASS** | `116.67 s`, `worst_rel` `4.811e-12` (CPU vs `corr3`) / `4.491e-12` (GPU vs `corr3`) / `1.863e-12` (GPU vs CPU) | [p12r_l3_3pt_summary.json](p12r_l3_3pt_summary.json) |

---

## 6. Repository Change Inventory (`git diff --stat` & Untracked Files)

### 6.1 Modified Tracked Files (`14` files, `+541 / -135` lines prior to final report creation)

```text
 README.md                                   | 110 ++++++++++++++++-----
 STATUS.md                                   |  25 ++---
 bench/bench_p12_gpu.py                      |  10 +-
 bench/p12_gpu_bench.json                    |  28 +++---
 docs/EQUIVALENCE.md                         |  39 ++++----
 docs/USAGE.md                               |  19 ++--
 reports/REPORT_P12_gpu_optimization.json    | 146 ++++++++++++++++++++++++++++
 reports/REPORT_P12_gpu_optimization.md      |  83 ++++++++++------
 src/capi/fc_capi.F90                        | 118 ++++++++++++++++++++--
 src/cuda/fcd_device.cuf                     |  44 +++++++--
 src/cuda/fcd_exact2.cuf                     |  47 ++++++---
 tests/l2_treecorr/allowlist_2pt_gpu.json    |   1 +
 tests/l2_treecorr/allowlist_3pt_gpu.json    |   1 +
 tests/unit/test_p12_memleak_compat_fixes.py |   5 +
 14 files changed, 541 insertions(+), 135 deletions(-)
```

### 6.2 Untracked Files

- **Delivered remediation & verification files:**
  - `LICENSE`
  - `tests/unit/test_p12_verdict_fixes.py`
  - `reports/REPORT_P12_VERDICT_REMEDIATION.md`
  - `reports/REPORT_P12_VERDICT_REMEDIATION.json`
  - `reports/p12r_fp32_gate.json`
  - `reports/p12r_l1_2pt_gpu.json`
  - `reports/p12r_l1_2pt_gpu_summary.json`
  - `reports/p12r_l1_3pt_gpu.json`
  - `reports/p12r_l3_2pt_summary.json`
  - `reports/p12r_l3_3pt_summary.json`
  - [reports/p12r_treecorr_2pt_gpu_default.xml](p12r_treecorr_2pt_gpu_default.xml) (tracked through the `!reports/p12r_treecorr_*.xml` `.gitignore` negation)
  - [reports/p12r_treecorr_2pt_gpu_det.xml](p12r_treecorr_2pt_gpu_det.xml) (tracked through the `!reports/p12r_treecorr_*.xml` `.gitignore` negation)
  - [reports/p12r_treecorr_3pt_gpu_default.xml](p12r_treecorr_3pt_gpu_default.xml) (tracked through the `!reports/p12r_treecorr_*.xml` `.gitignore` negation)
  - [reports/p12r_treecorr_3pt_gpu_det.xml](p12r_treecorr_3pt_gpu_det.xml) (tracked through the `!reports/p12r_treecorr_*.xml` `.gitignore` negation)
- **Pre-existing / review-prompt untracked files on the branch:**
  - `PLAN_P12_MEMLEAK_COMPAT_FIXES.md`
  - `PROMPT_P11_f2018_cpu_stdpar.md`
  - `PROMPT_P12_VERDICT_FIXES.md`
  - `PROMPT_P12_gpu_optimization.md`
  - `PROMPT_VERIFY_CODE_REVIEW.md`
  - `reports/CODE_REVIEW_MEMLEAK_COMPAT.md`
  - `reports/CODE_REVIEW_P12_VERDICT.md`
  - `reports/CODE_REVIEW_VERDICT.md`
  - `reports/VERIFICATION_CODE_REVIEW.json`
  - `reports/VERIFICATION_CODE_REVIEW.md`
  - `reports/kids_dr5_auto_xi/` (`kids_dr5_auto_xipm.{pdf,png}`, `metrics_bin{1..6}.json`, `summary_all_bins.json`)
