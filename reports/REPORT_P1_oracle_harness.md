# Phase 1 Report — Oracle Harness and 2-pt Test Matrix (`P1`)

- **Status:** PASS (verified independently by P1 Gate Reviewer)
- **User Decision (Gate P1):** Option 1 approved — accept Gate P1 self-comparison (TreeCorr 1 thread vs 8 threads) at `rtol = 5e-13` with `0` ties, keeping the `1e-12` gate for `fcorr` vs TreeCorr unchanged.
- **Structured metrics:** [REPORT_P1_oracle_harness.json](file:///home/anut/F-CUDA_corr/reports/REPORT_P1_oracle_harness.json)
- **Raw comparison output:** [p1_self_compare.json](file:///home/anut/F-CUDA_corr/reports/p1_self_compare.json)

## 1. Deliverables Built & Validated

- [catalogs.py](file:///home/anut/F-CUDA_corr/oracle/catalogs.py): Deterministic synthetic catalogue generator (`numpy.random.PCG64`, per-case low-RAM generation).
- [run_treecorr_l1.py](file:///home/anut/F-CUDA_corr/oracle/run_treecorr_l1.py): Direct `treecorr._treecorr` L1 oracle runner recording raw accumulators (`weight`, `meanr`, `meanlogr`, `npairs`, `xi0..xi3`), `field_size`, `ntop`, and runtime metadata (`TreeCorr 5.1.4`, `bc49781e1b5318deb5a067f0604eba8fe07c2510`, `numpy 2.5.5`, `Python 3.12.16`).
- [generate_matrix.py](file:///home/anut/F-CUDA_corr/tests/generate_matrix.py), [validate_matrix.py](file:///home/anut/F-CUDA_corr/tests/validate_matrix.py), and [matrix.yaml](file:///home/anut/F-CUDA_corr/tests/matrix.yaml): `181` total test cases (`806/806` valid pairwise axis combinations covered, `42` `kidspipe`, `90` `core_cosmology`, `9` `edge`, `3` `stress`).
- [tie_check_q128.f90](file:///home/anut/F-CUDA_corr/tests/tie_check_q128.f90) (compiled with `gfortran-15 -O2 -ffp-contract=off -fPIC -shared` to `build/libtie_check_q128.so`): `real(16)` $\pm 4\ \mathrm{ulp}$ boundary-tie helper.
- [compare.py](file:///home/anut/F-CUDA_corr/tests/compare.py) and [test_compare.py](file:///home/anut/F-CUDA_corr/tests/unit/test_compare.py): L1 equivalence comparator and unit test suite (`5/5` tests pass).

## 2. Verification Commands & Results

All commands ran in Standard Sandbox Mode (`BypassSandbox: false`) after sourcing [fcorr_env.sh](file:///home/anut/F-CUDA_corr/env/fcorr_env.sh).

### Matrix Validation & Comparator Unit Tests

```bash
source /home/anut/F-CUDA_corr/env/fcorr_env.sh && cd /home/anut/F-CUDA_corr && python tests/validate_matrix.py && pytest -v tests/unit/test_compare.py
```

- **Matrix validation:** `PASS: matrix valid. total_cases=181, pairwise_covered=806/806, kidspipe=42, core_cosmology=90, stress=3, edge=9`
- **Comparator unit tests (`tests/unit/test_compare.py`):** `5 passed in 0.20s` (Lead) / `5 passed in 0.14s` (Reviewer).

### L1 TreeCorr Oracle Runs & Self-Comparison (`1` vs `8` Threads)

Lead oracle artifacts: `oracle/refs/t1` (`1` thread) and `build/oracle_t8` (`8` threads).

| Run | Cases | Wall Time (s) | Peak RSS (KiB / MiB) | Command |
|---|---:|---:|---:|---|
| Lead 1-thread | 181 | 78.456 | 206036 / 201.2 MiB | `python oracle/run_treecorr_l1.py --out-dir oracle/refs/t1 --n-threads 1` |
| Lead 8-thread | 181 | 14.732 | 204676 / 200.0 MiB | `python oracle/run_treecorr_l1.py --out-dir build/oracle_t8 --n-threads 8` |
| Reviewer 1-thread | 181 | 78.782 | 205860 / 201.0 MiB | `python oracle/run_treecorr_l1.py --out-dir /tmp/p1_rev_t1 --n-threads 1 --quiet` |
| Reviewer 8-thread | 181 | 14.166 | 204992 / 200.2 MiB | `python oracle/run_treecorr_l1.py --out-dir /tmp/p1_rev_t8 --n-threads 8 --quiet` |

Gate P1 comparison command:

```bash
source /home/anut/F-CUDA_corr/env/fcorr_env.sh && cd /home/anut/F-CUDA_corr && python tests/compare.py oracle/refs/t1 build/oracle_t8 --rtol 5e-13 --max-ties 0 --json reports/p1_self_compare.json
```

| Check | Result | Passed / Total | `total_ties` | `worst_rel_err` |
|---|---|---:|---:|---:|
| Lead: `oracle/refs/t1` vs `build/oracle_t8` (`--rtol 5e-13`) | PASS | 181 / 181 | 0 | `3.761e-13` |
| Reviewer: `/tmp/p1_rev_t1` vs `/tmp/p1_rev_t8` (`--rtol 5e-13`) | PASS | 181 / 181 | 0 | `3.580e-13` |
| Reviewer: `oracle/refs/t1` vs `/tmp/p1_rev_t1` (`--rtol 0.0`) | PASS | 181 / 181 | 0 | `0.000e+00` |

## 3. Analysis of Cases Between `1e-13` and `5e-13`

At `--rtol 1e-13`, `174/181` cases passed on the Lead run and `7/181` fell in `[1.012e-13, 3.761e-13]` (all `< 5e-13` and `< 1e-12`, with `0` `npairs` mismatches or boundary ties):

| Case ID | Total Pairs | Max Rel Err | Worst Array | Physical / Numerical Source |
|---|---:|---:|---|---|
| `kp_arc_ng_cross_exact_zero_slop` | 2,157,069 | `3.761e-13` | `xi0` | Zero-mean uncorrelated spin cancellation |
| `stress_100k_1000bin_sph_euc_gg_tree` | 2,424,446,526 | `2.719e-13` | `weight` | OpenMP summation order over $2.42 \times 10^9$ pairs |
| `pw_092_flat_periodic_log_ng` | 2,540,184 | `1.984e-13` | `xi0` | Zero-mean uncorrelated spin cancellation |
| `kp_arc_gg_cross_exact_zero_slop` | 2,143,174 | `1.867e-13` | `xi0` | Zero-mean uncorrelated spin cancellation |
| `pw_095_flat_periodic_log_nt` | 2,538,909 | `1.150e-13` | `xi0` | Zero-mean uncorrelated spin cancellation |
| `pw_113_3d_rlens_log_tt` | 3,700,286 | `1.013e-13` | `xi1` | Zero-mean uncorrelated spin cancellation |
| `stress_100k_1000bin_sph_euc_gg_exact` | 144,158,701 | `1.012e-13` | `xi0` | Zero-mean uncorrelated spin cancellation |

On the Reviewer's fresh 1-vs-8-thread run (OpenMP scheduling is non-deterministic across runs), `6/181` cases fell above `1e-13` (`worst_max_rel_err = 3.580e-13`), confirming the same OpenMP thread-summation noise band. Single-threaded `oracle/refs/t1` vs `/tmp/p1_rev_t1` matched bit-for-bit (`0.000e+00` across all `181/181` cases).
