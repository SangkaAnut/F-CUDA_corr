# `fcorr` Session Review & Handoff Prompt

## 1. Session Review (2026-12-03)

### Completed & Merged on `main` (`0ffa77b`): Phases P0–P8
All 2-point library, Python drop-in backend, CUDA Fortran GPU exact/tree engines, standalone `fcorr2` CLI executable, and kidspipe DR5 real-data acceptance gates have passed independent review and are cleanly merged on `main`:

- **Phase 0 (`P0`, `d0c315a`):** NVIDIA HPC SDK `26.9-0` (`cuda_13.3`) + Python `3.12.16` `.venv` (`treecorr==5.1.4`), WSL2 `libnvidia-ptxjitcompiler` fix in [fcorr_env.sh](file:///home/anut/F-CUDA_corr/env/fcorr_env.sh), 5/5 smoke tests + baseline (`339/351` pytest) — [REPORT_P0_toolchain_and_env.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P0_toolchain_and_env.md).
- **Phase 1 (`P1`, `0dd6a1f`):** 181-case L1 parity matrix (`806/806` valid combinations), `libtie_check_q128.so` quadratic tie checker, Gate P1 (`181/181` at `rtol = 5e-13`, `0` ties, Option 1 approved) — [REPORT_P1_oracle_harness.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P1_oracle_harness.md).
- **Phase 2 (`P2`, `a2585a9`):** Fortran 2018 2-pt CPU reference core (`src/core/`) + C ABI (`src/capi/`, `include/fcorr.h`), `181/181` PASS (`<= 4.28e-13`, `0` ties) on `gfortran-15` 1t/8t and `nvfortran -Kieee` 8t — [REPORT_P2_cpu_core.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P2_cpu_core.md).
- **Phase 3 (`P3` + Gate U1, `0b768b3`):** Drop-in `treecorr._treecorr` Python backend ([backend.py](file:///home/anut/F-CUDA_corr/python/fcorr/backend.py)), `206/221` across all 27 2-pt test files (`15` U1-allowlisted offline wiki + mixed 3-pt tests in [allowlist_2pt.json](file:///home/anut/F-CUDA_corr/tests/l2_treecorr/allowlist_2pt.json), `test_mpi.py` ignored), `12/12` unit tests — [REPORT_P3_python_backend.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P3_python_backend.md).
- **Phase 4 (`P4`, `5df80bd`):** CUDA Fortran GPU exact mode (`fcd_{device,reduce,exact2}.cuf`), `33/33` core cosmology exact cases vs TreeCorr (`<= 3.747e-13`, `0` ties) & vs CPU (`<= 4.599e-14`, `0` ties), max slice `28.51 ms`, peak VRAM `12.29 MiB` — [REPORT_P4_gpu_exact.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P4_gpu_exact.md).
- **Phase 5 (`P5` + Gate U2, `01a2e45`):** CUDA Fortran chunked-frontier GPU tree mode (`fcd_frontier2.cuf`), `57/57` (`<= 2.710e-13` vs TreeCorr, `<= 9.733e-14` vs CPU, `0` ties), Gate U2 Option 1 approved (`1.66–2.16x` speedup vs 22t `fcorr` CPU on `1M–4M` tree, `1369 MiB` peak VRAM on `4M x 4M` `NG`) — [REPORT_P5_gpu_tree_and_perf.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P5_gpu_tree_and_perf.md).
- **Phase 6 (`P6`, `0f87d57`):** Complete 2-pt GPU coverage (all 6 metrics, all 3 bin types, all 18 classes, 65,536-slot chunked pool in `fcd_device.cuf`), `181/181` L1 vs TreeCorr (`<= 3.757e-13`) & vs CPU (`<= 4.928e-14`, `0` ties), `max_slice 11.24 ms`, `188/221` GPU L2 (`15` U1 + `18` `atomicAdd ==` repeatability `<= 8.578e-14` in [allowlist_2pt_gpu.json](file:///home/anut/F-CUDA_corr/tests/l2_treecorr/allowlist_2pt_gpu.json)), 2-rank MPI+GPU PASS, `14/14` unit tests — [REPORT_P6_gpu_full_2pt.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P6_gpu_full_2pt.md).
- **Phase 7 (`P7`, `0ef7190`):** Pure-Fortran standalone CLI `fcorr2` ([src/cli/](file:///home/anut/F-CUDA_corr/src/cli/fcorr2_main.f90), `build/fcorr2_cpu`, `build/fcorr2_gpu`, `build/fcorr2 -> fcorr2_gpu`, zero `libpython` dependency). Verified **96/96** 2-pt `corr2` configs (`98` outputs in `215.55 s`, `0` `npairs` diffs, `worst_rel = 4.374e-13` on `90` standard configs; `6` `ThreeD` `Cell.cpp:297` quirk configs verified `<= 6.43e-15` under `brute=true`; deterministic synthetic fixture for absent wiki file `nn_rperp.yaml`), `10` live CLI+FITS spot-checks (`<= 5.159e-14`), `14/14` unit + `make test_fortran` PASS — [REPORT_P7_fcorr2.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P7_fcorr2.md).
- **Phase 8 (`P8`, `0ffa77b`):** Real-data acceptance on kidspipe DR5 `bin5.npz` (`5,960,461` galaxies, `Bin6_Bin6` `c00_00` & `c00_01`, `GG`, `spherical`, `Euclidean`, `nbins=1000`, `bin_slop=0`, `angle_slop=0`, `2–300 arcmin`):
  - `c00_00` (`cat0 x cat0`, `85,863,517,312` pairs): **`0` boundary-tie mismatches**, `0/1000` bins differing, `worst_rel = 1.008e-13`, `xip_im_abs = 7.666e-18`, `480.257 s` (`max_slice_ms = 13.711 ms`, `peak_vram = 293.26 MiB`; 1-arg auto `gg.process(cat0)` took `262.969 s`).
  - `c00_01` (`cat0 x cat1`, `15,041,076,529` pairs): **`0` boundary-tie mismatches**, `0/1000` bins differing, `worst_rel = 1.050e-13`, `91.796 s` (`2.26x` faster than `fcorr` CPU 22t `207.179 s`, vs live native TreeCorr 22t `45.714 s` and Prompt 02 specialized Numba GPU `18.162 s`).
  - Independent `P8 Gate Reviewer` **PASS** (live `c00_01` GPU `1.045e-13`, `0` ties, `14/14` unit, `test_fortran`, all upstream directories untouched) — [REPORT_P8_kidspipe.md](file:///home/anut/F-CUDA_corr/reports/REPORT_P8_kidspipe.md).

### Current Stopping Point: **User Gate U3** (Before Phase 9 — 3-Point Correlations)
- Working tree is clean on `main` (`0ffa77b`).
- Ready for **User Gate U3**: confirm scope and ordering for Phase 9 (`P9`: 3-point correlations across `LogSAS`, `LogRUV`, `LogMultipole`, all 21 3-pt classes, 11 3-pt tests, and 50 `corr3` configs; spec in [03_three_point.md](file:///home/anut/F-CUDA_corr/docs/treecorr_spec/03_three_point.md)) before writing any P9 code, followed by Phase 10 (documentation and release).

---

## 2. Paste-Ready Handoff Prompt (Next Session)

````text
You are the lead engineering agent for `fcorr` in `/home/anut/F-CUDA_corr/`, resuming cleanly from merged `main` at User Gate U3 (Phases P0–P8 complete and verified).

Before making edits, read:
- `/home/anut/F-CUDA_corr/MASTER_PLAN_PROMPT.md`
- `/home/anut/F-CUDA_corr/STATUS.md`
- `/home/anut/F-CUDA_corr/RESUME.md`
- `/home/anut/F-CUDA_corr/HANDOFF_PROMPT.md`
- `/home/anut/F-CUDA_corr/docs/treecorr_spec/03_three_point.md` (in full, required before P9)

Verify `git -C /home/anut/F-CUDA_corr branch` and `git -C /home/anut/F-CUDA_corr status --short` are clean on `main`.

Standing constraints & environment:
- Source `/home/anut/F-CUDA_corr/env/fcorr_env.sh` before every build/test command and set `PYTHONDONTWRITEBYTECODE=1`.
- Never modify `reference/TreeCorr-5.1.4/`, `/home/anut/kidspipe`, or `/home/anut/kidspipe_sync` (git write commands and outside-workspace reads use `BypassSandbox: true`).
- Optimise host RAM (`15 GiB` + `4 GiB` swap) and RTX 4060 VRAM (`8188 MiB`, WDDM watchdog < 500 ms per slice): cap parallel builds (`-j 4`–`8`), release temporary fields between test cases, keep compact SoA cell storage, keep CUDA device kernels scalarized (no derived types inside `-cuda` calls in NVHPC 26.9 `fort2`), and maintain dual-compiler (`gfortran-15` + `nvfortran -Kieee`) + CUDA Fortran parity.
- Do not push to remotes unless asked; run an independent `self` gate reviewer (`Model: "inherit"`) before merging `--ff-only` into `main` at each phase gate.

Immediate tasks:
1. Ask the user to confirm **User Gate U3** (unless already specified in their opening message):
   - Option 1 (Recommended): Full Phase 9 (`P9a` CPU 3-pt core + L1 3-pt matrix -> `P9b` Python `_treecorr` 3-pt backend + TreeCorr L2 CPU tests -> `P9c` GPU 3-pt multipole & LogSAS/LogRUV kernels + L1/L2 GPU -> `P9d` standalone `fcorr3` executable + 50 `corr3` configs), then Phase 10 (`README.md`, `docs/USAGE.md`, `docs/EQUIVALENCE.md`, release closeout).
   - Option 2: CPU + Python + `fcorr3` first (`P9a` -> `P9b` -> `P9d`), deferring or scoping GPU 3-pt (`P9c`).
   - Option 3: Skip Phase 9 (3-pt) and go directly to Phase 10 (documentation and release for complete 2-pt `fcorr` & `fcorr2`).
2. Carry out the user's chosen option sequentially per `MASTER_PLAN_PROMPT.md`, enforcing `rtol <= 1e-12` vs TreeCorr and `max_ties = 0` (`libtie_check_q128.so`), keeping `STATUS.md`, `RESUME.md`, and `reports/REPORT_P*` updated until Definition of Done is met.
````
