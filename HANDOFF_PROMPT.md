# `fcorr` Release Status (Phases P0–P10 Complete)

All phases (`P0`–`P10`) of `fcorr` (`F-CUDA_corr`) are complete, independently reviewed, and verified against TreeCorr 5.1.4 (`reference/TreeCorr-5.1.4/`):

- **Phase 0–8:** 2-point CPU (`gfortran-15` & `nvfortran`), CUDA Fortran GPU exact & frontier engines, drop-in `_treecorr` backend, 2-rank MPI+GPU, standalone `fcorr2` CLI (`96/96` configs), and KiDS-DR5 `Bin6_Bin6` acceptance (`85.86B` pairs `<= 1.008e-13`, `0` boundary ties).
- **Phase 9 (`4290aa6`):** 3-point CPU (`fc_corr3.f90`, `fc_multipole.f90`), Python 21-class backend, atomic-free bitwise-deterministic CUDA Fortran kernels (`fcd_corr3.cuf`), 2-rank MPI+GPU, and standalone `fcorr3` CLI (`50/50` configs + `96/96` `fcorr2` regression).
- **Phase 10:** Documentation ([README.md](file:///home/anut/F-CUDA_corr/README.md), [USAGE.md](file:///home/anut/F-CUDA_corr/docs/USAGE.md), [EQUIVALENCE.md](file:///home/anut/F-CUDA_corr/docs/EQUIVALENCE.md)) and final regression check (`make all gpu fcorr2 fcorr3 test_fortran` + `16/16` unit tests).

See [STATUS.md](file:///home/anut/F-CUDA_corr/STATUS.md) and [EQUIVALENCE.md](file:///home/anut/F-CUDA_corr/docs/EQUIVALENCE.md) for the full phase and gate ledger.
