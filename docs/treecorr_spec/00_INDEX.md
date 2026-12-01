# TreeCorr 5.1.4 reimplementation specification — index

Reference source: `../../reference/TreeCorr-5.1.4/` (git tag `v5.1.4`, commit
`bc49781e1b5318deb5a067f0604eba8fe07c2510`, cloned 2026-11-29). Read-only.

| Chapter | File | Covers |
|---|---|---|
| 01 | `01_core_2pt.md` | Physics of the 2-pt measurements; positions; float32 cell storage; tree build; dual-tree traversal; bin_slop and angle_slop; metrics; binning; spin-s projections; threading; the `_treecorr` module interface |
| 02 | `02_python_layer.md` | Catalogues; fields from Python; parameter resolution; estimators and finalisation; patches and k-means; covariance; I/O; the corr2 executable; MPI |
| 03 | `03_three_point.md` | Triangle conventions; LogSAS, LogRUV and LogMultipole binning; 3-pt traversal; the multipole algorithm; GGG natural components; Map³; mixed 3-pt types |

Chapters 02 and 03 were drafted by research subagents from the source. The lead agent
spot-checked them against the source (2026-11-29). Confirmed: the class-dependent
`_default_angle_slop`, the GG shot-noise numerator, the missing rng in `Catalog(npatch)`, size-0
multi-point leaves, LogSAS defaulting to multipole + `toSAS` with `max_n = int(2π/phi_bin_size)`,
and the `meanlogd3` typo at `Corr3.cpp:2037`. The rest was not re-verified line by line.
Where a chapter and the source disagree, **the source is the authority**.

Probe results recorded in chapter 01 §9 (this machine, 2026-11-29): TreeCorr 5.1.4, 1 vs 8
threads, gives identical npairs and float sums within ≤1.25e-14 relative.
