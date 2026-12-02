# Upstream TreeCorr 5.1.4 Quirks

Parity builds (`fc_fix_upstream_quirks = .false.`, the default) reproduce every defined upstream quirk of TreeCorr 5.1.4 (`reference/TreeCorr-5.1.4/`, commit `bc49781e1b5318deb5a067f0604eba8fe07c2510`). Opt-in fixes require `fc_fix_upstream_quirks = .true.`.

## 1. `TwoD::singleBin` omits `r = sqrt(rsq)` (newly discovered in P2)
- **Location:** `reference/TreeCorr-5.1.4/include/BinType.h:313-374` (specifically lines 370-373) and `src/Corr2.cpp:348, 492-543`.
- **Effect:** When `TwoD` binning enters `singleBin` with `s1ps2 > b` and satisfies the single-bin checks, `TwoD::singleBin` sets `k = j*n + i` and `logr = 0.5*std::log(rsq)`, but does **not** assign `r = sqrt(rsq)` (unlike `Log::singleBin` at line 149 and `Linear::singleBin` at line 220). In release builds (`XAssert` disabled), `r` remains `0.0` from `process11`, so `finishProcess` adds `ww * 0.0` to `_meanr[k]` for those cell pairs while still adding `ww * (0.5*log(rsq))` to `_meanlogr[k]`.
- **Parity behaviour:** Replicated (`r` left unchanged when `TwoD::singleBin` takes the `s1ps2 > b` branch) when `fc_fix_upstream_quirks = .false.`. When `fc_fix_upstream_quirks = .true.`, `r = fc_sqrt(rsq)` is set.

## 2. `ParallelTransportSum` uses unnormalized `center.getZ()` in `ThreeD` (newly discovered in P2)
- **Location:** `reference/TreeCorr-5.1.4/src/Cell.cpp:286-308` (specifically line 297: `double z1 = center.getZ();` after `Position<Sphere> cen(center);`).
- **Effect:** For `Coord == Sphere`, `center` is already normalized so `center.getZ() == cen.getZ()`. For `Coord == ThreeD` with spin-s fields (`Z/V/G/T/Q`), `center` is unnormalized (radius $\neq 1$), whereas `cen` and `pi` are normalized to the unit sphere; using `center.getZ()` mixes an unnormalized `z1` into `cosA = (z1 - z2) + 0.5*z2*dsq` and `cosB = (z2 - z1) + 0.5*z1*dsq`.
- **Parity behaviour:** Replicated (`z1 = cz`) when `fc_fix_upstream_quirks = .false.`; uses normalized `z1 = cenz` when `fc_fix_upstream_quirks = .true.`.

## 3. `Rlens::TripleDistSq` double-divides `d1sq` (known, 3-pt P9)
- **Location:** `reference/TreeCorr-5.1.4/include/Metric.h:650-665`.
- **Effect:** `TripleDistSq` computes `d1sq = DistSq(p2, p3)` (`|p2 x p3|^2 / |p3|^2`) and then divides by `p2.normSq() / p1.normSq()`.

## 4. `Corr3` `meanlogd3` typo (known, 3-pt P9)
- **Location:** `reference/TreeCorr-5.1.4/src/Corr3.cpp:2037`.
- **Effect:** Accumulates `meanlogd3` using `d2` instead of `d3` in that branch.

## 5. `BinType` `maxcosphisq` typo (known, 3-pt P9)
- **Location:** `reference/TreeCorr-5.1.4/include/BinType.h:1091`.

## 6. Unclamped `k == nbins` in multipole binning (known, 3-pt P9)
- **Location:** `reference/TreeCorr-5.1.4/src/Corr3.cpp` multipole path (spec 03 §10).
- **Parity behaviour:** Undefined behaviour in C++; `fcorr` clamps to `nbins - 1` and counts occurrences.

## 7. `-O3 -ffast-math` `sizesq == 0.0` discontinuity on exact spherical duplicates (P2 note)
- **Location:** `reference/TreeCorr-5.1.4/setup.py:44` (`-O3 -ffast-math`), `include/Position.h:255-260`, `src/Cell.cpp:90-100, 592`.
- **Effect:** Because upstream `_treecorr` compiles with `-O3 -ffast-math`, averaging and re-normalizing exact-duplicate unit-sphere positions `(x, y, z)` yields `sizesq = max |cen - p_i|^2` of either `0.0` or `~1e-32` (1-ULP rounding). When `min_size = 0.0` (exact mode) and a duplicate cluster mixes `w = 0` and `w > 0` points, `sizesq == 0.0` produces a single `ListLeafInfo` (`size = 0`, retaining `w = 0` in `npairs`), whereas `sizesq ~ 1e-32 > 0.0` splits the cluster and drops `w = 0` leaves. Even upstream TreeCorr splits 160 of 286 duplicate clusters in `edge_duplicates_sph_gg`.
- **Parity behaviour:** `fcorr` enforces strict IEEE-754 arithmetic (`-ffp-contract=off` on `gfortran-15`; `-Kieee -Mnofma` on `nvfortran`) rather than mimicking `-ffast-math`. Under Option 2 (approved 2026-12-02), `edge_duplicates_sph_gg` uses `mode = tree_0.1_0.1` (`min_size ~ 1.09e-5 >> 1e-16`) and `split_method = middle` so spherical duplicate clusters form deterministic `ListLeafInfo` cells without hitting `std::nth_element` (`Median`) equal-key tie-breaking across duplicate coordinates with distinct weights.
