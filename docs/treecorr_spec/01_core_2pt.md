# 01 — TreeCorr 5.1.4 two-point core: physics, maths and algorithms

Scope: the compiled C++ layer of TreeCorr 5.1.4 (git tag `v5.1.4`, commit
`bc49781e1b5318deb5a067f0604eba8fe07c2510`) for **two-point** correlations: positions, leaf and
cell data, tree build, dual-tree traversal, bin_slop/angle_slop logic, metrics, binning,
spin-s projections, per-pair accumulation, threading, and the `_treecorr` module interface the
Python layer calls. Chapter 02 covers the Python layer (catalogues, estimators, finalisation,
patches, covariance, I/O). Chapter 03 covers three-point correlations.

Source paths are relative to `reference/TreeCorr-5.1.4/`. Line numbers refer to that tag.

---

## 1. What is being measured (physics)

TreeCorr estimates two-point correlation functions of point sets carrying a weight `w` and
optionally a field value:

| Letter | Data type (`DataType`) | Field value | Spin s | Example |
|---|---|---|---|---|
| N | `NData` | none (counts) | — | galaxy positions, randoms |
| K | `KData` | real scalar κ | 0 | convergence, temperature |
| Z | `ZData` | complex z = z1 + i z2 | 0 | any complex scalar |
| V | `VData` | complex v | 1 | vector field (e.g. velocity) |
| G | `GData` | complex γ = γ1 + i γ2 | 2 | weak-lensing shear |
| T | `TData` | complex t | 3 | trefoil field |
| Q | `QData` | complex q | 4 | quatrefoil field |

`DataType` enum: `include/Cell.h:30` (`NData, KData, ZData, VData, GData, TData, QData` = 0..6).

For a pair (i, j) with separation r in bin k the C++ adds, **unnormalised**:

- `weight[k] += w_i w_j`
- `npairs[k] += n_i n_j` (n = number of points in the cell; 1 for a leaf)
- `meanr[k] += w_i w_j r`, `meanlogr[k] += w_i w_j ln r`
- correlation sums (below), using projected spin-s values.

The Python layer then divides by `weight` (chapter 02). Correlation sums by pair type
(`src/Corr2.cpp:394-475`, `DirectHelper<algo>`):

- **NN** (`algo 0`): nothing beyond weight/npairs/meanr/meanlogr.
- **NK, KK** (`algo 1`): `xi[k] += WK(c1) * WK(c2)`, where `WK = w` for N cells and `w κ` for K
  cells (`getWK`, `include/ProjectHelper.h:75-80`).
- **N or K with a complex field** (NZ, NV, NG, NT, NQ, KZ, KV, KG, KT, KQ; `algo 2`):
  `z2' = (w z)_2 · e^{-i s α}` (projection, §8), then
  `z2' *= -WK(c1)` **for G only** (tangential shear), `z2' *= +WK(c1)` otherwise (radial
  convention), then `xi += Re z2'`, `xi_im += Im z2'`.
  So NG gives Σ w w γ_t and Σ w w γ_× with γ_t = −Re(γ e^{−2iα}), γ_× = −Im(γ e^{−2iα}).
- **Same-type complex pairs** (ZZ, VV, GG, TT, QQ; `algo 3`): project both, then
  `(xim, xip) = both_complex_prod(z2', z1')` (`include/ProjectHelper.h:85-101`), i.e.
  `xip = z1' · conj(z2')`, `xim = z1' · z2'`; accumulate the real and imaginary parts into
  `xip, xip_im, xim, xim_im`. For GG this is ξ± with the standard sign conventions.

Physics meaning (for the plan's acceptance tests): w(θ) or ξ(r) from NN with randoms; γ_t(θ)
galaxy–galaxy lensing from NG; ξ±(θ) cosmic shear from GG; κ correlations from KK/NK.

---

## 2. Coordinates and positions

`include/Position.h`. `enum Coord { Flat=1, ThreeD=2, Sphere=3 }` (line 25). Positions are
**double**.

- Flat: (x, y). ThreeD: (x, y, z). Sphere: stored as a 3-vector normalised to |p| = 1.
- `Position<Sphere>` normalises on construction: `p /= |p|`; if |p| = 0 it becomes (1,0,0)
  (`Position.h:255-261`). The Python layer passes x, y, z already computed from (ra, dec), and the
  C++ normalises them again (one extra rounding step that a port must replicate).
- ra/dec → xyz is `GenerateXYZ` (`src/KMeans.cpp:1013-1050`): `x = cos(dec)cos(ra)`,
  `y = cos(dec)sin(ra)`, `z = sin(dec)`, times r if a distance is given, computed with glibc
  `sincos`. **Parity gotcha:** Fortran or GPU `sin`/`cos` can differ from glibc in the last bit;
  for bit-level parity, call libm `sincos` through `iso_c_binding` on the host.
- Periodic wrap of a displacement (`Position.h:108-113`, `205-212`):
  `while (x > P/2) x -= P; while (x < -P/2) x += P;` per axis.
- Distances are in natural units (radians for spherical coordinates). `sep_units` conversion
  happens in Python.

---

## 3. Leaf and cell data, and precision

`include/Cell.h:66-200`. This table is the most important numerical fact for parity.

| Quantity | C++ storage | How set |
|---|---|---|
| position | `double` (Position) | leaf: input; cell: weighted mean (§4) |
| `_w` | **float** | leaf: `float(w)`; cell: `float(Σ_double w_i)` |
| `_wk` (K) | **float** | leaf: `float(w*k)` (product in double); cell: `float(Σ_double wk_i)` |
| `_wz` (Z,V,G,T,Q) | **`std::complex<float>`** | leaf: `complex<float>(w*z)`; cell: sum (§4.4) cast to float |
| `_size` | **float** | `float(sqrt(sizesq))` (double sqrt, then cast) |
| `_n` | `long` | number of points |

All per-pair arithmetic (distances, projections, products, bin sums) is in double, but it starts
from these float-rounded values. kidspipe prompt 02 measured that a pure-float64 port differs
from TreeCorr by ~1e-8 relative on shear sums, while emulating the float32 leaf storage gives
≤1.5e-13. The port must offer a `treecorr_f32` parity mode, the default for equivalence tests,
and may offer a `float64` mode.

---

## 4. Tree build

### 4.1 Field construction (`src/Field.cpp:180-235`)

- `_celldata` is a vector of (leaf CellData*, WPosLeafInfo{index i, wpos}) in **input order**.
  `wpos[i]` defaults to `w[i]` when no `wpos` array is given (`get_wpos`, line 172).
- The field centre and size are computed from all points (used for the cross-correlation
  early exit, §6.2, and `getSize()`).
- Builder signature (all field types):
  `(x, y, z, [d1, d2,] w, wpos, minsize, maxsize, SplitMethod sm, long long seed, bool brute,
  int mintop, int maxtop)`; N fields have no d1/d2, K fields have one, complex fields have two
  (`src/Field.cpp:431-560`). `z` is empty for Flat.

### 4.2 Top-level cells (`SetupTopLevelCells`, `src/Field.cpp:27-72`)

Recursive over [start, end):
1. If one point, then `ave` = the leaf and `sizesq = 0`. Otherwise build `ave`, a CellData
   averaged over [start, end), and set `sizesq = CalculateSizeSq(ave.pos, ...)`.
2. If `sizesq == 0` or (`sizesq <= maxsizesq` and `mintop <= 0`), then it becomes a top-level
   cell (`finishAverages` is called if n > 1).
3. Else if `maxtop <= 0`, then it becomes a top-level cell.
4. Else split (`SplitData`, §4.3) and recurse with `mintop-1`, `maxtop-1`.

This step never checks `minsizesq`, so the first `min_top` levels are always split.
`maxsizesq = max_size²`. Python defaults: `max_top = 10`;
`min_top = max(3, bit_length(n_cpu - 1))`, clipped to ≤ max_top (`treecorr/field.py:94-104`).
So the default min_top **depends on the CPU count** of the machine. Equivalence runs must pass
`min_top` and `max_top` explicitly. A probe on a 40k-point spherical GG run (bin_slop 0 and 1)
found no change between min_top 3 and 7, but the dependence is structural and can matter for
small fields or a large max_sep.

The top-level cells are then built in parallel (`omp parallel for`, `Field.cpp:265-280`)
by `BuildCell` (§4.3).

### 4.3 Cells (`BuildCell`, `src/Cell.cpp:573-620`)

For [start, end):
- One point: leaf cell (N = 1, size 0, LeafInfo{index}).
- Else compute `data` (weighted mean position, w, n) and `finishAverages` (K/Z sums), and set
  `sizesq = max_i |center − p_i|²` (`CalculateSizeSq`, `Cell.cpp:90-101`; for Sphere this is
  the squared chord in 3D).
- If `sizesq > minsizesq`, split into left and right children. `size = sqrt(sizesq)`, or
  `DBL_MAX` when `brute`, in which case `sizesq = DBL_MAX` too. `_size` is a float, so a brute
  non-leaf cell stores **+inf**.
- Else make a **multi-point leaf**: a `ListLeafInfo` holding the indices. The `ListLeafInfo`
  constructor sets **`_size = 0`** (`include/Cell.h:297-298`), so the leaf is a *point mass* at
  its weighted centre with its summed w, wk or wz. Two such leaves have s1 + s2 = 0, so
  `singleBin` accepts them immediately, through the leaf–leaf `log(sqrt(rsq))` path, at the
  centre–centre distance. `process2` on such a leaf returns at once (size 0 ≤ minsep/2), so the
  pairs inside it are never counted. This is how min_size > 0 approximates in tree mode. In
  exact mode min_size = 0, so only exact duplicates form these leaves.

Centre (`BuildCellData`, `Cell.cpp:181-213`): `pos = Σ wpos_i p_i / Σ wpos_i`, then
`pos.normalize()` (Sphere only). `w = float(Σ w_i)` accumulated in double. If Σ wpos = 0, then
pos = the first point's position.

Split (`SplitData`, `Cell.cpp:540-571`):
- Bounding box of the points. The split axis is the longest extent (`Bounds::getSplit`,
  `include/Bounds.h:65-66, 133-141`). 2D: y if `yrange > xrange`, else x. 3D:
  `yrange > xrange ? (zrange > yrange ? z : y) : (zrange > xrange ? z : x)`, with strict `>`
  tie rules.
- `Mean` (default): `std::partition` on `p.get(split) < center.get(split)`. The centre is the
  wpos-weighted mean, **normalised for Sphere**.
- `Middle`: partition at the bounding-box midpoint. `Median`: `std::nth_element` at
  `mid = (start+end)/2`. `Random`: `nth_element` at a random index in roughly the 2/5–3/5
  quantile range, using C `rand()` through `urand()` (`Cell.cpp:30-77, 440-451`; seeded from
  `seed` when non-zero).
- If the partition is degenerate (mid == start or end, e.g. duplicates), redo with Median.
- `std::partition`/`nth_element` decide *which* points go left or right (a set). The order
  inside each half is implementation-defined; it only affects floating summation order.

### 4.4 Parallel transport of spin-s cell sums (`ParallelTransportSum`, `Cell.cpp:265-310`)

Flat: `wz_cell = Σ wz_i` (double sum, stored as complex<float>). ThreeD and Sphere: each
`wz_i` is rotated to the cell centre before summing:

```
cen = Position<Sphere>(center)        # normalised, even for ThreeD
pi  = Position<Sphere>(p_i)
dsq = |cen − pi|²
if dsq < 1e-12:  sum += wz_i
else:
  cosA = (z_c − z_i) + 0.5 z_i dsq ;  sinA = y_c x_i − x_c y_i
  cosB = (z_i − z_c) + 0.5 z_c dsq ;  sinB = sinA
  cosβ = −cosA cosB + sinA sinB ;  sinβ = sinA cosB + cosA sinB
  sum += wz_i · expmsialpha_s(cosβ + i sinβ)      # §8 formula with r = e^{iβ}, unnormalised
```

This applies to Z (s = 0, factor 1), V, G, T and Q.

### 4.5 min_size and max_size (Python, `treecorr/corr2base.py:1594-1622`)

For the Euclidean metric:
- Log: `b1 = min(angle_slop, b)`, `min_size = min_sep·b1/(2+3 b1)`, `max_size = max_sep·b1`.
- Linear/TwoD: `min_size = min(a·min_sep/(2+3a), b/2)`, `max_size = min(a·max_sep, b)`, with
  `a = angle_slop`.

For every other metric: `(0, 0)`. With `brute`, the Field forces `min_size = 0`
(`field.py:569`). So `bin_slop = 0` plus `angle_slop = 0` gives min_size 0, and the leaves are
single points, except for exact duplicates, which form size-0 multi-point leaves.

---

## 5. Binning parameters

Python (`corr2base.py:373-535`) passes to the C++: `bin_type, minsep, maxsep, nbins, binsize,
b, a, minrpar, maxrpar, xperiod, yperiod, zperiod` plus numpy output arrays
(`xi0..xi3, meanr, meanlogr, weight, npairs`). The C++ writes **into those arrays in place**
(`BuildCorr2`, `src/Corr2.cpp:843-864`).

- `bin_size`: Log `ln(max/min)/nbins`; Linear `(max−min)/nbins`; TwoD `2·max_sep/nbins` (Python
  resolves any two of nbins, bin_size, min_sep, max_sep). Linear/TwoD bin sizes are converted to
  natural units; Log is dimensionless.
- `b = bin_size · bin_slop`. Default `bin_slop = min(max_good_slop, 1)` with `max_good_slop`
  = `0.1/bin_size` (Log), `0.1·(min_sep + bin_size/2)/bin_size` (Linear), `0.1` (TwoD).
  The default `angle_slop` is **class-dependent**: `_default_angle_slop = 0.1` in
  `corr2base.py:274` / `corr3base.py:413`, overridden to **1** for NN, NK, KK and the 3-pt
  NNK, NKK and KKK classes (`nncorrelation.py:82`, `nkcorrelation.py:90`,
  `kkcorrelation.py:88`, `nnkcorrelation.py:84`, `nkkcorrelation.py:83`,
  `kkkcorrelation.py:81`), where there is no projection angle to protect. `a` = angle_slop.
- Constructor-derived values (`Corr2.cpp:55-80`): `logminsep = ln minsep`,
  `halfminsep = minsep/2`, squares, and `fullmaxsep` = maxsep (Log, Linear) or √2·maxsep (TwoD).

Bin index (`include/BinType.h`):
- Log: `k = int((logr − logminsep)/binsize)`.
- Linear: `k = int((r − minsep)/binsize)`.
- TwoD: `i = int((dx + maxsep)/binsize)`, `j = int((dy + maxsep)/binsize)`,
  `n = int(2·maxsep/binsize + 0.5)`, clamp i, j to n − 1, `k = j·n + i`, with dx, dy = p2 − p1.
  TwoD range: `rsq ≠ 0`, `rsq ≥ minsepsq`, and `max(|dx|, |dy|) < maxsep`.
- In-range test (Log, Linear): `minsepsq ≤ rsq < maxsepsq`.
- `k == nbins` from rounding is clamped to `nbins − 1` (`Corr2.cpp:497-507`).
- **Two code paths for logr.** If `singleBin` returned true with s1 + s2 = 0 (leaf–leaf), then
  k is unset, and `directProcess11` computes `r = sqrt(rsq)`, `logr = log(r)`. If `singleBin`
  returned true for cells, then it already set `logr = 0.5·log(rsq)` and k. These differ at the
  ulp level, so bin-edge assignment must follow the same path to match TreeCorr exactly.
- `do_reverse`: true only for TwoD, and only in *auto* processing (`R = do_reverse` in
  `process(field)`; always false in `process(field1, field2)`). With R, each pair is added at k
  and again at k2 = the bin of (p2 → p1) (the mirrored offset).

---

## 6. Dual-tree traversal

### 6.1 Auto (`BaseCorr2::process(field)`, `Corr2.cpp:146-205`)

```
parallel (OpenMP), schedule(dynamic) over top-level cells i:
    process2(c_i)
    for j in i+1 .. ntop-1: process11(c_i, c_j)
    per-thread private accumulators; merged with += in a critical section at the end
process2(c):  if w(c)==0 or size(c) <= minsep/2: return
              process2(left); process2(right); process11(left, right)
```

Each unordered pair is counted **once**; there are no self-pairs. Pairs inside a cell with
size ≤ minsep/2 are skipped as too close.

**Pair orientation (which point is c1).** In `process2` it is always (left, right), and at top
level it is (c_i, c_j) with i < j. Partitioning is in place with the left half first, and
`SetupTopLevelCells` emits top cells depth-first, left first. So for every auto pair, **c1 is
the point (or cell) that comes earlier in the permuted point order**. That order is
deterministic once the tree is replicated. Orientation changes the sign of each pair's
contribution to `xip_im` (z1·conj(z2) → its conjugate). It changes the direction of the TwoD
offset (handled by k/k2). It does not affect weight, npairs, meanr, xim, or the real parts. A
port that sums both orientations gets exactly 0 for auto `xip_im`, while TreeCorr gets a small
non-zero value (kidspipe prompt 02 saw ≤ 9e-18 absolute), so a strict L1 match needs the
orientation rule. In a cross-correlation, c1 is always from field 1.

### 6.2 Cross (`process(field1, field2)`, `Corr2.cpp:207-288`)

First an early exit if the two whole fields (centre plus size) are entirely out of range, using
the same tests as below. Then all (i, j) pairs of top-level cells go through `process11`, in
parallel over i.

### 6.3 `process11(c1, c2)` (`Corr2.cpp:308-392`)

```
if w1==0 or w2==0: return
s1,s2 = size(c1), size(c2)               # float -> double
rsq   = metric.DistSq(p1, p2, s1, s2)    # metric may INFLATE s1, s2 in place (§7)
s1ps2 = s1 + s2
if metric.isRParOutsideRange(p1,p2,s1ps2,rpar): return
if BinType.tooSmallDist(rsq,s1ps2,minsep,minsepsq) and metric.tooSmallDist(...): return
if BinType.tooLargeDist(rsq,s1ps2,maxsep,maxsepsq) and metric.tooLargeDist(..., fullmaxsep, ...): return
if metric.isRParInsideRange(...) and BinType.singleBin(rsq,s1ps2,p1,p2,binsize,b,bsq,a,asq,...,k,r,logr):
    if BinType.isRSqInRange(rsq,p1,p2,...): directProcess11(c1,c2,rsq,metric.Displacement(p1,p2),k,r,logr)
    return
bsq_eff = BinType.getEffectiveBSq(rsq, bsq, asq)  # Log: rsq*min(bsq,asq); Linear/TwoD: min(bsq, asq*rsq)
CalcSplitSq(split1, split2, s1, s2, s1ps2, bsq_eff)
recurse into (L1,L2),(L1,R2),(R1,L2),(R1,R2) | (L1,c2),(R1,c2) | (c1,L2),(c1,R2)
```

Log tooSmall/tooLarge (`BinType.h:62-74`):
`tooSmall = rsq < minsepsq && s1ps2 < minsep && rsq < (minsep − s1ps2)²`;
`tooLarge = rsq ≥ maxsepsq && rsq ≥ (maxsep + s1ps2)²`. For TwoD, tooLarge uses 2·maxsepsq and
√2·maxsep.

**`singleBin`, Log** (`BinType.h:88-140`), in order:
1. `s1ps2 == 0`, so return true (k unset; see the logr gotcha in §5).
2. `s1ps2² > asq·rsq`, so false (angle_slop test).
3. `s1ps2² ≤ bsq·rsq`, so true (k unset).
4. `s1ps2² > 0.25 (binsize + b)² rsq`, so false.
5. `logr = 0.5 ln rsq`; `kk = (logr − logminsep)/binsize`; `ik = int(kk)`; `f = min(frac, 1 − frac)`.
6. `s1ps2² > (f·binsize + b)² rsq`, so false.
7. `s1ps2² > (frac·binsize + b − s1ps2²/rsq)² rsq`, so false.
8. Else `r = sqrt(rsq)` and true, with k = ik.

Linear and TwoD have the analogous tests in linear units (`BinType.h:185-215, 330-372`). TwoD
also refuses the central bin (i = j = int(maxsep/binsize)) when s1ps2 > 0, so that duplicate
points are excluded.

**`CalcSplitSq`** (`include/Split.h:78-95`), where s are sizes and bsq is the effective b²:
```
if split1 and split2: return
if s2 > s1: CalcSplitSq(split2, split1, s2, s1, s1ps2, bsq)   # swap so s1 is the larger
elif s1 > 2*s2: split1 = True
else: split1 = True; split2 = (s2*s2 > 0.3422*bsq)            # note: '=' not '|='
```
The non-squared `CalcSplit` (factor 0.585, `split2 |= ...`) is used by the 3-pt code.

### 6.4 `directProcess11` and `finishProcess` (`Corr2.cpp:476-567`)

```
if k < 0: r = sqrt(rsq); logr = log(r); k = calculateBinK(p1,p2,r,logr,...)
if k == nbins: k -= 1
if R: k2 = calculateBinK(p2,p1,...); if k2 == nbins: k2 -= 1
ww = double(w1)*double(w2);  weight[k] += ww   (and k2 if R)
if not quick:                                   # quick == Python's corr_only
    npairs[k] += double(n1)*double(n2); meanr[k] += ww*r; meanlogr[k] += ww*logr   (and k2)
DirectHelper<algo>::ProcessXi(...)              # §1
```

Note `xi` for algo 2 is never mirrored to k2; R is forced to 0 unless D1 == D2.

---

## 7. Metrics (`include/Metric.h`)

`enum Metric { Euclidean=1, Rperp=2, Rlens=3, Arc=4, OldRperp=5, Periodic=6 }` (line 29). Each
`MetricHelper<M,P>` declares the coordinate type it runs in for each input coord
(`_Flat/_ThreeD/_Sphere`). `P` = whether min/max r_par are non-trivial; that requires ThreeD
(`Corr2.cpp:867-885`).

| Metric | Coords | DistSq | Size adjustment | Extra too-small/large |
|---|---|---|---|---|
| Euclidean | Flat, 3D, Sphere | \|p2−p1\|² (chord on sphere) | none | none (return true) |
| Arc | Sphere, 3D | Sphere: θ = 2 asin(L/2), L = chord; 3D: θ = atan2(\|p1×p2\|, p1·p2) | 3D: s1 /= \|p1\|, s2 /= \|p2\| | none |
| Rperp (Fisher+94) | 3D | \|p1×p2\|² / \|L\|², L = (p1+p2)/2 (4\|p1\|² if L = 0) | s1 *= √(r2²/L²) if r2² > L²; s2 *= √(r1²/L²) if r1² > L² | yes, uses saved `_normLsq` (`Metric.h:505-545`) |
| OldRperp (v3) | 3D | \|d\|² − r_par², with r_par² = (r1²−r2²)²/(r1²+r2²+2 r1 r2), abs() | inflate the nearer cell by (1 + ¼Δr²/r²) | yes (`Metric.h:365-395`) |
| Rlens | 3D | \|p1×p2\|² / \|p2\|² | s2 *= √(\|p1\|²/\|p2\|²) | yes |
| Periodic | Flat, 3D | wrapped \|p2−p1\|² | none | none |

r_par (`Metric.h:52-90`): P = 1 (Rperp, Rlens, Euclidean in 3D) uses
`r_par = r·L/|L|` with r = p2 − p1, L = p1 + r/2. OldRperp uses `r_par = |p2| − |p1|`. Outside
range: `r_par + s1ps2 < minrpar` or `r_par − s1ps2 > maxrpar`. Inside (needed for singleBin):
`r_par − s1ps2 ≥ minrpar` and `r_par + s1ps2 ≤ maxrpar`.

Spherical Euclidean output: the accumulated r is the chord. Python converts after normalising:
`meanr = 2 asin(meanr/2)`, `meanlogr = ln(2 asin(exp(meanlogr)/2))` (`corr2base.py:1586-1592`),
then divides by sep_units. **The bin edges are chord lengths with no conversion.** The angular
min_sep and max_sep (in radians) are compared directly with the chord L = 2 sin(θ/2)
(`corr2base.py:76-79` docstring; there is no angle→chord conversion in `corr2base.py`). So the
true angular edge is θ = 2 asin(edge/2), larger than the nominal edge by about edge³/24
(~3e-4 relative at 300 arcmin, per kidspipe prompt 02). Only `metric='Arc'` bins in true angle.

---

## 8. Spin-s projections (`include/ProjectHelper.h`)

`expmsialpha_s(r) = conj(r^s)/|r|^s` with `safe_norm` (|r|² or 1 if 0) (lines 24-71):
s=0 → 1; s=1 → conj(r)/|r|; s=2 → conj(r²)/|r|²; s=3 → conj(r³)/|r³|; s=4 → conj(r⁴)/|r²|².
The spin is taken from the data type: Z→0, V→1, G→2, T→3, Q→4.

- **Flat** (`ProjectHelper<Flat>`, line 104): r = complex(r12) with r12 = p2 − p1. Both z1
  and z2 are multiplied by `expmsialpha_s(r)` (the same direction for both points).
- **Sphere** (line 268): `calculate_direction(p1, p2)` (lines 271-340):
  `cosA = (z1−z2) + ½ z2 dsq`, `sinA = y1 x2 − x1 y2`, return `(sinA, −cosA)` (unnormalised;
  normalisation comes from expmsialpha). z2 uses direction(p1, p2), and z1 uses
  direction(p2, p1). **For odd spin (V, T), z1 is negated** so that both points are expressed in
  the frame with p1 on the left (`ProjectHelper.h:375-385`). In NG, only z2 is projected with
  direction(p1, p2).
- **ThreeD** (line 548): project onto the sphere of directions. `q1 = Sphere(p1)`,
  `q2 = Sphere(p1 + r12)` (so the Periodic displacement works), then as for Sphere.
- kidspipe prompt 02 found `sinA = y1 x2 − x1 y2` loses accuracy at arcmin separations. Writing
  it as `dy·x2 − dx·y2` with d = p1 − p2 is algebraically identical, but **not** bit-identical,
  to TreeCorr. For parity, use TreeCorr's form and turn off FMA contraction; an FMA or
  rearranged form is a "fast" mode with its own tolerance.

---

## 9. Threading and determinism inside TreeCorr itself

- OpenMP parallel over top-level cells i (dynamic schedule). Each thread owns a duplicate
  `Corr2` and merges in a `critical` section, so the summation order depends on the thread
  count and scheduling.
- Probe (this machine, 40k spherical points, GG, 20 log bins 1–200 arcmin): 1 vs 8 threads
  gives identical npairs and xip changes of ≤ 1.25e-14 relative, for both bin_slop 0 and
  bin_slop 1. That is TreeCorr's own reproducibility floor. Any equivalence tolerance below
  ~1e-13 relative on float sums is meaningless.
- `Random` split uses process-global C `rand()`, so it is not reproducible across
  implementations. Equivalence tests must avoid `split_method='random'` or compare it only
  statistically.

---

## 10. The `_treecorr` module interface (what a drop-in backend must provide)

`src/module.cpp`, `src/Field.cpp:599-703`, `src/Corr2.cpp:1133-1236`, `src/Corr3.cpp:4220-4294`.
The Python layer (`treecorr/__init__.py:26`: `from . import _treecorr`; it also reads
`_treecorr.__file__`) uses:

- **Enums**: `Log, Linear, TwoD, LogRUV, LogSAS, LogMultipole`; `Flat, Sphere, ThreeD`;
  `Euclidean, Rperp, Rlens, Arc, OldRperp, Periodic`; `Middle, Median, Mean, Random`.
- **Fields**: `{N,K,Z,V,G,T,Q}Field{Flat,Sphere,ThreeD}(...)` (constructor signature §4.1).
  Methods: `getNObj, getSize, countNear(x,y,z,sep), getNear(x,y,z,sep,indices_out),
  getNTopLevel, KMeansInitTree(cen,npatch,seed), KMeansInitRand, KMeansInitKMPP,
  KMeansRun(cen,npatch,max_iter,tol,alt), KMeansAssign(cen,npatch,patches_out)`.
- **Corr2**: `{NN,NK,KK,NZ,KZ,ZZ,NV,KV,VV,NG,KG,GG,NT,KT,TT,NQ,KQ,QQ}Corr(bin_type, minsep,
  maxsep, nbins, binsize, b, a, minrpar, maxrpar, xp, yp, zp, xi0, xi1, xi2, xi3, meanr,
  meanlogr, weight, npairs)`; methods `processAuto(field, dots, quick, metric)`,
  `processCross(f1, f2, dots, quick, metric)`, `samplePairs(f1, f2, minsep, maxsep, metric,
  seed, i1_out, i2_out, sep_out) -> long`, `triviallyZero(metric, coords, x1,y1,z1,s1,
  x2,y2,z2,s2) -> int`. Calls from Python: `corr2base.py:779, 1111, 1160, 1716`.
- **Corr3**: `{NNN,...}Corr(...)`, `processAuto, processCross12, processCross21,
  processCross, triviallyZero` (chapter 03).
- **Module functions**: `SetOMPThreads, GetOMPThreads, QuickAssign, SelectPatch, GenerateXYZ`.

Everything is passed as float64 numpy arrays (int64 for indices), and outputs are written in
place. A backend can be a Python module (ctypes or CFFI over a C-ABI Fortran library) installed
as `sys.modules['treecorr._treecorr']` *before* `import treecorr`, or a vendored copy of the
Python layer. TreeCorr's licence permits redistribution with its notice.

---

## 11. Facts relevant to a GPU design (no design here)

- Tree depth is ~log2(N) (about 25 for 3e7 points); the traversal is irregular, with very
  uneven work per top-level pair.
- Per-correlation state is tiny: nbins × (≤ 4 xi + 4 bookkeeping) doubles. So per-block shared
  histograms, followed by an ordered reduction, are affordable and give deterministic sums.
- Exact mode (bin_slop = 0 and angle_slop = 0, or brute) means every leaf pair inside
  [minsep, maxsep) is evaluated. The tree then only prunes by distance, so a cell-list or
  leaf-bucket kernel is equivalent if it reproduces the same per-pair arithmetic.
- Approximate mode (b > 0) depends on the exact tree (split rules, float-cast sizes, top-level
  layout, min_top, max_top) and the exact traversal decisions. Reproducing TreeCorr there means
  reproducing the tree and the decision sequence (§4, §6), not just "a tree".
- On this laptop (RTX 4060 Laptop, sm_89) FP64 throughput is 1/64 of FP32, and WSL2/WDDM kills
  kernels after ~2 s (kidspipe prompt 02 capped launches at ≤2.5e8 candidate pairs). FP64
  atomics on doubles are native on sm_60+.

---

## 12. Gotchas, ranked by how likely a port is to get them wrong

1. float32 storage of w, w·k, w·z and the cell size (§3). Multi-point leaves (size ≤
   min_size) have size **0** and act as point masses; brute non-leaf sizes are +inf (§4.3).
2. Leaf–leaf bins use `log(sqrt(rsq))`; cell pairs use `0.5·log(rsq)` (§5).
3. Spherical Euclidean bins are in **chord** length, with the nominal angular edges used
   unchanged as chord edges; meanr is converted back by 2 asin(·/2) (§7).
4. min_top depends on the CPU count by default; pin min_top and max_top (§4.2).
5. Metrics inflate s1 and s2 *before* the split decision (§7).
6. `CalcSplitSq` uses `split2 = …`, the non-squared one `split2 |= …`; split factor
   0.3422 (squared) vs 0.585 (§6.3).
7. NG multiplies by −w1 (tangential); NV, NT, NQ, NZ by +w1 (radial). Odd-spin z1 is negated
   on the sphere (§8).
8. `xip = z1·conj(z2)`, `xim = z1·z2` after projection, through `both_complex_prod(z2, z1)` (§1).
9. Auto counts each unordered pair once, with c1 the earlier point in the permuted tree
   order (§6.1); TwoD auto adds each pair twice (k and k2) (§5). The default angle_slop is 1
   for NN/NK/KK and 0.1 for the rest (§5).
10. The Sphere centre is renormalised, and the Mean split uses that renormalised centre
    coordinate (§4.3).
11. glibc `sincos` in GenerateXYZ; GPU `log`/`sqrt`/`asin` may differ by 1 ulp from glibc.
    Count and report bin-boundary ties instead of hiding them.
12. TreeCorr's own thread-order noise is ~1e-14 relative (§9).
