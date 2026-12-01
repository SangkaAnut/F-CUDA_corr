# Chapter 02 - The Python layer for two-point correlations (TreeCorr 5.1.4)

Scope: `Catalog`, fields as seen from Python, `Corr2` parameter handling, process/finalize,
estimators, covariance/patches, I/O, the `corr2` executable, MPI, and the test oracles.
Out of scope (other chapters): the C++ tree build, metrics, binning index formulas, shear
projection, per-pair accumulation, 3-pt classes.

All paths are relative to `/home/anut/F-CUDA_corr/reference/TreeCorr-5.1.4/` (git tag v5.1.4).
`file:line` cites are to that tree (line numbers are exact for the blocks quoted; a trailing `-` means
"and following"). **[verified]** = also confirmed by running the installed 5.1.4 on a tiny case.
**[test]** = backed by an assertion in `tests/`.

---------------------------------------------------------------------------------------------------

## 0. The contract between the Python layer and the core

The Python layer is a thin shell. Everything it needs from the core (C++ today, Fortran/CUDA in the
rebuild) is the list below. Names are the pybind11 names (`src/module.cpp`, `src/Field.cpp`,
`src/Corr2.cpp`, `src/KMeans.cpp`); the rebuild may bind differently as long as the *semantics* hold.
The rebuilt Python API must mirror the Python names used in sections 1-9.

| Core entry point | Called from | Arguments (float64 / int64, contiguous) |
|---|---|---|
| `GenerateXYZ(x,y,z, ra,dec, r)` | `catalog.py:1609-1622` | writes `x=cos(dec)cos(ra)`, `y=cos(dec)sin(ra)`, `z=sin(dec)`, each times `r[i]` if `r` has size n (empty array = no r). `src/KMeans.cpp:1013-1062`. |
| `NFieldFlat/Sphere/ThreeD(x,y,z,w,wpos,min_size,max_size,sm,seed,brute,min_top,max_top)`; `K/Z/V/G/T/Q` analogues with the value arrays `k`, `(z1,z2)`, `(v1,v2)`, `(g1,g2)`, `(t1,t2)`, `(q1,q2)` inserted after `z` | `field.py:582-594, 647, 712, 777, 842, 907, 971` | `z` is an *empty* array for `Flat`; `wpos` is an *empty* array when the catalog has none; `sm` = enum Mean/Median/Middle/Random; `seed` = `0` or `int(rng.random()*2**63)`; `max_size = inf` if None. |
| field methods `getNTopLevel`, `countNear`, `getNear` | `field.py:107-110, 192-284` | utility, not in any estimator path. |
| `KMeansInitTree/Rand/KMPP(centers, npatch, seed)` | `field.py:405-460` | fill `centers[(npatch,2 or 3)]`. |
| `KMeansRun(centers, npatch, max_iter, tol, alt)` | `field.py:462-507` | in/out centers. |
| `KMeansAssign(centers, npatch, patches[int64])` | `field.py:509-526` | fills labels. |
| `QuickAssign(centers, npatch, x,y,z, patch)`; `SelectPatch(patch_no, centers, npatch, x,y,z, use)` | `catalog.py:1556-1566, 1576-1595` | brute nearest-centre assignment: squared Euclidean distance in (x,y[,z]); strict `<` so the lowest index wins ties. `src/KMeans.cpp:890-1011`. |
| `NNCorr/NKCorr/KKCorr/NZCorr/.../QQCorr(bintype, min_sep, max_sep, nbins, bin_size, b, angle_slop, min_rpar, max_rpar, xperiod, yperiod, zperiod, xi0, xi1, xi2, xi3, meanr, meanlogr, weight, npairs)` | `corr2base.py:685-695` | The numpy arrays are **bound by reference and accumulated in place**; the core only `+=`s into them. Unused `xi` slots are empty arrays. `min_sep, max_sep, bin_size` arrive in natural units (radians, or x/y/z units), i.e. already multiplied by `_sep_units`; `b = bin_size*bin_slop`; `nbins` is `_nbins` (= nbins^2 for TwoD). |
| `corr.processAuto(field.data, output_dots, corr_only, metric)`, `processCross(f1.data, f2.data, output_dots, corr_only, metric)` | `corr2base.py:1109, 1157` | accumulate **un-normalised** sums, see below. |
| `corr.triviallyZero(metric, coords, x1,y1,z1,s1, x2,y2,z2,s2)` | `corr2base.py:776-780` | patch-pair prune test (2.5). |
| `corr.samplePairs(...)` | `corr2base.py:1716-1721` | random pair sampler for `sample_pairs`; not in any estimator path. |
| `SetOMPThreads / GetOMPThreads` | `util.py` | thread control. |

Accumulated quantities (the contract the Python finaliser relies on), per bin, sums over pairs
`(i in cat1, j in cat2)` whose binned separation falls in the bin:

```
weight[b]   = sum w_i w_j                  (pair weight uses w, never wpos)
npairs[b]   = number of pairs              (stored in a float64 array)
meanr[b]    = sum w_i w_j r_ij             (r in internal metric units; chord length for sphere+Euclidean)
meanlogr[b] = sum w_i w_j ln r_ij
xi_k[b]     = class dependent weighted sums (table in 6.0), k = 0..3
```
With `corr_only=True` the core may skip `meanr, meanlogr, npairs` (they stay 0); Python then overwrites them (`corr2base.py:1274-1294`).

---------------------------------------------------------------------------------------------------

## 1. Catalog (`treecorr/catalog.py`)

### 1.1 Accepted inputs

`Catalog(file_name=None, config=None, *, num=0, logger=None, is_rand=False, x, y, z, ra, dec, r, w, wpos, flag, k, z1, z2, v1, v2, g1, g2, t1, t2, q1, q2, patch, patch_centers, rng, **kwargs)` (`catalog.py:783-786`).
`kwargs` and `config` are merged with `kwargs` winning (`config.py:400-413`); keys of `config` that are not valid Catalog parameters are ignored, unknown `kwargs` raise
`TypeError("Invalid parameter ...")` (`config.py:216-250`).

* **Arrays** (`file_name=None`). Each goes through `makeArray` (`catalog.py:1662-1682`): `np.array(col, dtype=float)` (a **copy**; `flag` and `patch` use `dtype=int`), reshaped to 1-d if needed
  (warning), then `np.ascontiguousarray(col[start:end:every_nth])` with `start = first_row-1 if first_row>1 else 0`, `end = last_row if last_row>0 else None`, `every_nth>=1`
  (`catalog.py:844-862`). So `first_row/last_row/every_nth` also apply to array input. Zero-length input -> `ValueError` (`catalog.py:1036`).
* **Files**: `file_name` plus column specs. File type from `file_type` (`'ASCII','FITS','HDF','Parquet'`) or from the extension: `.fit*` FITS, `.hdf*`/`.h5*` HDF, `.par*` Parquet (input only), else ASCII (`util.py:109-133`).
  FITS needs `fitsio`, HDF needs `h5py`, Parquet needs `pandas` (+pyarrow). ASCII uses pandas `read_csv` when importable, else `numpy.genfromtxt` (`catalog.py:938-954`, `reader.py`).
* Vectors together with `file_name` -> `TypeError` (`catalog.py:902`).

File catalogs are **lazy**: the constructor only validates column names (`_check_file`, `catalog.py:1706-1957`); data are read on first access of `x, w, ...` via `load()` (`catalog.py:2787-2800`: `_read_file` then `_finish_input`).
`unload()` (`2803-2842`) drops all arrays and the field caches.

### 1.2 Column semantics (file input)

Each quantity `X` has `X_col` (default `'0'` = absent), `X_ext` (default the global `ext`), `X_eval` (a Python `eval` string) (`catalog.py:564-757`). `X_col` is a name (FITS/HDF/Parquet; ASCII if the last leading `#` comment line holds names)
or a **1-based integer** for ASCII (`reader.py:79-137, 223-235`). `ext` default: FITS `1`, HDF `'/'`, Parquet none. Most parameters (`*_col, *_ext, *_eval, *_units, flip_*, ok_flag, ignore_flag, first_row, ...`) may be lists; element `num` is used
(`config.py:348-398`, `get_from_list`), which is how `corr2` gives `file_name` (num=0) and `file_name2` (num=1) different columns.

`X_eval` is run as `eval(s, globals)` with `numpy`, `np`, `math`, `coord` imported and each column name listed in `extra_cols` (plus declared `*_col` names) bound to its data (`catalog.py:1969-1977`).
Every value column is cast with `.astype(float)`; `flag` and `patch` with `.astype(int)` (`catalog.py:1981-1985, 2014-2016`).

| Parameter | Meaning |
|---|---|
| `x_col, y_col [, z_col]` | flat (x,y) or 3d Cartesian (x,y,z). `x_units, y_units` optional (default radians = factor 1); must be given together. |
| `ra_col, dec_col [, r_col]` | spherical (ra,dec) or 3d (ra,dec,r). `ra_units, dec_units` **required**. `r` only with ra,dec. |
| `x/y(/z)` together with `ra/dec` | allowed only with `allow_xyz=True` (used internally when patch catalogs are re-made). |
| `w_col` | pair weight `w`; absent => all ones and `nontrivial_w=False`. |
| `wpos_col` | weight used only to centroid positions; absent => implicitly `wpos = w`. |
| `flag_col`, `ignore_flag`, `ok_flag` | 1.6. |
| `k_col` | scalar `k`. |
| `z1_col,z2_col` / `v1,v2` / `g1,g2` / `t1,t2` / `q1,q2` | complex fields of spin 0 / 1 / 2 / 3 / 4; both components or neither. |
| `patch_col`, `npatch`, `patch_centers`, `kmeans_init`, `kmeans_alt`, `save_patch_dir` | section 2. |
| `first_row` (1-based), `last_row` (inclusive, -1 = all), `every_nth` | row slicing. |
| `keep_zero_weight` | 1.6. |
| `vark, varz, varv, varg, vart, varq` | override the computed variances (also sets the means to 0) (`catalog.py:1062-1091`). |
| `flip_z1 ... flip_q2` | sign flips, 1.5. There is **no** `flip_k`. |
| `split_method` (`'mean'`), `cat_precision` (16) | field building; `Catalog.write` ASCII digits. |

Validation (`_check_file`): lone component of a pair, missing position columns, or `ra_col` with `x_col` (without `allow_xyz`) -> `ValueError`. A `k_col/g1_col/...` missing from the file is an error unless the catalog is random
(`is_rand`: the config key contains `'rand'`) or `corr2` is running and the requested outputs do not need it, in which case a warning is logged and the column skipped (`isKColRequired ... isQColRequired`, `catalog.py:3517-3642`):
K needed by `kk`, and for num=0 by `kv, kg, kt, kq`, for num=1 by `nk`; Z by `zz`, num=1: `nz, kz`; V by `vv`, num=1: `nv, kv`; G by `gg, m2`, num=1: `norm, ng, nm, kg`; T by `tt`, num=1: `nt, kt`; Q by `qq`, num=1: `nq, kq`.

### 1.3 Pipeline order in `_finish_input` (`catalog.py:1343-1487`)

The order determines exactly what arrays reach the core:

1. `flip_*` (1.5).
2. Flag -> weight (1.6).
3. NaN scrub of `x, y, z, ra, dec, r, k, z1, z2, v1, v2, g1, g2, t1, t2, q1, q2, w, wpos`, in this order (`checkForNaN`, 1684-1704): rows with a NaN in any get `w=0` (an all-ones `w` is created if needed) and the NaN entry becomes `0`.
4. (ra,dec[,r]) -> x,y,z (1.4).
5. wpos/w consistency (1432-1447): rows with `wpos==0` get `w=0` (error log if they had `w!=0`; all-ones `w` made first if absent).
6. Weight bookkeeping (1449-1457): if a `w` exists: `nontrivial_w=True`, `sumw=sum(w)`, `ValueError("Catalog has invalid sumw == 0")` if 0. Else `nontrivial_w=False`, `sumw=ntot` and **an all-ones `w` array is created** (the core always receives `w`).
7. Drop zero-weight rows (1459-1466): if `nontrivial_w and not keep_zero_weight`, take `wpos` if present else `w`; if any is 0, `select(where(that != 0))` on every column (incl. `patch`). Rows are dropped on `wpos==0` when `wpos` exists, **not** on `w==0` alone.
8. Patches: section 2 (only if no labels yet).

### 1.4 Units and coordinate systems

* **flat**: `x *= x_units`, `y *= y_units` in place (radians-per-unit factors, default 1) (`1603-1607`). The core sees the scaled values; `sep_units` (section 4) is the matching separation unit.
* **spherical / 3d with ra,dec**: `ra *= ra_units`, `dec *= dec_units` (`1597-1601`). Unit factors from `coord.AngleUnit`: `rad=1, deg=pi/180, hr=hour=pi/12, arcmin=pi/10800, arcsec=pi/648000` **[verified]**; names are matched by `startswith`
  (`config.py:88-105`, `check_config` 190-205), so `'degrees'`, `'hours'` work; any key containing `'unit'` is converted by `config.convert` (`config.py:325-345`).
* **Unit vectors** (`src/KMeans.cpp:1013-1062`): for ra,dec in radians `x = cos(dec) cos(ra)`, `y = cos(dec) sin(ra)`, `z = sin(dec)`; with `r` all three are multiplied by `r`. `cat.x, cat.y, cat.z` hold these; `x_units=y_units=1` afterwards.
  `ra, dec, r` arrays are kept but the core never sees them.
* `coords` property (`catalog.py:1318-1328`): `ra is not None -> 'spherical' if r is None else '3d'`; else `'flat' if z is None else '3d'`.
  The corr-level `coords` used to build fields may differ (Arc metric mixing 3d and spherical -> `'spherical'`, `util.py:293-342`); a `Sphere`-built field renormalises positions to unit length (`include/Position.h:238-262`).
* `ntot = len(x)`.

### 1.5 Flips (`catalog.py:1346-1390`)

`flip_{z1,z2,v1,v2,g1,g2,t1,t2,q1,q2}` (bool, default False, per-catalog list-able) do `self._g1 = -self._g1` etc., independently per component, **before** flag and NaN handling. No automatic convention change on the sphere.
Conventions (`docs/shear.rst`): `g = g1 + i g2 = |g| e^{2 i phi}`, `v = v1 + i v2 = |v| e^{i phi}`; flat: phi from +x counter-clockwise; sphere: local frame with north up and **west to the right** (g real positive = E-W elongation). `flip_g2=True` converts from the "as seen from space" convention.

### 1.6 Weights, wpos, flag, keep_zero_weight

* `flag` (int array): `ignore_flag` if given, else `ignore_flag = ~ok_flag` (default `ok_flag=0` => `-1`, i.e. any nonzero flag bit). `w[(flag & ignore_flag) != 0] = 0`, and the same for `wpos` if present (`1392-1405`). Without a `w`, an all-ones float `w` is made first.
* `wpos`: used by the core only to compute cell centroids; Python passes `cat.wpos` or an empty array (`field.py:578`).
* `keep_zero_weight=True`: zero-weight rows stay (index alignment preserved; k-means still assigns them a patch, `tests/test_kmeans.py:test_zero_weight`). They count in `ntot` and `npairs` but not in `nobj`, `sumw`, `weight`.
  Patch-catalog re-creation and `combine` set `keep_zero_weight=np.any(wpos==0)` (`catalog.py:3028`, `1509`).
* Negative weights are never rejected in Python (`tests/test_kg.py:test_negw`).

### 1.7 Derived statistics (exact formulas)

With `w` the stored array (all ones if trivial) (`catalog.py`):

```
ntot  = len(x)                                         (1283)
nobj  = ntot                         if not nontrivial_w;  else count(w != 0)       (1287-1295)
sumw  = ntot                         if trivial;           else sum(w)              (1449-1457)
sumw2 = ntot                         if trivial;           else sum(w^2)            (1302-1309)
meanw = 1                            if trivial;           else sumw / nobj         (1311-1316)
```
`_calculate_weighted_var(a)` (1215-1230), per component array `a`:
```
nontrivial w:  use = (w != 0)
               m  = sum_use(w a)   / sumw
               m' = sum_use(w^2 a) / sumw2          ("altmean", needed to merge catalogs)
               v  = sum_use(w^2 (a - m)^2) / sumw
trivial w:     m = m' = mean(a);   v = sum((a-m)^2) / nobj          (population variance, not N-1)
array absent:  m = m' = v = 0
```
`vark = v(k)`; `varz = (v(z1)+v(z2))/2`; likewise `varv, varg, vart, varq` (1232-1276). (`v` is "<w> Var(a)", the quantity that shot noise needs: docstring 99-171.)

Multi-catalog merge (lists/patches; `_compute_var_multi_cat`, 3324-3346), with per-catalog `(v_c, m_c, m'_c, S_c = sumw, S2_c = sumw2)`:
```
M = sum_c m_c S_c / sum_c S_c ;   A = sum_c m'_c S2_c / sum_c S2_c
V = [ sum_c ( v_c S_c + m_c S2_c (2 m'_c - m_c) )  -  M S2tot (2A - M) ] / Stot
```
which equals `sum_all w^2 (a-M)^2 / Stot` over the union. `calculateVarK/Z/V/G/T/Q(cat_or_list)` (3377-3515) apply it per component and average the two components for complex fields; a single catalog returns its own property.
`calculateMeanW(list) = sum sumw / sum nobj` (3349-3375). The correlation classes obtain these from `_processed_cats1/2`, which are the *patch catalogs* (2.4), so patch runs use the union value (equal to the non-patch value to rounding **[verified]**).

### 1.8 Other Catalog API

`combine(cat_list, mask_list, low_mem)` (1490-1554): concatenates the columns the first catalog has and builds `Catalog(ra_units='rad', dec_units='rad', allow_xyz=True, keep_zero_weight=any(wpos==0), ...)`. `select(indx)` (1633-1660).
`write()` (3060-3181): `ra,dec[,r]` (divided back by units) or `x,y[,z]`, then `w` (only if nontrivial), `wpos, k, z1, z2, v1, v2, g1, g2, t1, t2, q1, q2, patch`; ASCII precision default 16 (`cat_precision`).
`write_patch_centers` writes `patch, x, y[, z]` at precision 16; `read_patch_centers` reads them back (2734-2785). `copy()` = deepcopy; pickling drops logger and field caches.

---------------------------------------------------------------------------------------------------

## 2. Patches

### 2.1 Where patch labels come from (`catalog.py:866-900, 1468-1486`)

Mutually exclusive: (a) `patch=<array>` or `patch_col` -> labels; `npatch = max(label)+1` (`_set_npatch`, 1568-1574; a given `npatch` must be >= that, else `ValueError`); (b) `patch_centers=<array (npatch,2|3) or file name>` -> nearest-centre labels (`QuickAssign`);
(c) `npatch>1` alone -> k-means (2.2); (d) `patch=<int>`: the catalog is *trimmed* to that patch (`_select_patch`, 1624-1631), requires `npatch` or `patch_centers` (`ValueError` otherwise); (e) nothing -> `npatch=1`.
`patch` together with `patch_centers`/`patch_col` -> `ValueError` (line 875). `npatch<1` -> `ValueError`. Centre arrays must be `(n,2)` for flat, `(n,3)` otherwise (line 1470). `npatch` and given centres must agree.
**Quirk**: for an `(ra,dec,r)` catalog `QuickAssign` compares `x,y,z` *including r* with unit-sphere centres, while k-means itself ran on the unit sphere (2.2). `tests/test_kmeans.py:test_catalog_3d` only checks the (ra,dec)-only round trip.

### 2.2 K-means (`Field.run_kmeans`, `field.py:286-403`; `src/KMeans.cpp`)

Entry from the Catalog (`catalog.py:1473-1486`):
```
init   = kmeans_init   ('tree' default | 'random' | 'kmeans++');   alt = kmeans_alt (False)
max_top = int.bit_length(npatch) - 1                 # floor(log2 npatch)
c = 'spherical' if ra is not None else coords        # (ra,dec,r) catalogs are patched on the unit sphere only
field = getNField(max_top=max_top, coords=c)          # min_size=0, max_size=None, min_top default, split_method from config
patch, centers = field.run_kmeans(npatch, init=init, alt=alt)      # NOTE: rng not forwarded -> seed 0
self.nfields.clear()
```
`run_kmeans(npatch, max_iter=200, tol=1e-5, init='tree', alt=False, rng=None)` = `kmeans_initialize_centers` -> `kmeans_refine_centers` -> `kmeans_assign_patches`. `npatch>ntot` or `<1` -> `ValueError` (`field.py:441-444`).
Centres are `(npatch,2)` flat, `(npatch,3)` otherwise (xyz on the unit sphere for `Sphere`).

**Seed / RNG** (`field.py:445`, `src/Cell.cpp:59-84`): `seed = 0 if rng is None else int(rng.random()*2**63)`. The core's `urand(seed)`: `seed != 0` -> `srand(seed)` (libc `srand` takes `unsigned int`, so the 64-bit seed is truncated mod 2^32);
`seed == 0` -> on first use seed from `/dev/urandom` (else time). Each draw is `rand()/RAND_MAX` (glibc `RAND_MAX = 2^31-1`). The Catalog path passes no `rng` (the Catalog's own `rng` only goes to the *field* seed used by `split_method='random'`),
so **`npatch=N` patches are nondeterministic run to run** wherever a random draw affects the result; `Field.run_kmeans(..., rng=...)` is deterministic for a given top-level-cell list and the same libc `rand`.

**Initialisation** (operates on the field's top-level cells `cells`, `ncells=len(cells)`, `ncenters=npatch`):

* `tree` (`KMeans.cpp:29-107`): if `ncells > ncenters`, pick `ncenters` distinct cells with `SelectRandomFrom(ncells, .)` (Floyd if `m>3n`, else partial Fisher-Yates, `Corr2.cpp:623-`) and take their centroids
  (with the default top-level logic `ncells <= 2^min(min_top,max_top) <= npatch`, so this branch only occurs with user-built fields). Else: `n1 = ncenters // ncells`, `k2 = ncenters % ncells`, `n2 = n1+1`, `k1 = ncells-k2`;
  `nvalues = [n1]*k1 + [n2]*k2`, shuffled by Fisher-Yates: `for k in ncells..2: j = int(urand()*k); if j != k-1: swap(nvalues[j], nvalues[k-1])`; then for each cell in order recurse
  `Init(cell, first, nvalues[k])`: `ncenters==1` -> the cell centroid (`getPos()`); else `m1 = nc//2, m2 = nc-m1; if urand() < 0.5: swap(m1,m2)` (this draw is consumed even when `nc` is even), recurse into left with `m1` then right with `m2`.
  A leaf reached with `nc>1` gets `nc` copies of its position times `(1 + urand()*1e-8)`.
* `random` (`112-158`): `SelectRandomFrom(ntot, ncenters)` global leaf indices over all cells in order; centre = that leaf's position; a duplicate of an earlier centre is perturbed `*= (1+urand()*1e-8)`.
* `kmeans++` (`160-345`): first centre = leaf `m = int(urand()*ntot)`; each further centre: per top cell `p_k = (N_k - chosen_k) * (dsq_k + coef * size_k^2)` with `dsq_k` the squared distance from the cell centroid to the nearest chosen centre and
  `coef = (C == ThreeD ? 0.6 : 0.5)` (line ~290; the template argument `C` is the Coord enum, so Flat and Sphere use 0.5); choose a cell with one `urand()` against normalised cumulative `p`; inside it descend picking left/right with probability proportional to the
  daughters' `dsq` to the nearest chosen centre, backtracking to the sibling on `LeafAlreadyUsed`.

**Iteration** (`KMeansRun1`, `KMeans.cpp:774-834`):
```
tolsq = (tol * field.size)^2 * npatch               # field.size = size of the whole field (max distance of any point from the mean)
for it in 0..max_iter-1:
    if alt: inertia = CalculateInertia(centers)      # reset, FindCellsInPatches, finalise
    assign top cells to centres: FindCellsInPatches(centers, cells, UpdateCenters, inertia if alt)
    c'_p = sum_{cells in p} cell.W * cell.pos / sum cell.W ;  on Sphere renormalised to unit length   (UpdateCenters, 347-386)
           (a patch with sum W == 0 keeps the default-constructed accumulator, i.e. the zero vector)
    shiftsq = sum_p |c_p - c'_p|^2 ;  centers = c'
    if shiftsq < tolsq: break
```
`cell.W` is the cell's total `w` (not `wpos`); `cell.pos` its centroid (weighted with `wpos`). So `tol` is a per-patch rms shift as a fraction of the field size. Up to 200 iterations; the centres are written back whether or not converged.

**Assignment with pruning** (`FindCellsInPatches`, `KMeans.cpp:544-646`; top-level OpenMP wrapper 648-): for a cell (centre `c`, size `s`) with a candidate list: find the nearest candidate by `dsq` (alt: `dsq + I_i`);
`thresh = (d_min + 2 s)^2` for standard, or `(d_min + s)^2 + I_closest` with inertia; drop candidate `j` if `dsq_j > thresh` (alt: `dsq_j := 0 if s > d_j else (d_j - s)^2 + I_j`). If one candidate remains **or `s == 0`**, the whole cell goes to the nearest candidate (calls `f.run(closest, cell)`), else recurse into both daughters with the surviving candidates (order preserved up to swaps; strict `<` for new minima).
Final labels (`KMeansAssign1`, 836-) use the same traversal (`alt=False`, no inertia) and write the label to every object index in the cell (leaf with N>1 stores an index list).

**alt option** (`CalculateInertia`, 388-464): `I_p = sum over cells of p [ W (|pos-c_p|^2) + 0.75 s^2 W ]` (second term only if `s>0`), then `I_p /= (sumw / npatch / 3)`, i.e. `f = 3/<N>`. Assignment minimises `|x - c_p|^2 + I_p`. Recomputed every iteration.

**Determinism**: with `init='tree'`, when `ncenters` is a multiple of `ncells` the only draws are the always-consumed coin flips and the all-equal shuffle, so the result is deterministic for a given top-level cell list. That list has `2^min_top_eff` cells,
`min_top_eff = min(max(3, bit_length(ncpu-1)), max_top)` (`field.py:94-105`; for `npatch>8` the **cpu count can change the initial centres**). `tests/test_kmeans.py` therefore asserts only statistics, never exact labels.

### 2.3 Patch centres (`Catalog.get_patch_centers`, `catalog.py:2682-2732`)

If centres were given or found by k-means they are returned as is. Otherwise: for each patch `p`, weighted mean (weights `w`, plain mean if trivial) of `x`, `y` (, `z`); for `coords=='spherical'` each row is renormalised to unit length; **3d rows are not renormalised**.
A patch without members -> `RuntimeError`. Used by `_make_expanded_patch` (2.5) and `write_patch_centers`.

### 2.4 `get_patches`, `low_mem`, saving (`catalog.py:2844-3058`)

* `npatch==1` or a single-patch catalog: `patches = [self]`.
* `save_patch_dir` set: try `read_patches()` first. File names `<basename>_%03d<ext>` (ext kept if one of `.fits .fit .hdf5 .hdf`, else `.fits`) or `patch%03d.fits` for array catalogs (`2844-2857`). After building, `write_patches()` (existing files are deleted first) writes
  them with `Catalog.write` (ra/dec as radians, `ra_units=dec_units=1`); if `low_mem`, they are re-read unloaded.
* `low_mem=True` with a file catalog: each patch is a new lazy `Catalog(config, file_name, patch=i, npatch=npatch, patch_centers=self._centers)`; the patch is selected at load time (`QuickAssign`/`SelectPatch` vs the centres, or by `patch_col`).
* Else patches are cut from the arrays: for each `i in sorted(set(patch))`: `Catalog(x=.., y=.., ..., w=w if nontrivial else None, wpos=..., patch=i, npatch=self.npatch, keep_zero_weight=any(wpos==0) [, ra_units='rad', dec_units='rad', allow_xyz=True])`.
  Empty labels only log an error: the list is shorter than `npatch`, but each element's `_single_patch` carries its label.
* `low_mem` never changes numerics; it unloads catalogs after use (which also clears field caches). `resize_cache(n)` / `clear_cache()` (2317-2411) manage the per-type LRU field caches (section 3).

### 2.5 How patch pairs are enumerated and skipped (`corr2base.py:855-1050`)

`process()` turns each catalog argument into a list with `get_patches(low_mem)` unless the argument is already a **list**; list elements play the role of patches, labelled `i = c._single_patch if not None else position`.

**Auto** (`_process_all_auto`). If `len(cat1)==1 and cat1[0].npatch==1`: plain `process_auto`. Else `npatch1 = npatch2 = cat1[0].npatch (or len(cat1) if that is 1)` and, with the default `patch_method='global'`:
```
for i in patches (subject to the MPI job rule, section 9):
    temp.clear(); temp.process_auto(patch_i);   results[(i,i)] stored (always; += if present);  self += temp
    for j in patches with j > i  (loop runs in reverse order; irrelevant to the sum):
        if not trivially_zero(patch_i, patch_j):  temp.clear(); temp.process_cross(patch_i, patch_j)
        if temp.nonzero:  results[(i,j)] = temp.copy() (+= if present);  self += temp
        else:             NN only: tot += sumw_i*sumw_j and a zero copy is stored (nncorrelation.py:194-204)
```
Hence each **unordered** pair of objects is counted **once** (within a patch by the core's auto algorithm; across patches by `process_cross(patch_i, patch_j)` with `i<j`, patch `i` as the *first* catalog). `results` has keys `(i,j)`, `i<=j`.

**Cross** (`_process_all_cross`): `npatch1 = cat1[0].npatch or len(cat1)`, same for 2; if both `!= 1` they must be equal (`RuntimeError`). Loop over all ordered `(i,j)`; results stored when non-zero or when `i==j or n1==1 or n2==1`.
A catalog without patches is cross-correlated against every patch of the other (its index is 0).

**Pruning** (`_trivially_zero`, `corr2base.py:776-780`): `corr.triviallyZero(metric, coords, centre/size of patch1, centre/size of patch2)` with `_get_center_size` (`catalog.py:1330-1341`):
`mx = mean(x)`, `my = mean(y)`, `mz = mean(z)` (unweighted; `mz=0` without z), `s = max_i sqrt((x-mx)^2 + (y-my)^2 + (z-mz)^2)`. If the core says every pair is outside `[min_sep, max_sep]`, the pair is skipped. [verified: pairs of far patches are absent from `results`.]

**`patch_method='local'`** (anything but `'local'`/`'global'` -> `ValueError`): for patch `i`, `c1e = _make_expanded_patch(c1, cat_list)` (`corr2base.py:782-834`) = `Catalog.combine` of all objects of the (other) list lying within `s1 + max_sep` of patch `i`'s centre
(patches whose centre is farther than `max_sep + s1 + s2` are skipped wholesale; for 3d coordinates positions are first projected to the unit sphere; `max_sep` is `_max_sep`, natural units), with `c1e._sumw` overwritten by the sum of all patch `sumw` (so NN `tot` stays right).
Then `process_cross(patch_i, c1e)` is stored under `(i,i)` only. **Quirk [verified]**: for an *auto*-correlation `c1e` includes patch `i` itself and its neighbours, so every unordered pair is processed from both sides: `weight`, `npairs`, and NN `tot` are **2x** the global result
(xi of K/G types unchanged). In cross-correlations totals equal the global ones (`tests/test_kk.py:test_direct`, lines 190-240).

### 2.6 Summing patch pairs into the total
`self += temp` (`__iadd__`, `corr2base.py:1308-1331`): elementwise `+=` of the four `_xi` arrays, `meanr`, `meanlogr`, `weight`, `npairs`; NN also `tot`. Incompatible `nbins/min_sep/max_sep` -> `ValueError`; wrong class -> `TypeError`. Sums are not bitwise independent of patch order or thread count.

---------------------------------------------------------------------------------------------------

## 3. Field construction from Python

`Catalog.getXField(*, min_size=0, max_size=None, split_method=None, brute=False, min_top=None, max_top=10, coords=None, logger=None)` for X in N,K,Z,V,G,T,Q (`catalog.py:2419-2668`); the K/Z/V/G/T/Q getters raise `TypeError("k is not defined.")` etc. if the needed arrays are missing; `split_method=None` -> config value (default `'mean'`).

`Field.__init__` (`field.py:559-595`, siblings):
```
min_size = float(min_size) if not brute else 0.0         # brute => leaves all the way
max_size = float(max_size) if max_size is not None else inf
min_top default = max(3, int.bit_length(n_cpu-1))         # = max(3, ceil(log2 n_cpu)); n_cpu = get_omp_threads()
min_top = min(min_top, max_top)                           # max_top wins   (field.py:94-105)
coords  = coords or cat.coords  -> enum Flat / Sphere / ThreeD (util.coord_enum, 344-354)
seed    = 0 if rng is None else int(rng.random() * 2**63)     # rng = the Catalog's rng kwarg
arrays  = cat.x, cat.y, (cat.z or empty), [value arrays], cat.w, (cat.wpos or empty)   # float64 contiguous
```
The C++ constructor is chosen from `coords`, not `cat.coords`. `sm` is Mean/Median/Middle/Random (anything else -> Random). Top-level cells (`src/Field.cpp:26-80, 225-270`, `SetupTopLevelCells`): a cell becomes a top-level node if `size==0`, or `size^2 <= max_size^2 and min_top<=0`, or `max_top<=0`; otherwise it is split with `SplitData(split_method)` and both halves recurse with `min_top-1, max_top-1`.
The number of top-level nodes is therefore data and `max_size` dependent (`tests/test_nn.py:test_nn` asserts `380 < nTop < 410` for one field and `== 1024` for another).

**What the correlation classes pass** (`corr2base.py:1096-1108, 1137-1155`):
* auto: `get<L>Field(min_size, max_size, split_method=self.split_method, brute=bool(self.brute), min_top=self.min_top, max_top=self.max_top, coords=self.coords)`.
* cross: field 1 `brute = (brute is True or brute == 1)`, field 2 `brute = (brute is True or brute == 2)`.
* `min_size, max_size` (`_get_minmax_size`, `corr2base.py:1595-1625`), with `b = _bin_size*bin_slop`, `a = angle_slop`, natural units:
  ```
  Euclidean metric:
    Log:           b1 = min(a, b);  min_size = _min_sep * b1/(2 + 3 b1);   max_size = _max_sep * b1
    Linear, TwoD:  min_size = min(a*_min_sep/(2+3a), b/2);                  max_size = min(a*_max_sep, b)
  any other metric (Rperp, Rlens, Arc, Periodic):  (0.0, 0.0)       # => top-level cells split down to max_top layers
  ```
* Field type letters come from the class: NN->N,N; NK->N,K; KK->K,K; NZ->N,Z; ... GG->G,G, etc.

**Caching** (`catalog.py:2230-2316`, `util.py:166-250`): one `LRU_Cache(maxsize=1)` per field type per Catalog, keyed on the *positional* tuple `(min_size, max_size, split_method, brute, min_top, max_top, coords)`; `rng` and `logger` are kwargs and not part of the key.
A new key evicts the old field. `resize_cache(n)`, `clear_cache()`. `cat.field` is a weakref to the last field built. A Field keeps a weakref to its Catalog. The k-means field built inside `_finish_input` is cleared right away.

**Reproducibility**: tree build and accumulation are multithreaded (OpenMP, per-thread partial sums merged in a critical section), so results depend on `num_threads`; tests assert exact equality only with `num_threads=1` (`tests/test_nn.py:test_nn`: `assert dd2 == dd  # Only exactly == if num_threads == 1`).

---------------------------------------------------------------------------------------------------

## 4. `Corr2` parameter handling (`corr2base.py:34-575`)

`Corr2(config=None, *, logger=None, rng=None, **kwargs)`; `config` merged with `kwargs` (kwargs win); valid keys are `Corr2._valid_params` (`corr2base.py:279-346`); unknown kwargs -> `TypeError`; types parsed by `config.check_config`.
Defaults: `brute=False, verbose=1, split_method='mean', min_top=None, max_top=10, precision=4, m2_uform='Crittenden', metric='Euclidean', bin_type='Log', var_method='shot', num_bootstrap=500, cross_patch_weight=None, num_threads=None, output_dots=None`.
Valid values: `brute in [False, True, 1, 2]`; `metric in [Euclidean, Rperp, FisherRperp, OldRperp, Rlens, Arc, Periodic]`; `bin_type in [Log, Linear, TwoD]`; `var_method in [shot, jackknife, sample, bootstrap, marked_bootstrap]`;
`cross_patch_weight in [simple, mean, match, geom]`; `sep_units` any of `rad, deg, hr, hour, arcmin, arcsec` (prefix match). Derived read-only attributes live in the `_ro` namespace.

### 4.1 Resolving `nbins / bin_size / min_sep / max_sep` (`corr2base.py:361-498`)

Exactly three of the four must be given (for `TwoD`: two of `nbins, bin_size, max_sep`, with optional `min_sep`, default 0). Missing items -> `TypeError("Missing required parameter ...")`; all four given (non-TwoD) -> `TypeError("Only 3 of ...")`;
`min_sep >= max_sep` -> `ValueError`; unknown `bin_type` -> `ValueError`; `nbins=None` is the same as omitting it. `nbins` is `int(...)`, the others `float(...)`.

```
Log (420-443):
  nbins missing:    nbins = ceil( ln(max_sep/min_sep) / bin_size );   bin_size = ln(max_sep/min_sep) / nbins     (bin_size only shrinks)
  bin_size missing: bin_size = ln(max_sep/min_sep) / nbins
  max_sep missing:  max_sep = exp(nbins*bin_size) * min_sep
  min_sep missing:  min_sep = max_sep * exp(-nbins*bin_size)
  logr = linspace(0, nbins*bin_size, nbins, endpoint=False) + ln(min_sep) + 0.5*bin_size        # natural log, in sep_units
  rnom = exp(logr);  half = exp(bin_size/2);  left_edges = rnom/half;  right_edges = rnom*half
Linear (444-468):
  nbins missing:    nbins = ceil((max_sep-min_sep)/bin_size);  bin_size = (max_sep-min_sep)/nbins
  bin_size missing: bin_size = (max_sep-min_sep)/nbins
  max_sep missing:  max_sep = min_sep + nbins*bin_size
  min_sep missing:  min_sep = max_sep - nbins*bin_size
  rnom = linspace(min_sep, max_sep, nbins, endpoint=False) + 0.5*bin_size;  left/right = rnom -/+ bin_size/2;  logr = ln(rnom)
TwoD (469-497):
  nbins missing:    nbins = ceil(2*max_sep/bin_size);  bin_size = 2*max_sep/nbins
  bin_size missing: bin_size = 2*max_sep/nbins
  max_sep missing:  max_sep = nbins*bin_size/2
  sep = linspace(-max_sep, max_sep, nbins, endpoint=False) + bin_size/2
  dxnom, dynom = meshgrid(sep, sep)                 # shape (nbins,nbins), index [iy, ix]
  rnom = sqrt(dx^2+dy^2);  logr = ln(rnom) where rnom>0 else -inf
  left/right_edges = dx -/+ bin_size/2;  bottom/top_edges = dy -/+ bin_size/2;   internal _nbins = nbins^2
```
Bin index rules are in `docs/binning.rst`: Log `int((ln r - ln min_sep)/bin_size)`, Linear `int((r-min_sep)/bin_size)`, TwoD `int((dx+max_sep)/bin_size), int((dy+max_sep)/bin_size)` (core chapter). `tests/test_nn.py:test_log_binning` checks every combination and error class.

`sep_units` (default `''`): `_sep_units` = radians per unit (1 if unset), `_log_sep_units = ln(_sep_units)`. Natural-unit attributes (`corr2base.py:506-511`): `_min_sep = min_sep*_sep_units`, `_max_sep = max_sep*_sep_units`;
`_bin_size = bin_size*_sep_units` for Linear and TwoD, but `_bin_size = bin_size` for Log. All user-visible arrays (`rnom, logr, left_edges, right_edges, meanr, meanlogr`) are in **sep_units**.

### 4.2 `bin_slop`, `angle_slop`, `b` (`corr2base.py:443, 468, 494, 519-534`)

```
max_good_slop = 0.1/bin_size                              Log
              = 0.1 (min_sep + bin_size/2)/bin_size       Linear
              = 0.1                                       TwoD
bin_slop   (default, if not given or < 0) = min(max_good_slop, 1.0)       # Log: 1 if bin_size <= 0.1 else 0.1/bin_size
angle_slop (default) = 1.0 for NN, NK, KK;   0.1 for every other 2-pt class (NZ, KZ, ZZ, NV, KV, VV, NG, KG, GG, NT, KT, TT, NQ, KQ, QQ)
b = _bin_size * bin_slop                                  # handed to the core
```
Class defaults: `nncorrelation.py:82`, `nkcorrelation.py:90`, `kkcorrelation.py:88`, base `corr2base.py:274`. `bin_slop=0`, `angle_slop=0` are allowed. A warning is logged if `bin_slop > max_good_slop + 1e-4 and angle_slop > 0.1`.
**[verified]**: NN `min_sep=.5, max_sep=4, nbins=3`: `bin_slop=0.1443, angle_slop=1, b=0.1`; Linear (`min_sep=.5,max_sep=4,nbins=3`): `bin_slop=0.0929`; GG `bin_size=0.46`: `bin_slop=0.217, angle_slop=0.1`.

### 4.3 Other parameters
* `min_rpar, max_rpar` default `-/+ sys.float_info.max`; `min_rpar > max_rpar` -> `ValueError`; only valid for 3d coordinates (`_set_metric`, `corr2base.py:1551-1584`).
* `period` (default 0) feeds `xperiod, yperiod, zperiod` unless they are given; `metric='Periodic'` needs non-zero `xperiod, yperiod` (and `zperiod` for 3d); with any other metric all must be 0 (`ValueError`).
* `sep_units` with 3d coordinates and a metric other than Arc -> `ValueError`. `bin_type='TwoD'` needs flat coordinates and the Euclidean metric.
* Metric/coordinate compatibility (`util.py:293-342`): Rperp/OldRperp/FisherRperp/Rlens need 3d; Rlens needs a cross-correlation; Arc needs spherical or 3d; Periodic not spherical; coordinate systems must match except Arc (3d+spherical -> spherical) and Rlens (spherical second catalog treated as 3d).
  `'Rperp'` aliases `FisherRperp` (`treecorr.Rperp_alias`).
* `var_method, num_bootstrap, cross_patch_weight` -> section 7. `m2_uform` -> 6.5-6.6. `precision` -> 8. `split_method, min_top, max_top, brute` -> section 3.
* `copy()` shares everything except numpy arrays (deep-copied) and resets `_corr`; `clear()` zeroes arrays, empties `results`, resets `npatch1=npatch2=1`; `__eq__` compares binning, `meanr, meanlogr, weight, npairs` and `_xi`.

### 4.4 Finalisation of the binned arrays (`_finalize`, `corr2base.py:1274-1294`; `_apply_units`, 1586-1593)

```
mask1 = weight != 0
xi_k[mask1] /= weight[mask1]                                       (those of the 4 arrays that exist)
if corr_only:  meanr = rnom ;  meanlogr = logr ;  npairs = weight / _meanww          # _meanww = meanw(cat1)*meanw(cat2)  (auto: meanw^2)
else:
   meanr[mask1] /= weight[mask1] ;  meanlogr[mask1] /= weight[mask1]
   if coords == 'spherical' and metric == 'Euclidean':                               # chord -> great-circle angle
        meanr    = 2 asin(meanr/2)
        meanlogr = ln( 2 asin( exp(meanlogr)/2 ) )
   meanr /= _sep_units ;  meanlogr -= ln(_sep_units)
   bins with weight == 0:  meanr = rnom ,  meanlogr = logr
```
`weight` is never normalised. `npairs` counts every pair, including `w=0` pairs when `keep_zero_weight`. With `corr_only=True`, `_meanww` is recomputed from the processed catalogs in `process()` (`corr2base.py:1255-1261`) and `npairs` is non-integer.
For sphere + Euclidean the binning is done in **chord** space with `min_sep/max_sep` (converted to radians) used directly as chord bounds; only the `meanr/meanlogr` outputs are converted to angles
(**[test]** `tests/test_nn.py:test_direct_spherical`: `r = chord * (180/pi)` in degrees, `index = floor(ln(r/min_sep)/bin_size)`; `docs/metric.rst`).

---------------------------------------------------------------------------------------------------

## 5. `process`, `process_auto`, `process_cross`; pair counting

### 5.1 API and call flow (`corr2base.py:1070-1272`)

* `process_auto(cat, *, metric=None, num_threads=None, corr_only=False)`: `TypeError` for non-symmetric classes. Steps: `_set_metric(metric, cat.coords)` (4.3; logs a warning if coords/metric changed since a previous call), `_set_num_threads`, `_corr_only`, `_meanww = cat.meanw**2`,
  `min_size, max_size`, field via `cat.get<L>Field` (cached), `corr.processAuto(field.data, output_dots, corr_only, metric_enum)`.
* `process_cross(cat1, cat2, ...)`: the same with two fields and `_meanww = cat1.meanw*cat2.meanw`. Both only **accumulate**.
* `process(cat1, cat2=None, metric=None, num_threads=None, comm=None, low_mem=False, initialize=True, finalize=True, patch_method='global', corr_only=False)`:
  1. asymmetric class with `cat2 is None` -> `TypeError`; 2. `initialize` -> `clear()`, empty `_processed_cats1/2`, store `_corr_only`; 3. `patch_method` must be `'local'` or `'global'` (`ValueError`);
  4. catalogs -> patch lists (2.5), `_process_all_auto` or `_process_all_cross`; 5. `_processed_cats1/2.extend(...)`;
  6. if `finalize`: `var1 = _calculateVar1(_processed_cats1)`, `var2 = _calculateVar2(...)` (auto: `var2 = var1`; the N side returns `None`); if `corr_only`, `_meanww = calculateMeanW(c1)*calculateMeanW(c2)`;
     then `finalize()` (NN), `finalize(var2)` (N? classes) or `finalize(var1, var2)`; clear `_processed_cats`.
  `initialize=False, finalize=False` allows several `process` calls to be accumulated and finalised once (the variance then uses all processed catalogs).

### 5.2 What "auto" means for counting **[verified]**

Single un-patched catalog, `w=[1,2,3]` at `x=[0,1,2.5]`, `min_sep=.5, max_sep=4, nbins=3, brute=True`:

* **Auto-correlation**: each *unordered* pair `{i,j}`, `i != j`, is counted **once** with weight `w_i w_j`; self-pairs are never counted. Result `weight=[0,8,3]`, `npairs=[0,2,1]` (`1*2 + 2*3 = 8`; separation exactly 1.0 falls in bin `[1,2)`).
* **Cross-correlation of a catalog with itself**: ordered pairs; each unordered pair appears twice: `weight=[0,16,6]`, `npairs=[0,4,2]`.
* TwoD auto-correlation also accumulates the reflected `(-dx,-dy)` bin (template flag `R`, `src/Corr2.cpp:451-472`), so the result is symmetric.
* Direction convention for complex fields in a cross-correlation: the connecting line is directed from the `cat1` object to the `cat2` object (6.0). In an auto-correlation the direction of a pair depends on which member the core visits first, so `xip_im, xim_im` (odd under the swap) are only zero in expectation, while `xip, xim` are swap-symmetric.

`NNCorrelation.tot` (`nncorrelation.py:138-145, 194-204`):
```
process_auto(cat):      tot += 0.5 * cat.sumw^2        # includes the diagonal: N^2/2, not N(N-1)/2
process_cross(c1, c2):  tot += c1.sumw * c2.sumw
patch run (auto):       tot = sum over every patch pair, stored or skipped = 0.5 (sum_i sumw_i)^2        [verified: tot == sumw^2/2]
```
`tot` is summed by `__iadd__`/`_sum`, zeroed by `_clear`, and stored in output headers (`params['tot']`).

---------------------------------------------------------------------------------------------------

## 6. Finalisation and estimators, per class

Notation: `S = weight = sum w_i w_j` in a bin. `_xi[k]` is the raw per-bin sum; after `finalize` it equals `_xi[k]/S`.

### 6.0 Per-pair accumulands and the meaning of `xi`

Fixed by the brute-force oracles in the tests (cites give the code building `true_xi`) and by `src/Corr2.cpp:395-478` (`DirectHelper<2>` real-complex, `<3>` complex-complex). `z = a1 + i a2` is the complex field value, `s` its spin
(Z0, V1, G2, T3, Q4), `alpha` the direction angle of the connecting line, `e^{-i s alpha}` the projection onto it (flat case; sphere/3d projection is the core's job).

| Class | per pair, before /S | output attributes |
|---|---|---|
| NN | nothing (only `weight`, `npairs`) | |
| NK | `w1 w2 k2` | `xi` |
| KK | `w1 w2 k1 k2` | `xi` |
| NZ | `w1 w2 z2` (no projection) | `xi, xi_im` |
| KZ | `w1 w2 k1 z2` (no projection) | `xi, xi_im` |
| NV, NT, NQ | `w1 w2 z2 e^{-i s alpha}` with s=1,3,4, alpha = direction from cat1 object to cat2 object (`dx = x2 - x1`) | NV: `vR, vT`; NT: `tR, tR_im`; NQ: `qR, qR_im` (written names; attributes `xi, xi_im`) |
| KV, KT, KQ | `w1 w2 k1 z2 e^{-i s alpha}` | `xi, xi_im` |
| **NG** | `-w1 w2 g2 e^{-2 i alpha}` (**minus sign**: tangential, `Corr2.cpp:439-446`) | `xi, xi_im` (written `gamT, gamX`) |
| **KG** | `-w1 w2 k1 g2 e^{-2 i alpha}` | `xi, xi_im` (`kgamT, kgamX`) |
| ZZ, VV, GG, TT, QQ | `xi+ = w1 w2 z1 conj(z2)` (projection phases cancel); `xi- = w1 w2 z1 z2 e^{-2 i s alpha}` (ZZ: s=0, no phase). Stored `_xi[0]=Re xi+, _xi[1]=Im xi+, _xi[2]=Re xi-, _xi[3]=Im xi-` | `xip, xip_im, xim, xim_im` |

Evidence: `tests/test_nk.py:test_direct`, `test_kk.py:test_direct`, `test_nz.py:72`, `test_kz.py`, `test_nv.py:70-73`, `test_nt.py:70-73` (`expmialpha**3`), `test_nq.py:70-73` (`**4`), `test_kv.py:69-72`, `test_kt.py:66-73`, `test_kq.py:69-72`,
`test_ng.py:60-66` (`xi = -ww * (g12 + 1j*g22) * expmialpha**2`), `test_kg.py:60-63`, `test_gg.py:55-65` (`xip = ww*g1*conj(g2)`, `xim = ww*g1*g2*expmialpha**4` with `expmialpha = (dx - 1j dy)/r`), `test_vv.py:78` (`**2`), `test_tt.py:78` (`**6`), `test_qq.py:78` (`**8`).
For the odd-spin N?/K? classes `dx = x2 - x1`; for even exponents the sign of `dx` is irrelevant. **Meaning of xi+/xi- by spin**: `xi+ = <z1 z2*>` is rotation invariant; `xi- = <z1 z2 e^{-2 i s alpha}>` (exponent 0, 2, 4, 6, 8 for Z, V, G, T, Q); for G these are the usual weak-lensing xi+/xi-.
Sphere oracle: `tests/test_ng.py:test_direct_spherical` (lines 284-305), `test_gg.py:test_direct_spherical` use `theta = 90deg - c2.angleBetween(c1, north_pole)` and rotate each shear by `e^{-2 i theta}` before forming the products.

### 6.1 Shot-noise variance (`var_method='shot'`)

Each class stores `_var_num` in `finalize`; `varxi = _var_num / weight` bin by bin (0 where `weight==0`) (`_cov_shot`, `corr2base.py:2393-2407`; diagonal only):

| Class | `_var_num` | source |
|---|---|---|
| NN | `ddw * varxi_factor^2` and denominator `RR.weight*rrf` (6.2) | `nncorrelation.py:336-344` |
| NK | `vark` (of cat2) | `nkcorrelation.py:114-127` |
| KK | `vark1 * vark2` | `kkcorrelation.py:100-114` |
| NZ, NV, NT, NQ, NG | `varz / varv / vart / varq / varg` of cat2 (per component) | `nzcorrelation.py:65-69` |
| KZ, KV, KT, KQ, KG | `vark * var?` | `kzcorrelation.py:51-55` |
| ZZ, VV, TT, QQ, GG | `2 * var?1 * var?2`; `varxip` and `varxim` both use it; the data vector is `[xip, xim]` so `getWeight()` duplicates `weight` | `zzcorrelation.py:67-72` |

with `var?` from 1.7 over all processed (patch) catalogs. **[verified]**: `GG.varxip == 2 varg^2/weight`, `NG.varxi == varg/weight`, `KK.varxi == vark^2/weight`.
`varxi*` are stored as slices of `cov_diag` (`_calculate_varxi`, 1354-1358: `[i*nbins:(i+1)*nbins]`, zero if `_var_num == 0`).

### 6.2 NN (`nncorrelation.py`)

`calculateXi(*, rr, dr=None, rd=None)` returns `(xi, varxi)` and sets `self.xi`, `self.varxi`. With `DD = self.weight`, `RR = rr.weight`, etc. (raw sums):

```
rrf = DD.tot/RR.tot ;  drf = DD.tot/DR.tot ;  rdf = DD.tot/RD.tot            (ValueError if a tot is 0)
denom = RR * rrf
dr None, rd None:  num = DD - denom                           # natural / Peebles-Hauser (DD/RR - 1)
rd only:           num = DD - 2 RD rdf + denom
dr only:           num = DD - 2 DR drf + denom                # Landy-Szalay
dr and rd:         num = DD - DR drf - RD rdf + denom         # cross-correlation LS
xi = num / denom                                              # bins with RR == 0: warning, denom := 1
```
There is **no Davis-Peebles (DD/DR - 1)** estimator in 5.1.4. Shot variance (semi-empirical; comments `nncorrelation.py:309-335`):
```
ddw = mean(DD.weight)/mean(DD.npairs)      (_mean_weight: 1 if mean(npairs)==0);  rrw, drw, rdw likewise
varxi_factor = 1 + rrf rrw/ddw                                       (no dr, rd)
             = 1 + 2 rdf rdw/ddw + rrf rrw/ddw                       (rd only)
             = 1 + 2 drf drw/ddw + rrf rrw/ddw                       (dr only)
             = 1 + drf drw/ddw + rdf rdw/ddw + rrf rrw/ddw           (both)
_var_num = ddw * varxi_factor^2 ;   _rr_weight = RR*rrf ;   varxi_shot = _var_num / (RR*rrf)
```
**[verified]** by recomputation. Formula is empirical (`tests/test_nn.py:test_varxi`: rtol 0.05 mean-vs-simulation, 0.25 single run) and must be copied literally. Afterwards `calculateXi` runs `self._cov = estimate_cov(var_method)` and `self.varxi = cov_diag`.
`getStat()` raises `RuntimeError("You need to call calculateXi before calling estimate_cov.")` if `calculateXi` has not run; `getWeight()` returns `_rr_weight`.

Patch rows for jackknife/bootstrap (`_calculate_xi_from_pairs`, `nncorrelation.py:395-454`): sum DD over the chosen weighted pair list; for RR sum the same list (filtered by `rr._keep_ok`, `corr_only=True`), `dd_tot = self.tot` (the tot of that same pair subset), `rrf = dd_tot/rr.tot` (`rr.tot` for the subset), likewise DR (`(i,j)->(i,0)` for `i==j` when `dr.npatch2==1`) and RD (`(0,j)`).
**If RR was run without patches** (`len(rr.results)==0`): `area_frac = sum_{(i,i,w) in pairs} sqrt(tot_ii w) / sum_{(i,i) in results} sqrt(tot_ii)`; `dd_tot = (sum of all result tots) * area_frac`; `rrf = dd_tot/rr.tot`. Then the same estimator, `denom[denom==0]=1`.
`calculateXi` also inserts zero-copy dummy `results` for every `(i,j)` present in `rr/dr/rd.results` but not in `self.results` (`nncorrelation.py:353-379`) and requires identical patching (`RuntimeError`).

`calculateNapSq(rr, R=None, dr=None, rd=None, m2_uform=None)` (`nncorrelation.py:676-757`): `<N_ap^2>(R_i) = bin_size * sum_j Tp(s_ij) s_ij^2 xi_j`, `s_ij = meanr_j/R_i` (`np.outer(1/R, meanr)`); Crittenden `Tp = (32 + s^2(-16 + s^2))/128 e^{-s^2/4}`; Schneider (only `s<2`) as in 6.5; `Tp *= s^2`; `var = bin_size^2 (Tp^2) . varxi`; `xi, varxi = calculateXi(rr, dr, rd)`; `R=None -> rnom`.

### 6.3 Compensated N? statistics (NK, NZ, NV, NT, NQ, NG)

`calculateXi(rk=None)` (`nkcorrelation.py:153-210`; shared `BaseNZCorrelation.calculateXi`, `nzcorrelation.py:98-135`; argument names `rk, rz, rv, rt, rq, rg`):
```
no random:  xi = raw_xi ; xi_im = raw_xi_im ; varxi = raw_varxi      (raw_varxi = _var_num/weight)
random rk (same class, random lenses, same source catalog; already per-weight normalised):
            xi = raw_xi - rk.xi ;  xi_im = raw_xi_im - rk.xi_im
            RuntimeError unless rk.npatch1 in (1, self.npatch1) and rk.npatch2 == self.npatch2
            with patches (len(self.results) > 0): missing (i,j) of rk are added as zero results; _cov = estimate_cov(var_method); _comp_varxi = cov_diag
            without patches:                     _comp_varxi = raw_varxi + rk.varxi
```
`varxi` returns `_comp_varxi` if set else `raw_varxi`. In patch rows `_calculate_xi_from_pairs` computes `raw(pairs) - rk(pairs)` (with `(i,i)->(0,i)` when `rk.npatch1 == 1`). `write(file, rk=...)` calls `calculateXi(rk)` first.
KK, K?, ZZ, VV, GG, TT, QQ have **no** compensated option.

### 6.4 Data vectors for covariances
`getStat()`: `xi.ravel()` (TwoD flattened row-major over (iy, ix)); `concat(xip.ravel(), xim.ravel())` for ZZ/VV/GG/TT/QQ. Imaginary parts are not in the data vector unless the user passes `func`.

### 6.5 GG derived statistics (`ggcorrelation.py`)

`calculateMapSq(R=None, m2_uform=None)` (Log binning only, else `ValueError`; `m2_uform` default `'Crittenden'`, invalid -> `ValueError`; `R=None -> rnom`) (`99-207`):
```
s = outer(1/R, meanr) ; ssq = s*s
Crittenden:  e = exp(-ssq/4);  Tp = (32 + ssq(-16 + ssq))/128 * e ;   Tm = ssq*ssq/128 * e
Schneider (only where s < 2, else 0):
   Tp = 12/(5 pi) (2 - 15 ssq) arccos(s/2) + 1/(100 pi) s sqrt(4 - ssq) (120 + ssq(2320 + ssq(-754 + ssq(132 - 9 ssq))))
   Tm = 3/(70 pi) s ssq (4 - ssq)^3.5
Tp *= ssq ; Tm *= ssq
mapsq    = 0.5 bin_size (Tp.xip    + Tm.xim)         # <Map^2>
mxsq     = 0.5 bin_size (Tp.xip    - Tm.xim)         # <Mx^2>
mapsq_im = 0.5 bin_size (Tp.xip_im + Tm.xim_im)
mxsq_im  = 0.5 bin_size (Tp.xip_im - Tm.xim_im)
varmapsq = 0.25 bin_size^2 ( (Tp^2).varxip + (Tm^2).varxim )
```
(`.` = matrix-vector product). The integral is a Riemann sum in `d ln r` evaluated at `meanr` (not `rnom`). Returns `(mapsq, mapsq_im, mxsq, mxsq_im, varmapsq)`.
`calculateGamSq(R=None, eb=False)` (209-288, Log only): `Sp = (1/pi) ssq (4 arccos(s/2) - s sqrt(4 - ssq))` for `s<2`, else 0; `gamsq = bin_size Sp.xip`; `vargamsq = bin_size^2 (Sp^2).varxip`. With `eb=True`:
`Sm = 1/(pi ssq) ( s sqrt(4-ssq)(6-ssq) - 8(3-ssq) arcsin(s/2) )` for `s<2`, `Sm = 4(ssq-3)/ssq` for `s>=2` (already includes the extra `ssq`); `gamsq_e = 0.5 bin_size (Sp.xip + Sm.xim)`, `gamsq_b = 0.5 bin_size (Sp.xip - Sm.xim)`,
`vargamsq_e = 0.25 bin_size^2 ((Sp^2).varxip + (Sm^2).varxim)`. Returns `(gamsq, vargamsq[, gamsq_e, gamsq_b, vargamsq_e])`.
`writeMapSq(file, R, m2_uform, file_type, precision)` columns `R, Mapsq, Mxsq, MMxa, MMxb, sig_map, Gamsq, sig_gam` = `R, mapsq, mxsq, mapsq_im, -mxsq_im, sqrt(varmapsq), gamsq, sqrt(vargamsq)` (`290-343`).

### 6.6 NG derived statistics (`ngcorrelation.py`)
`calculateNMap(R=None, rg=None, m2_uform=None)`: `Tx = ssq (12 - ssq)/128 e^{-ssq/4}` (Crittenden) or (`s<2`) `Tx = 18/pi ssq arccos(s/2) - 3/(40 pi) s ssq sqrt(4 - ssq)(196 + ssq(-74 + ssq(14 - ssq)))`; `Tx *= ssq`;
`nmap = bin_size Tx.xi`, `nmx = bin_size Tx.xi_im`, `varnmap = bin_size^2 (Tx^2).varxi`, with `xi, xi_im, varxi = calculateXi(rg=rg)`. `writeNMap` columns `R, NMap, NMx, sig_nmap`.
`writeNorm(file, gg, dd, rr, R, dr, rg, m2_uform)`: `nsq,varnsq = dd.calculateNapSq(R, rr, dr)`, `mapsq,...,varmapsq = gg.calculateMapSq(R)`; `nmnorm = nmap^2/(nsq mapsq)`, `varnmnorm = nmnorm^2 (4 varnmap/nmap^2 + varnsq/nsq^2 + varmapsq/mapsq^2)`, `nnnorm = nsq/mapsq`, `varnnnorm = nnnorm^2 (varnsq/nsq^2 + varmapsq/mapsq^2)`;
columns `R, NMap, NMx, sig_nmap, Napsq, sig_napsq, Mapsq, sig_mapsq, NMap_norm, sig_norm, Nsq_Mapsq, sig_nn_mm`. No other `calculate*` methods exist for the 2-pt classes in 5.1.4 (no aperture statistics for K/Z/V/T/Q).

---------------------------------------------------------------------------------------------------

## 7. Covariance

### 7.1 Entry points
`cov` (`corr2base.py:660-669`): lazily `self._cov = estimate_cov(var_method)`; a 1-d (shot) `_cov` is returned as `np.diag`. `cov_diag` returns the diagonal without building the matrix.
`estimate_cov(method, func=None, comm=None, num_bootstrap=None, cross_patch_weight=None)` = `estimate_multi_cov([self], ...)` (`func` wrapped as `lambda corrs: func(corrs[0])`). `estimate_multi_cov(corrs, method, ...)` (`corr2base.py:2131-2257`):
`num_bootstrap` default for bootstrap-type methods = **max** of `c.num_bootstrap`; `cross_patch_weight = corrs[0]._check_cpw(method, cpw)` (`1931-1948`): explicit > corr's own > `'simple'`; the default `'simple'` logs a warning for `jackknife` (suggest `match`) and `bootstrap` (suggest `geom`).
`'shot'` with `func` -> `ValueError`. `build_cov_design_matrix` / `build_multi_cov_design_matrix` return `(A, w)`; `'shot'` -> `ValueError`; unknown method -> `ValueError`.

### 7.2 Design-matrix machinery (`_make_cov_design_matrix_core`, `corr2base.py:2321-2368`)
```
corrs = [c.copy() for c in corrs]
func  = func or (lambda corrs: np.concatenate([c.getStat() for c in corrs]))
for each row r (a list, per corr, of (i,j,w)):                 # rows are skipped on other MPI ranks: if r % size != rank
    for each corr c:
        cpairs = [(i,j,w) for (i,j,w) in pairs if c._ok[i,j] and w != 0]
        if none:  log error; c._clear()
        else:     c._sum([(c.results[(i,j)], w) ...], corr_only=c._corr_only);  c._finalize()    # weighted sums of the stored UN-finalised patch-pair arrays, then divide by weight
                  (NN: remap RR/DR/RD pair lists, 6.2;  N?: subtract the rk part, 6.3)
    A[r] = func(corrs) ;   w[r] = sum over corrs of sum(c.getWeight())
```
(`corr_only=c._corr_only or (func is None)` at line 2360 is dead: `func` was reassigned a few lines earlier, so the effective value is `c._corr_only`.) `_sum` (`corr2base.py:1333-1352`) scales **all** accumulated arrays by `w`: `_xi`, `weight`, and (unless corr_only) `meanr, meanlogr, npairs`; NN also `tot`.
`np.sum(list_of_arrays, axis=0)` is used (pairwise summation in list order). `_check_patch_nums` (2410-2421): every corr must have non-empty `results` (`ValueError("Using <name> covariance requires using patches")`) and the same `max(npatch1, npatch2)` (`RuntimeError`).

### 7.3 Pair lists (`corr2base.py:1787-1929`)
`n = npatch`; results keys `(i,j)` (auto: `i<=j` only). A row's pair list gives weights `w` multiplying the stored patch-pair sums. "One-sided" = one of the two catalogs had no patches (`npatch2==1` -> `j=0`; `npatch1==1` -> `i=0`).

* **jackknife** (`n` rows, `idx = 0..n-1`): one-sided: all keys whose patched index `!= idx`, `w=1`. `simple`: all `(i,j)` with `i != idx and j != idx`, `w=1`. `mean`: all `(i,j)` except `(idx,idx)`; `w=0.5` if `i==idx or j==idx` else 1.
  `match`: same set as `mean` with `w = 1 - n/(2 + sqrt(2)(n-1))` for pairs touching `idx` (MP22 eq. 27), else 1. `geom` -> `ValueError`.
* **sample** (`n` rows): one-sided: keys whose patched index `== idx`. `simple`: keys with `i == idx`, `w=1` (in an auto result only `j >= idx` exist). `mean`: keys with `i==idx or j==idx`; `w = 1` for `(idx,idx)` else `0.5`. `geom`, `match` -> `ValueError`.
* **marked_bootstrap** (`num_bootstrap` rows): `index = rng.choice(arange(n), size=n, replace=True)`; `(uniq, cnt) = np.unique(index, return_counts=True)`. one-sided: `(i,0,1)` (or `(0,j,1)`) for each `i` **in `index` (with repeats)** with `ok`. `simple`: `(i,j,cnt_i)` for each `i in uniq`, all `j` with `ok[i,j]`.
  `mean`: for `i in uniq`, all `j` with `ok[i,j] or ok[j,i]`: `(i,i,cnt_i)` if `i==j`, else `(i,j,cnt_i/2)` if `ok[i,j]` else `(j,i,cnt_i/2)`. `geom`, `match` -> `ValueError`.
* **bootstrap** (`num_bootstrap` rows): same `index`. First `(i,i,cnt_i)` for `i in uniq` with `ok[i,i]`; then `simple`: `(i,j,cnt_i cnt_j)` for ordered `i != j` both in `uniq` with `ok[i,j]`; `mean`: `(i,j,(cnt_i + cnt_j)/2)` for **all** `i != j` with `ok[i,j]` (cnt = 0 for patches not drawn);
  `geom`: `(i,j,sqrt(cnt_i cnt_j))` for `i != j` in `uniq`. `match` -> `ValueError`. One-sided: as marked bootstrap.

### 7.4 Covariance formulas (`corr2base.py:2432-2536`)
`A` = design matrix (rows `v_r`, may be complex), `V = A - mean_rows(A)`:
```
jackknife            C = (1 - 1/n) * conj(V)^T V                                  n = number of rows = npatch
sample               C = 1/(n-1) * (w * conj(V)^T) V     w = row weights / sum(w);  RuntimeError if any row weight == 0
bootstrap, marked    C = 1/(num_bootstrap - 1) * conj(V)^T V                      (code comment says 1/nboot; the code uses B-1)
shot                 diagonal only: concat_c ( _var_num_c / getWeight_c )  (1-d, zero where weight == 0)
```
`tests/test_patch.py:test_brute_jk` shows `C_jackknife = np.cov(xi_list.T, bias=True)*(n-1)` for `xi_list` obtained by literally removing each patch (rtol 1e-7), and `C_sample = (w*(v-xi).T).dot(v-xi)/(n-1)` with normalised row weights.

### 7.5 Defaults and `func`
* `var_method` default `'shot'`; non-shot methods need patches. `cross_patch_weight` default `'simple'` for every method in 5.1 (docs recommend `'match'` for jackknife, `'geom'` for bootstrap).
* `func` returns the data vector from the temporary, re-finalised copies (complex allowed; dtype is kept in `A`). Example: `lambda ng: ng.xi_im`. For multiple correlations the default data vector is the concatenation of each `getStat()`; all must share the patch layout.

### 7.6 Randomness / reproducibility
* Bootstrap rows draw `rng.choice(np.arange(npatch), size=npatch, replace=True)` from `corrs[0].rng` (`Corr2.rng` is `np.random.default_rng()` unseeded unless `rng=` was passed; the stream continues across calls).
  `Generator.choice(..., replace=True)` equals `rng.integers(0, npatch, size=npatch)` for numpy 1.26.4 **[verified]** (PCG64 plus numpy's bounded-integer algorithm; a bitwise port needs numpy's exact generator).
* All `num_bootstrap` index sets are drawn **up front on every process** before the rows are split, so MPI ranks must use identically seeded `rng`s (`tests/mpi_test.py:do_mpi_cov` passes `rng=np.random.default_rng(31415)` on each rank).
  `tests/test_patch.py:test_brute_bootstrap` re-seeds `kk._rng = default_rng(1234)` and matches a by-hand bootstrap to default rtol 1e-7.
* Given the same rows the covariance is deterministic up to summation order; results are **not bitwise reproducible across `num_threads` or MPI size**.

---------------------------------------------------------------------------------------------------

## 8. I/O and the `corr2` executable

### 8.1 Writers/readers (`writer.py`, `reader.py`, `util.py:135-164`)
Output type: `file_type` argument or extension (`.fit*` FITS, `.hdf*`/`.h5*` HDF, else ASCII; Parquet is input-only). `precision` (default `config['precision']` = **4**) only matters for ASCII.

* **ASCII** (`AsciiWriter`, `writer.py:23-78`): `width = precision + 8`, number format `'%{width}.{precision}e'` (default `%12.4e`, space separated). Layout: optional `## <extname>` line, then `## {params dict repr}`, then `#` + column names centred (first one `width-1` wide, rest `width`), then rows via `np.savetxt`.
  **[verified]** header: `## {'min_sep': 2.0, 'max_sep': 30.0, 'nbins': 5, 'coords': 'flat', 'metric': 'Euclidean', 'corr': 'GG'}` then `#   r_nom       meanr       meanlogr       xip ...`.
  With `write_patch_results` the main table is under `## main`, patch-pair tables `## main_pp_<i>` (precision 16) and `zp` entries for zero NN pairs; with `write_cov` a `## cov` block (plain `savetxt`) and `cov_shape` in the params (`corr2base.py:1959-2003`).
* **FITS** (`FitsWriter`): one binary table of `float64` columns, `params` as header keywords, `extname=ext`. **HDF** (`HdfWriter`): one dataset per column, params as group attributes. Neither uses `precision`.
* Reading (`Corr2.read`, `from_file`, `_read`, `corr2base.py:2005-2128`): `meanr, meanlogr, weight` (NN: `DD`), `npairs`, plus `coords, metric` from params; constructor kwargs from the header (`make_minimal_config`); `from_file` checks the stored `corr` code against the class (`OSError`). NN also restores `tot, xi, sigma_xi` and `_rr/_dr/_rd` when patch results were written.
  `read()` assumes the object was constructed with the same binning (not checked). `corr2base.Corr2.from_file` on the base class dispatches on `params['corr']`.
* `params` (`_write_params`, `corr2base.py:1950-1957`) = all `Corr2._valid_params` entries that differ from their default + `coords`, `metric`, `corr` (two-letter code); NN adds `tot` (`nncorrelation.py:577-584`).

### 8.2 Columns written by `write()` (all flattened, in sep_units)
Common prefix `r_nom (=rnom), meanr, meanlogr`. Errors are `sqrt(var)`.

| Class | Columns after the prefix |
|---|---|
| NN | `[xi, sigma_xi]` (only when `rr` was given or `calculateXi` already run), then `DD` (= weight), `[RR]`, `[DR]` (+`[RD]` only if both `dr` and `rd`), `npairs`. `RR = rr.weight*(tot/rr.tot)`, `DR = dr.weight*(tot/dr.tot)`, `RD` likewise. Without `rr`: `DD, npairs` only. Passing `rr/dr/rd` to `write` triggers `calculateXi`. |
| NK | `kappa, sigma, weight, npairs` |
| KK | `xi, sigma_xi, weight, npairs` |
| NZ | `z_real, z_imag, sigma, weight, npairs` |
| NV | `vR, vT, sigma, weight, npairs` |
| NT / NQ | `tR, tR_im, sigma, weight, npairs` / `qR, qR_im, sigma, weight, npairs` |
| NG | `gamT, gamX, sigma, weight, npairs` |
| KZ, KV, KT, KQ | `xi, xi_im, sigma, weight, npairs` |
| KG | `kgamT, kgamX, sigma, weight, npairs` |
| ZZ, VV, GG, TT, QQ | `xip, xim, xip_im, xim_im, sigma_xip, sigma_xim, weight, npairs` |
| extras | `GG.writeMapSq`: `R, Mapsq, Mxsq, MMxa, MMxb, sig_map, Gamsq, sig_gam`; `NG.writeNMap`, `NG.writeNorm`: 6.6 |

For N?/K? classes the single `sigma` column is `sqrt(varxi)` and applies to both real and imaginary parts. `write(..., write_patch_results=False, write_cov=False)`.

### 8.3 The `corr2` executable (`scripts/corr2`, `treecorr/exec_corr2.py`, `config.py`)
CLI: `corr2 config_file [key=value ...] [-v 0..3] [-l log_file] [-f yaml|json|params] [--version]`. Config file type from extension `.yaml/.json/.params` (`config.read_config`, 107-145); `.params` syntax `key = value # comment` with whitespace- or `[a, b]`-separated lists and `+file` includes (`config.py:26-60, 146-165`).
`key=value` command-line items override the file (`parse_variable`). Then `treecorr.corr2(config, logger)` (`exec_corr2.py:129-`):

1. `check_config(config, corr2_valid_params)`: `corr2_valid_params = (file/output keys) U Catalog._valid_params U Corr2._valid_params` (`exec_corr2.py:48-125`); unknown key -> `TypeError`; types parsed; defaults filled; `config['corr2'] = True`; `output_dots` True if `verbose>=2` and no log file; `num_threads` applied.
2. Catalogs: `read_catalogs(config, key, list_key, num)` for `file_name`/`file_list` (num 0), `file_name2`/`file_list2` (1), `rand_file_name`/`rand_file_list` (0), `rand_file_name2`/`rand_file_list2` (1) (`catalog.py:3264-3321`); names may be a whitespace/list; a `file_list` is a text file with one name per line;
   each name -> `Catalog(file, config, num=num, is_rand='rand' in key).get_patches()` and the lists are concatenated. Random catalogs skip k/g/... columns.
3. Outputs in this fixed order, each if its `*_file_name` key is set:
   `nn` (needs `file_name`; `nn_statistic` `'compensated'` (default) or `'simple'`. No randoms: warning, only DD/npairs are written. Auto: `RR=process(rand1)`, compensated adds `DR=process(cat1, rand1)`. With `file_name2`: `RR=process(rand1, rand2)` (`TypeError` if `rand_file_name2` missing), compensated adds `DR=process(cat1, rand2)`, `RD=process(rand1, cat2)`; then `dd.write(name, rr, dr, rd)`),
   `nk` (needs `file_name2`; `rk = process(rand1, cat2)` if randoms exist and `nk_statistic` is `'compensated'`, which is the default iff randoms given; `'compensated'` without randoms -> `TypeError`), `kk`, `ng` + `nm` + `norm` (the latter runs `GG(cat2)`, `DD(cat1)`, `RR(rand1)`, and `DR(cat1, rand1)` if `nn_statistic=='compensated'`; `m2_uform` from config),
   `kg`, `gg` + `m2` (`writeMapSq`), then `nz, kz, zz, nv, kv, vv, nt, kt, tt, nq, kq, qq` with the same patterns as `nk/kk/gg` (`*_statistic` for the N? ones). Missing `file_name2` for a cross class -> `TypeError`.

**Parameters that change numerics** (besides the data): `min_sep, max_sep, nbins, bin_size, bin_type, sep_units, bin_slop, angle_slop, brute, metric, min_rpar, max_rpar, period/xperiod/yperiod/zperiod, split_method, min_top, max_top, flip_*, *_eval, *_units,
w/wpos/flag/ok_flag/ignore_flag/keep_zero_weight, first_row/last_row/every_nth, vark/varz/varv/varg/vart/varq`, `nn_statistic` and the other `*_statistic` keys, `m2_uform`, and `var_method/num_bootstrap/cross_patch_weight` (variance/covariance only).
Patch keys (`npatch, kmeans_init, kmeans_alt, patch_centers, patch_col, save_patch_dir`) leave point estimates unchanged except for summation order, but change every non-shot covariance. `num_threads` changes summation order only.
Cosmetic: `verbose, log_file, output_dots, precision, cat_precision, file_type, ext, delimiter, comment_marker, extra_cols`.

---------------------------------------------------------------------------------------------------

## 9. MPI (`corr2base.py:855-1050`, `2370-2391`)

`comm` (an mpi4py communicator) is accepted by `process` (only effective with patches; unpatched runs make every rank do the whole job) and by `estimate_cov` / `build_cov_design_matrix`. All ranks must pass identical inputs.

* **Auto** (`n = npatch`): `my_indices = arange(n*rank//size, n*(rank+1)//size)`. Job `(i,j)`, `i<=j`, (`(i,i)` = patch auto) runs on this rank iff both `i,j` are mine; or exactly one is mine and: if `j-i < n//2` then `i % 2 == (0 if i in mine else 1)`, else `j % 2 == (0 if j in mine else 1)`;
  never if neither is mine. (`(i,i)` is mine iff `i` is mine.) `local` mode: only `(i,i)` jobs, mine iff `i` is mine.
* **Cross**: `n = max(n1,n2)` for `my_indices`; the larger-count side decides: `k = i if n1 > n2 else j`; job mine iff `k in my_indices`.
* **Reduction**: afterwards each rank holds a partial `self` (un-finalised sums + its own `results`). Ranks `>0` do `comm.send(self, dest=0)` (pickles the whole correlation object); rank 0 loops `p = 1..size-1`: `temp = comm.recv(source=p); self += temp; self.results.update(temp.results)`.
  `process` then finalises on **every** rank (non-zero ranks finalise partial data, meaningless): **only rank 0 has the final result**.
* **Rank dependence**: the partition determines the floating-point summation order, so results depend on `size` at rounding level only. `tests/mpi_test.py:do_mpi_corr` compares serial vs 1/4 mock-MPI ranks with default `assert_allclose` (rtol 1e-7) for GG, NG, NK, NN, KG, KK; not bitwise.
* **Covariance**: row `r` of the design matrix is done by rank `r % size`; other rows stay zero; then `comm.Allreduce(IN_PLACE, v)` and `Allreduce(IN_PLACE, w)` so all ranks end with the full matrix. `tests/test_mpi.py:test_mpi_cov_*` use 1, 2, 4 ranks.
* Patch assignment must be identical on all ranks (tests use a shared `patch_centers` file `data/mpi_patches.fits`).

---------------------------------------------------------------------------------------------------

## 10. Oracles: which tests and reference data exercise what

NumPy `assert_allclose` default rtol is 1e-7 when none is given. "brute" = `brute=True` (for shear also `bin_slop=0, angle_slop=0`). `tol_factor` is 1 when a test file is run directly and 3-8 under pytest (smaller catalogs).
Tolerance values below come from reading the quoted tests; counts per file were taken from grep of the assert lines, so isolated exceptions exist.

### 10.1 Exact / brute-force oracles (numpy inside the test)
| Test | What is checked | Tolerance |
|---|---|---|
| `test_nn.py:test_direct_count` (427), `test_direct_spherical` (652), `test_direct_3d` (772), `test_direct_arc` (835), `test_direct_partial` (925), `test_direct_linear` (982) | `npairs` exact; `weight` | `npairs` exact; `weight` rtol 1e-6, atol 1e-8 |
| `test_nk/kk/ng/kg/gg.py:test_direct`, `test_nz/kz/zz/nv/kv/vv/nt/kt/tt/nq/kq/qq.py:test_direct` | per-pair formulas of 6.0, `npairs` exact; `bin_slop=0` shear `xim` only to `atol=3e-4` unless `angle_slop=0` | rtol 1e-6, atol 1e-8 |
| `*_direct_spherical` tests | same with `coord.CelestialCoord.angleBetween` rotation | same |
| `corr_only` checks (inside the above) | `npairs == weight/(mean(w1)*mean(w2))`, `meanr == rnom`, `meanlogr == logr`, `xi` unchanged | default rtol |
| `test_kk.py:test_direct` (190-240) | `npatch=10`, `patch_method='local'/'global'` reproduce the non-patch **cross** result; `'nonlocal'` -> `ValueError` | `npairs` exact, `weight` default, `xi` rtol 1e-5 |
| `test_patch.py:test_brute_jk` (2721) | jackknife (simple, mean, match) and sample (simple, mean) covariances for NK, NG, GG, KK, KG equal literally removing patches; with randoms (`rk`) too | default rtol 1e-7 |
| `test_patch.py:test_brute_bootstrap` (3110) | bootstrap and marked-bootstrap (simple, mean, geom) match a by-hand construction with the same seeded `rng` | default rtol (xi itself rtol 0.03) |
| `test_catalog.py:test_var` (1482), `test_nan` (1799), `test_nan2` (1952), `test_contiguous`, `test_write`, `test_field`, `test_lru`, `test_combine`, `test_direct`, `test_ext`, `test_list`, `test_ascii/fits/hdf5/parquet` | variance formulas (1.7), NaN handling, caching, `combine`, file readers | `np.isclose` / rtol 1e-3, exact for structure |
| `test_config.py` | `parse_variable`, `parse_bool`, `parse_unit`, `read_config` (yaml/json/params), `check_config`, `get`, `get_from_list`, `merge_config` | exact |
| `test_reader.py` | FITS/HDF/Parquet/ASCII/pandas readers (uses `data/test1.dat`, `test2.dat`, `test3.dat`) | exact |
| `test_index.py` | `count_near`, `get_near`, `sample_pairs` | exact |
| `test_periodic.py` | Periodic metric vs hand brute force | atol 1e-12 |
| `test_rperp.py` | Rperp / OldRperp / Rlens, `min_rpar/max_rpar`, patch + local variants | mostly rtol 1e-3 |
| `test_twod.py` | TwoD bins vs a hand-coded `corr2d` | atol 1e-7..2e-7, a few rtol 1e-2 |
| `test_mpi.py`, `mpi_test.py` | serial vs 1/2/4 mock-MPI ranks for GG, NG, NK, NN, KG, KK and the four covariance methods (needs `Aardvark.fit`) | default rtol |

### 10.2 Statistical / physics regression
* `test_nn.py:test_nn` (1136): Gaussian field, analytic `xi(r) = (1/4pi)(L/s)^2 exp(-r^2/4s^2) - 1`; LS and simple estimators; `rtol 0.1*tol_factor` on `xi`, `atol 0.1*tol_factor` on `ln|xi|`; also `nTopLevelNodes` (380-410 / 1024).
* `test_nn/nk/kk/ng/kg/gg/zz/vv/...py:test_varxi`: shot-noise `varxi` vs the variance over simulations stored in `tests/data/test_varxi_*.npz` (mean-of-var `rtol 0.02-0.05`; single run `rtol 0.25-0.3`).
* `test_patch.py:test_gg_jk, test_ng_jk, test_nn_jk, test_kappa_jk, test_clusters, test_config, test_save_patches, test_lowmem, test_finalize_false, test_empty_patches, test_huge_npatch, test_cat_patches, test_cat_centers` and `test_{nz,kz,nv,kv,nt,kt,nq,kq,zz,vv,tt,qq}.py:test_jk`:
  patch covariances vs `tests/data/test_{gg,ng,nn,kappa}_jk_*.npz`, `test_clusters_*.npz`, `test_{nz,kz,nv,kv,nt,kt,nq,kq,zz,vv,tt,qq}_jk_1000.npz` (1000-realisation simulations generated by TreeCorr itself); pulls `atol 0.3-0.7*tol_factor`, shot-vs-patch `rtol 1e-2*tol_factor` (3e-2 for xim).
* `test_kmeans.py` (`test_dessv, test_radec, test_3d, test_2d, test_init_random, test_init_kmpp, test_zero_weight, test_catalog_sphere, test_catalog_3d`): statistics only: total inertia `< 200`, `std(inertia)/mean < 0.2` (standard) and `< 0.07-0.10` (alt), centres equal normalised weighted patch means (`atol 1e-3..3e-3`), all labels present including `w=0` objects with `keep_zero_weight`. **No test pins exact labels.**
* `test_gg.py:test_mapsq` (703): analytic `<Map^2> = 6 pi gamma0^2 r0^8 R^4 / (L^2 (r0^2+R^2)^5)`, `<Mx^2> = 0`; `rtol 0.1, atol 1e-9` (first 16 R skipped), `atol 3e-8` for Mx; reads `tests/data/gg_map.out` (a stored old-format TreeCorr GG output, 100 bins). A usable regression oracle for `calculateMapSq/GamSq`. `test_ng.py:test_nmap` (750) analogous for `<N Map>`.
* `test_gg.py:test_spherical`, `test_ng.py:test_spherical`, `test_nv/nt/nq.py:test_spherical`, `test_vv/tt/qq.py:test_spherical`, `*:test_pieces`, `test_haloellip`: analytic signals / processing in pieces vs whole; rtol 1e-3..0.1.

### 10.3 Comparisons against *external* codes or data (not TreeCorr itself)
| Reference | Where | What |
|---|---|---|
| `tests/data/Aardvark.direct` (Eric Suchyta's brute-force GG on the Aardvark catalogue; columns `R_left R_nom R_right xip xim`, arcmin) | `test_gg.py:test_aardvark` (1060) | `max|xip-direct| < 2e-7`, `max|xim-direct| < 1e-7`, `max|xip_im| < 3e-7`, `max|xim_im| < 1e-7` (default `bin_slop`). The test comment states his spherical trigonometry for the shear rotation was wrong, so this is a loose, historical oracle. |
| `Aardvark.fit` (**not in the repo**; downloaded from the TreeCorr wiki) | `test_gg.py:test_aardvark`, `test_catalog.py` (`_test_aardvark` for FITS/HDF5/Parquet), `test_patch.py:test_config`, `mpi_test.py` | these tests need network access. |
| `des_sv.fits` (wiki download) | `test_kmeans.py:test_dessv` | k-means statistics. |
| `halotools.mock_observables.npairs_3d` | `test_periodic.py:test_halotools` (404) | Periodic-metric NN counts (cumulative) compared with halotools (rtol 1e-3); skipped if halotools/astropy missing. |
| `scipy.spatial.distance.pdist/squareform` | `test_twod.py`, `test_zz/vv/tt/qq.py:test_twod` | only to generate correlated Gaussian input fields; not an estimator oracle. |
| `coord` (GalSim `CelestialCoord`) | all `*_spherical` tests | `angleBetween(.., north_pole)` and `xyz_to_radec` define the sphere projection and unit conversions. |

TreeCorr-against-TreeCorr (regression, not independent): `tests/data/Aardvark.bs0` (an earlier TreeCorr run with `bin_slop=0`; columns `R_nom <R> xi+ xi- xi+_im xi-_im sig_xi weight npairs`; checks in `test_aardvark`: `|xip-bs0| < 1e-7`, `|xim-bs0| < 5e-8`, with `bin_slop=0.2` `2e-8`/`3e-8`, command-line run only),
`tests/data/oldrperptest.dat` plus hard-coded arrays in `test_rperp.py:test_ng_rperp` (784, from a v4.0.2 bug report; `rtol 1e-3`, `atol 1e-4`), `tests/data/test_*.npz`, `gg_map.out`, `mpi_patches.fits`.
3-pt data (`ggg_map.out`, `ggg_map_logsas.fits`, `test_ggg*/kkk*/...npz`) belong to the other chapter.

### 10.4 Config examples
`tests/configs/*.yaml` (146 files): each `*_direct*.yaml` is a `corr2` run reproducing a test's brute-force numbers; `nn_list*.{yaml,json,params,config}` exercise `file_list`, list-valued parameters and every config syntax; `nn_3d`, `nn_periodic`, `nn_rperp`, `nn_linear` cover metrics/bin types.
`tests/Aardvark.yaml` is the documented `gg` + `m2` example (`nbins=100, min_sep=1, max_sep=400, sep_units=arcmin`, default `bin_slop`).

---------------------------------------------------------------------------------------------------

## 11. Open questions / ambiguities

1. **Pair-visit order in auto-correlations** (which member is "first") only affects the sign of `xip_im/xim_im` for the spin-s auto estimators; it cannot be derived from the Python layer. The core chapter should specify it.
2. **K-means exact reproducibility**: seeding uses libc `srand(unsigned)` and `rand()/RAND_MAX` (glibc generator); `Catalog(npatch=N)` forwards no `rng`, so it is nondeterministic by design. Bitwise-identical patches would require glibc's `rand` TYPE_3 generator, the exact order of `urand()` calls in `InitializeCentersTree` (including the always-consumed per-node coin flip) and the same top-level cell list (which depends on `n_cpu` through `min_top` for `npatch>8`).
   I read the `kmeans++` branch but did not run it; I did not check whether the `0.6` coefficient (written `C == ThreeD ? 0.6 : 0.5`) is hit for Sphere (by the template integer it is not).
3. **numpy dependence**: bootstrap indices equal `Generator.integers` for numpy 1.26.4; the bounded-integer algorithm is an implementation detail I did not document.
4. **`patch_method='local'` double counting for auto-correlations** (2.5) looks like a latent bug or undocumented normalisation (K/G `xi` unaffected; `weight, npairs, tot` doubled). No test covers local-auto totals.
5. **3d catalogs and patch centres**: `QuickAssign/SelectPatch` use un-normalised `x,y,z` (including `r`) against centres k-means made on the unit sphere (2.1); the behaviour for `(ra,dec,r)` catalogs given `patch_centers` is untested.
6. **ASCII/FITS/HDF/Parquet reader details** (pandas vs `genfromtxt` NaN and whitespace handling, FITS column-name case via `fitsio`) are not pinned down. The Fortran rebuild must decide which formats to support natively.
7. **`finalize()` on non-zero MPI ranks** runs on partial data (harmless; those objects are meaningless).
8. **Sample covariance for auto-correlations** uses only keys `(i,j)`, `i<=j`, so patch `idx`'s row contains pairs with patches `j >= idx` only under `simple`; whether `mean` is intended to cure this is not tested numerically.
9. **`corr2` with `nn_file_name` but no randoms** writes only DD/npairs (warning); covered only indirectly by `test_nn.py:test_list`.
10. The `x_units` + `sep_units` combination for flat coordinates is purely multiplicative; mixed unit cases were not read in detail. Per-test tolerance exceptions (e.g. `rtol=0.8` in `test_tt.py`) are not individually catalogued.
