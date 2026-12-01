# Chapter 3 - Three-point correlations (TreeCorr 5.1.4)

Scope: everything in TreeCorr 5.1.4 that is specific to 3-point statistics: `Corr3` (Python,
`treecorr/corr3base.py`), the nine class families (NNN KKK GGG NNK NKK NNG NGG KKG KGG, each with the
permutations of the vertex types), and the C++ core in `src/Corr3.cpp`, `include/Corr3.h`,
`include/MultipoleScratch.h`, and the 3-pt parts of `include/BinType.h` and `include/ProjectHelper.h`.
2-point machinery (tree build, 2-pt metrics, `BinTypeHelper<Log>` as a binning type, catalogue/field
classes, I/O writers) is only cited where 3-pt depends on it.

Authority: the code. Where the code disagrees with the papers (or with its own comments) this chapter
documents the code and flags the disagreement ("QUIRK").  Paths are relative to
`/home/anut/F-CUDA_corr/reference/TreeCorr-5.1.4`.  Line citations are `file:line` (5.1.4).

Papers cited by the code/docs: Jarvis, Bernstein & Jain 2004 (MNRAS 352, 338; "JBJ": triangle algorithm,
T_i functions, Map^3); Schneider & Lombardi 2003 (A&A 397, 809; natural components Gamma_0..3);
Schneider, Kilbinger & Lombardi 2005 (A&A 431, 9; "SKL": Map^3 with R1!=R2!=R3); Chen & Szapudi 2005,
Slepian & Eisenstein 2015, Philcox et al 2022 (multipole idea); Porth, Heydenreich, Burger, Linke &
Schneider 2024 (A&A 689, A227, "road map III: efficient estimation of third-order shear correlation
functions", "Porth et al"): the multipole algorithm for GGG, which TreeCorr implements (docs/binning3pt.rst:
"Three-point Algorithm"; Corr3.cpp:1971-1972, 2699-2709 cite its eqs 21, 23-27).  `include/Process3.h` is
dead code from the pre-5.0 algorithm: nothing includes it.

---------------------------------------------------------------------------------------------------

## 0. Pipeline map (what runs when)

Python `X.process(cat1[,cat2[,cat3]], ordered=, algo=, ...)` (corr3base.py:2090-2310):

1. `algo` default: `multipole` unless `bin_type=='LogRUV'` (only `triangle` allowed there) (2183-2189).
2. If `multipole` and `bin_type != 'LogMultipole'` (i.e. the default `LogSAS`): build a *temporary*
   object of the same class with `bin_type='LogMultipole'`, `max_n = 2*pi/phi_bin_size` (Python float!,
   see section 4.9), run `process` on it, then `toSAS(target=self)` (2190-2208).
   => **The default LogSAS result is an approximation derived from LogMultipole, not a triangle count.**
   `algo='triangle'` gives the direct tree result (tests use it as the "exact" reference).
3. `patch_method` default: `'local'` iff `bin_type=='LogMultipole'`, else `'global'` (2211-2217).
4. Dispatch on number of catalogues to `_process_all_auto / _cross12 / _cross21 / _cross`, which for
   unpatched input call `process_auto / process_cross12 / process_cross21 / process_cross`
   (1870-2088), which build Fields (`cat.getNField/getKField/getGField`, with
   `min_size,max_size = _get_minmax_size()`) and call the C++ entry points `processAuto`,
   `processCross12`, `processCross21`, `processCross` (Corr3.cpp:4228-4231).
5. C++ picks template instantiation on (bin type B, metric M, rpar-flag P, coord C) and runs either the
   triangle recursion (section 3) or the multipole recursion (section 4), with `quick = corr_only`.
6. `finalize(var1,var2,var3)` -> `_finalize()` (2312-2396): normalises, applies units, sets nominal
   values for empty bins.

C++ type switch: `ProcessAuto` (3740-3758), `ProcessCross12` (3840-3858), `ProcessCross21` (3947-3965),
`ProcessCross` (4077-4096).  `B==LogMultipole` is routed to `multipole<_B=Log,...>` unless the macro
`DIRECT_MULTIPOLE` is defined (3689-3698, 3767-3782...). **`DIRECT_MULTIPOLE` is commented out
(Corr3.cpp:21): in a stock build `finishProcessMP` / `BinTypeHelper<LogMultipole>::isTriangleInRange` /
`DirectHelper::ProcessMultipole` are never executed.** They document the brute-force definition of the
multipole quantities and the Python tests reproduce them (section 9).

---------------------------------------------------------------------------------------------------

## 1. Triangle conventions

### 1.1 Vertices and sides

Vertex i is opposite side d_i.  With positions p1,p2,p3:
    d1 = |p2 - p3|,  d2 = |p1 - p3|,  d3 = |p1 - p2|
(`MetricHelper::TripleDistSq`, Metric.h:247-257 and analogues: `d1sq=DistSq(p2,p3)`, `d2sq=DistSq(p1,p3)`,
`d3sq=DistSq(p1,p2)`; it only computes a distance whose input value is exactly 0, so callers pass
already-known values.)  Consequences: in SAS/multipole, **vertex 1 is the apex; point 3 sits at the far
end of side d2; point 2 sits at the far end of side d3** (docs/binning3pt.rst; corr3base.py:49-60).
Which catalogue supplies which vertex: cat1 -> vertex 1, cat2 -> vertex 2, cat3 -> vertex 3.  With 2
catalogues (`process(cat1,cat2)`): letters (2,3) equal -> vertex 1 = cat1, vertices 2,3 = cat2
("cross12"); letters (1,2) equal and 3 different -> vertices 1,2 = cat1, vertex 3 = cat2 ("cross21").
Mixed-type classes only keep triangles whose vertices carry the class' field types
(`validCellTypes`, Corr3.h:53-56, checked at Corr3.cpp:995-998; triangle algorithm only).

### 1.2 Orientation (CCW) tests

`MetricHelper::CCW(p1,p2,p3)`:
* Flat (Euclidean/Periodic): `cross2d(p2-p1, p3-p1) > 0` (Metric.h:162-168, 897ff).
* Sphere / ThreeD (all metrics): `dot( cross(p2-p1, p3-p1), p1 ) < 0` (Metric.h:218-228, 713-722...).
  (The sign flip is because the frame used on the sphere is (x=east, y=south): `ExpIPhi` of a point
  displaced due north from p1 is -i, due east +1 - derived by hand from
  `calculate_direction`, ProjectHelper.h:270-345.  CCW is measured in that frame.)
Degenerate (collinear) triangles give `false` (strict inequality).

### 1.3 phi (SAS and multipole) and v (RUV)

* SAS/multipole: phi at vertex 1 is the angle **from the d2 direction (towards p3) to the d3 direction
  (towards p2), counter-clockwise**, 0 <= phi <= pi in SAS.  Equivalent: CCW(p1,p3,p2) is true.
  cos(phi) = (d2^2 + d3^2 - d1^2)/(2 d2 d3) (Metric.h:261-266; Arc metric uses the spherical law of
  cosines in chord form, Metric.h:802-831; all other metrics the plain formula).
  Verified numerically: A=(0,0),B=(3,0),C=(0,4) with cat1=A,cat2=C,cat3=B gives d2=3,d3=4,
  phi=pi/2, `ordered=True` (algo='triangle').
* Multipole: phi is signed, in (-pi,pi]: phi = +acos(cosphi) if CCW(p1,p3,p2) else -acos(cosphi)
  (brute-force definition in tests/test_ggg.py:4472-4506, and in C++ `finishProcessMP`:
  `expiphi = ExpIPhi(p1,p2) * conj(ExpIPhi(p1,p3))`, BinType.h:1618-1624; z = exp(-i n phi),
  Corr3.cpp:3177).
* RUV: sort the three sides d1>=d2>=d3; r=d2, u=d3/d2, v=(d1-d2)/d3 (in [0,1]); sign of v = +
  if CCW(p1,p2,p3) (vertices in the sorted/assigned order) else - (BinType.h:811-817).

### 1.4 The `ordered` argument

Python -> C++ code `O` (corr3base.py:1968, 2027, 2086):

| call                         | O                                                                                   |
|------------------------------|-------------------------------------------------------------------------------------|
| `process(cat)` (auto)        | 0 at every level (C++ `process3`), no argument                                      |
| `process(c1,c2)` cross12     | `1 if (ordered or letter1!=letter2) else 0`                                         |
| `process(c1,c2)` cross21     | `3 if (ordered or letter2!=letter3) else 0`                                         |
| `process(c1,c2,c3)`          | `4` if `ordered is True`; `0` if `False`; else the integer `ordered` (1,2,3)        |

Integer `ordered` only allowed with 3 catalogues (2209-2229).  Meaning of O in `process111`
(Corr3.cpp:786-940), where c1,c2,c3 are the three cells in slot order:
* O=0: all 6 assignments of cells to vertices are allowed.
* O=1: slot 1 fixed, slots 2<->3 interchangeable.  O=2: slot 2 fixed, 1<->3 interchangeable.
  O=3: slot 3 fixed, 1<->2 interchangeable.  O=4: nothing interchangeable.
  (The comment block at 786-789 describing 3 as "all fixed" is wrong; code is as stated.)
Realisation per bin type (`process111`, 810-940):
* **LogRUV** (`sort_d123=true`): O=0: sort so d1>=d2>=d3, permuting cells (each triangle lands once per
  visit).  O=1: only sort c2,c3 on d2sq>d3sq; O=2: only 1/3 on d1sq>d3sq; O=3: only 1/2 on d1sq>d2sq; then
  `isTriangleInRange` (BinType.h:756) rejects the triangle unless the *full* ordering d1>=d2>=d3 holds,
  i.e. the fixed slot really sits opposite the right side.  O=4: no sorting, same rejection.
* **LogSAS** (`sort_d123=false, swap_23=true`): O=0: if `!CCW(c1,c3,c2)` process (c1,c3,c2),(c2,c1,c3),
  (c3,c2,c1) else (c1,c2,c3),(c3,c1,c2),(c2,c3,c1) - all with O=1, i.e. the three cyclic rotations, with
  the 2/3 swap chosen to make CCW(p1,p3,p2) true (849-863); O=1: swap 2,3 if needed (889-896);
  O=2,3,4: SAS cannot swap 2<->3, so it processes the needed fixed permutations with O=4 and
  `isTriangleInRange<4>` rejects triangles with `!CCW(p1,p3,p2)` (BinType.h:1307-1311).
* **LogMultipole**: never goes through `process111` in a stock build (see section 4).

Multiplicities (verified by tests/test_ggg.py:2638-2663, test_nnn.py:3303-3320 and my runs):
per unordered point-triple of one catalogue, for SAS algo='triangle':
auto: 3 entries (one per apex); `(cat,cat)` ordered=True: 3; `(cat,cat,cat)` ordered=True: 3;
`(cat,cat)` ordered=False: 9; `(cat,cat,cat)` ordered=False: 18.  For RUV: auto 1; `(cat,cat,cat)`
ordered=False: 6 (each cell triple visited 6 times, each lands in exactly one bin).
Multipole (auto): the weight/zeta arrays sum over all 6 ordered (apex, p2, p3) assignments with signed
phi (both orientations), i.e. 3 apexes x 2 orientations.  `ntri` likewise.
`DRR`/`RDD` for `NNNCorrelation.calculateZeta` must be run with `ordered=False` (tests/test_nnn.py:1245).
With O>0 C++ never double counts; with mixed field types the swap options are meaningless (the C++
multipole path does not validate; the triangle path silently drops permutations that fail
`validCellTypes`).

---------------------------------------------------------------------------------------------------

## 2. Bin types

C++ enum `BinType {Log, Linear, TwoD, LogRUV, LogSAS, LogMultipole}` (BinType.h:35).  Constructor
arguments passed by `Corr3.corr` (corr3base.py:1116-1132): `(bintype, min_sep, max_sep, nbins, bin_size,
b, angle_slop, min_u,max_u,nubins,ubin_size,bu, min_v,max_v,nvbins,vbin_size,bv, min_rpar,max_rpar,
xperiod,yperiod,zperiod, zeta arrays x8, meand1,meanlogd1,meand2,meanlogd2,meand3,meanlogd3,meanu,
meanv, weightr, weighti, ntri)`.  `min_sep/max_sep/bin_size` are in natural units (`sep_units` applied,
radians for angles).  For Sphere+Euclidean metric the edges are **chord** lengths (only the *output
means* are converted to arc afterwards, corr3base.py:2896-2932).

Radial bins (all three types): `logr = ln d`; `k = floor((ln d - ln min_sep)/bin_size)`; a distance is in
range iff `min_sep <= d < max_sep` (strict upper).  If the computed k == nbins ("rare, numerical") it is
decremented (BinType.h:786, 1330, 1336, 1607, 1613); k>nbins would only trip a disabled `Assert`.

### 2.1 Radial parameter algebra (Python, corr3base.py:530-596)
Exactly 3 of {nbins, bin_size, min_sep, max_sep}.  If nbins missing: nbins=ceil(ln(max/min)/bin_size),
then bin_size = ln(max/min)/nbins.  If bin_size missing: bin_size=ln(max/min)/nbins.  If max_sep missing:
max=min*exp(nbins*bin_size).  If min missing: min=max*exp(-nbins*bin_size).  Nominal centres:
`logr1d[i] = ln(min_sep) + (i+0.5)*bin_size` (numpy linspace + offset, 757-760), `rnom1d=exp(logr1d)`.

### 2.2 LogRUV
* Python params `min_u=0, max_u=1, ubin_size=bin_size, nubins` (default `nubins=ceil((max_u-min_u-1e-10)/ubin_size)`),
  same for `v` (`min_v=0,max_v=1`, `nvbins` = number of **positive** v bins).  Allowed ranges
  0<=u<=1, 0<=|v|<=1.  After choosing nubins, `ubin_size=(max_u-min_u)/nubins` (corr3base.py:599-650).
  If `nubins`+`ubin_size` given without min/max, min_u=max(max_u-n*size,0) / max_u=min(min_u+n*size,1);
  same for v.
* Arrays have shape (nbins, nubins, 2*nvbins).  v1d = concat(-v1d[::-1], v1d), `v1d[j]=min_v+(j+0.5)*vbin_size`
  (positive half); u1d[j] = min_u+(j+0.5)*ubin_size.  Flat C index (BinType.h:825):
  `index = (kr*nubins + ku) * (2*nvbins) + kv`, ntot = nbins*nubins*nvbins*2 (BinType.h:386).
* Bin placement (`isTriangleInRange`, BinType.h:738-838), with d1>=d2>=d3, u=d3/d2, v=(d1-d2)/d3>=0:
    reject if d2<min_sep or d2>=max_sep; u<min_u or u>=max_u; v<min_v or v>=max_v;
    kr = floor((ln d2 - ln min_sep)/bin_size) (kr==nbins -> nbins-1);
    ku = floor((u-min_u)/ubin_size) (ku==nubins -> nubins-1);
    kv = floor((v-min_v)/vbin_size) (kv==nvbins -> nvbins-1);
    if !CCW(p1,p2,p3): v=-v, kv = nvbins-kv-1  else kv += nvbins.
  (So negative-v bins are mirrored: |v| increases towards the centre kv=nvbins-1... i.e. index nvbins-1 is
  the smallest |v| negative bin.)  Also in this function `logd1=ln d1, logd3=ln d3` are filled; `logd2` before.
* Accumulators (`finishProcess`, Corr3.cpp:3112-3145): per triangle (cell triple) with www=w1 w2 w3:
  `weight[i]+=www; ntri[i]+=N1*N2*N3 (as double); meand1[i]+=www*d1; meanlogd1+=www*ln d1; meand2, meanlogd2,
  meand3, meanlogd3 likewise; meanu+=www*u; meanv+=www*v` (v **signed** after the CCW flip, because
  `isTriangleInRange` takes `double& v` and negates it) and zeta arrays += product (section 5).  With `quick`
  (corr_only) everything except weight and zeta is skipped.
* Finalize (`_finalize`, corr3base.py:2312-2396): `zeta_i /= weight` where weight!=0 (all non-multipole
  types); `meand1/logd1/d2/logd2/d3/logd3/meanu/meanv /= weight`; units applied (`_apply_units`); bins with
  weight==0 get nominal values: `meand2=rnom, meanlogd2=logr, meanu=u, meanv=v, meand3=u*meand2,
  meanlogd3=ln(meand3), meand1=|v|*meand3+meand2, meanlogd1=ln meand1`.  `corr_only=True`: all means are the
  nominal values, `ntri = weight/(w1mean*w2mean*w3mean)` (2336-2364, `_meanwww` 2294-2308; for the multipole->SAS route ntri = |weight|/_meanwww at 2207).

### 2.3 LogSAS
* Python params `min_phi=0, max_phi=pi, phi_bin_size=bin_size, nphi_bins` (default
  `ceil((max_phi-min_phi-1e-10)/phi_bin_size)`), `phi_units` (default radians; converts only the *config
  values* min_phi/max_phi and the *output* meanphi; attributes `min_phi,max_phi,phi_bin_size,phi1d,phi` are
  radians).  `phi_bin_size = (max_phi-min_phi)/nphi_bins`; allowed 0<=phi<=pi (corr3base.py:645-693).
  Stored in the C++ "u" slots (`_minu,_maxu,_ubinsize,_nubins`); `nvbins=0`.
* Arrays (nbins, nbins, nphi_bins), axis0 = d2 bin, axis1 = d3 bin, axis2 = phi bin;
  `index = (kr2*nbins + kr3)*nphibins + kphi`, ntot = nbins^2*nphibins (BinType.h:849, 1350).
  Nominal: logd2[i,:,:]=logr1d[i], logd3[:,j,:]=logr1d[j], phi1d[k]=min_phi+(k+0.5)*phi_bin_size.
* Placement (`isTriangleInRange`, 1270-1363): `phi = acos(cosphi)` clamped (cosphi<=-1 -> pi, >=1 -> 0);
  reject d2 or d3 outside [min_sep,max_sep); reject if O>1 and !CCW(p1,p3,p2); reject phi<min_phi or
  phi>=max_phi; `kr2,kr3` as above; `kphi=floor((phi-min_phi)/phi_bin_size)` (==nphi_bins -> -1).
* C++ ctor precomputes `_minv=min cosphi, _maxv=max cosphi` from [min_phi,max_phi]
  (`_maxv=1` if min_phi<0<max_phi (never), else max(cos min_phi, cos max_phi); `_minv=-1` if min_phi<pi<max_phi
  else min(cos..)), and `_minvsq,_maxvsq` signed squares (Corr3.cpp:93-125) used by the stop tests.
* Accumulators: same as RUV but `u` slot holds phi and `v` slot holds **cos(phi)**:
  `meanu += www*phi` (this is `meanphi`), `meanv += www*cosphi` (array exists, is not normalised for SAS,
  not output; Python keeps it as junk).  Finalize divides meand1..3,meanlogd1..3,meanu(=meanphi) by weight,
  then `_apply_units`: for Sphere+Euclidean, SAS fixes phi by
  `cos(phi') = (cos phi - d2 d3/4)/sqrt((1-d2^2/4)(1-d3^2/4))` (clamped) using the mean chord d2,d3, converts all
  chord means to arcs via `2 asin(x/2)` (meanlogd via ln of that), then `meanphi /= phi_units`, distances
  `/= sep_units`, `meanlogd -= ln(sep_units)` (2896-2932).  Empty bins: `meanu=phi (nominal, radians)`,
  `meand1 = sqrt(d2nom^2+d3nom^2-2 d2nom d3nom cos phi)`.
  QUIRK: `corr_only` path sets `meanphi[:]=phi` (radians) without dividing by `phi_units` (2350).

### 2.4 LogMultipole
* Python: required `max_n` >= 0 (stored in the C++ `nubins` slot); no u/v/phi parameters allowed.
  Arrays (nbins, nbins, 2*max_n+1), third axis n = -max_n..max_n (`n1d`).
  `index = (kr2*nbins+kr3)*(2*max_n+1) + max_n + n`, ntot = nbins^2*(2 max_n+1) (BinType.h:1377, 1628).
* Accumulated per bin: complex `weight[k2,k3,n]` (`weightr`,`weighti` arrays; `weighti` exists only here),
  the zeta components as **complex** arrays (real/imag split: `_z[0],_z[1]`, ...) *un-normalised*, and for
  `ntri, meand2, meanlogd2, meand3, meanlogd3` only the n=0 slot (index `...+max_n`) is written by C++;
  `meand1, meanlogd1, meanu, meanv` are never written (stay 0).  Finalize divides the n=0 slot by
  `weightr` (which at n=0 equals the total real weight sum_www), applies units, and **broadcasts** the n=0
  value of ntri, meand2, meanlogd2, meand3, meanlogd3 along n (corr3base.py:2365-2396).  No zeta
  normalisation for LogMultipole.
* Meaning (brute-force definition, tests/test_ggg.py:4472-4510, verified by me to 3e-14 for NNN weight,
  exact for ntri):
      weight[k2,k3,n] = sum_{ordered triples (i,j,l), all distinct, d2,d3 in the (k2,k3) bins}
                        w_i w_j w_l exp(-i n phi_ijl)
      ntri[k2,k3,*]   = number of such ordered triples (6 per point triple when auto)
      zeta/gam_mu[k2,k3,n] = same sum with the product of values (K: k_i k_j k_l; G: projected shears with the
                        **x projection**, section 5.3), times exp(-i n phi).
  i = apex (vertex 1), l at distance d2, j at distance d3 (phi as in 1.3, signed).

### 2.5 Slop parameters (corr3base.py:713-748)
* `bin_slop` default <0: if bin_size <= 0.1: bin_slop=1, `b=bin_size`; else bin_slop=0.1/bin_size, `b=0.1`.
  If given: `b = bin_size*bin_slop`.
* RUV: default `bu=min(ubin_size,0.1)`, `bv=min(vbin_size,0.1)`; given: `bu=ubin_size*bin_slop` etc.
  SAS: `bu = min(phi_bin_size,0.1)` (or `phi_bin_size*bin_slop`), `bv=0`.  Multipole: `bu=bv=0`.
* `angle_slop` (C++ `a`): default = class attribute `_default_angle_slop`: **1.0** for NNN, KKK, NNK(NKN,KNN),
  NKK(KNK,KKN); **0.1** for GGG, NNG family, NGG family, KKG family, KGG family (Corr3._default_angle_slop=0.1,
  corr3base.py:413).  For `bin_type=='LogMultipole'` the default is **pi/(2*max_n+1)** for every class
  (716), also for the temp object created by the SAS wrapper.
* `_get_minmax_size` (corr3base.py:2934-2964), Euclidean metric only (other metrics: 0,0):
  RUV: `b1=min(a,b,bu,bv)`, `min_size=min_sep*min_u*b1/(2+3 b1)`, `b2=min(a,b)`, `max_size=2*max_sep*b2`;
  SAS: `b1=min(a,b)`, `min_size1=min_sep*b1/(2+3b1)`, `b2=min(a,bu)`,
  `min_size2=2 min_sep tan(min_phi/2) b2/(2+3b2)`, `min_size=min(..)`, `max_size=max_sep*b1`;
  Multipole: `b1=min(a,b)`, `min_size=2 min_sep b1/(2+3b1)`, `max_size=max_sep*b1`.
  (Field uses them: cells with size^2<=min_size^2 stop splitting; top-level cells larger than max_size are
  split; Field.cpp:228-268.)

---------------------------------------------------------------------------------------------------

## 3. Triangle algorithm (algo='triangle', all bin types; the only algorithm for LogRUV)

### 3.1 Cells seen by the recursion (cite 2-pt chapter for construction)
Binary tree, each `BaseCell` has `getPos()` (double 3-vector or 2-vector), `getW()` (sum of weights),
`getN()` (long count), `getSize()` (**float**: max distance of any member from the cell centre),
`getLeft()/getRight()`.  Special sizes (Cell.cpp:556-610, Cell.h:297-306):
* leaf with N==1: size 0.
* **cell that stopped splitting because size^2 <= min_size^2 but has N>1: constructed with `_size(0.)`**
  (it is a list leaf) -> treated as a *point mass at its centroid with N>1* (weights/ntri use N, W).
* `brute=True`: every non-leaf cell has `size = (float)numeric_limits<double>::max() = +inf` so the recursion
  always splits to single points (leaves).  `brute=1/2/3` applies this to the field of catalogue 1/2/3 only
  (corr3base.py:1913-2088).
* `getW()==0` cells are skipped everywhere in the triangle recursion (Corr3.cpp:585, 620-627, 706-713, 793-804).

### 3.2 Top level (Corr3.cpp:300-576)
* auto (`process3` field version): over top-level cells i (omp dynamic): `process3(c_i)`; for j>i:
  `process12<B,0>(c_i,c_j)` and `process12<B,0>(c_j,c_i)`; for k>j `process111<B,0,quick>(c_i,c_j,c_k)`.
* cross12: for i in cat1, j in cat2: `process12<B,O>(c1_i, c2_j)`; for k>j: `process111<B,O>(c1_i,c2_j,c2_k)`.
* cross21: for k in cat2 (omp loop), i in cat1: `process21<B,O>(c1_i, c2_k)`; j>i: `process111<B,O>(c1_i, c1_j, c2_k)`.
* cross: triple loop `process111<B,O>(c1_i, c2_j, c3_k)`.
Each omp thread owns a private `Corr3` copy (`duplicate()`), summed into `this` in a critical section.

### 3.3 `process3(c1)` (all 3 points inside c1), 578-602
`if W==0 or size < halfminsep (=min_sep/2): return`; recurse `process3(left)`, `process3(right)`,
`process12<B,0>(left,right)`, `process12<B,0>(right,left)`.

### 3.4 `process12(c1,c2)` (1 point in c1, 2 in c2), 604-688; `process21` mirrored (690-774)
```
if W1==0 or W2==0: return
s2 = size(c2);  if tooSmallS2(s2, halfminsep, minu|minphi, ..) return       [RUV: s2==0 || s2 < halfminsep*min_u;
                                                                              SAS: s2==0 || s2 < halfminsep*min_phi;
                                                                              Multipole: s2==0]
rsq = metric.DistSq(pos1,pos2, s1, s2)          # may rescale s1,s2 (Rperp, Rlens, Arc-3D); s1ps2 = s1+s2
if tooSmallDist(rsq, s1ps2, minsep, minsepsq): return   # rsq<minsepsq && s1ps2<minsep && rsq<(minsep-s1ps2)^2
if tooLargeDist(rsq, s1ps2, maxsep, maxsepsq): return   # rsq>=maxsepsq && rsq>=(maxsep+s1ps2)^2
if noAllowedAngles<O>(rsq, s1ps2, s1, s2, ...): return
if s1 > s2:  four process12(child1 x child2) + process111(c1.left,c2.left,c2.right), process111(c1.right,c2.left,c2.right)
else:        process12(c1,c2.left), process12(c1,c2.right), process111(c1,c2.left,c2.right)
```
(`process21`: c1 holds two points and is *always* split; c2 is additionally split if `s2 > s1`.  `if s2 > s1`:
four `process21(c1.child, c2.child)` + `process111(c1.left,c1.right,c2.left)`, `process111(c1.left,c1.right,c2.right)`;
else `process21(c1.left,c2)`, `process21(c1.right,c2)`, `process111(c1.left,c1.right,c2)` (750-772).
`tooSmallS2` in process21 is applied to s1 (715) and `noAllowedAngles` gets `(rsq,s1ps2,s2,s1,...)` (740).)
`noAllowedAngles`:
* RUV (BinType.h:413-424): `rsq > s1ps2^2 && min_u^2 * rsq > (2 s2 + min_u*s1ps2)^2`   (process12: args (s1ps2,s1,s2);
  process21 passes (s1ps2, s2, s1)).
* SAS (876-905): `if maxcosphi<1 && (O>0 || s2<halfminsep) && s1^2<rsq: h=sqrt(rsq)-s1; cosphi=1-2(s2/h)^2;
  return cosphi > maxcosphi`.  (O here is the process12/21 O, 0 or 1 / 0,3,4.)
* Multipole: always false.

### 3.5 `process111(c1,c2,c3)` (Corr3.cpp:776-942)
Returns if any W==0; `metric.TripleDistSq(pos1,pos2,pos3,d1sq,d2sq,d3sq)` (fills only entries equal to 0);
then the O-dependent re-ordering of section 1.4 (call `process111Sorted<B,O'>` with permuted cells and
permuted squared distances, d's travel with the cells).

### 3.6 `process111Sorted` (944-1114): the decision core
```
(s1,s2,s3)=sizes; (p1,p2,p3)=positions; d1=d2=d3=u=v=-1
if metric.isRParOutsideRange(p1,p2,s1+s2,rpar2) or ...(p1,p3,s1+s3,rpar3): return   # rpar only pairs (1,2),(1,3)
if stop111<O>(...): return                  # "no triangle in range" (sections 3.7/3.8)
if isRParInsideRange(p1,p2,s1+s2,rpar2) && isRParInsideRange(p1,p3,s1+s3,rpar3) && singleBin(...):
    if !validCellTypes: return
    if isTriangleInRange<O>(...):           # fills index, logd1..3; may flip v sign etc.
        directProcess111<B,Q>(c1,c2,c3,d1,d2,d3, r23=Disp(p2,p3), r13=Disp(p1,p3), r12=Disp(p1,p2),
                              u, v, logd1, logd2, logd3, index)        # -> finishProcess (section 2.2)
else:   # split
    if P(rpar active) and none of split1..3: split the largest of {s2,s3,s1} (ties: s2>s3? (s2>s1?2:1):(s3>s1?3:1))
    split-set -> recurse process111<B,O>(...) over the product of children of the split cells, passing
      the unchanged squared distances: split1 only -> d1sq; split2 only -> (0,d2sq); split3 only -> (0,0,d3sq);
      multiple splits -> all distances recomputed (0).
```
Recursion depth <= depth(T1)+depth(T2)+depth(T3) + (process12/3 prefixes); no memoisation; each leaf call is
O(1).  `directProcess111` -> `finishProcess` (non-multipole) as 2.2.

### 3.7 LogRUV stop and single-bin tests (BinType.h:428-736)
`stop111<O>(d1sq,d2sq,d3sq,s1,s2,s3,...)` (returns true = discard); sets d2=sqrt(d2sq) (and d1 when O>0):
1. d2<minsep for sure: `d2sq<minsepsq && s1+s3<minsep && s1+s2<minsep && (s1+s3==0 || d2sq<(minsep-s1-s3)^2) && (s1+s2==0 || d3sq<(minsep-s1-s2)^2)`.
2. d2>=maxsep for sure: `d2sq>=maxsepsq && (s1+s3==0 || d2sq>=(maxsep+s1+s3)^2) && (s2+s3==0 || d1sq>=(maxsep+s2+s3)^2)`.
3. if O>0 (not sorting): `O==4 && d3sq > (d2+2s1+s2+s3)^2` ; `ss=s1+s2+2s3; ss<d2 && d1sq<(d2-ss)^2` ; (d1=sqrt(d1sq)) `d3sq > (d1+s1+2s2+s3)^2`.
4. u too large for min_u / too small for max_u / |v| vs max_v / min_v, each with the geometric bounds listed at
   BinType.h:496-560 (min_u>0 test with extra d1 check; `max_u<1` test; `maxv<1 && d1sq>((1+maxv)d2+sums+maxv(s1+s2))^2`;
   `minv>0 && d3sq>(s1+s2)^2 && minv^2 d3sq > ((d1sq-d2sq)/(2 d2)+sums+minv(s1+s2))^2`, `sums=s1+s2+s3`).
5. degenerate leaves: `s2==0&&s3==0&&d1sq==0`, `s1==0&&s3==0&&d2sq==0`, `s1==0&&s2==0&&d3sq==0` -> true.
`singleBin` (611-736), constant `splitfactor=0.7`; inputs b,a,bu,bv; d2 already set; `d3, d1, u, v` set when the
function returns true.  Pseudocode:
```
split3 = s3>0 && ( s3 > d2*b
            || ((s1ps3=s1+s3)>0 && s1ps3 > d2*b && (d2split=true, s3>=s1))
            || (bu<b && s3^2*d3sq > (bu*d2sq)^2)
            || s3^2 > a^2*d2sq
            || (bv<b && s3 > d2*bv) )
if split3: temp=0.7*s3^2*d3sq; split1 = s1^2*d2sq > temp; split2 = s2^2*d2sq > temp; return false
elif s1>0 or s2>0:
   split1 = s1>0 && (d2split || s1 > b*d2 || s1^2 > a^2*d3sq)
   split2 = s2>0 && (s2^2 > a^2*d3sq || (s2>s3 && d3sq>(d2-s2+s3)^2) || (s2>s1 && d1sq<(d2+s2-s1)^2))
   split  = split1 || split2 ||
            (d3=sqrt(d3sq), u=d3/d2, (s1ps2=s1+s2 ... (s1ps2 + s1ps3*u)^2 > d2sq*bu^2 )   # u slop
            || (d1=sqrt(d1sq), v=(d1-d2)/d3, (s1ps2*(1+v))^2 > d3sq*bv^2)                   # v slop
   if split: split1 |= s1>=s2; split2 |= s2>=s1; return false  else return true
else: d1=sqrt(d1sq); d3=sqrt(d3sq); u=d3/d2; v=(d1-d2)/d3; return true
```
QUIRK: `s1ps3` (initialised 0) is only assigned inside the split3 test; if `s3==0` the `&&` short-circuits and
`s1ps3` stays 0 in the later u-slop term `(s1ps2 + s1ps3*u)^2`.  Copy the evaluation order exactly.

### 3.8 LogSAS stop and single-bin tests (BinType.h:907-1268)
`stop111<O>`: discard if (a) `d2sq<minsepsq && s1+s3<minsep && (s1+s3==0 || d2sq<(minsep-s1-s3)^2)`, (b) same for d3 with s1+s2,
(c),(d) `>= maxsep` analogues, (e) degenerate-leaf tests.  Then `d3=sqrt(d3sq); if s1+s2>=d3 return false`
(**d2, cosphi not yet set**); `d2=sqrt(d2sq); if s1+s3>=d2 return false`; `cosphi=metric.calculateCosPhi(...)`;
if `O>1 && !CCW(p1,p3,p2)`: discard unless the sines of the angular uncertainty
(`sin dphi2=(s1+s2)/d3`, `sin dphi3=(s1+s3)/d2`, combined) could flip the orientation (returns false = keep splitting);
if `min_phi>0 && cosphi>maxcosphi` the "phi cannot be as large as min_phi" test with the
angle-addition formulas (1003-1053); `if (s2+s3)^2 >= d1sq return false`; if `max_phi<pi && cosphi<mincosphi` the
mirror test (1060-1104).  (QUIRK: in the `else if (s1+s3>0)` branch at 1088-1094 the guard compares
`cosdphi3sq < maxcosphisq` rather than `-mincosphisq`.)
`singleBin` (1166-1268), `splitfactor=0.7`, `bphi=min(bu,a)`, inputs d2,d3,cosphi from stop111, defaults -1:
```
split1 = s1>0 && ( s1>d2*b || s1>d3*b || ((s1ps2=s1+s2) > d3*b && (d2split=true, s1>=s2))
                  || ((s1ps3=s1+s3) > d2*b && (d3split=true, s1>=s3))
                  || (1+cosphi)*(d2+d3)/(sqrt(1-cosphi^2)*d2*d3)*s1 > bphi )
if split1: split2 = s2 > 0.7*s1; split3 = s3 > 0.7*s1; return false
elif s2>0 or s3>0:
   d1=sqrt(d1sq); ad1=a*d1
   split2 = s2>0 && (d2split || (s1==0 && s2>d3*b) || s2>ad1 || (s2+s3>ad1 && s2>=s3) || s1ps2 > bphi*d3)
   split3 = s3>0 && (d3split || (s1==0 && s3>d2*b) || s3>ad1 || (s2+s3>ad1 && s3>=s2) || s1ps3 > bphi*d2)
   if split2||split3: split2 |= s2>=s3; split3 |= s3>=s2; return false  else return true
else: d1=sqrt(d1sq); return true
```
NaN note: when stop111 returned early, `cosphi=-1` (init) makes the phi term `0*inf=NaN`, comparison false;
Fortran must keep IEEE semantics (no trapping, `NaN > x == false`).
`calculateCosPhi` (Metric.h:261, Arc 802): `(d2sq+d3sq-d1sq)/(2 d2 d3)` for all metrics except Arc.

### 3.9 Metric-specific caveats affecting 3-pt (cite 2-pt chapter)
* `DistSq(p1,p2,s1,s2)` may modify s1,s2 in place (Rperp: Metric.h:451-476; Rlens: 601-615 modifies s2; Arc-3D: 730-741
  divides by |p|).  `process12/21` use the modified local copies; `TripleDistSq` uses a throw-away `s`, so
  `process111Sorted` uses raw sizes.
* Rperp `TripleDistSq` recomputes all three with L=(p1+p2+p3)/3 (544-570) ignoring passed values.
* QUIRK (Rlens): `TripleDistSq` ends with `d1sq /= p2.normSq()/p1.normSq()` *unconditionally*, also when d1sq was
  passed in from the parent call -> the factor is applied again with the child's positions (Metric.h:650-666).
* min_rpar/max_rpar (`P=1`, ThreeD only) are tested only for pairs (p1,p2) and (p1,p3) (Corr3.cpp:963-968, 986-987).
* Periodic: `Displacement` wraps (Metric.h:850-860, 906-910).  3-pt ambiguity if max_sep > period/4 (RUV) or /2 (SAS)
  is documented, not enforced (corr3base.py:100-104).
* Sphere/ThreeD coordinates are x,y,z; ThreeD projections use `Position<Sphere>(p1 + r12)` (normalised) so periodic
  wrapping goes through `r12` (ProjectHelper.h:511-515).

### 3.10 `trivially_zero` (patch pre-filter) (Corr3.cpp:275-298, corr3base.py:1277-1285)
Called per patch triple with patch centre/size: `p13 = (c2 is c3 or c1 is c2)`; if p13: only
`tooLargeDist(DistSq(p1,p3,s1,s3), s1+s3, maxsep)`; else `trivial_stop(d1sq,d2sq,d3sq,s1,s2,s3, ordered)` of the bin
type (RUV 571-609 sorts if `!ordered`; SAS/Multipole 1109-1160: counts how many sides are certainly <min_sep or
>=max_sep: `ordered` -> any one of d2,d3; unordered -> at least two of d1,d2,d3).  rpar ignored.

---------------------------------------------------------------------------------------------------

## 4. Multipole algorithm (bin_type='LogMultipole'; also the default engine for LogSAS)

Idea (Porth et al): for each apex cell c1, accumulate for every radial bin k the "multipole" sums over
points j at distance r_j in bin k from the apex:
    W_n(k) = sum_j w_j z_j^n,   G_n(k) = sum_j (w g)_j z_j^n   (or w k, or projected shear),
    z_j = exp(i theta_j) = unit direction c1 -> j (`ExpIPhi`).
Then the triangle sums over (j in bin k2 at vertex 3, l in bin k3 at vertex 2) factorise,
because exp(-i n phi) = z_3^n conj(z_2^n) (phi = theta_2 - theta_3):
    weight_n(k2,k3) = w1 W_n(k2) conj(W_n(k3))   [auto: minus the j=l diagonal]
Cost per apex is O(N_neighbour*max_n + nbins^2*max_n) instead of O(N_nb^2).

All work uses the **2-pt `Log` bin type** (`ValidMPB<B>::_B = Log`, Corr3.cpp:3677-3682) for the pair tests: the
functions `BinTypeHelper<Log>::tooSmallDist/tooLargeDist/singleBin/isRSqInRange/calculateBinK/getEffectiveBSq/
oneBinLessThan` (BinType.h:40-156).  Their definitions:
* `tooSmallDist(rsq,s,minsep,minsepsq) = rsq<minsepsq && s<minsep && rsq<(minsep-s)^2`;
  `tooLargeDist(rsq,s,maxsep,maxsepsq) = rsq>=maxsepsq && rsq>=(maxsep+s)^2`.
* `isRSqInRange = rsq>=minsepsq && rsq<maxsepsq`; `calculateBinK = int((logr-logminsep)/binsize)` (C `int()`
  truncation toward 0, no clamp, no `k==nbins` guard: an unguarded out-of-range hazard when
  `log(sqrt(rsq))` rounds across the edge; the arrays are indexed directly).
* `getEffectiveBSq(rsq,bsq,asq) = rsq*min(bsq,asq)`;  `oneBinLessThan(r,binsize)=(1-binsize)*r`.
* `singleBin(rsq,s1ps2,p1,p2,binsize,b,bsq,a,asq,minsep,maxsep,logminsep, &k,&r,&logr)` (93-151):
  1. `s1ps2==0` -> true.  2. `s^2 > a^2 rsq` -> false.  3. `s^2 <= b^2 rsq` -> true.
  4. `s^2 > 0.25 (binsize+b)^2 rsq` -> false.  5. `logr=0.5 ln rsq; kk=(logr-logminsep)/binsize; ik=int(kk);
  frac=kk-ik; f=min(frac,1-frac)`; `s^2 > (f*binsize+b)^2 rsq` -> false;
  `s^2 > (frac*binsize + b - s^2/rsq)^2 rsq` -> false; else `k=ik; r=sqrt(rsq)`, true.
  (k,logr are only set on exit 5; callers recompute `logr=ln r`, `k=calculateBinK` when k<0.)

### 4.1 Driver (Corr3.cpp:1128-1309)
* auto: omp over top-level cells c1: `multipoleSplit1<B>(c1, all_top_cells, metric, quick, mp)` with
  `mp = getMP2(true)` (use_ww=true), one per thread.
* cross12 (`multipole(field1,field2)`): `multipoleSplit1(c1 in field1, cells of field2, mp)`, use_ww=true
  (vertices 2 and 3 both from field2: the j=l diagonal must be removed).
* cross (3 lists): `multipole(field1,field2,field3, ordered)`: `mp2=getMP2(false), mp3=getMP3(false)`;
  `multipoleSplit1(c1, c2list, c3list, ordered, mp2, mp3)`.  use_ww=false (no diagonal terms: j,l from
  different catalogues).  `ordered` in {1,4}: 1 = also add the swapped (2<->3) contribution, 4 = no swap.
* The Python->C++ ordered mapping for multipole (`ProcessCross12c` 3768-3779, `ProcessCross21c` 3868-3884,
  `ProcessCrossc` 3976-4007):
    - cross12, O=1: `multipole(f1,f2)` (single-list). O=0: additionally `multipole(f2,f1,f2,ordered=1)`.
    - cross21, O=3: `multipole(f1,f1,f2,4)`.  O=0: `multipole(f2,f1,f1,1)`, `multipole(f1,f2,f1,1)`, `multipole(f1,f1,f2,1)`.
    - cross: O=1: `multipole(f1,f2,f3,1)`; O=0: that plus `(f2,f1,f3,1)`, `(f3,f1,f2,1)`; O=2: `(f1,f2,f3,4)`+`(f3,f2,f1,4)`;
      O=3: `(f1,f2,f3,4)`+`(f2,f1,f3,4)`; O=4: `(f1,f2,f3,4)`.
  So all multipole cross calls are "apex = first field".
* `getMP2/getMP3` (1311-1325): `MultipoleScratch<D2>(nbins, max_n, use_ww, buffer)` and `<D3>`, with
  `buffer = (D1 <= KData) ? 0 : 1` (the apex-vertex type decides whether n+-1 shifts are needed: G apex -> 1).

### 4.2 `multipoleSplit1` (1378-1454)
```
newc2list = splitC2Cells(c1, c2list)            # (and newc3list)
maxbsq_eff = max_sep^2 * min(b^2, a^2)           # getEffectiveBSq(maxsepsq,bsq,asq)
if size(c1)^2 > maxbsq_eff:  recurse on c1.left and c1.right with newc2list(,newc3list)
else: mp.clear() (and mp3.clear()); multipoleFinish<B,quick>(c1, newc2list(,newc3list), mp, mink_zeta=nbins, maxr=0)
```
`c1` only reaches `multipoleFinish` when it is small enough that at least the largest-separation pairs *could*
be binned with c1 as a whole.  (A leaf has size 0 so always qualifies.)

### 4.3 `splitC2Cells` (1327-1376): prune/split the neighbour list for this c1
for each c2 in list: `rsq=DistSq(p1,p2,s1,s2); s1ps2=s1+s2; rpar-outside -> drop;
tooSmallDist(Log) && metric.tooSmallDist -> drop; tooLargeDist(Log) && metric.tooLargeDist -> drop;
split = !Log::singleBin(...)`; if `split && s2 > s1` push c2's two children, else push c2 itself.
(c1 is never split here.)

### 4.4 `multipoleFinish` (1552-1617 single list; 1619-1683 two lists)
Recursive; state: scratch `mp`, `mink_zeta` (lowest radial bin already converted to zeta; initially nbins),
`maxr` (max possible remaining separation from the parent call; initially 0).
```
anysplit1 = false
(newc2list, maxr) = splitC2CellsOrCalculateGn(c1, c2list, mp, prev_max_remaining_r=maxr, &anysplit1)   # (+ c3 list, maxr=max(maxr2,maxr3))
if newc2list non-empty (or newc3list):
     # (Assert maxr>0)
     if maxr < max_sep:
         k = (maxr < min_sep) ? 0 : calculateBinK(maxr, log(maxr)) + 1
         if k < mink_zeta:  calculateZeta(c1, mp, kstart=k, mink_zeta);  mink_zeta = k
     if anysplit1:  mp_copy = mp.duplicate();  multipoleFinish(c1.left, newlist, mp, mink_zeta, maxr);
                                              multipoleFinish(c1.right, newlist, mp_copy, mink_zeta, maxr)
     else:          multipoleFinish(c1, newlist, mp, mink_zeta, maxr)
else:  calculateZeta(c1, mp, kstart=0, mink_zeta)           # all neighbours consumed
```
IMPORTANT consequences for exact reproduction:
1. Gn/Wn contributions of neighbour cells already consumed are computed with the **position and size of the
   cell c1 at the level where they were consumed** (an ancestor, if c1 is later split); the children then reuse
   (a copy of) the same sums.  Zeta for bins >= k (those complete) is computed once with the ancestor's
   `w1`/`wk1`/`wg1` (`calculateZeta(c1,...)` uses `c1.getW()`, `getWK`, `getWZ` of the current cell), and the
   children only compute bins < `mink_zeta`.
2. `calculateZeta(kstart,mink_zeta)` writes pairs (k2,k3) with both >= kstart and not both >= mink_zeta
   (auto: k2 in [kstart,mink_zeta), k3>=k2; cross: k2 in [kstart,nbins), k3 in [kstart, (k2<mink_zeta? nbins : mink_zeta))).
3. The arrays `mp.*` are filled in place; a copy is made only when c1 will split (memory = one scratch per
   recursion level).

### 4.5 `splitC2CellsOrCalculateGn` (1456-1550)
```
thresh1 = (1 - bin_size) * prev_max_remaining_r        # oneBinLessThan
max_remaining_r = 0
for c2 in list:
   rsq, s1ps2 as before; rpar-outside/tooSmall/tooLarge -> drop (same three tests as splitC2Cells)
   r = sqrt(rsq)
   if isRParInsideRange(...) && Log::singleBin(rsq,s1ps2,p1,p2,...,&k,&r,&logr):
        if isRSqInRange(rsq): { if k<0: logr=ln r; k=calculateBinK(r,logr);  calculateGn(c1,c2,rsq,Disp(p1,p2),r,logr,k,mp) }
        continue                                       # consumed (even if outside [minsep,maxsep): dropped)
   max_remaining_r = max(max_remaining_r, r+s1ps2)
   bsq_eff = rsq*min(b^2,a^2);  CalcSplitSq(split1,split2,s1,s2,s1ps2,bsq_eff)
   if split1 && r+s1ps2 > thresh1: anysplit1 = true
   push (split2 ? {c2.left,c2.right} : {c2})
return max_remaining_r
```
`CalcSplitSq(split1,split2,s1,s2,s1ps2,bsq)` (Split.h:97-114; both flags start false): if `s2>s1` swap roles; else if
`s1 > 2 s2`: `split1=true`; else `split1=true; split2 = s2^2 > 0.3422*bsq`.  (Note: with s1=0 and s2>0 the swap
gives split2=true, split1 stays false.)
Note `logr` from `singleBin` exit 5 is `0.5*ln(rsq)` while the k<0 path uses `ln(sqrt(rsq))`: differ by ~1 ulp.

### 4.6 `calculateGn(c1, c2, rsq, r12, r, logr, k, mp)` (Corr3.cpp:1685-1832)
Common part (1692-1707):
```
mp.npairs[k]  += N(c2)                       mp.sumw[k]  += W(c2)
mp.sumwr[k]   += W*r                         mp.sumwlogr[k] += W*logr
if mp.ww: wsq = c2.calculateSumWSq();  mp.sumww[k] += wsq;  mp.sumwwr[k] += wsq*r;  mp.sumwwlogr[k] += wsq*logr
```
`calculateSumWSq` (Cell.cpp:138-143): `size==0 -> W^2` (a coincident/min-size list leaf is one "point"), `N==1 -> W^2`,
else sum over children (recursion to the leaves!).  Then type-specific:
* z = `ProjectHelper<C>::ExpIPhi(p1,p2,r,r12)`: Flat: `complex(r12)/r` (r12 = p2-p1, wrapped for Periodic);
  Sphere: `calculate_direction(p2,p1)/|.|` ; ThreeD: same with `q1=Pos<Sphere>(p1)`, `q2=Pos<Sphere>(p1+r12)`.
* **NData**: `Wn[k][0] += w; Wn[k][n] += w z^n` for n=1..maxn+wbuffer (iterated multiplication `wz *= z`);
  if `ww && wbuffer`: `sumwwzz[k] += wsq*conj(z*z)`.
* **KData**: `wk=c2.getWK()`.  `Wn[k][0]+=w; Wn[k][n]+=w z^n` (n=1..maxn); `Gn[k][0]+=wk; Gn[k][n]+=wk z^n`
  (n=1..maxn, plus n=maxn+1..maxn+buffer for Gn only).  If `ww`: `wwkk = c2.calculateSumWKSq()` (real, recursion to leaves),
  `if buffer: wwkk *= conj(z*z)`; `sumwwkk[k] += wwkk`.
* **GData**: `wg=c2.getWZ()`; `Project<GData>`: `wg *= conj(r12^2)/|r12|^2` (Flat; Sphere/ThreeD: with
  `calculate_direction(p1,p2)` as "r") i.e. the shear is rotated to the frame of the line apex->c2 (this deviates from
  Porth et al, comment 1779-1782).  If `ww`: `wgsq=c2.calculateSumWZSq()` (complex, recursion to leaves),
  `ProjectWithSq`: same rotation applied as `wgsq *= e^2` where e is the single-shear rotation phase;
  `abswgsq = c2.calculateSumAbsWZSq()` (real); if `buffer`: `zsq=z*z; sumwwgg0[k] += wgsq*conj(zsq);
  sumwwgg1[k] += wgsq*zsq; sumwwgg2[k] += abswgsq*conj(zsq)` else `sumwwgg0[k]+=wgsq; sumwwgg2[k]+=abswgsq`
  (sumwwgg1 not used when buffer==0).  Then `Wn[k][0]+=w; Wn[k][n]+=w z^n (n=1..maxn)`;
  `Gn(k,0)+=wg; Gn(k,+n)+=wg z^n; Gn(k,-n)+=wg conj(z)^n` for n=1..maxn+buffer (iterated products).
  NOTE the projection of the leaf sums: `wgsq` is the sum over **leaf** (w g)^2 **before** projection (raw values) times
  the cell-level phase; this is exact only because all leaves share the c2->c1 phase approximately.
Index maps (MultipoleScratch.h:80-82, 244-245, 334-335): `Windex(k,n)=k*(maxn+1+wbuffer)+n` (stores n>=0 only, W_{-n}=conj(W_n));
KData: `Gindex(k,n)=k*(maxn+1+buffer)+n`, `Gn(idx,n<0)=conj(_Gn[idx-n])`; NData: `Gn` = Wn with the same conj rule;
GData: `Gindex(k,n)=(2k+1)*(maxn+buffer)+k+n` (full range -maxn-buffer..maxn+buffer, size nbins*(2(maxn+buffer)+1)).
Scratch arrays (double / complex<double>): `Wn, npairs, sumw, sumwr, sumwlogr, [sumww, sumwwr, sumwwlogr], _Gn, sumwwkk | sumwwgg0/1/2 | sumwwzz`.

### 4.7 `calculateZeta` (1865-2089)
Let `maxn=nubins`, `w1=c1.getW()`, `n1=c1.getN()`; nnbins=2maxn+1.  Output index `iz(k2,k3,n) = (k2*nbins+k3)*nnbins+maxn+n`.

**(a) single-list (auto and cross12 with identical vertex-2/3 catalogue), 1866-1978.**
If `!quick`: for k2 in [kstart,mink_zeta):
```
i22 = iz(k2,k2,0)
ntri[i22]     += n1 * npairs[k2]*(npairs[k2]-1)
meand2[i22]   += w1*(sumw[k2]*sumwr[k2]   - sumwwr[k2]);   meanlogd2[i22] += w1*(sumw*sumwlogr - sumwwlogr);   (meand3,meanlogd3 identical)
for k3 in k2+1..nbins-1:  i23=iz(k2,k3,0), i32=iz(k3,k2,0)
   nnn=n1*npairs[k2]*npairs[k3]; ntri[i23]+=nnn; ntri[i32]+=nnn
   ww12=w1*sumw[k2]; ww13=w1*sumw[k3]
   meand2[i23]  += ww13*sumwr[k2];       meand3[i32] += same        # d2 of pair (k2,k3) is the bin-k2 point
   meanlogd2[i23] += ww13*sumwlogr[k2];  meanlogd3[i32] += same
   meand3[i23]  += ww12*sumwr[k3];       meand2[i32] += same
   meanlogd3[i23] += ww12*sumwlogr[k3];  meanlogd2[i32] += same
```
Weight (always): for k2 in [kstart,mink_zeta):
```
weight[iz(k2,k2,0)] += w1*(|Wn[k2][0]|^2 - sumww[k2]);   for n=1..maxn: weight[iz(k2,k2,±n)] += w1*(|W_n(k2)|^2 - sumww[k2])
for k3>k2:   www = w1 * W_n(k2) * conj(W_n(k3))   (n>=0: W stored n>=0)
   n=0:  weight[iz(k2,k3,0)] += Re, weight_im += Im;   weight[iz(k3,k2,0)] += Re, weight_im -= Im
   n>=1: iz(k2,k3,+n) += www;  iz(k3,k2,+n) += conj(www);  iz(k2,k3,-n) += conj(www);  iz(k3,k2,-n) += www
```
(i.e. weight_n(k2,k3) = w1 W_n(k2) conj(W_n(k3)) for all n in [-maxn,maxn], with W_{-n}=conj(W_n); k2 is the bin of the
point at **vertex 3** (distance d2), k3 the bin of the point at vertex 2 (distance d3).)
Then `MultipoleHelper<algo>::CalculateZeta(c1, mp, kstart, mink_zeta, zeta, nbins, maxn)` (section 4.8).

**(b) two-list (3 catalogues, or cross21/cross with different catalogues), 1980-2089.**  `mp2` = sums over cat2 points
(vertex 2: distance from apex is **d3** -> index k3), `mp3` = sums over cat3 points (vertex 3: distance **d2** -> index k2).
Loop `for k2 in [kstart,nbins): k3end = (k2<mink_zeta)? nbins : mink_zeta; for k3 in [kstart,k3end)`.
ordered==4: `ntri += n1*mp3.npairs[k2]*mp2.npairs[k3]`; `meand2 += w1*mp2.sumw[k3]*mp3.sumwr[k2]`,
`meanlogd2 += w1*mp2.sumw[k3]*mp3.sumwlogr[k2]`, `meand3 += w1*mp3.sumw[k2]*mp2.sumwr[k3]`,
`meanlogd3 += w1*mp3.sumw[k2]*mp2.sumwlogr[k3]`.
ordered==1 (swap 2<->3, i.e. the two catalogues interchangeable): the same plus the exchanged term:
  `ntri += n1*(mp2.npairs[k2]*mp3.npairs[k3] + mp3.npairs[k2]*mp2.npairs[k3])`,
  `meand2 += w1*(mp2.sumw[k3]*mp3.sumwr[k2] + mp3.sumw[k3]*mp2.sumwr[k2])`, `meanlogd2` likewise with sumwlogr,
  `meand3 += w1*(mp2.sumw[k2]*mp3.sumwr[k3] + mp3.sumw[k2]*mp2.sumwr[k3])`,
  `meanlogd3 += w1*(mp2.sumw[k2]*mp3.sumwlogr[k3] + mp3.sumw[k3]*mp2.sumwlogr[k3])`   <-- **QUIRK/BUG (line 2036-2037)**:
  the second term should read `mp3.sumw[k2]`; as written it uses `mp3.sumw[k3]`.  Verified numerically: `meanlogd3`
  disagrees with brute force by ~20 for ordered=1 and ordered=False multipole with 3 distinct catalogues; weight, zeta,
  meand2/3, meanlogd2 agree to 1e-14.  Reproduce as written if matching TreeCorr outputs is the goal.
Weight: `www = w1*mp3.W_n(k2)*conj(mp2.W_n(k3))` (+ `w1*mp2.W_n(k2)*conj(mp3.W_n(k3))` if ordered==1), stored at
`iz(k2,k3,+n)` as (Re,Im) and at `iz(k2,k3,-n)` as (Re,-Im), n=1..maxn; n=0 stored once.  (No diagonal subtraction.)
Then `MultipoleHelper<algo>::CalculateZeta(c1, ordered, mp2, mp3, ...)`.

### 4.8 Zeta kernels per `TripleTraits` algo (Corr3.cpp:1839-1863, 2091-3090)
`algo` from (D1,D2,D3) (N<K<Z<V<G...): D1==N: NNN->0; D2,D3 real (<Z) ->1; D2,D3 complex ->2; mixed ->3.
D1==K: real ->1; complex ->2; mixed ->3.  D1 complex(G): D2,D3 real ->4; both complex ->5; mixed ->6.
`direct_algo` = 13 for algo 3 with D2 complex (NGN,KGK), 16 for algo 6 with D2 complex (GGK), else algo.
Storage (`ZetaData<Z>`, Corr3.h:617-623): Z=0 NNN (none); Z=1 all-real classes: `zeta` (+`zeta_im` only if the Python
side allocated `_z[1]`, i.e. for LogMultipole); Z=2 one complex (`zeta,zeta_im`); Z=3 two complex
(`gam0r,gam0i,gam1r,gam1i`); Z=4 GGG (`gam0..3 r,i`).
Below `wk1` = `w1` for N apex, `wk` for K apex; `wg1` = `c1.getWZ()` = raw (unprojected!) shear*weight of the apex;
`G^(2)_n(k)`, `G^(3)_n(k)` = `mp2.Gn(Gindex(k),n)`, `mp3.Gn(...)` (for N/K types G_{-n}=conj(G_n); N: G=W).  For
the **single-list** variants set G^(2)=G^(3)=G and apply the diagonal corrections shown.  All formulas hold for every
n in [-maxn,maxn] (the code evaluates +n, -n explicitly and uses symmetries; the `#if 0` blocks at 2613-2634, 2711-2741,
2873-2894 are the reference loops).  Entry (k2,k3,n) with k2<k3 is `K23`, (k3,k2,n) is obtained by evaluating the same
formula with the roles of k2 and k3 exchanged.

algo 1 (all real; NNK,NKN,KNN,NKK,KNK,KKN,KKK):
    zeta_n(k2,k3) = wk1 * G^(3)_n(k2) * conj(G^(2)_n(k3))            [code: Gn(ig2,n)*Gn(ig3,-n)];
    single-list diagonal (k2==k3): zeta_n = wk1*(|G_n(k2)|^2 - corr0r(k2)), real, same for +-n,
    corr0r = sumww (N), Re(sumwwkk) (K).  If swap (ordered==1): add the term with G^(2)<->G^(3).
algo 2 (N/K apex, G at vertices 2 and 3: NGG,KGG):  `gam0` = Gamma_0-like, `gam1` slot = Gamma_2 = conj(g2) g3:
    gam0_n(k2,k3)  = wk1 * G^(3)_n(k2) * G^(2)_{-n}(k3)
    gam1_n(k2,k3)  = wk1 * G^(3)_n(k2) * conj(G^(2)_{n}(k3))
    diagonal (single list): gam0_n(k2,k2) = wk1 G_n G_{-n} - wk1*sumwwgg0[k2];
                            gam1_n(k2,k2) = wk1 |G_n|^2 - wk1*sumwwgg2[k2]   (n>=0 uses G_n, n<0 uses G_{-|n|} i.e. |G_n|^2 at n -> same formula).
    swap: add the same terms with G^(2)<->G^(3).
algo 3 (N/K apex, one complex vertex: KKG,NNG [direct_algo 3]; KGK,NGN [13]) - two-list only, ordered must be 4:
    zeta_n(k2,k3) = wk1 * G^(3)_n(k2) * G^(2)_{-n}(k3)     (the real-type list supplies conj(W))
algo 4 (G apex, N/K at 2,3: GNN,GKK) - single (ordered 1, cross12) and two-list (ordered must be 4):
    zeta_n(k2,k3) = wg1 * G^(3)_{n-1}(k2) * G^(2)_{-n-1}(k3)           (needs buffer=1: Gn up to |n|=maxn+1)
    single-list diagonal: zeta_n(k2,k2) = wg1*G_{n-1}(k2) G_{-n-1}(k2) - wg1*corr0(k2), corr0 = sumwwzz (N) / sumwwkk (K)
    (both with the conj(z^2) factor included at accumulation); note +n and -n entries are equal here.
algo 5 (GGG):
    Gamma0_n(k2,k3) = wg1        * G^(3)_{n-1}(k2) * G^(2)_{-n-1}(k3)
    Gamma1_n(k2,k3) = conj(wg1)  * G^(3)_{n+1}(k2) * G^(2)_{-n+1}(k3)
    Gamma2_n(k2,k3) = wg1        * G^(3)_{n-1}(k2) * conj(G^(2)_{n+1}(k3))
    Gamma3_n(k2,k3) = wg1        * conj(G^(3)_{-n+1}(k2)) * G^(2)_{-n-1}(k3)
    single-list diagonal (k2==k3): subtract  wg1*corr0(k2)  from Gamma0, conj(wg1)*corr1(k2) from Gamma1, wg1*corr2(k2) from
    Gamma2 and Gamma3, where corr0=sumwwgg0, corr1=sumwwgg1, corr2=sumwwgg2 (Corr3.cpp:2618-2625, 2640-2691).
    swap (ordered==1): add the same four with G^(2)<->G^(3) (2873-2885).
    (these are Porth et al eqs 21,23-25 with the n-3 shifts replaced by n-1: the rotation of shears 2,3 has been
    applied in calculateGn.)
algo 6 (G apex, one more complex vertex: GKG [6], GGK [16]) - two-list, ordered must be 4:
    gam0_n = wg1 * G^(3)_{n-1}(k2) * G^(2)_{-n-1}(k3);  gam1_n = conj(wg1) * G^(3)_{n+1}(k2) * G^(2)_{-n+1}(k3)
Python names for the 2-complex classes: GGK/GKG `gam1` array = Gamma1; NGG/KGG array 2 = Gamma2 (section 5).
Because the vertex-2 list is `mp2` (distance d3) and the vertex-3 list is `mp3` (distance d2), `G^(3)` carries index k2.

### 4.9 Numerical details
* Everything in the scratch/zeta math is `double` / `complex<double>`.  Cell-level inputs `W, WK, WZ, size` are float32
  values widened to double (section 7).  Powers `z^n` are accumulated by repeated multiplication `wz *= z`
  (rounding differs from `pow`/`exp(i n theta)`).
* max_n default for LogSAS-via-multipole: **`max_n = 2*np.pi / phi_bin_size` is a float and is truncated by
  `int(...)`** when the temp object is built (corr3base.py:2192-2197 + `int(self.config["max_n"])` line 700).
  `phi_bin_size=(pi-0)/nphi_bins` in double, so e.g. nphi_bins=10 -> 20, **25 -> 49 (49.99999999999999),
  50 -> 99, 100 -> 199, 41 -> 81**: 26 of the values 1..399 are off by one (checked).  If the config contains
  `max_n` it is used instead (`config.get('max_n', max_n)`).
  `toSAS()` without kwargs sets `nphi_bins = max_n`.
* Default multipole angular slop: `angle_slop = pi/(2*max_n+1)` (see 2.5) -> `min(b,a)` mostly = b = bin_size.
* The multipole output is *not* converted to the natural-component projection (section 5.3).
* The cutoff for using the scratch arrays: `nbins*(maxn+1+buffer)` complex doubles for W/K Gn; `nbins*(2(maxn+buffer)+1)`
  for G; `sumww*` arrays `nbins`.

### 4.10 `toSAS` (corr3base.py:2553-2676, NNN extra 220-225)
Input: finalized LogMultipole object (arrays (nbins,nbins,2max_n+1)); output: LogSAS object with
`nphi_bins = max_n` unless given, default [0,pi].  Steps:
```
sas.meand2/meanlogd2/meand3/meanlogd3 = multipole's (n-broadcast) values;  sas.meanphi = phi_nominal/phi_units
sas.meand1 = sqrt(meand2^2 + meand3^2 - 2 meand2 meand3 cos(phi_nominal));  meanlogd1 = ln meand1
E[n,j] = exp(i * n * phi1d[j])  (n=-max_n..max_n, phi1d nominal bin centres)
sas.weight[k2,k3,j] = Re( sum_n weight[k2,k3,n] E[n,j] ) / (2 pi) * phi_bin_size
phi_frac = (max_phi-min_phi)/(2 pi);  denom[k2,k3] = sum_j sas.weight (0->1);  ratio = ntri_mp[k2,k3,0]/denom*phi_frac
sas.ntri = sas.weight * ratio
zeta_x[k2,k3,j] = ( sum_n Z_n[k2,k3,n] E[n,j] ) / (2 pi) * phi_bin_size        (Z_n = the complex multipole component)
zeta_x[weight!=0] /= sas.weight                                                   (multipole zeta is un-normalised)
zeta_nat = zeta_x * phase_mu   (G-type classes only; section 5.3)
sas._z[2i] = Re(zeta_nat_i), sas._z[2i+1] = Im (if allocated);  sas._var_num = multipole._var_num; NNN: sas.tot = tot
```
(also the same for every `results[k]` patch entry; weight/ntri/zeta only, with the d-means un-normalised first.)
Note the Fourier sum truncates at max_n: the SAS result is the band-limited reconstruction of
delta-function-like phi histograms (strongly smoothed for sparse data; the 3-point toy test in section 9 shows weights
spread over several phi bins).

---------------------------------------------------------------------------------------------------

## 5. Per field-type physics

Common: per-bin arrays `weight`, `ntri`, means as section 2; "zeta" arrays below are accumulated as sums of products
of the **cell-level** quantities `getWK(c)` (= `w` for N cells, `w*k` for K cells) and `getWZ()` (= `w*(g1+i g2)`),
so each factor already contains its weight; `finalize` divides by `weight = sum w1 w2 w3` (non-multipole types).
Hence zeta = <product of fields>_{weights w1w2w3}.  N vertices contribute only their weight.

### 5.1 NNN (nnncorrelation.py)
* No zeta arrays (`_z` empty).  Output: `weight` (real; complex for LogMultipole), `ntri`, means.
* Bookkeeping `tot` (the number of possible triples used to scale randoms): `process_auto: tot += sumw^3/6`;
  `cross12: tot += 0.5*sumw1*sumw2^2`; `cross: tot += sumw1 sumw2 sumw3` (nnncorrelation.py:130-146).  (cross21 not
  overridden, never used for NNN.)  In patch runs `_add_tot` adds `sumw1 sumw2 sumw3` (/2 if c2 is c3) even for
  skipped/zero patch triples (172-186).
* `calculateZeta(rrr, drr=None, rdd=None)` (nnncorrelation.py:236-382; invalid for LogMultipole; convert both with `toSAS`
  first):
```
rrrf = ddd.tot/rrr.tot ; (drrf = ddd.tot/drr.tot; rddf = ddd.tot/rdd.tot)
denom = rrr.weight * rrrf
zeta  = (ddd.weight - denom)                     if only rrr          # = (DDD-RRR)
zeta  = ddd.weight - rdd.weight*rddf + drr.weight*drrf - denom     if drr and rdd given   # DDD-RDD+DRR-RRR
bins where rrr.weight==0: denom=1 (and a warning);  zeta /= denom
```
  `drr` must be `drr.process(data, rand, ordered=False)`, `rdd.process(rand, data, ordered=False)` (each already
  contains all 3 vertex placements of the single catalogue, hence the non-Landy-Szalay coefficients).
  Variance numerator: `dddw=mean(ddd.weight)/mean(ddd.ntri)` (`_mean_weight`, 1 if mean ntri==0), same for randoms;
  `varzeta_factor = 1 + rrrf*rrrw/dddw` (rrr only) or `1 + drrf*drrw/dddw + rddf*rddw/dddw + rrrf*rrrw/dddw`;
  `_var_num = dddw*varzeta_factor^2`; `varzeta = var_num / (|rrr.weight|*rrrf)` through `estimate_cov('shot')`.
* LogSAS default (multipole route): `weight` from `toSAS`; `ntri` = weight*ratio (4.10); `tot` copied.

### 5.2 KKK, mixed K/N (kkkcorrelation.py, nnk.., nkk..)
* Direct: `zeta += wk(c1)*wk(c2)*wk(c3)` (`DirectHelper<1>`, Corr3.cpp:3216-3245), N cells contribute `w`.
  Multipole direct reference: same times `exp(-i n phi)` at n (-n gets conj), `zeta` and `zeta_im` arrays.
* KKK/NKK/KNK/KKN/NNK/NKN/KNN raw output `zeta` (normalised mean) real for SAS/RUV; complex for Multipole
  (`zetar,zetai` file columns).
* `calculateZeta` for N-containing mixed classes (compensated with randoms; invalid for LogMultipole):
  - `KNN`: `krr` only: `zeta = raw - krr.zeta`; `krd` only: `raw - 2 krd.zeta + krr.zeta`; `kdr` only: `raw - 2 kdr.zeta + krr.zeta`;
    both: `raw - kdr.zeta - krd.zeta + krr.zeta` (nnkcorrelation.py:157-200). `NKN` (rkr,dkr,rkd) and `NNK` (rrk,drk,rdk) identical
    with the corresponding names (466-570, 775-880).  Variance: patch covariance if patches, else `raw_varzeta + krr.varzeta (+ ...)`.
  - `NKK/KNK/KKN` (`rkk`/`krk`/`kkr`): `zeta = raw - rkk.zeta` (nkkcorrelation.py:149-215, 385, 621).
  - `GNN/NGN/NNG` (`grr,gdr,grd` / `rgr,dgr,rgd` / `rrg,drg,rdg`): same four combinations as KNN (nngcorrelation.py:165, 474, 783).
  - `NGG/GNG/GGN` `calculateGam(rgg=|grg=|ggr=)`: each independent gam array minus the random one, e.g. NGG:
    `gam0 = raw_gam0 - rgg.gam0`, `gam2 = raw_gam2 - rgg.gam2` (nggcorrelation.py:273-348, 641, 1009).
  - KKG/KGG families: no calculateZeta/Gam (no N vertex).

### 5.3 GGG and every class with a G vertex: projections
Direct triangle algorithm (`DirectHelper<5>::ProcessZeta` etc., Corr3.cpp:3534-3558; `ProjectHelper::Project`):
"centroid projection" - each shear is rotated into the frame whose x axis points from the vertex to the triangle centroid
(Schneider & Lombardi's "most natural" choice).
* Flat: `cen=(p1+p2+p3)/3`; `r_i = complex(cen - p_i)`; `g_i *= conj(r_i^2)/|r_i|^2` (= `calculate_expmsialpha<2>`,
  ProjectHelper.h:46-47; `safe_norm` returns 1 if |z|^2==0).  `z1,z2,z3` are the cell values `getWZ()`.
* Sphere: `cen = normalize((p1+p2+p3)/3)`; `g_i *= expmsialpha<2>( calculate_direction(cen, p_i) )` (ProjectHelper.h:391-403) where
  `calculate_direction(P,Q)` (270-345) = complex `(sinA, -cosA)` with
  `z1=P.z, z2=Q.z, dsq=|P-Q|^2, cosA=(z1-z2)+0.5*z2*dsq, sinA = P.y*Q.x - P.x*Q.y` (un-normalised; the phase function normalises).
* ThreeD: `q_i = p_i/|p_i|` (p_i via `p1 + r1i` for periodicity), `cen=normalize(mean(q))`, same as Sphere (510-543).
* Components, with `g_i` projected: 
      Gamma0 = g1 g2 g3,  Gamma1 = conj(g1) g2 g3,  Gamma2 = g1 conj(g2) g3,  Gamma3 = g1 g2 conj(g3)
  (`ProcessZetaZZZ` with `both_complex_prod`, 3444-3472; each also multiplied by the three weights since g = w*gamma).
* K/N at some vertices: no projection for those; products as in the table.
Mixed classes (non-multipole), `directProcess` (3247-3621):
  | class | zeta arrays (C++ order) | formulas (g = projected w*gamma, k = wk of N/K vertex) |
  |-------|---|---|
  | NGG, KGG (algo2) | gam0, gam1 | gam0 = k1 g2 g3; gam1 = k1 conj(g2) g3  (Python: Gamma0=z0; **Gamma2 = z1**; Gamma1=Gamma0; Gamma3=conj(Gamma2)) |
  | GNG, GKG (6)     | gam0, gam1 | gam0 = k2 g1 g3; gam1 = k2 conj(g1) g3  (Python gam0, gam1; Gamma2=Gamma0; Gamma3=conj(Gamma1)); projection `Project(c2,c3,c1,r23,-r12,g3,g1)` |
  | GGN, GGK (16)    | gam0, gam1 | gam0 = k3 g1 g2; gam1 = k3 conj(g1) g2  (Gamma2=conj(Gamma1); Gamma3=Gamma0); `Project(c3,c1,c2,-r13,-r23,g1,g2)` |
  | KKG, NNG (3)     | zeta (complex) | k1 k2 g3 ; `Project(c1,c2,c3,r12,r13,g3)` |
  | KGK, NGN (13)    | zeta | k1 g2 k3; `Project(c3,c1,c2,-r13,-r23,g2)` |
  | GKK, GNN (4)     | zeta | g1 k2 k3 ; `Project(c2,c3,c1,r23,-r12,g1)` |
  (The reordered argument lists make the *same* centroid regardless of which vertex is spinny.)
Python property aliases (nggcorrelation.py, kggcorrelation.py):  NGG/KGG: `gam0=z0, gam1=gam0, gam2=z2+iz3, gam3=conj(gam2)`;
GNG/GKG: `gam0=z0, gam1=z2+iz3, gam2=gam0, gam3=conj(gam1)`; GGN/GGK: `gam0=z0, gam1=z2+iz3, gam2=conj(gam1), gam3=gam0`.

Multipole (and therefore default-SAS) path: the **x projection** (Porth et al Fig. 1), `ProjectX` (ProjectHelper.h:201-260 Flat, 432-520
Sphere, ThreeD analogue): g2 rotated by `conj(r12^2)/|r12|^2` (direction apex->p2, a unit complex number computed as `r12/d3`),
g3 by direction apex->p3 (`r13/d2`), g1 by the *bisector* `r1 = r2_hat + r3_hat` (not renormalised before `_expmsialpha`).
Sphere: `r2=calculate_direction(p1,p2)`, `r3=calculate_direction(p1,p3)` (shears at p2,p3 projected along the lines to p1),
`r1 = unit(calculate_direction(p2,p1)) + unit(calculate_direction(p3,p1))` (directions at p1).
In the fast algorithm g2,g3 are rotated at accumulation time (`Project<GData>` in `calculateGn`) and g1 through the n-1/n+1 shifts.
`_x_to_natural_phases` (corr3base.py:2489-2551), used only by `toSAS`, converts to the centroid projection per SAS bin, using the
mean d2,d3 and *nominal* phi (all radians):
```
s = meand2 (real axis, vertex 3 at p1+s);  t = meand3*exp(i phi)  (vertex 2);  u = (1 + t/|t|)/2 (bisector direction)
q1 = (s+t)/3 ; q2 = q1 - t ; q3 = q1 - s
g1phase = (u conj(q1))^spin1 / |.| ;  g2phase = (t conj(q2))^spin2 / |.| ;  g3phase = (s conj(q3))^spin3 / |.|    (spin: N,K=0; G=2)
GGG:  gam0*=g1ph g2ph g3ph; gam1*=conj(g1ph) g2ph g3ph; gam2*=g1ph conj(g2ph) g3ph; gam3*=g1ph g2ph conj(g3ph)
2 complex vertices (len(zetas)==2): zeta0 *= g1ph g2ph g3ph; zeta1 *= conj(g2ph) g3ph if letter1 in 'NK' else conj(g1ph) g2ph g3ph
1 complex vertex: zeta *= g1ph g2ph g3ph (spinless ones equal 1)
```
(this is an exact change of projection only if the three phases are those of the mean triangle; applied to bin means, hence an
approximation within each bin.)

### 5.4 `GGGCorrelation.calculateMap3` (gggcorrelation.py:277-577)
Aperture-mass skewness via the JBJ (k1=k2=k3=1) / SKL (otherwise) kernels; valid only for LogRUV or LogSAS (uses meanu,meanv /
meanphi); R array default `rnom1d`.  For each R_i and each bin j (ravelled over the 3 bin axes):
```
s = meand2_j / R_i          (real; triangle apex at origin, vertex 3 at s)
SAS:  t = (meand3_j/R_i) * exp(i meanphi_j * phi_units)        d2t = (meand3_j/R_i)^2 * bin_size * phi_bin_size/(2 pi)
RUV:  d3=meand3/R, d1=meand1/R, u=meanu, v=meanv ; tx = d3*(0.5*u*(1-v^2) - |v|) ;  bad = (tx<=-d3)|(tx>=d3) -> tx=0 (excluded, jac=0)
      ty = sqrt(d3^2 - tx^2), ty *= -1 where v>0 ; t = tx + i ty ; jac = |d3^2 d1/ty| ; d2t = jac*ubin_size*vbin_size/(2 pi)
sds = s^2 * bin_size
T0..T3 = _calculateT(s,t,1,k2,k3);  T_i *= sds*d2t
mmm = T0.gam0 ; mcmm = T1.gam1 ; mmcm = T2.gam2 ; mmmc = T3.gam3        (dot over ravelled bins; Gammas are the finalized, weight-normalised ones)
```
`_calculateT(s,t,k1,k2,k3)`: `q1=(s+t)/3, q2=q1-t, q3=q1-s; a_i=|q_i|^2; a123=a1a2a3; b1=conj(q1)^2 q2 q3, b2=conj(q2)^2 q1 q3, b3=conj(q3)^2 q1 q2`.
k1=k2=k3=1 (JBJ eqs 51-52, rotated to the centroid projection): `E=-exp(-(a1+a2+a3)/2)`,
 `T0 = E a123/24`; `T1 = E (a123/24 - b1/9 + (b1^2 + 2 a2 a3 b1)/(27 a123))`; `T2` (b2; a1a3), `T3` (b3; a1a2) analogous.
Otherwise SKL eqs 62-69 (code 321-372 in the file; transcribe from there: `Theta2 = sqrt((k1^2k2^2+k1^2k3^2+k2^2k3^2)/3)`, `S`, `Z`, `f_i`, `g_i`, T0..T3).
Symmetrisation (k2=k3=1): RUV: `mmm*=6; mcmm=2*(mcmm+mmcm+mmmc); mmcm=mmmc=mcmm; var_i*=6`;
SAS: `mmm*=2; mcmm*=2; mmcm+=mmmc; mmmc=mmcm; var_i*=2`.  k2 or k3 != 1: add the other permutations (RUV 5 more with permuted (k1,k2,k3) and
component swaps; SAS 1 more with (k2,k3) swapped).  Outputs:
```
map3     = 0.25*Re(mcmm+mmcm+mmmc+mmm)       mapmapmx = 0.25*Im(mcmm+mmcm-mmmc+mmm)
mapmxmap = 0.25*Im(mcmm-mmcm+mmmc+mmm)       mxmapmap = 0.25*Im(-mcmm+mmcm+mmmc+mmm)
mxmxmap  = 0.25*Re(mcmm+mmcm-mmmc-mmm)       mxmapmx  = 0.25*Re(mcmm-mmcm+mmmc-mmm)
mapmxmx  = 0.25*Re(-mcmm+mmcm+mmmc-mmm)      mx3      = 0.25*Im(mcmm+mmcm+mmmc-mmm)
var = sum_i |T_i'|^2 . vargam_i  with T_i' = (accumulated T_i incl. symmetry factors)/4     (assumes independent gam_i)
```
`writeMap3` outputs R, Map3 (=map3), Map2Mx (=mapmapmx), MapMx2 (=mxmxmap), Mx3, sig_map (=sqrt var) (577ff).
Corr3 has only this Map3; no `calculateMapSq`-like function for 3pt other mixed classes.

### 5.5 Mixed classes: outputs and meaning (summary)
Vertex letters are positional: first letter = vertex 1 (opposite d1) etc.
| class (letters) | arrays | quantity |
|---|---|---|
| NNN | weight, ntri | triple counts (zeta only via `calculateZeta`) |
| KKK | zeta | <k1 k2 k3> |
| GGG | gam0..3 | natural components, section 5.3 |
| KNN,NKN,NNK | zeta | <k> at the K vertex weighted by counts at the others |
| NKK,KNK,KKN | zeta | <k k> with a count at the N vertex |
| GNN,NGN,NNG | zeta (complex) | <gamma_proj> at the G vertex (tangential-like, projected to centroid direction) with counts elsewhere |
| NGG,GNG,GGN | gam0,gam1/2,.. (2 independent) | see table in 5.3 |
| KKG,KGK,GKK | zeta (complex) | <k k gamma_proj> |
| KGG,GKG,GGK | gam0,gam1/2 | <k gamma gamma> components as NGG |
(GNN,NGN,NNG; KKG..: ZetaData<2>; NGG..: ZetaData<3>.)
For every class the **triangle is kept only if the field types at vertices 1,2,3 equal the class letters** (`validCellTypes`); a
complete characterisation of a mixed statistic needs all three permutations (docs/binning3pt.rst).

---------------------------------------------------------------------------------------------------

## 6. Variance and patches (only what differs from 2-pt)

### 6.1 Shot-noise variance
`varzeta[i] = _var_num / |weight[i]|` per component, 0 where weight==0 (`_cov_shot`, corr2base.py:2393-2410, via `estimate_cov('shot')`;
`getWeight()` = `abs(weight.ravel())`, 4 copies for GGG, `_rrr_weight` for NNN).  `_calculate_varzeta(n)` copies slices
`cov_diag[i*_nbins:(i+1)*_nbins].real` (corr3base.py:2483-2487; `_nbins` = total flattened bin count).  `_var_num` is set in `finalize`:

| class | `_var_num` (before SAS/Multipole doubling) |
|---|---|
| KKK | vark1*vark2*vark3 |
| GGG | 4*varg1*varg2*varg3 |
| NNK,NKN,KNN | vark |
| NNG,NGN,GNN | varg |
| NKK,KNK,KKN | vark1*vark2 |
| NGG,GNG,GGN | 2*varg1*varg2 |
| KKG,KGK,GKK | vark1*vark2*varg |
| KGG,GKG,GGK | 2*vark*varg1*varg2 |
| NNN (in `calculateZeta`) | dddw*varzeta_factor^2 (5.1; no doubling) |

**Doubled** (`_var_num *= 2`) when `bin_type in ['LogSAS','LogMultipole']` ("I don't really understand why ... factor 2",
kkkcorrelation.py:109-114, gggcorrelation.py:171-177); toSAS copies `_var_num`.  `vark/varg` per catalogue
(`Catalog.vark/varg`, `_calculate_weighted_var`, catalog.py:1215-1262): weighted: `meank = sum(w k)/sumw`,
`vark = sum(w^2 (k-meank)^2)/sumw`; unweighted `mean((k-mean)^2)`; `varg=(var(g1)+var(g2))/2`; list-of-catalogues combos
`calculateVarK/G` (3377-3469).  With one catalogue given for several vertices (auto, cross12, cross21) the same variance
is used for the shared vertices (corr3base.py:2243-2279).  The tests show shot variance is only approximately right (rtol 0.1-0.6;
equilateral triangles are under-estimated) - see tests/test_kkk.py:3077ff.
Note: the multipole `weight` entering the denominator is the n-summed SAS weight for SAS, and `|weight_n|` (complex modulus) for raw LogMultipole.

### 6.2 Patches / covariance
* Results are stored per **triple** of patch indices `(i,j,k)` in `corr.results` (dict of per-triple `Corr3` copies); the covariance
  methods (`jackknife, sample, bootstrap, marked_bootstrap`) sum over triples exactly like the 2-pt code with
  `TripleIterator`s (corr3base.py:2977-3340); `cross_patch_weight in {simple, mean, match, geom}`:
  `simple`: drop any triple containing the deselected patch; `mean`: weight = (#selected indices)/3; `match`: pair/triple weights
  `w = 1 - n/(2+sqrt2 (n-1))` (two in the deselected patch) and `1 - sqrt2 n/(3(n-1+sqrt2))` (all three distinct) (3055-3085).
* `patch_method='global'` (triangle algorithm default): for each i: `(i,i,i)` auto; for j>i: `(i,j,j)` and `(i,i,j)` via
  `process_cross12` (ordered=0), `(i,j,k)` for k>j via `process_cross` (ordered=0) (corr3base.py:1353-1472).  Needs `trivially_zero` pre-filter.
* `patch_method='local'` (default for LogMultipole): per patch i only `(i,i,i)`: apex = all points of patch i, the other two
  vertices taken from an "expanded patch" containing every point of the catalogue(s) within `max_sep` (+sizes) of patch i
  (`_make_expanded_patch`, corr2base.py:782-830) with `ordered=1`/`4`; for `ordered=False`/partial orders the loops are repeated with
  cat2 (and cat3) as the apex catalogue (1536-1570, 1775-1822).  So every triangle is attributed to the patch of its apex (vertex 1).
* `process()` with a list/patches then `finalize` once; `_sum` of results gives totals; `NNN.tot`/`_add_tot` as 5.1.
* MPI (`comm`) just partitions the (i,j,k) jobs (`is_my_job`, corr3base.py:1355-1385 etc.) and gathers `results` on rank 0.
* For the SAS-from-multipole route patches are processed in the multipole object, and `toSAS` converts each stored result too (4.10).

---------------------------------------------------------------------------------------------------

## 7. Data types (float vs double)

C++ (`include/Cell.h`, `src/Cell.cpp`):
| item | type | where |
|---|---|---|
| cell position | `double` x,y,z (`Position<C>`; sphere unit vectors) | Position.h |
| leaf/cell weight `_w` | **`float`** (leaf: `w` double -> float; node: `float(sum double)`) | Cell.h:93, Cell.cpp:172-196 |
| K cell `_wk` | **`float`** (leaf: `w*k` computed in double then stored float; node: double sum -> float) | Cell.h:154, Cell.cpp:209-218 |
| G cell `_wz` | **`std::complex<float>`** (leaf `w*(g1+i g2)` computed double, stored float; node: double sum of leaf values (parallel transported on sphere/3D, `ParallelTransportSum` 278-323) -> float) | Cell.h:190 |
| cell size `_size` | **`float`**; 0 for leaves and for size<=min_size list leaves; `+inf` for non-leaf if brute | Cell.h:346, Cell.cpp:594-596 |
| count `_n` | `long` | Cell.h:94 |
| getters | `getW()`, `getWK()`, `getWZ()`, `getSize()` return `double`/`complex<double>` (value widened from float) | Cell.h:87, 149, 185 |
| `calculateSumWSq/WKSq/WZSq/AbsWZSq` | double / complex<double>, summed over the **leaf** cells' float values (recursion to leaves; `size==0` cells use the cell's own `W^2` etc.) | Cell.cpp:138-168 |
| `Corr3` arrays `_zeta*, _meand*, _meanlogd*, _meanu, _meanv, _weight, _weight_im, _ntri` | `double*` (numpy float64, owned by Python); per-thread copies `new double[_ntot]` | Corr3.h:626-636, Corr3.cpp:171-192 |
| ntri increment | `double(N1)*N2*N3` | Corr3.cpp:3125 |
| all distances, logs, projections, `Gn,Wn,sum*` scratch | `double`, `complex<double>` | MultipoleScratch.h |
| Python `Catalog` w,k,g1,g2 | float64 arrays converted to the cell float32 as above | - |

=> To reproduce TreeCorr to ~1e-13 in single-threaded runs: truncate **leaf and node weights, `w*k`, `w*g` (both components) and
cell sizes to float32** exactly where TreeCorr does (leaf creation and node averaging: sums in double, then one rounding to float),
keep positions in double.  The direct tests compare to double-precision brute force with rtol 1e-5..1e-4 for exactly this reason
(tests/test_ggg.py:2589-2593, 4509-4513); my own check of multipole NNN against a float32-weight brute force gives 3e-14.
Note the float rounding of `w` affects K/G sums (`wk` is rounded separately from `w`).

---------------------------------------------------------------------------------------------------

## 8. GPU-relevant facts (no design)

* OpenMP: `#pragma omp parallel` with a private `Corr3` duplicate (`duplicate()` -> `Corr3(rhs, false)` allocating `_ntot` doubles
  x (#zeta arrays + weight + weight_im(opt) + 6 means + meanu,meanv + ntri) and zeroing) per thread, `#pragma omp for schedule(dynamic)`
  over **top-level cells** (field->getNTopLevel(); ~2^min_top..2^max_top, default max_top=10, min_top=max(3,log2(ncpu))), final
  `addData` under `omp critical` (Corr3.cpp:313-361, 387-431, 457-501, 531-574, 1142-1177...).  Triangle algorithm: index i of
  the auto loop owns all triangles with first cell c_i plus pairs j>i, k>j (work ~ O(n1^2) for small i): dynamic schedule needed.
  Multipole: iteration i = apex top-level cell; the recursion below it is sequential in a thread with a per-thread `MultipoleScratch`.
  No other omp regions in Corr3.cpp (the Field build has its own `omp parallel for`, Field.cpp:263).  Results are not bitwise
  reproducible across thread counts (summation order), only to float/double rounding.
* Recursion: triangle `process111`: depth <= sum of the three tree depths (each call splits >=1 cell, children are strictly
  smaller); no heap allocation; plain C++ recursion; branching 2,4 or 8 (up to 8 sub-calls when all three split).  `process12/21`
  recursion of depth <= depth(c1)+depth(c2) interleaved with `process111` calls.  Multipole: `multipoleSplit1` depth <= depth(c1);
  `multipoleFinish` recursion depth up to (#levels of c1) + (#levels of c2 trees) since each call either splits c1 (anysplit1) or
  replaces c2 cells by children; it **allocates `std::vector` lists (`newc2list`) and `mp.duplicate()` copies per level** (heap).
* Data dependencies: (1) apex->neighbour lists are shrunk top-down (a child list derives from the parent's); (2) scratch `Wn/Gn/sum*` are
  accumulated additively along the recursion and **copied (not recomputed) at c1 splits**, so child c1 cells see ancestor-position
  Gn for already-consumed neighbours (4.4); (3) `calculateZeta` partial calls depend on `mink_zeta`, which depends on the order of
  the traversal (bins are completed from high r downward).  The *set* of (apex cell, neighbour cell) contributions is fixed by the
  decision rules, independent of order, but floating-point sums differ with order.
* Accumulation sites: all writes are `+=` into the output arrays at computed indices (direct: one index per accepted cell triple,
  ~8-13 doubles: weight, ntri, 6 means, meanu, meanv, up to 8 zeta; multipole: `calculateZeta` writes (k2,k3,+-n) blocks of up to
  nnbins entries per (k2,k3)); no reads of the output arrays during the traversal => commutative/associative sums, atomic-add or
  privatised-reduction friendly.  Scratch arrays are private per apex task.  Counts `npairs/sumw/...` are sums.
* Memory: per output set `nbins^2 * (2 max_n+1)` (multipole) or `nbins^2*nphi` (SAS) or `nbins*nubins*2nvbins` (RUV) doubles per array;
  GGG multipole: 8 zeta + weight + weight_im + 4 used means + ntri = 15 live arrays (+ 4 allocated-unused) per thread; e.g. nbins=20,
  max_n=100: 80,400 entries each = 0.64 MB/array.  Scratch per apex per recursion level: `Wn: nbins*(maxn+1+wbuf)` complex;
  `Gn`: K: same; G: `nbins*(2(maxn+buf)+1)` complex (e.g. 20*(203)*16 B = 65 KB); plus 3-6 `nbins` doubles/complex arrays.
* Compute per apex: Gn accumulation O(N_cells_consumed * maxn) (repeated complex multiplies, strictly sequential in n), zeta
  assembly O(nbins^2 * maxn) with all-to-all in (k2,k3).
* Tree-recursion dependent control flow (singleBin tests include a `log`, `sqrt`, several branches) is highly divergent; the leaf
  work is tiny in the triangle algorithm (O(1)).

---------------------------------------------------------------------------------------------------

## 9. Oracles

All in `tests/` (run with pytest from `tests/`; tests need `fitsio` for the .fits cases; anaconda python here lacks fitsio).
Direct/brute tests build the expected answer with an explicit O(N^3) Python loop (these loops are the best executable specification
of conventions); `brute=True` makes TreeCorr itself exact.

| feature | tests (file:function) | what is compared; tolerance |
|---|---|---|
| RUV binning arithmetic, nominal centres | test_nnn.py:test_logruv_binning (25) | exact/`almost_equal` |
| SAS binning arithmetic | test_nnn.py:test_logsas_binning (461) | same |
| Multipole binning arithmetic | test_nnn.py:test_logmultipole_binning (836) | same |
| NNN RUV direct (brute, auto/cross/cross12/spherical/arc/3d/partial) | test_nnn.py:1084-2574 | `ntri`, `weight` **exactly equal** (array_equal) to the python triple loop (bin_slop=0 variants too); corr3 script output rtol 1e-3 |
| NNN LogSAS direct | test_nnn.py:3223, 3452, 3688 | ntri exact; weight rtol~1e-5; multiplicities 3/9/18 (see 1.4) |
| NNN LogMultipole direct | test_nnn.py:4503, 4695, 4935 | ntri/weight/meand* rtol 1e-4..1e-5 vs ordered-triple loop with exp(-i n phi) |
| NNN physics (zeta vs analytic Gaussian) | test_nnn.py:test_nnn_logruv (2574), test_nnn_logsas (3881), 3d, list | rtol 0.03-0.5 x tol_factor (statistical) |
| KKK RUV/SAS/Multipole direct + spherical + cross | test_kkk.py:23-2922 | zeta/weight rtol~1e-5 (atol 1e-8); multipole rtol 1e-4 |
| KKK physics, constant field | test_kkk.py:test_constant (1095), test_kkk_logruv (1162), test_kkk_logsas (2170) | rtol 1e-4..0.1 |
| GGG direct RUV/SAS/Multipole (auto, spherical, cross, cross12) | test_ggg.py:24-5359 | gam0..3, weight rtol 1e-5 (SAS/RUV), 1e-4 (multipole gam), ntri exact; the loops embed centroid (SAS/RUV) and x-projection (multipole) |
| GGG physics (analytic gamma(r)) | test_ggg.py:test_ggg_logruv (1481), test_ggg_logsas (3693) | statistical |
| Map^3 (calculateMap3) | test_ggg.py:test_map3_logruv (1806), test_map3_logsas (4077), test_map3_logmultipole (5359) | against analytic `2816/243 pi g0^3 r0^12 R^6/(L^2 (R^2+r0^2)^8)`: rtol 0.05 (atol 5e-10) RUV, 0.05-0.1 SAS (atol 7e-10..2e-9), mx terms ~0 (atol 5e-10); k2=k3=1+1e-15 vs 1: rtol 1e-15 (JBJ vs SKL formulas), `writeMap3` file == calculateMap3 rtol default |
| NNK/NKK/NNG/NGG/KKG/KGG direct (RUV, SAS, Multipole, cross12/21) incl. all vertex permutations | test_nnk.py, test_nkk.py, test_nng.py, test_ngg.py, test_kkg.py, test_kgg.py (`test_direct_*`) | ntri exact, weight/zeta/gam rtol 1e-5 (triangle), 1e-4 (multipole) |
| Mixed physics with randoms (compensated) | test_nnk.py:2260, test_nkk.py:2093, test_nng.py:2547, test_ngg.py:2661, test_kkg.py:2123, test_kgg.py:2587 | statistical (rtol 0.02-0.3 x tol_factor) |
| Rlens/Rperp 3pt | test_ngg.py:3614, 3781; test_ggg.py:5657 | statistical |
| varzeta / vargam shot noise | test_kkk.py:3077, test_nnk.py:2557, test_nkk.py:2354, test_nng.py:2843, test_ngg.py:2985, test_kkg.py:2354, test_kgg.py:2869, test_ggg.py:5454 (+ `*_logruv` versions) | mean(varzeta) vs measured var from many runs: rtol 0.6 (all), 0.1 excluding equilateral |
| patches / jackknife / bootstrap | test_patch3pt.py (`test_*_logruv_jk`, `test_*_logsas_jk`, `test_brute_jk`, `test_finalize_false`, `test_lowmem`) ; test_mpi3pt.py | statistical 0.01-0.9 x tol_factor; one exact 1e-10 |
| corr3 script / config outputs | tests/configs/{nnn,kkk,ggg,nnk,...}*.yaml | rtol 1e-3 |

Reference data files (all in `tests/data/`):
* `ggg_map.out` (ASCII, 5.9 MB, 9400 rows = 47 r x 10 u x 20 v, **LogRUV** GGG of 100,000 galaxies, bin_size 0.1, min_sep 1; columns
  r_nom,u_nom,v_nom,meand1,meanlogd1,meand2,meanlogd2,meand3,meanlogd3,meanu,meanv,gam0r..gam3i,sigma_gam0..3,weight,ntri; precision 16)
  and `ggg_map_logsas.fits` (13.6 MB, **LogSAS** triangle-algorithm GGG, same catalogue) - inputs for `calculateMap3`; useful as a fixed
  *input* oracle for the Map^3 integral (the correlation function is not recomputed).  `ggg_map_logmultipole.fits` is downloaded
  from the TreeCorr wiki at test time (not in the repo).  `gg_map.out` is 2-pt.
* `test_*_jk_*.npz` (jackknife/covariance reference means/variances, e.g. `mean_nnns`,`var_nnns` shape (180,), `mean_ggg`,`var_ggg` (4,)),
  `test_varzeta_*.npz`, `test_vargam_*.npz` (mean_zeta/var_zeta/mean_varzeta shape (2,2,20) from 50,000 runs): statistical
  oracles for covariance/variance code only, not for the kernels.
Recommended equivalence ladder for the Fortran/CUDA code: (1) brute-force Python loops of the tests (exact definitions; tolerances
above); (2) `brute=True, bin_slop=0` TreeCorr runs on 30-200 points (bit-comparable up to float32 weights, multithread sum order);
(3) multipole with `bin_slop=0, angle_slop=0` vs brute multipole (test_*_logmultipole_*: rtol 1e-4); (4) `toSAS` vs `algo='triangle'`
on a smooth signal (test_ggg_logsas, rtol statistical); (5) `calculateMap3` on `ggg_map.out`.

---------------------------------------------------------------------------------------------------

## 10. Open questions / ambiguities / hazards

1. **meanlogd3 typo** in the two-list `calculateZeta` for `ordered==1` (Corr3.cpp:2036-2037, section 4.7).  Real TreeCorr behaviour; decide
   whether to reproduce.
2. Rlens `TripleDistSq` re-divides a passed-in `d1sq` (Metric.h:650-666); effect on results for Rlens 3pt only (test_ngg_rlens uses it).  Not
   quantified.
3. LogSAS `stop111` has a likely typo at BinType.h:1091 (`maxcosphisq` instead of `-mincosphisq`) in the s1+s3-only branch of the max-phi test;
   conservative impact only (stops fewer branches?) - not analysed.
4. `multipoleFinish`/`calculateBinK`: `int((logr-logminsep)/binsize)` is not clamped to [0,nbins-1] (asserts compiled out); a pair at r just
   below max_sep could round to k==nbins and write out of bounds.  Behaviour in C++ is undefined; a re-implementation should clamp.
5. The exact interplay of `min_top/max_top` (default `min_top = max(3, log2(ncpu))`) with results: the tree shape (top-level cells and thus
   leaf sets) depends on the number of CPUs unless `min_top` is fixed; with bin_slop>0 results then differ at the slop level.  (Tree
   construction is chapter 2; `Field.cpp:228ff`, `SetupTopLevelCells`.)
6. `corr_only=True` + `phi_units!='radians'`: meanphi gets radians (2350) while the normal path gives phi_units.  Probably a bug.
7. Sphere ThreeD/Euclidean: user-visible bin edges are chord lengths (not arc); only means are converted afterwards.  Confirm intended for the
   target use (HI-gamma use of `Arc` metric avoids it).
8. For mixed-type classes with `ordered=False` and 3 catalogues the multipole C++ path casts cells to the wrong type (no `validCellTypes`
   check in the multipole code); the Python layer does not reject it in `_process_all_cross`.  Assume only ordered=True (or valid integer) is meaningful.
9. In `calculateGn` for G the `wgsq`/`abswgsq` sums are over raw leaf values rotated by the *cell-level* phase (4.6): reproducing 1e-13 requires
   keeping the recursion to leaves (`calculateSumW*Sq`) and the `size==0` shortcut.  Cost: O(#leaves in c2) per call (not O(1)).
10. `ExpIPhi` for Sphere returns `calculate_direction(p2,p1)` normalised and the (east,south) frame (1.2); I derived the frame handedness by hand
    from the formulas, not by running a spherical example.  Check against `test_direct_logsas_spherical` / `test_direct_logmultipole_spherical`.
11. The paper equations (Porth et al 2024) were not consulted directly; the multipole kernels in 4.8 are taken from the code (`#if 0` reference loops
    and optimized blocks agree term by term, but I did not diff all +-n optimised branches line-by-line for algos 2 and 6).
12. `Corr3._finalize` mask for multipole: n!=0 entries of means are divided by `weightr[...,n]` which may be exactly 0 or tiny; irrelevant because the
    values are then overwritten by the broadcast of the n=0 slot (checked by reading, not run).
13. `include/Process3.h` is unused; `DIRECT_MULTIPOLE` direct path would need to be rebuilt (`-DDIRECT_MULTIPOLE` in the C++ file) to get its
    internal intermediates - the Python brute-force loops in the tests are equivalent.
