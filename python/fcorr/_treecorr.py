"""Drop-in replacement for TreeCorr 5.1.4's pybind11 `_treecorr` module backed by fcorr."""

from __future__ import annotations

from enum import IntEnum
import threading

import numpy as np

from fcorr.backend import get_lib

_is_fcorr_backend = True

# Thread safety: the C ABI serializes every stateful fc_* call with a process-wide POSIX mutex
# that is held only inside the foreign call (no Python bytecode, GC or callbacks run on that
# thread while it is held), so it can never be re-entered from the same thread. This re-entrant
# Python lock additionally serializes field handle creation/destruction and the bookkeeping of
# `_handle` / `_lib`; being an RLock, a `__del__` triggered by GC on a thread that already holds
# it (e.g. while converting arguments) re-acquires it without deadlocking.
_LOCK = threading.RLock()


class BinType(IntEnum):
    Log = 0
    Linear = 1
    TwoD = 2
    LogRUV = 3
    LogSAS = 4
    LogMultipole = 5


class Coord(IntEnum):
    Flat = 1
    ThreeD = 2
    Sphere = 3


class Metric(IntEnum):
    Euclidean = 1
    Rperp = 2
    Rlens = 3
    Arc = 4
    OldRperp = 5
    Periodic = 6


class SplitMethod(IntEnum):
    Middle = 0
    Median = 1
    Mean = 2
    Random = 3


# Module-level enum constants matching pybind11 `_treecorr`.
Log = BinType.Log
Linear = BinType.Linear
TwoD = BinType.TwoD
LogRUV = BinType.LogRUV
LogSAS = BinType.LogSAS
LogMultipole = BinType.LogMultipole

Flat = Coord.Flat
ThreeD = Coord.ThreeD
Sphere = Coord.Sphere

Euclidean = Metric.Euclidean
Rperp = Metric.Rperp
Rlens = Metric.Rlens
Arc = Metric.Arc
OldRperp = Metric.OldRperp
Periodic = Metric.Periodic

Middle = SplitMethod.Middle
Median = SplitMethod.Median
Mean = SplitMethod.Mean
Random = SplitMethod.Random

_DTYPE_N = 0
_DTYPE_K = 1
_DTYPE_Z = 2
_DTYPE_V = 3
_DTYPE_G = 4
_DTYPE_T = 5
_DTYPE_Q = 6


def _as_f64_req(arr) -> tuple[np.ndarray, int]:
    """Return a C-contiguous float64 array (zero-copy when already compliant) and ptr."""
    a = np.ascontiguousarray(arr, dtype=np.float64)
    return a, (int(a.ctypes.data) if a.size > 0 else 0)


def _as_f64_opt(arr) -> tuple[np.ndarray | None, int, int]:
    """Return (array_or_None, ptr, has_flag) for optional float64 input arrays."""
    if arr is None:
        return None, 0, 0
    a = np.asarray(arr)
    if a.size == 0:
        return None, 0, 0
    c = np.ascontiguousarray(a, dtype=np.float64)
    return c, int(c.ctypes.data), 1


class _InOutBuf:
    """Binds a caller numpy array for zero-copy C mutation, copying back if needed."""

    __slots__ = ("_dst", "_tmp", "_need_copy", "ptr", "size")

    def __init__(self, arr, dtype) -> None:
        self._dst = np.asarray(arr)
        self.size = int(self._dst.size)
        if self.size == 0:
            self._tmp = None
            self._need_copy = False
            self.ptr = 0
        elif (
            self._dst.dtype == dtype
            and self._dst.flags["C_CONTIGUOUS"]
            and self._dst.flags["WRITEABLE"]
        ):
            self._tmp = self._dst
            self._need_copy = False
            self.ptr = int(self._dst.ctypes.data)
        else:
            self._tmp = np.ascontiguousarray(self._dst, dtype=dtype).copy()
            self._need_copy = True
            self.ptr = int(self._tmp.ctypes.data)

    def commit(self) -> None:
        if self._need_copy and self._tmp is not None:
            np.copyto(self._dst, self._tmp)


def _check_rc(rc: int, name: str) -> int:
    if rc < 0:
        raise RuntimeError(f"{name} failed with error code {rc}")
    return rc


def _so_identity(lib) -> int:
    """dlopen handle of a CDLL: re-installing the same .so yields a new CDLL object but the same
    loaded library (and therefore the same valid field-handle table)."""
    handle = getattr(lib, "_handle", None)
    return id(lib) if handle is None else int(handle)


def _field_lib(*fields):
    """Return the shared library owning all given fields, rejecting mixed-library calls."""
    libs = []
    for f in fields:
        lib = getattr(f, "_lib", None)
        if lib is None:
            lib = get_lib()
        libs.append(lib)
    lib0 = libs[0]
    for lib in libs[1:]:
        if lib is not lib0 and _so_identity(lib) != _so_identity(lib0):
            raise RuntimeError(
                "fcorr fields passed to one correlation belong to different loaded fcorr "
                f"libraries ({getattr(lib0, '_name', '?')} vs {getattr(lib, '_name', '?')}); "
                "rebuild all catalogs/fields after switching backends with fcorr.install()."
            )
    return lib0


def SetOMPThreads(num_threads: int) -> int:
    return int(get_lib().fc_set_omp_threads(int(num_threads)))


def GetOMPThreads() -> int:
    return int(get_lib().fc_get_omp_threads())


def QuickAssign(cen, npatch: int, x, y, z, patches) -> None:
    n = int(len(x))
    if n == 0:
        return
    c_arr, c_ptr = _as_f64_req(cen)
    x_arr, x_ptr = _as_f64_req(x)
    y_arr, y_ptr = _as_f64_req(y)
    z_arr, z_ptr, has_z = _as_f64_opt(z)
    p_buf = _InOutBuf(patches, np.int64)
    get_lib().fc_quick_assign(c_ptr, int(npatch), has_z, n, x_ptr, y_ptr, z_ptr, p_buf.ptr)
    p_buf.commit()
    _ = (c_arr, x_arr, y_arr, z_arr)


def SelectPatch(patch: int, cen, npatch: int, x, y, z, use) -> None:
    n = int(len(x))
    if n == 0:
        return
    c_arr, c_ptr = _as_f64_req(cen)
    x_arr, x_ptr = _as_f64_req(x)
    y_arr, y_ptr = _as_f64_req(y)
    z_arr, z_ptr, has_z = _as_f64_opt(z)
    u_buf = _InOutBuf(use, np.int64)
    get_lib().fc_select_patch(
        int(patch), c_ptr, int(npatch), has_z, n, x_ptr, y_ptr, z_ptr, u_buf.ptr
    )
    u_buf.commit()
    _ = (c_arr, x_arr, y_arr, z_arr)


def GenerateXYZ(x, y, z, ra, dec, r) -> None:
    n = int(len(ra))
    if n == 0:
        return
    ra_arr, ra_ptr = _as_f64_req(ra)
    dec_arr, dec_ptr = _as_f64_req(dec)
    r_arr, r_ptr, has_r = _as_f64_opt(r)
    x_buf = _InOutBuf(x, np.float64)
    y_buf = _InOutBuf(y, np.float64)
    z_buf = _InOutBuf(z, np.float64)
    get_lib().fc_generate_xyz(
        n, ra_ptr, dec_ptr, r_ptr, has_r, x_buf.ptr, y_buf.ptr, z_buf.ptr
    )
    x_buf.commit()
    y_buf.commit()
    z_buf.commit()
    _ = (ra_arr, dec_arr, r_arr)


class _FieldBase:
    """Base wrapper holding an opaque fcorr Fortran field handle."""

    _dtype: int = -1
    _coord: int = -1

    def __init__(
        self,
        x,
        y,
        z,
        d1,
        d2,
        w,
        wpos,
        minsize: float,
        maxsize: float,
        sm: int,
        seed: int,
        brute: bool,
        mintop: int,
        maxtop: int,
    ) -> None:
        self._handle = -1
        self._lib = None
        nobj = int(len(x))
        x_arr, x_ptr = _as_f64_req(x)
        y_arr, y_ptr = _as_f64_req(y)
        z_arr, z_ptr, has_z = _as_f64_opt(z)
        d1_arr, d1_ptr, has_d1 = _as_f64_opt(d1)
        d2_arr, d2_ptr, has_d2 = _as_f64_opt(d2)
        w_arr, w_ptr = _as_f64_req(w)
        wpos_arr, wpos_ptr, has_wpos = _as_f64_opt(wpos)

        # Pin the owning library so the handle is always freed by (and only used with) the .so
        # that created it, even after fcorr.uninstall() or a backend switch (Finding #12).
        lib = get_lib()
        args = (
            int(self._dtype),
            int(self._coord),
            nobj,
            x_ptr,
            y_ptr,
            z_ptr,
            has_z,
            d1_ptr,
            d2_ptr,
            has_d1,
            has_d2,
            w_ptr,
            wpos_ptr,
            has_wpos,
            float(minsize),
            float(maxsize),
            int(sm),
            int(seed),
            int(bool(brute)),
            int(mintop),
            int(maxtop),
        )
        with _LOCK:
            handle = int(lib.fc_field_create(*args))
            if handle >= 1:
                self._lib = lib
                self._handle = handle
        _check_rc(handle, "fc_field_create")
        _ = (x_arr, y_arr, z_arr, d1_arr, d2_arr, w_arr, wpos_arr)

    def __del__(self) -> None:
        try:
            with _LOCK:
                handle = getattr(self, "_handle", -1)
                lib = getattr(self, "_lib", None)
                self._handle = -1
                self._lib = None
                if handle >= 1 and lib is not None:
                    lib.fc_field_free(handle)
        except Exception:
            pass

    def getNObj(self) -> int:
        return int(self._lib.fc_field_get_nobj(self._handle))

    def getSize(self) -> float:
        return float(self._lib.fc_field_get_size(self._handle))

    def getNTopLevel(self) -> int:
        return int(self._lib.fc_field_get_ntoplevel(self._handle))

    def countNear(self, x: float, y: float, z: float, sep: float) -> int:
        return int(
            _check_rc(
                int(
                    self._lib.fc_field_count_near(
                        self._handle, float(x), float(y), float(z), float(sep)
                    )
                ),
                "fc_field_count_near",
            )
        )

    def getNear(self, x: float, y: float, z: float, sep: float, indices) -> None:
        buf = _InOutBuf(indices, np.int64)
        _check_rc(
            int(
                self._lib.fc_field_get_near(
                    self._handle,
                    float(x),
                    float(y),
                    float(z),
                    float(sep),
                    buf.ptr,
                    buf.size,
                )
            ),
            "fc_field_get_near",
        )
        buf.commit()

    def KMeansInitTree(self, cen, npatch: int, seed: int) -> None:
        buf = _InOutBuf(cen, np.float64)
        _check_rc(
            int(
                self._lib.fc_field_kmeans_init_tree(
                    self._handle, buf.ptr, int(npatch), int(seed)
                )
            ),
            "fc_field_kmeans_init_tree",
        )
        buf.commit()

    def KMeansInitRand(self, cen, npatch: int, seed: int) -> None:
        buf = _InOutBuf(cen, np.float64)
        _check_rc(
            int(
                self._lib.fc_field_kmeans_init_rand(
                    self._handle, buf.ptr, int(npatch), int(seed)
                )
            ),
            "fc_field_kmeans_init_rand",
        )
        buf.commit()

    def KMeansInitKMPP(self, cen, npatch: int, seed: int) -> None:
        buf = _InOutBuf(cen, np.float64)
        _check_rc(
            int(
                self._lib.fc_field_kmeans_init_kmpp(
                    self._handle, buf.ptr, int(npatch), int(seed)
                )
            ),
            "fc_field_kmeans_init_kmpp",
        )
        buf.commit()

    def KMeansRun(self, cen, npatch: int, max_iter: int, tol: float, alt: bool) -> None:
        buf = _InOutBuf(cen, np.float64)
        _check_rc(
            int(
                self._lib.fc_field_kmeans_run(
                    self._handle,
                    buf.ptr,
                    int(npatch),
                    int(max_iter),
                    float(tol),
                    int(bool(alt)),
                )
            ),
            "fc_field_kmeans_run",
        )
        buf.commit()

    def KMeansAssign(self, cen, npatch: int, patches) -> None:
        c_arr, c_ptr = _as_f64_req(cen)
        p_buf = _InOutBuf(patches, np.int64)
        _check_rc(
            int(
                self._lib.fc_field_kmeans_assign(
                    self._handle, c_ptr, int(npatch), p_buf.ptr, p_buf.size
                )
            ),
            "fc_field_kmeans_assign",
        )
        p_buf.commit()
        _ = c_arr


class FieldFlat(_FieldBase):
    _coord = int(Coord.Flat)


class FieldSphere(_FieldBase):
    _coord = int(Coord.Sphere)


class FieldThreeD(_FieldBase):
    _coord = int(Coord.ThreeD)


def _make_nfield_cls(base_cls, name: str):
    class _NField(base_cls):
        _dtype = _DTYPE_N

        def __init__(self, x, y, z, w, wpos, minsize, maxsize, sm, seed, brute, mintop, maxtop):
            super().__init__(
                x, y, z, None, None, w, wpos, minsize, maxsize, sm, seed, brute, mintop, maxtop
            )

    _NField.__name__ = name
    _NField.__qualname__ = name
    return _NField


def _make_kfield_cls(base_cls, name: str):
    class _KField(base_cls):
        _dtype = _DTYPE_K

        def __init__(
            self, x, y, z, k, w, wpos, minsize, maxsize, sm, seed, brute, mintop, maxtop
        ):
            super().__init__(
                x, y, z, k, None, w, wpos, minsize, maxsize, sm, seed, brute, mintop, maxtop
            )

    _KField.__name__ = name
    _KField.__qualname__ = name
    return _KField


def _make_2comp_field_cls(base_cls, name: str, dtype_code: int):
    class _TwoCompField(base_cls):
        _dtype = dtype_code

        def __init__(
            self, x, y, z, d1, d2, w, wpos, minsize, maxsize, sm, seed, brute, mintop, maxtop
        ):
            super().__init__(
                x, y, z, d1, d2, w, wpos, minsize, maxsize, sm, seed, brute, mintop, maxtop
            )

    _TwoCompField.__name__ = name
    _TwoCompField.__qualname__ = name
    return _TwoCompField


NFieldFlat = _make_nfield_cls(FieldFlat, "NFieldFlat")
NFieldSphere = _make_nfield_cls(FieldSphere, "NFieldSphere")
NFieldThreeD = _make_nfield_cls(FieldThreeD, "NFieldThreeD")

KFieldFlat = _make_kfield_cls(FieldFlat, "KFieldFlat")
KFieldSphere = _make_kfield_cls(FieldSphere, "KFieldSphere")
KFieldThreeD = _make_kfield_cls(FieldThreeD, "KFieldThreeD")

ZFieldFlat = _make_2comp_field_cls(FieldFlat, "ZFieldFlat", _DTYPE_Z)
ZFieldSphere = _make_2comp_field_cls(FieldSphere, "ZFieldSphere", _DTYPE_Z)
ZFieldThreeD = _make_2comp_field_cls(FieldThreeD, "ZFieldThreeD", _DTYPE_Z)

VFieldFlat = _make_2comp_field_cls(FieldFlat, "VFieldFlat", _DTYPE_V)
VFieldSphere = _make_2comp_field_cls(FieldSphere, "VFieldSphere", _DTYPE_V)
VFieldThreeD = _make_2comp_field_cls(FieldThreeD, "VFieldThreeD", _DTYPE_V)

GFieldFlat = _make_2comp_field_cls(FieldFlat, "GFieldFlat", _DTYPE_G)
GFieldSphere = _make_2comp_field_cls(FieldSphere, "GFieldSphere", _DTYPE_G)
GFieldThreeD = _make_2comp_field_cls(FieldThreeD, "GFieldThreeD", _DTYPE_G)

TFieldFlat = _make_2comp_field_cls(FieldFlat, "TFieldFlat", _DTYPE_T)
TFieldSphere = _make_2comp_field_cls(FieldSphere, "TFieldSphere", _DTYPE_T)
TFieldThreeD = _make_2comp_field_cls(FieldThreeD, "TFieldThreeD", _DTYPE_T)

QFieldFlat = _make_2comp_field_cls(FieldFlat, "QFieldFlat", _DTYPE_Q)
QFieldSphere = _make_2comp_field_cls(FieldSphere, "QFieldSphere", _DTYPE_Q)
QFieldThreeD = _make_2comp_field_cls(FieldThreeD, "QFieldThreeD", _DTYPE_Q)


class BaseCorr2:
    """Base wrapper for TreeCorr 2-point correlation builders."""

    _dtype1: int = -1
    _dtype2: int = -1

    def __init__(
        self,
        bin_type: int,
        minsep: float,
        maxsep: float,
        nbins: int,
        binsize: float,
        b: float,
        a: float,
        minrpar: float,
        maxrpar: float,
        xp: float,
        yp: float,
        zp: float,
        xi0,
        xi1,
        xi2,
        xi3,
        meanr,
        meanlogr,
        weight,
        npairs,
    ) -> None:
        self.bin_type = int(bin_type)
        self.minsep = float(minsep)
        self.maxsep = float(maxsep)
        self.nbins = int(nbins)
        self.binsize = float(binsize)
        self.b = float(b)
        self.a = float(a)
        self.minrpar = float(minrpar)
        self.maxrpar = float(maxrpar)
        self.xp = float(xp)
        self.yp = float(yp)
        self.zp = float(zp)
        self._outputs = (xi0, xi1, xi2, xi3, meanr, meanlogr, weight, npairs)

    def _prepare_outputs(self) -> tuple[list[_InOutBuf], list[int]]:
        bufs = [_InOutBuf(arr, np.float64) for arr in self._outputs]
        return bufs, [b.ptr for b in bufs]

    def processAuto(self, field, dots: bool, quick: bool, metric: int) -> None:
        _ = dots
        bufs, ptrs = self._prepare_outputs()
        _check_rc(
            int(
                _field_lib(field).fc_corr2_process_auto(
                    self._dtype1,
                    self.bin_type,
                    self.minsep,
                    self.maxsep,
                    self.nbins,
                    self.binsize,
                    self.b,
                    self.a,
                    self.minrpar,
                    self.maxrpar,
                    self.xp,
                    self.yp,
                    self.zp,
                    field._handle,
                    int(metric),
                    int(bool(quick)),
                    *ptrs,
                )
            ),
            "fc_corr2_process_auto",
        )
        for buf in bufs:
            buf.commit()

    def processCross(self, field1, field2, dots: bool, quick: bool, metric: int) -> None:
        _ = dots
        bufs, ptrs = self._prepare_outputs()
        _check_rc(
            int(
                _field_lib(field1, field2).fc_corr2_process_cross(
                    self._dtype1,
                    self._dtype2,
                    self.bin_type,
                    self.minsep,
                    self.maxsep,
                    self.nbins,
                    self.binsize,
                    self.b,
                    self.a,
                    self.minrpar,
                    self.maxrpar,
                    self.xp,
                    self.yp,
                    self.zp,
                    field1._handle,
                    field2._handle,
                    int(metric),
                    int(bool(quick)),
                    *ptrs,
                )
            ),
            "fc_corr2_process_cross",
        )
        for buf in bufs:
            buf.commit()

    def samplePairs(
        self,
        field1,
        field2,
        minsep: float,
        maxsep: float,
        metric: int,
        seed: int,
        i1,
        i2,
        sep,
    ) -> int:
        lib = _field_lib(field1, field2)
        b_i1 = _InOutBuf(i1, np.int64)
        b_i2 = _InOutBuf(i2, np.int64)
        b_sep = _InOutBuf(sep, np.float64)
        ntot = int(
            lib.fc_corr2_sample_pairs(
                self._dtype1,
                self._dtype2,
                self.bin_type,
                self.minsep,
                self.maxsep,
                self.nbins,
                self.binsize,
                self.b,
                self.a,
                self.minrpar,
                self.maxrpar,
                self.xp,
                self.yp,
                self.zp,
                field1._handle,
                field2._handle,
                float(minsep),
                float(maxsep),
                int(metric),
                int(seed),
                b_i1.ptr,
                b_i2.ptr,
                b_sep.ptr,
                b_i1.size,
            )
        )
        _check_rc(ntot, "fc_corr2_sample_pairs")
        b_i1.commit()
        b_i2.commit()
        b_sep.commit()
        return ntot

    def triviallyZero(
        self,
        metric: int,
        coords: int,
        x1: float,
        y1: float,
        z1: float,
        s1: float,
        x2: float,
        y2: float,
        z2: float,
        s2: float,
    ) -> bool:
        rc = int(
            get_lib().fc_corr2_trivially_zero(
                self.bin_type,
                self.minsep,
                self.maxsep,
                self.nbins,
                self.binsize,
                self.b,
                self.a,
                self.minrpar,
                self.maxrpar,
                self.xp,
                self.yp,
                self.zp,
                int(metric),
                int(coords),
                float(x1),
                float(y1),
                float(z1),
                float(s1),
                float(x2),
                float(y2),
                float(z2),
                float(s2),
            )
        )
        return bool(rc)


def _make_corr2_cls(name: str, d1: int, d2: int):
    return type(name, (BaseCorr2,), {"_dtype1": d1, "_dtype2": d2})


NNCorr = _make_corr2_cls("NNCorr", _DTYPE_N, _DTYPE_N)
NKCorr = _make_corr2_cls("NKCorr", _DTYPE_N, _DTYPE_K)
KKCorr = _make_corr2_cls("KKCorr", _DTYPE_K, _DTYPE_K)

NZCorr = _make_corr2_cls("NZCorr", _DTYPE_N, _DTYPE_Z)
KZCorr = _make_corr2_cls("KZCorr", _DTYPE_K, _DTYPE_Z)
ZZCorr = _make_corr2_cls("ZZCorr", _DTYPE_Z, _DTYPE_Z)

NVCorr = _make_corr2_cls("NVCorr", _DTYPE_N, _DTYPE_V)
KVCorr = _make_corr2_cls("KVCorr", _DTYPE_K, _DTYPE_V)
VVCorr = _make_corr2_cls("VVCorr", _DTYPE_V, _DTYPE_V)

NGCorr = _make_corr2_cls("NGCorr", _DTYPE_N, _DTYPE_G)
KGCorr = _make_corr2_cls("KGCorr", _DTYPE_K, _DTYPE_G)
GGCorr = _make_corr2_cls("GGCorr", _DTYPE_G, _DTYPE_G)

NTCorr = _make_corr2_cls("NTCorr", _DTYPE_N, _DTYPE_T)
KTCorr = _make_corr2_cls("KTCorr", _DTYPE_K, _DTYPE_T)
TTCorr = _make_corr2_cls("TTCorr", _DTYPE_T, _DTYPE_T)

NQCorr = _make_corr2_cls("NQCorr", _DTYPE_N, _DTYPE_Q)
KQCorr = _make_corr2_cls("KQCorr", _DTYPE_K, _DTYPE_Q)
QQCorr = _make_corr2_cls("QQCorr", _DTYPE_Q, _DTYPE_Q)


class BaseCorr3:
    _dtype1: int = _DTYPE_N
    _dtype2: int = _DTYPE_N
    _dtype3: int = _DTYPE_N

    def __init__(
        self,
        bin_type: int,
        minsep: float,
        maxsep: float,
        nbins: int,
        binsize: float,
        b: float,
        a: float,
        minu: float,
        maxu: float,
        nubins: int,
        ubinsize: float,
        bu: float,
        minv: float,
        maxv: float,
        nvbins: int,
        vbinsize: float,
        bv: float,
        minrpar: float,
        maxrpar: float,
        xp: float,
        yp: float,
        zp: float,
        zeta0,
        zeta1,
        zeta2,
        zeta3,
        zeta4,
        zeta5,
        zeta6,
        zeta7,
        meand1,
        meanlogd1,
        meand2,
        meanlogd2,
        meand3,
        meanlogd3,
        meanu,
        meanv,
        weight,
        weight_im,
        ntri,
    ) -> None:
        self.bin_type = int(bin_type)
        self.minsep = float(minsep)
        self.maxsep = float(maxsep)
        self.nbins = int(nbins)
        self.binsize = float(binsize)
        self.b = float(b)
        self.a = float(a)
        self.minu = float(minu)
        self.maxu = float(maxu)
        self.nubins = int(nubins)
        self.ubinsize = float(ubinsize)
        self.bu = float(bu)
        self.minv = float(minv)
        self.maxv = float(maxv)
        self.nvbins = int(nvbins)
        self.vbinsize = float(vbinsize)
        self.bv = float(bv)
        self.minrpar = float(minrpar)
        self.maxrpar = float(maxrpar)
        self.xp = float(xp)
        self.yp = float(yp)
        self.zp = float(zp)
        self._outputs = (
            zeta0, zeta1, zeta2, zeta3, zeta4, zeta5, zeta6, zeta7,
            meand1, meanlogd1, meand2, meanlogd2, meand3, meanlogd3,
            meanu, meanv, weight, weight_im, ntri,
        )

    def _geom_args(self) -> tuple:
        return (
            self.minsep, self.maxsep, self.nbins, self.binsize, self.b, self.a,
            self.minu, self.maxu, self.nubins, self.ubinsize, self.bu,
            self.minv, self.maxv, self.nvbins, self.vbinsize, self.bv,
            self.minrpar, self.maxrpar, self.xp, self.yp, self.zp,
        )

    def _prepare_outputs(self) -> tuple[list[_InOutBuf], list[int]]:
        bufs = [_InOutBuf(arr, np.float64) for arr in self._outputs]
        return bufs, [b.ptr for b in bufs]

    def processAuto(self, field, dots: bool, quick: bool, metric: int) -> None:
        _ = dots
        bufs, ptrs = self._prepare_outputs()
        _check_rc(
            int(
                _field_lib(field).fc_corr3_process_auto(
                    self._dtype1,
                    self.bin_type,
                    *self._geom_args(),
                    field._handle,
                    int(metric),
                    int(bool(quick)),
                    *ptrs,
                )
            ),
            "fc_corr3_process_auto",
        )
        for buf in bufs:
            buf.commit()

    def processCross12(
        self, field1, field2, ordered: int, dots: bool, quick: bool, metric: int
    ) -> None:
        _ = dots
        bufs, ptrs = self._prepare_outputs()
        _check_rc(
            int(
                _field_lib(field1, field2).fc_corr3_process_cross12(
                    self._dtype1,
                    self._dtype2,
                    self._dtype3,
                    self.bin_type,
                    *self._geom_args(),
                    field1._handle,
                    field2._handle,
                    int(ordered),
                    int(metric),
                    int(bool(quick)),
                    *ptrs,
                )
            ),
            "fc_corr3_process_cross12",
        )
        for buf in bufs:
            buf.commit()

    def processCross21(
        self, field1, field2, ordered: int, dots: bool, quick: bool, metric: int
    ) -> None:
        _ = dots
        bufs, ptrs = self._prepare_outputs()
        _check_rc(
            int(
                _field_lib(field1, field2).fc_corr3_process_cross21(
                    self._dtype1,
                    self._dtype2,
                    self._dtype3,
                    self.bin_type,
                    *self._geom_args(),
                    field1._handle,
                    field2._handle,
                    int(ordered),
                    int(metric),
                    int(bool(quick)),
                    *ptrs,
                )
            ),
            "fc_corr3_process_cross21",
        )
        for buf in bufs:
            buf.commit()

    def processCross(
        self, field1, field2, field3, ordered: int, dots: bool, quick: bool, metric: int
    ) -> None:
        _ = dots
        bufs, ptrs = self._prepare_outputs()
        _check_rc(
            int(
                _field_lib(field1, field2, field3).fc_corr3_process_cross(
                    self._dtype1,
                    self._dtype2,
                    self._dtype3,
                    self.bin_type,
                    *self._geom_args(),
                    field1._handle,
                    field2._handle,
                    field3._handle,
                    int(ordered),
                    int(metric),
                    int(bool(quick)),
                    *ptrs,
                )
            ),
            "fc_corr3_process_cross",
        )
        for buf in bufs:
            buf.commit()

    def triviallyZero(
        self,
        metric: int,
        coords: int,
        x1: float,
        y1: float,
        z1: float,
        s1: float,
        x2: float,
        y2: float,
        z2: float,
        s2: float,
        x3: float,
        y3: float,
        z3: float,
        s3: float,
        ordered: int,
        p13: bool,
    ) -> bool:
        rc = int(
            get_lib().fc_corr3_trivially_zero(
                self.bin_type,
                *self._geom_args(),
                int(metric),
                int(coords),
                float(x1), float(y1), float(z1), float(s1),
                float(x2), float(y2), float(z2), float(s2),
                float(x3), float(y3), float(z3), float(s3),
                int(ordered),
                int(bool(p13)),
            )
        )
        return bool(rc)


def _make_corr3_cls(name: str, d1: int, d2: int, d3: int):
    return type(name, (BaseCorr3,), {"_dtype1": d1, "_dtype2": d2, "_dtype3": d3})


NNNCorr = _make_corr3_cls("NNNCorr", _DTYPE_N, _DTYPE_N, _DTYPE_N)
KKKCorr = _make_corr3_cls("KKKCorr", _DTYPE_K, _DTYPE_K, _DTYPE_K)
GGGCorr = _make_corr3_cls("GGGCorr", _DTYPE_G, _DTYPE_G, _DTYPE_G)

NNKCorr = _make_corr3_cls("NNKCorr", _DTYPE_N, _DTYPE_N, _DTYPE_K)
NKNCorr = _make_corr3_cls("NKNCorr", _DTYPE_N, _DTYPE_K, _DTYPE_N)
KNNCorr = _make_corr3_cls("KNNCorr", _DTYPE_K, _DTYPE_N, _DTYPE_N)

NKKCorr = _make_corr3_cls("NKKCorr", _DTYPE_N, _DTYPE_K, _DTYPE_K)
KNKCorr = _make_corr3_cls("KNKCorr", _DTYPE_K, _DTYPE_N, _DTYPE_K)
KKNCorr = _make_corr3_cls("KKNCorr", _DTYPE_K, _DTYPE_K, _DTYPE_N)

NNGCorr = _make_corr3_cls("NNGCorr", _DTYPE_N, _DTYPE_N, _DTYPE_G)
NGNCorr = _make_corr3_cls("NGNCorr", _DTYPE_N, _DTYPE_G, _DTYPE_N)
GNNCorr = _make_corr3_cls("GNNCorr", _DTYPE_G, _DTYPE_N, _DTYPE_N)

NGGCorr = _make_corr3_cls("NGGCorr", _DTYPE_N, _DTYPE_G, _DTYPE_G)
GNGCorr = _make_corr3_cls("GNGCorr", _DTYPE_G, _DTYPE_N, _DTYPE_G)
GGNCorr = _make_corr3_cls("GGNCorr", _DTYPE_G, _DTYPE_G, _DTYPE_N)

KKGCorr = _make_corr3_cls("KKGCorr", _DTYPE_K, _DTYPE_K, _DTYPE_G)
KGKCorr = _make_corr3_cls("KGKCorr", _DTYPE_K, _DTYPE_G, _DTYPE_K)
GKKCorr = _make_corr3_cls("GKKCorr", _DTYPE_G, _DTYPE_K, _DTYPE_K)

KGGCorr = _make_corr3_cls("KGGCorr", _DTYPE_K, _DTYPE_G, _DTYPE_G)
GKGCorr = _make_corr3_cls("GKGCorr", _DTYPE_G, _DTYPE_K, _DTYPE_G)
GGKCorr = _make_corr3_cls("GGKCorr", _DTYPE_G, _DTYPE_G, _DTYPE_K)
