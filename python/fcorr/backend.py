"""Dynamic loader and importlib hook swapping `treecorr._treecorr` to fcorr."""

from __future__ import annotations

import ctypes
import importlib
import importlib.abc
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TREECORR_PY_PATH = Path(__file__).resolve().with_name("_treecorr.py")
_TARGET_FULLNAME = "treecorr._treecorr"

_STATE: dict[str, Any] = {
    "active": False,
    "device": None,
    "compiler": None,
    "lib_path": None,
    "lib": None,
    "finder": None,
}


def _configure_capi(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Attach exact C ABI argtypes and restypes matching include/fcorr.h."""
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_f64 = ctypes.c_double
    c_vp = ctypes.c_void_p

    lib.fc_set_omp_threads.argtypes = [c_i32]
    lib.fc_set_omp_threads.restype = c_i32

    lib.fc_get_omp_threads.argtypes = []
    lib.fc_get_omp_threads.restype = c_i32

    lib.fc_set_fix_upstream_quirks.argtypes = [c_i32]
    lib.fc_set_fix_upstream_quirks.restype = None

    lib.fc_get_fix_upstream_quirks.argtypes = []
    lib.fc_get_fix_upstream_quirks.restype = c_i32

    lib.fc_generate_xyz.argtypes = [c_i64, c_vp, c_vp, c_vp, c_i32, c_vp, c_vp, c_vp]
    lib.fc_generate_xyz.restype = None

    lib.fc_quick_assign.argtypes = [c_vp, c_i32, c_i32, c_i64, c_vp, c_vp, c_vp, c_vp]
    lib.fc_quick_assign.restype = None

    lib.fc_select_patch.argtypes = [
        c_i32, c_vp, c_i32, c_i32, c_i64, c_vp, c_vp, c_vp, c_vp
    ]
    lib.fc_select_patch.restype = None

    lib.fc_field_create.argtypes = [
        c_i32, c_i32, c_i64,
        c_vp, c_vp, c_vp, c_i32,
        c_vp, c_vp, c_i32, c_i32,
        c_vp, c_vp, c_i32,
        c_f64, c_f64, c_i32, c_i64, c_i32, c_i32, c_i32,
    ]
    lib.fc_field_create.restype = c_i32

    lib.fc_field_free.argtypes = [c_i32]
    lib.fc_field_free.restype = c_i32

    lib.fc_field_get_nobj.argtypes = [c_i32]
    lib.fc_field_get_nobj.restype = c_i64

    lib.fc_field_get_size.argtypes = [c_i32]
    lib.fc_field_get_size.restype = c_f64

    lib.fc_field_get_ntoplevel.argtypes = [c_i32]
    lib.fc_field_get_ntoplevel.restype = c_i64

    lib.fc_field_count_near.argtypes = [c_i32, c_f64, c_f64, c_f64, c_f64]
    lib.fc_field_count_near.restype = c_i64

    lib.fc_field_get_near.argtypes = [c_i32, c_f64, c_f64, c_f64, c_f64, c_vp, c_i64]
    lib.fc_field_get_near.restype = c_i32

    lib.fc_field_kmeans_init_tree.argtypes = [c_i32, c_vp, c_i32, c_i64]
    lib.fc_field_kmeans_init_tree.restype = c_i32

    lib.fc_field_kmeans_init_rand.argtypes = [c_i32, c_vp, c_i32, c_i64]
    lib.fc_field_kmeans_init_rand.restype = c_i32

    lib.fc_field_kmeans_init_kmpp.argtypes = [c_i32, c_vp, c_i32, c_i64]
    lib.fc_field_kmeans_init_kmpp.restype = c_i32

    lib.fc_field_kmeans_run.argtypes = [c_i32, c_vp, c_i32, c_i32, c_f64, c_i32]
    lib.fc_field_kmeans_run.restype = c_i32

    lib.fc_field_kmeans_assign.argtypes = [c_i32, c_vp, c_i32, c_vp, c_i64]
    lib.fc_field_kmeans_assign.restype = c_i32

    lib.fc_corr2_process_auto.argtypes = [
        c_i32, c_i32,
        c_f64, c_f64, c_i32, c_f64, c_f64, c_f64,
        c_f64, c_f64, c_f64, c_f64, c_f64,
        c_i32, c_i32, c_i32,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
    ]
    lib.fc_corr2_process_auto.restype = c_i32

    lib.fc_corr2_process_cross.argtypes = [
        c_i32, c_i32, c_i32,
        c_f64, c_f64, c_i32, c_f64, c_f64, c_f64,
        c_f64, c_f64, c_f64, c_f64, c_f64,
        c_i32, c_i32, c_i32, c_i32,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
    ]
    lib.fc_corr2_process_cross.restype = c_i32

    lib.fc_corr2_trivially_zero.argtypes = [
        c_i32,
        c_f64, c_f64, c_i32, c_f64, c_f64, c_f64,
        c_f64, c_f64, c_f64, c_f64, c_f64,
        c_i32, c_i32,
        c_f64, c_f64, c_f64, c_f64,
        c_f64, c_f64, c_f64, c_f64,
    ]
    lib.fc_corr2_trivially_zero.restype = c_i32

    lib.fc_corr2_sample_pairs.argtypes = [
        c_i32, c_i32, c_i32,
        c_f64, c_f64, c_i32, c_f64, c_f64, c_f64,
        c_f64, c_f64, c_f64, c_f64, c_f64,
        c_i32, c_i32, c_f64, c_f64, c_i32, c_i64,
        c_vp, c_vp, c_vp, c_i64,
    ]
    lib.fc_corr2_sample_pairs.restype = c_i64

    lib.fc_gpu_reset_stats.argtypes = []
    lib.fc_gpu_reset_stats.restype = None

    lib.fc_gpu_get_stats.argtypes = [c_vp, c_vp, c_vp, c_vp]
    lib.fc_gpu_get_stats.restype = None

    lib.fc_get_mp_k_clamp_count.argtypes = []
    lib.fc_get_mp_k_clamp_count.restype = c_i64

    lib.fc_reset_mp_k_clamp_count.argtypes = []
    lib.fc_reset_mp_k_clamp_count.restype = None

    corr3_geom = [
        c_f64, c_f64, c_i32, c_f64, c_f64, c_f64,
        c_f64, c_f64, c_i32, c_f64, c_f64,
        c_f64, c_f64, c_i32, c_f64, c_f64,
        c_f64, c_f64, c_f64, c_f64, c_f64,
    ]
    corr3_out = [c_vp] * 19

    lib.fc_corr3_process_auto.argtypes = (
        [c_i32, c_i32] + corr3_geom + [c_i32, c_i32, c_i32] + corr3_out
    )
    lib.fc_corr3_process_auto.restype = c_i32

    lib.fc_corr3_process_cross12.argtypes = (
        [c_i32, c_i32, c_i32, c_i32]
        + corr3_geom
        + [c_i32, c_i32, c_i32, c_i32, c_i32]
        + corr3_out
    )
    lib.fc_corr3_process_cross12.restype = c_i32

    lib.fc_corr3_process_cross21.argtypes = (
        [c_i32, c_i32, c_i32, c_i32]
        + corr3_geom
        + [c_i32, c_i32, c_i32, c_i32, c_i32]
        + corr3_out
    )
    lib.fc_corr3_process_cross21.restype = c_i32

    lib.fc_corr3_process_cross.argtypes = (
        [c_i32, c_i32, c_i32, c_i32]
        + corr3_geom
        + [c_i32, c_i32, c_i32, c_i32, c_i32, c_i32]
        + corr3_out
    )
    lib.fc_corr3_process_cross.restype = c_i32

    lib.fc_corr3_trivially_zero.argtypes = (
        [c_i32]
        + corr3_geom
        + [c_i32, c_i32]
        + [c_f64] * 12
        + [c_i32, c_i32]
    )
    lib.fc_corr3_trivially_zero.restype = c_i32

    return lib


def resolve_lib_path(
    device: str = "cpu",
    compiler: str = "gfortran",
    lib_path: str | os.PathLike[str] | None = None,
) -> Path:
    """Resolve the shared library path for the requested device/compiler."""
    if lib_path is not None:
        return Path(lib_path).resolve()

    root = Path(os.environ.get("FCORR_ROOT", str(_REPO_ROOT))).resolve()
    dev = device.strip().lower()
    comp = compiler.strip().lower()

    if dev == "cpu":
        if comp == "gfortran":
            return root / "build" / "libfcorr_cpu_gfortran.so"
        if comp == "nvfortran":
            return root / "build" / "libfcorr_cpu_nvfortran.so"
        raise ValueError(f"Unsupported compiler {compiler!r}; expected 'gfortran' or 'nvfortran'.")
    if dev == "gpu":
        return root / "build" / "libfcorr_gpu.so"
    if dev == "stdpar":
        return root / "build" / "libfcorr_stdpar.so"
    raise ValueError(f"Unsupported device {device!r}; expected 'cpu', 'gpu', or 'stdpar'.")


class _FcorrMetaPathFinder(importlib.abc.MetaPathFinder):
    """Intercepts `treecorr._treecorr` imports with fcorr's ctypes wrapper module."""

    def find_spec(self, fullname, path, target=None):
        if fullname != _TARGET_FULLNAME:
            return None
        return importlib.util.spec_from_file_location(fullname, str(_TREECORR_PY_PATH))


def _rebind_loaded_treecorr(new_mod: Any) -> None:
    """Update `_treecorr` and `_builder` bindings on already-imported treecorr modules."""
    pkg = sys.modules.get("treecorr")
    if pkg is None:
        return
    pkg._treecorr = new_mod
    pkg.lib_file = os.path.abspath(new_mod.__file__)

    for name, mod in list(sys.modules.items()):
        if not name.startswith("treecorr.") or mod is None:
            continue
        if hasattr(mod, "_treecorr"):
            setattr(mod, "_treecorr", new_mod)
        for attr_name in dir(mod):
            val = getattr(mod, attr_name, None)
            builder = getattr(val, "_builder", None)
            if builder is not None and hasattr(new_mod, builder.__name__):
                setattr(val, "_builder", getattr(new_mod, builder.__name__))


def install(
    device: str = "cpu",
    compiler: str = "gfortran",
    lib_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Install the fcorr `_treecorr` finder and load the requested shared library."""
    resolved = resolve_lib_path(device=device, compiler=compiler, lib_path=lib_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"fcorr shared library not found: {resolved}")

    lib = _configure_capi(ctypes.CDLL(str(resolved)))

    finder = _STATE["finder"]
    if finder is None:
        finder = _FcorrMetaPathFinder()
        _STATE["finder"] = finder
    if finder not in sys.meta_path:
        sys.meta_path.insert(0, finder)

    _STATE.update(
        {
            "active": True,
            "device": device.strip().lower(),
            "compiler": compiler.strip().lower(),
            "lib_path": str(resolved),
            "lib": lib,
        }
    )

    # If treecorr._treecorr was already imported (e.g. native .so), replace cleanly.
    if _TARGET_FULLNAME in sys.modules:
        del sys.modules[_TARGET_FULLNAME]
        new_mod = importlib.import_module(_TARGET_FULLNAME)
        _rebind_loaded_treecorr(new_mod)

    return active_backend()  # type: ignore[return-value]


def uninstall() -> None:
    """Remove the fcorr import hook and restore native `treecorr._treecorr` if loaded."""
    finder = _STATE["finder"]
    if finder is not None:
        sys.meta_path[:] = [f for f in sys.meta_path if f is not finder]

    _STATE.update(
        {
            "active": False,
            "device": None,
            "compiler": None,
            "lib_path": None,
            "lib": None,
        }
    )

    if _TARGET_FULLNAME in sys.modules:
        del sys.modules[_TARGET_FULLNAME]
    if "treecorr" in sys.modules:
        native_mod = importlib.import_module(_TARGET_FULLNAME)
        _rebind_loaded_treecorr(native_mod)


def active_backend() -> dict[str, str] | None:
    """Return metadata for the currently active backend, or None if inactive."""
    if not _STATE["active"]:
        return None
    return {
        "device": _STATE["device"],
        "compiler": _STATE["compiler"],
        "lib_path": _STATE["lib_path"],
    }


def get_lib() -> ctypes.CDLL:
    """Return the loaded ctypes library handle, raising if backend is not active."""
    lib = _STATE.get("lib")
    if lib is None or not _STATE["active"]:
        raise RuntimeError("fcorr backend is not installed; call fcorr.install() first.")
    return lib
