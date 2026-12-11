"""Dynamic loader and importlib hook swapping `treecorr._treecorr` to fcorr."""

from __future__ import annotations

import ctypes
import importlib
import importlib.abc
import importlib.util
import os
import sys
import warnings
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
    "precision": "fp64",
    "deterministic": False,
}


# Optional C-API symbols added in P12; older shared libraries may lack them.
_OPTIONAL_GPU_SYMBOLS = (
    "fc_set_gpu_precision",
    "fc_get_gpu_precision",
    "fc_set_gpu_deterministic",
    "fc_get_gpu_deterministic",
    "fc_gpu_release_scratch",
)

_TRUE_STRINGS = ("1", "true", "yes", "on", "t")
_FALSE_STRINGS = ("0", "false", "no", "off", "f")


def _parse_precision(val: str) -> tuple[str, int]:
    norm = str(val).strip().lower()
    if norm == "fp64":
        return "fp64", 0
    if norm == "fp32":
        return "fp32", 1
    raise ValueError(f"Unsupported GPU precision {val!r}; expected 'fp64' or 'fp32'.")


def _parse_bool_env(val: str) -> bool:
    """Strictly parse a boolean string (case-insensitive, whitespace-trimmed)."""
    norm = str(val).strip().lower()
    if norm in _TRUE_STRINGS:
        return True
    if norm in _FALSE_STRINGS:
        return False
    raise ValueError(
        f"Unsupported boolean flag {val!r}; expected one of 1/true/yes/on/t or 0/false/no/off/f."
    )


def _coerce_deterministic(flag: Any) -> bool:
    """Explicit Python argument: strings are parsed strictly (ValueError), others via bool()."""
    if isinstance(flag, str):
        return _parse_bool_env(flag)
    return bool(flag)


def _resolve_precision(precision: str | None) -> tuple[str, int]:
    """Explicit argument raises on bad values; FCORR_GPU_PRECISION warns and falls back to fp64."""
    if precision is not None:
        return _parse_precision(precision)
    env_val = os.environ.get("FCORR_GPU_PRECISION")
    if env_val is None or not env_val.strip():
        return "fp64", 0
    try:
        return _parse_precision(env_val)
    except ValueError as exc:
        warnings.warn(
            f"Ignoring invalid FCORR_GPU_PRECISION={env_val!r} ({exc}); falling back to 'fp64'.",
            RuntimeWarning,
            stacklevel=3,
        )
        return "fp64", 0


def _resolve_deterministic(deterministic: Any) -> bool:
    """Explicit argument raises on bad strings; FCORR_GPU_DETERMINISTIC warns and falls back."""
    if deterministic is not None:
        return _coerce_deterministic(deterministic)
    env_val = os.environ.get("FCORR_GPU_DETERMINISTIC")
    if env_val is None or not env_val.strip():
        return False
    try:
        return _parse_bool_env(env_val)
    except ValueError as exc:
        warnings.warn(
            f"Ignoring invalid FCORR_GPU_DETERMINISTIC={env_val!r} ({exc}); falling back to False.",
            RuntimeWarning,
            stacklevel=3,
        )
        return False


def _require_symbol(lib: ctypes.CDLL, name: str, purpose: str) -> Any:
    """Return lib.<name>, raising a clear RuntimeError on libraries built before it existed."""
    if not hasattr(lib, name):
        raise RuntimeError(
            f"The loaded fcorr library ({getattr(lib, '_name', '?')}) does not export {name}; "
            f"{purpose} requires a library rebuilt from the current sources (make clean && make)."
        )
    return getattr(lib, name)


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

    # P12 GPU controls are optional so that older/stale libraries still load (Finding #13).
    if hasattr(lib, "fc_set_gpu_precision"):
        lib.fc_set_gpu_precision.argtypes = [c_i32]
        lib.fc_set_gpu_precision.restype = None

    if hasattr(lib, "fc_get_gpu_precision"):
        lib.fc_get_gpu_precision.argtypes = []
        lib.fc_get_gpu_precision.restype = c_i32

    if hasattr(lib, "fc_set_gpu_deterministic"):
        lib.fc_set_gpu_deterministic.argtypes = [c_i32]
        lib.fc_set_gpu_deterministic.restype = None

    if hasattr(lib, "fc_get_gpu_deterministic"):
        lib.fc_get_gpu_deterministic.argtypes = []
        lib.fc_get_gpu_deterministic.restype = c_i32

    if hasattr(lib, "fc_gpu_release_scratch"):
        lib.fc_gpu_release_scratch.argtypes = []
        lib.fc_gpu_release_scratch.restype = None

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

    dev = device.strip().lower()
    comp = compiler.strip().lower()

    if dev == "cpu":
        if comp in ("gfortran", "ifx", "flang"):
            filename = "libfcorr_cpu_gfortran.so"
        elif comp == "nvfortran":
            filename = "libfcorr_cpu_nvfortran.so"
        else:
            raise ValueError(
                f"Unsupported compiler {compiler!r}; expected 'gfortran', 'ifx', 'flang', or 'nvfortran'."
            )
    elif dev == "gpu":
        filename = "libfcorr_gpu.so"
    elif dev == "stdpar":
        filename = "libfcorr_stdpar.so"
    else:
        raise ValueError(f"Unsupported device {device!r}; expected 'cpu', 'gpu', or 'stdpar'.")

    env_root = os.environ.get("FCORR_ROOT")
    if env_root:
        return Path(env_root).resolve() / "build" / filename

    candidates = (
        _REPO_ROOT / "build" / filename,
        Path(__file__).resolve().parent / "_libs" / filename,
        Path(sys.prefix).resolve() / "lib" / filename,
    )
    for cand in candidates:
        if cand.is_file():
            return cand

    return _REPO_ROOT / "build" / filename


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
    precision: str | None = None,
    deterministic: bool | None = None,
) -> dict[str, Any]:
    """Install the fcorr `_treecorr` finder and load the requested shared library.

    Explicit invalid ``precision``/``deterministic`` arguments raise ValueError. When they are
    None, FCORR_GPU_PRECISION / FCORR_GPU_DETERMINISTIC are read from the environment; invalid
    environment values emit a RuntimeWarning and fall back to 'fp64' / False.
    """
    prec_name, prec_code = _resolve_precision(precision)
    det_flag = _resolve_deterministic(deterministic)

    resolved = resolve_lib_path(device=device, compiler=compiler, lib_path=lib_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"fcorr shared library not found: {resolved}")

    lib = _configure_capi(ctypes.CDLL(str(resolved)))
    # Older libraries lack the GPU control symbols: defaults (fp64, non-deterministic) are their
    # only behaviour, so skip silently; non-default requests fail loudly instead of being ignored.
    if hasattr(lib, "fc_set_gpu_precision"):
        lib.fc_set_gpu_precision(prec_code)
    elif prec_code != 0:
        _require_symbol(lib, "fc_set_gpu_precision", f"precision={prec_name!r}")
    if hasattr(lib, "fc_set_gpu_deterministic"):
        lib.fc_set_gpu_deterministic(1 if det_flag else 0)
    elif det_flag:
        _require_symbol(lib, "fc_set_gpu_deterministic", "deterministic=True")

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
            "precision": prec_name,
            "deterministic": det_flag,
        }
    )

    # If treecorr._treecorr was already imported (e.g. native .so), replace cleanly.
    if _TARGET_FULLNAME in sys.modules:
        del sys.modules[_TARGET_FULLNAME]
        new_mod = importlib.import_module(_TARGET_FULLNAME)
        _rebind_loaded_treecorr(new_mod)

    return active_backend()  # type: ignore[return-value]


def uninstall() -> None:
    """Remove the fcorr import hook and restore native `treecorr._treecorr` if loaded.

    Also releases the loaded library's retained GPU scratch VRAM and CUDA events. Fields that are
    still alive keep a reference to their library and free their handles when collected.
    """
    lib = _STATE.get("lib")
    if lib is not None and hasattr(lib, "fc_gpu_release_scratch"):
        lib.fc_gpu_release_scratch()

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
            "precision": "fp64",
            "deterministic": False,
        }
    )

    if _TARGET_FULLNAME in sys.modules:
        del sys.modules[_TARGET_FULLNAME]
    if "treecorr" in sys.modules:
        native_mod = importlib.import_module(_TARGET_FULLNAME)
        _rebind_loaded_treecorr(native_mod)


def active_backend() -> dict[str, Any] | None:
    """Return metadata for the currently active backend, or None if inactive."""
    if not _STATE["active"]:
        return None
    return {
        "device": _STATE["device"],
        "compiler": _STATE["compiler"],
        "lib_path": _STATE["lib_path"],
        "precision": _STATE["precision"],
        "deterministic": _STATE["deterministic"],
    }


def set_gpu_precision(precision: str) -> str:
    """Set GPU precision mode ('fp64' default or 'fp32' fast) on the active backend."""
    prec_name, prec_code = _parse_precision(precision)
    fn = _require_symbol(get_lib(), "fc_set_gpu_precision", "set_gpu_precision()")
    fn(prec_code)
    _STATE["precision"] = prec_name
    return prec_name


def get_gpu_precision() -> str:
    """Return active GPU precision mode ('fp64' or 'fp32')."""
    fn = _require_symbol(get_lib(), "fc_get_gpu_precision", "get_gpu_precision()")
    code = int(fn())
    prec_name = "fp32" if code == 1 else "fp64"
    _STATE["precision"] = prec_name
    return prec_name


def set_gpu_deterministic(flag: bool) -> bool:
    """Enable/disable atomic-free bitwise-reproducible GPU kernels (2-point and 3-point).

    Strings are parsed strictly (1/true/yes/on/t, 0/false/no/off/f) and raise ValueError
    otherwise; other values are converted with bool().
    """
    det_flag = _coerce_deterministic(flag)
    fn = _require_symbol(get_lib(), "fc_set_gpu_deterministic", "set_gpu_deterministic()")
    fn(1 if det_flag else 0)
    _STATE["deterministic"] = det_flag
    return det_flag


def get_gpu_deterministic() -> bool:
    """Return whether atomic-free bitwise-reproducible GPU mode is enabled."""
    fn = _require_symbol(get_lib(), "fc_get_gpu_deterministic", "get_gpu_deterministic()")
    det_flag = bool(int(fn()))
    _STATE["deterministic"] = det_flag
    return det_flag


def release_gpu_scratch() -> bool:
    """Release retained GPU scratch VRAM and CUDA events of the loaded library.

    Safe no-op (returns False) when fcorr is not installed or the loaded library predates
    fc_gpu_release_scratch; CPU/stdpar libraries export it as a no-op. Returns True if called.
    """
    lib = _STATE.get("lib")
    if lib is None or not hasattr(lib, "fc_gpu_release_scratch"):
        return False
    lib.fc_gpu_release_scratch()
    return True


def get_lib() -> ctypes.CDLL:
    """Return the loaded ctypes library handle, raising if backend is not active."""
    lib = _STATE.get("lib")
    if lib is None or not _STATE["active"]:
        raise RuntimeError("fcorr backend is not installed; call fcorr.install() first.")
    return lib
