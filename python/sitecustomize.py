"""Optional startup hook activating fcorr when FCORR_BACKEND is set to cpu, gpu, or stdpar.

FCORR_GPU_PRECISION / FCORR_GPU_DETERMINISTIC are resolved by fcorr.install() itself: invalid
values emit a RuntimeWarning and fall back to 'fp64' / False, so a typo never silently disables
the requested backend. Any other installation failure is reported as a RuntimeWarning stating
that native TreeCorr is being used.
"""

import os
import warnings

_backend = os.environ.get("FCORR_BACKEND", "").strip().lower()
if _backend in ("cpu", "gpu", "stdpar"):
    _compiler = os.environ.get("FCORR_COMPILER", "gfortran").strip().lower() or "gfortran"
    if _backend == "cpu" and _compiler not in ("gfortran", "nvfortran"):
        warnings.warn(
            f"Ignoring invalid FCORR_COMPILER={_compiler!r}; expected 'gfortran' or 'nvfortran'. "
            "Falling back to 'gfortran'.",
            RuntimeWarning,
        )
        _compiler = "gfortran"
    _lib_path = os.environ.get("FCORR_LIB_PATH") or None
    try:
        import fcorr

        fcorr.install(device=_backend, compiler=_compiler, lib_path=_lib_path)
    except Exception as _exc:  # noqa: BLE001 - startup hook must never die silently
        warnings.warn(
            f"FCORR_BACKEND={_backend!r} requested but fcorr could not be installed "
            f"({type(_exc).__name__}: {_exc}); native TreeCorr will be used instead.",
            RuntimeWarning,
        )
elif _backend not in ("", "native"):
    warnings.warn(
        f"Ignoring unknown FCORR_BACKEND={_backend!r}; expected 'cpu', 'gpu', 'stdpar' or "
        "'native'. Native TreeCorr will be used.",
        RuntimeWarning,
    )
