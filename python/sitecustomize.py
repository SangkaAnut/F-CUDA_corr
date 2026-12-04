"""Optional startup hook activating fcorr when FCORR_BACKEND is set to cpu, gpu, or stdpar."""

import os

_backend = os.environ.get("FCORR_BACKEND", "").strip().lower()
if _backend in ("cpu", "gpu", "stdpar"):
    import fcorr

    _compiler = os.environ.get("FCORR_COMPILER", "gfortran").strip().lower() or "gfortran"
    _lib_path = os.environ.get("FCORR_LIB_PATH") or None
    fcorr.install(device=_backend, compiler=_compiler, lib_path=_lib_path)
