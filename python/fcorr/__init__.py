"""fcorr Python package exposing TreeCorr backend installation hooks."""

__version__ = "1.1.0"

from fcorr.backend import (
    active_backend,
    get_gpu_deterministic,
    get_gpu_precision,
    get_lib,
    install,
    release_gpu_scratch,
    resolve_lib_path,
    set_gpu_deterministic,
    set_gpu_precision,
    uninstall,
)

__all__ = [
    "__version__",
    "install",
    "uninstall",
    "active_backend",
    "get_lib",
    "resolve_lib_path",
    "set_gpu_precision",
    "get_gpu_precision",
    "set_gpu_deterministic",
    "get_gpu_deterministic",
    "release_gpu_scratch",
]
