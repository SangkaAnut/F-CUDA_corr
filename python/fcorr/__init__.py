"""fcorr Python package exposing TreeCorr backend installation hooks."""

from fcorr.backend import active_backend, get_lib, install, resolve_lib_path, uninstall

__all__ = [
    "install",
    "uninstall",
    "active_backend",
    "get_lib",
    "resolve_lib_path",
]
