"""Pytest hook activating the fcorr backend when running L2 TreeCorr suites."""

import os
import fcorr


def pytest_configure(config):
    """Ensure fcorr backend is installed during L2 test execution."""
    if fcorr.active_backend() is None:
        device = os.environ.get("FCORR_BACKEND", "cpu").strip().lower()
        if device == "native":
            return
        compiler = os.environ.get("FCORR_COMPILER", "gfortran").strip().lower()
        fcorr.install(device=device, compiler=compiler)
