"""Unit tests for 3-point fcorr Python backend wiring."""

from __future__ import annotations

import numpy as np
import pytest

import fcorr

_HAS_GPU = fcorr.resolve_lib_path(device="gpu").is_file()


def _run_corr3_smoke(device: str, compiler: str = "gfortran") -> None:
    if device == "gpu":
        fcorr.install(device="gpu")
    else:
        fcorr.install(device="cpu", compiler=compiler)
    try:
        import treecorr

        rng = np.random.default_rng(12345)
        n = 60
        x = rng.uniform(0.0, 10.0, size=n)
        y = rng.uniform(0.0, 10.0, size=n)
        k = rng.normal(0.0, 0.5, size=n)
        g1 = rng.normal(0.0, 0.2, size=n)
        g2 = rng.normal(0.0, 0.2, size=n)
        cat = treecorr.Catalog(x=x, y=y, k=k, g1=g1, g2=g2)

        for bt in ("LogRUV", "LogSAS", "LogMultipole"):
            kw = dict(min_sep=0.5, max_sep=5.0, nbins=3, bin_type=bt)
            if bt == "LogRUV":
                kw.update(min_u=0.2, max_u=0.8, nubins=3, min_v=0.0, max_v=0.6, nvbins=3)
            elif bt == "LogSAS":
                kw.update(min_phi=0.0, max_phi=np.pi, nphi_bins=4)
            else:
                kw.update(max_n=3)

            nnn = treecorr.NNNCorrelation(**kw)
            nnn.process(cat)
            assert np.sum(nnn.ntri) > 0

            kkk = treecorr.KKKCorrelation(**kw)
            kkk.process(cat)
            assert np.sum(kkk.ntri) > 0

            ggg = treecorr.GGGCorrelation(**kw)
            ggg.process(cat)
            assert np.sum(ggg.ntri) > 0
    finally:
        fcorr.uninstall()


def test_corr3_end_to_end_cpu():
    _run_corr3_smoke("cpu", "gfortran")


@pytest.mark.skipif(not _HAS_GPU, reason="build/libfcorr_gpu.so not built")
def test_corr3_end_to_end_gpu():
    _run_corr3_smoke("gpu")
