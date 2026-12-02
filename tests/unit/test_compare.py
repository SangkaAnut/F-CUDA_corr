"""Unit tests (positive & negative controls) for tests/compare.py and tie_check_q128."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compare import (
    compare_case,
    is_boundary_tie_radial,
    is_boundary_tie_twod,
    load_tie_lib,
)


def _write_case(path: Path, **overrides) -> None:
    base = {
        "xi0": np.array([1.0, 2.0, -0.5], dtype=np.float64),
        "xi1": np.array([1e-17, -2e-17, 5e-18], dtype=np.float64),
        "xi2": np.array([0.4, 0.2, 0.1], dtype=np.float64),
        "xi3": np.array([0.05, -0.02, 0.01], dtype=np.float64),
        "meanr": np.array([1.5, 3.0, 6.0], dtype=np.float64),
        "meanlogr": np.array([0.4, 1.1, 1.8], dtype=np.float64),
        "weight": np.array([10.0, 20.0, 30.0], dtype=np.float64),
        "npairs": np.array([100.0, 200.0, 300.0], dtype=np.float64),
        "field1_nobj": np.int64(500),
        "field1_size": np.float64(1.25),
        "field1_ntop": np.int64(8),
        "field2_nobj": np.int64(500),
        "field2_size": np.float64(1.25),
        "field2_ntop": np.int64(8),
        "min_sep_nat": np.float64(1.0),
        "max_sep_nat": np.float64(8.0),
        "bin_size_nat": np.float64(math.log(8.0) / 3.0),
        "nbins_total": np.int64(3),
        "nbins_1d": np.int64(3),
        "pair_type": np.array("GG"),
        "bin_type": np.array("Log"),
        "kind": np.array("auto"),
    }
    base.update(overrides)
    np.savez(path, **base)


def test_exact_match_passes(tmp_path: Path) -> None:
    ref = tmp_path / "ref.npz"
    cand = tmp_path / "cand.npz"
    _write_case(ref)
    _write_case(cand)
    res = compare_case(ref, cand, rtol=1e-12, max_ties=0, max_tie_frac=1e-9, tie_records=None, tie_lib=None)
    assert res["pass"]
    assert res["max_rel_err"] == 0.0


def test_xi_perturbation_fails(tmp_path: Path) -> None:
    ref = tmp_path / "ref.npz"
    cand = tmp_path / "cand.npz"
    _write_case(ref)
    _write_case(cand, xi0=np.array([1.0, 2.0 + 4.0e-12, -0.5], dtype=np.float64))
    res = compare_case(ref, cand, rtol=1e-12, max_ties=0, max_tie_frac=1e-9, tie_records=None, tie_lib=None)
    assert not res["pass"]
    assert any("xi0" in e for e in res["errors"])


def test_auto_xip_im_uses_real_scale(tmp_path: Path) -> None:
    ref = tmp_path / "ref.npz"
    cand = tmp_path / "cand.npz"
    _write_case(ref)
    # 5e-13 absolute shift on auto xip_im (~0) is <= 1e-12 * max|xi0|=2.0 -> should PASS
    _write_case(cand, xi1=np.array([1e-17 + 5e-13, -2e-17, 5e-18], dtype=np.float64))
    res = compare_case(ref, cand, rtol=1e-12, max_ties=0, max_tie_frac=1e-9, tie_records=None, tie_lib=None)
    assert res["pass"]

    # 3e-12 absolute shift exceeds 1e-12 * 2.0 -> should FAIL
    _write_case(cand, xi1=np.array([1e-17 + 3e-12, -2e-17, 5e-18], dtype=np.float64))
    res2 = compare_case(ref, cand, rtol=1e-12, max_ties=0, max_tie_frac=1e-9, tie_records=None, tie_lib=None)
    assert not res2["pass"]


def test_npairs_mismatch_fails_when_max_ties_zero(tmp_path: Path) -> None:
    ref = tmp_path / "ref.npz"
    cand = tmp_path / "cand.npz"
    _write_case(ref)
    _write_case(cand, npairs=np.array([99.0, 201.0, 300.0], dtype=np.float64))
    res = compare_case(ref, cand, rtol=1e-12, max_ties=0, max_tie_frac=1e-9, tie_records=None, tie_lib=None)
    assert not res["pass"]
    assert any("npairs" in e for e in res["errors"])


def test_q128_tie_helper() -> None:
    lib = load_tie_lib()
    assert lib is not None, "build/libtie_check_q128.so must be compiled"
    min_sep = 1.0
    max_sep = 8.0
    nbins = 3
    bin_size = math.log(8.0) / 3.0
    # Exact edge between bin 0 and bin 1: r = 2.0 => rsq = 4.0
    edge_rsq = 4.0
    ulp = math.ulp(edge_rsq)
    assert is_boundary_tie_radial(lib, edge_rsq + 2.0 * ulp, min_sep, max_sep, nbins, bin_size, True)
    assert not is_boundary_tie_radial(lib, edge_rsq + 100.0 * ulp, min_sep, max_sep, nbins, bin_size, True)
    assert not is_boundary_tie_radial(lib, 2.5, min_sep, max_sep, nbins, bin_size, True)

    # Linear edge at r = 3.0 => rsq = 9.0
    lin_bs = (8.0 - 1.0) / 7.0
    assert is_boundary_tie_radial(lib, 9.0 - 2.0 * math.ulp(9.0), 1.0, 8.0, 7, lin_bs, False)
    assert not is_boundary_tie_radial(lib, 9.0 - 100.0 * math.ulp(9.0), 1.0, 8.0, 7, lin_bs, False)

    # TwoD edge at dx = 0.0 with max_sep = 4.0, nbins_1d = 4, bin_size = 2.0
    assert is_boundary_tie_twod(lib, 2.0, 1.5, 0.2, 4.0, 4, 2.0)
    assert not is_boundary_tie_twod(lib, 1.5, 1.5, 0.2, 4.0, 4, 2.0)
