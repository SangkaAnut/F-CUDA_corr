"""Deterministic synthetic catalogue generator for fcorr oracle & tests."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def make_catalog(
    *,
    coords: str,
    n: int,
    seed: int,
    kind: str = "standard",
    weights: str = "random",
    dtype_letters: str = "G",
    box: float = 10.0,
    patch_deg: float = 10.0,
    r_range: tuple[float, float] = (100.0, 200.0),
    bin_edges_info: dict[str, Any] | None = None,
    npatch: int = 0,
) -> dict[str, Any]:
    """Generate a deterministic float64 catalogue dictionary.

    For `coords == 'spherical'`, returns `ra`, `dec` (radians) so the caller can
    invoke `GenerateXYZ` (glibc sincos) identically to TreeCorr.
    For `coords == 'flat'`, returns `x`, `y`.
    For `coords == '3d'`, returns `x`, `y`, `z`.
    """
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    out: dict[str, Any] = {"coords": coords, "n": int(n)}

    if coords == "flat":
        if kind == "bin_edges" and bin_edges_info is not None:
            x, y = _make_flat_bin_edges(rng, n, bin_edges_info)
        else:
            x = rng.uniform(0.0, box, size=n)
            y = rng.uniform(0.0, box, size=n)
            if kind == "duplicates" and n >= 20:
                n_dup = max(4, n // 10)
                src = rng.integers(0, n - n_dup, size=n_dup)
                x[-n_dup:] = x[src]
                y[-n_dup:] = y[src]
        out["x"] = np.ascontiguousarray(x, dtype=np.float64)
        out["y"] = np.ascontiguousarray(y, dtype=np.float64)

    elif coords == "spherical":
        width = math.radians(patch_deg)
        ra0 = 0.5
        dec0 = -0.5 * width
        if kind == "spherical_edge":
            # Span RA wrap 0/2pi, include poles, and include antipodal pairs
            n_special = min(64, max(8, n // 20))
            n_bulk = n - n_special
            ra_bulk = np.mod(rng.uniform(-0.5 * width, 0.5 * width, size=n_bulk), 2.0 * math.pi)
            smin, smax = math.sin(dec0), math.sin(dec0 + width)
            dec_bulk = np.arcsin(rng.uniform(smin, smax, size=n_bulk))
            ra_sp = np.empty(n_special, dtype=np.float64)
            dec_sp = np.empty(n_special, dtype=np.float64)
            for idx in range(n_special):
                mode = idx % 4
                if mode == 0:
                    # Near north/south pole
                    ra_sp[idx] = rng.uniform(0.0, 2.0 * math.pi)
                    dec_sp[idx] = (0.5 * math.pi - 1e-6) if (idx % 8 == 0) else (-0.5 * math.pi + 1e-6)
                elif mode == 1:
                    # Straddling RA=0 / 2pi
                    ra_sp[idx] = 1e-7 if (idx % 8 == 1) else (2.0 * math.pi - 1e-7)
                    dec_sp[idx] = rng.uniform(-0.1, 0.1)
                elif mode == 2:
                    # Exact pole
                    ra_sp[idx] = 0.0
                    dec_sp[idx] = 0.5 * math.pi if (idx % 8 == 2) else -0.5 * math.pi
                else:
                    # Antipodal to previous or random point
                    ra_sp[idx] = (ra_bulk[idx % n_bulk] + math.pi) % (2.0 * math.pi)
                    dec_sp[idx] = -dec_bulk[idx % n_bulk]
            ra = np.concatenate([ra_bulk, ra_sp])
            dec = np.concatenate([dec_bulk, dec_sp])
        elif kind == "bin_edges" and bin_edges_info is not None:
            ra, dec = _make_spherical_bin_edges(rng, n, bin_edges_info)
        else:
            ra = rng.uniform(ra0, ra0 + width, size=n)
            smin, smax = math.sin(dec0), math.sin(dec0 + width)
            dec = np.arcsin(rng.uniform(smin, smax, size=n))
            if kind == "duplicates" and n >= 20:
                n_dup = max(4, n // 10)
                src = rng.integers(0, n - n_dup, size=n_dup)
                ra[-n_dup:] = ra[src]
                dec[-n_dup:] = dec[src]
        out["ra"] = np.ascontiguousarray(ra, dtype=np.float64)
        out["dec"] = np.ascontiguousarray(dec, dtype=np.float64)

    elif coords == "3d":
        if kind == "periodic_box":
            x = rng.uniform(0.0, box, size=n)
            y = rng.uniform(0.0, box, size=n)
            z = rng.uniform(0.0, box, size=n)
        else:
            width = math.radians(patch_deg)
            ra = rng.uniform(0.3, 0.3 + width, size=n)
            smin, smax = math.sin(-0.5 * width), math.sin(0.5 * width)
            dec = np.arcsin(rng.uniform(smin, smax, size=n))
            r = rng.uniform(r_range[0], r_range[1], size=n)
            cdec = np.cos(dec)
            x = r * cdec * np.cos(ra)
            y = r * cdec * np.sin(ra)
            z = r * np.sin(dec)
            if kind == "duplicates" and n >= 20:
                n_dup = max(4, n // 10)
                src = rng.integers(0, n - n_dup, size=n_dup)
                x[-n_dup:] = x[src]
                y[-n_dup:] = y[src]
                z[-n_dup:] = z[src]
        out["x"] = np.ascontiguousarray(x, dtype=np.float64)
        out["y"] = np.ascontiguousarray(y, dtype=np.float64)
        out["z"] = np.ascontiguousarray(z, dtype=np.float64)
    else:
        raise ValueError(f"Unknown coords={coords}")

    # Weights
    if weights == "unit":
        w = np.ones(n, dtype=np.float64)
        wpos = np.array([], dtype=np.float64)
    elif weights == "random":
        w = rng.uniform(0.2, 2.0, size=n)
        wpos = np.array([], dtype=np.float64)
    elif weights == "some_zero":
        w = rng.uniform(0.2, 2.0, size=n)
        mask = rng.random(n) < 0.12
        w[mask] = 0.0
        wpos = np.array([], dtype=np.float64)
    elif weights == "distinct_wpos":
        w = rng.uniform(0.2, 2.0, size=n)
        wpos = rng.uniform(0.4, 1.8, size=n)
    else:
        raise ValueError(f"Unknown weights={weights}")

    out["w"] = np.ascontiguousarray(w, dtype=np.float64)
    out["wpos"] = np.ascontiguousarray(wpos, dtype=np.float64)

    # Field values (always generate requested letters deterministically)
    need = set(dtype_letters)
    if "K" in need:
        out["k"] = np.ascontiguousarray(rng.normal(0.0, 0.15, size=n), dtype=np.float64)
    if need & {"Z", "V", "G", "T", "Q"}:
        out["z1"] = np.ascontiguousarray(rng.normal(0.0, 0.2, size=n), dtype=np.float64)
        out["z2"] = np.ascontiguousarray(rng.normal(0.0, 0.2, size=n), dtype=np.float64)

    if npatch > 0:
        idx = rng.choice(n, size=npatch, replace=False)
        if coords == "flat":
            centers = np.column_stack([out["x"][idx], out["y"][idx]])
        elif coords == "3d":
            centers = np.column_stack([out["x"][idx], out["y"][idx], out["z"][idx]])
        else:
            cdec = np.cos(out["dec"][idx])
            centers = np.column_stack([
                cdec * np.cos(out["ra"][idx]),
                cdec * np.sin(out["ra"][idx]),
                np.sin(out["dec"][idx]),
            ])
        out["patch_centers"] = np.ascontiguousarray(centers, dtype=np.float64)

    return out


def _make_flat_bin_edges(
    rng: np.random.Generator, n: int, info: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Place pairs near nominal bin edges in flat space, plus bulk points."""
    min_sep = float(info["min_sep"])
    max_sep = float(info["max_sep"])
    nbins = int(info["nbins"])
    bin_type = info.get("bin_type", "Log")
    n_pairs = min(n // 4, nbins * 6)
    x = rng.uniform(0.0, max_sep * 2.0, size=n)
    y = rng.uniform(0.0, max_sep * 2.0, size=n)
    if bin_type == "Log":
        edges = np.geomspace(min_sep, max_sep, nbins + 1)
    else:
        edges = np.linspace(min_sep, max_sep, nbins + 1)
    for k in range(n_pairs):
        edge = edges[k % len(edges)]
        # Perturb slightly across +/- 1e-13 relative around edge
        delta = edge * (1.0 + rng.choice([-1e-13, 0.0, 1e-13]))
        ang = rng.uniform(0.0, 2.0 * math.pi)
        i1 = 2 * k
        i2 = 2 * k + 1
        x[i2] = x[i1] + delta * math.cos(ang)
        y[i2] = y[i1] + delta * math.sin(ang)
    return x, y


def _make_spherical_bin_edges(
    rng: np.random.Generator, n: int, info: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Place pairs near nominal angular bin edges on the sphere."""
    min_sep = float(info["min_sep"])
    max_sep = float(info["max_sep"])
    nbins = int(info["nbins"])
    bin_type = info.get("bin_type", "Log")
    width = max_sep * 2.0
    ra = rng.uniform(0.5, 0.5 + width, size=n)
    dec = rng.uniform(-0.5 * width, 0.5 * width, size=n)
    if bin_type == "Log":
        edges = np.geomspace(min_sep, max_sep, nbins + 1)
    else:
        edges = np.linspace(min_sep, max_sep, nbins + 1)
    n_pairs = min(n // 4, nbins * 6)
    for k in range(n_pairs):
        edge = edges[k % len(edges)]
        delta = edge * (1.0 + rng.choice([-1e-13, 0.0, 1e-13]))
        i1 = 2 * k
        i2 = 2 * k + 1
        # Equator-adjacent pair with exact RA difference = delta
        dec[i1] = 0.0
        dec[i2] = 0.0
        ra[i2] = ra[i1] + delta
    return ra, dec
