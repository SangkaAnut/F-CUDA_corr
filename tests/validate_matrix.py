"""Validator for tests/matrix.yaml pairwise coverage and required slices."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path
from typing import Any

import yaml

COORDS = ["flat", "3d", "spherical"]
METRICS = ["Euclidean", "Arc", "Rperp", "OldRperp", "Rlens", "Periodic"]
BIN_TYPES = ["Log", "Linear", "TwoD"]
PAIR_TYPES = [
    "NN", "NK", "KK",
    "NZ", "KZ", "ZZ",
    "NV", "KV", "VV",
    "NG", "KG", "GG",
    "NT", "KT", "TT",
    "NQ", "KQ", "QQ",
]
MODES = [
    "exact_brute",
    "exact_zero_slop",
    "tree_0.1_0.1",
    "tree_0.5_0.1",
    "tree_1.0_0.1",
    "tree_1.0_0.05",
]
KINDS = ["auto", "cross"]
WEIGHTS = ["unit", "random", "some_zero"]
RPARS = ["none", "bounded"]
SPLIT_METHODS = ["mean", "median", "middle"]


def is_valid_combo(c: dict[str, Any]) -> tuple[bool, str]:
    coords = c["coords"]
    metric = c["metric"]
    bin_type = c["bin_type"]
    pt = c["pair_type"]
    kind = c["kind"]
    rpar = c["rpar"]

    if coords == "flat" and metric not in ("Euclidean", "Periodic"):
        return False, "flat only supports Euclidean/Periodic"
    if coords == "spherical" and metric not in ("Euclidean", "Arc"):
        return False, "spherical only supports Euclidean/Arc"
    if bin_type == "TwoD" and (coords != "flat" or metric != "Euclidean"):
        return False, "TwoD only valid with flat+Euclidean"
    if kind == "auto" and pt[0] != pt[1]:
        return False, "auto only valid when D1 == D2"
    if kind == "auto" and metric == "Rlens":
        return False, "Rlens is cross-only"
    if rpar == "bounded" and (coords != "3d" or metric not in ("Euclidean", "Rperp", "OldRperp", "Rlens")):
        return False, "bounded rpar only valid for 3d + Euclidean/Rperp/OldRperp/Rlens"
    if "min_top" not in c or "max_top" not in c:
        return False, "min_top and max_top must be explicitly pinned"
    return True, ""


def expected_valid_pairs() -> set[tuple[str, str, str, str]]:
    axes = {
        "coords": COORDS,
        "metric": METRICS,
        "bin_type": BIN_TYPES,
        "pair_type": PAIR_TYPES,
        "mode": MODES,
        "kind": KINDS,
        "weights": WEIGHTS,
        "rpar": RPARS,
        "split_method": SPLIT_METHODS,
    }
    valid_pairs: set[tuple[str, str, str, str]] = set()
    # Enumerate valid full assignments to determine reachable pairs
    # (fast enough: 3*6*3*18*6*2*3*2*3 = 209,952 combos, filtered ~50k)
    keys = list(axes.keys())
    for vals in itertools.product(*(axes[k] for k in keys)):
        rec = dict(zip(keys, vals))
        rec["min_top"] = 3
        rec["max_top"] = 10
        ok, _ = is_valid_combo(rec)
        if not ok:
            continue
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                valid_pairs.add((keys[i], str(rec[keys[i]]), keys[j], str(rec[keys[j]])))
    return valid_pairs


def validate(matrix_path: Path) -> int:
    data = yaml.safe_load(matrix_path.read_text())
    cases = data["cases"]
    seen_ids: set[str] = set()
    covered_pairs: set[tuple[str, str, str, str]] = set()
    axes_keys = ["coords", "metric", "bin_type", "pair_type", "mode", "kind", "weights", "rpar", "split_method"]

    kidspipe_seen: set[tuple[str, str, str, str]] = set()
    core_cosmo_count = 0
    stress_count = 0
    edge_count = 0

    for c in cases:
        cid = c["id"]
        if cid in seen_ids:
            print(f"ERROR: duplicate id {cid}")
            return 1
        seen_ids.add(cid)

        ok, msg = is_valid_combo(c)
        if not ok:
            print(f"ERROR: invalid case {cid}: {msg}")
            return 1

        if c["weights"] in WEIGHTS:
            for i in range(len(axes_keys)):
                for j in range(i + 1, len(axes_keys)):
                    k1, k2 = axes_keys[i], axes_keys[j]
                    covered_pairs.add((k1, str(c[k1]), k2, str(c[k2])))

        tags = set(c.get("tags", []))
        if "kidspipe" in tags:
            kidspipe_seen.add((c["metric"], c["pair_type"], c["mode"], c["kind"]))
            if "core_cosmology" not in tags:
                print(f"ERROR: kidspipe case {cid} missing core_cosmology tag")
                return 1
        if "core_cosmology" in tags:
            core_cosmo_count += 1
        if "stress" in tags:
            stress_count += 1
        if "edge" in tags:
            edge_count += 1

    req_pairs = expected_valid_pairs()
    missing_pairs = sorted(req_pairs - covered_pairs)
    if missing_pairs:
        print(f"ERROR: {len(missing_pairs)} valid pairwise combinations missing! First 15:")
        for p in missing_pairs[:15]:
            print("  ", p)
        return 1

    # Check full kidspipe slice:
    # spherical x {Euclidean, Arc} x Log x {GG, NG, NN, KK} x {exact_zero_slop, tree_0.1_0.1, tree_0.5_0.1, tree_1.0_0.1, tree_1.0_0.05}
    kp_modes = ["exact_zero_slop", "tree_0.1_0.1", "tree_0.5_0.1", "tree_1.0_0.1", "tree_1.0_0.05"]
    missing_kp = []
    for metric in ("Euclidean", "Arc"):
        for pt in ("GG", "NG", "NN", "KK"):
            kind = "cross" if pt == "NG" else "auto"
            for mode in kp_modes:
                if (metric, pt, mode, kind) not in kidspipe_seen:
                    missing_kp.append((metric, pt, mode, kind))
    if missing_kp:
        print(f"ERROR: missing kidspipe slice entries: {missing_kp}")
        return 1

    print(
        f"PASS: matrix valid. total_cases={len(cases)}, "
        f"pairwise_covered={len(req_pairs)}/{len(req_pairs)}, "
        f"kidspipe={len(kidspipe_seen)}, core_cosmology={core_cosmo_count}, "
        f"stress={stress_count}, edge={edge_count}"
    )
    return 0


if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/anut/F-CUDA_corr/tests/matrix.yaml")
    raise SystemExit(validate(p))
