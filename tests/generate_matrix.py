"""Generate tests/matrix.yaml with guaranteed 100% pairwise coverage plus kidspipe, stress, and edge cases."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from validate_matrix import (
    BIN_TYPES,
    COORDS,
    KINDS,
    METRICS,
    MODES,
    PAIR_TYPES,
    RPARS,
    SPLIT_METHODS,
    WEIGHTS,
    expected_valid_pairs,
    is_valid_combo,
)

MODE_PARAMS = {
    "exact_brute": {"brute": True, "bin_slop": 0.0, "angle_slop": 0.0},
    "exact_zero_slop": {"brute": False, "bin_slop": 0.0, "angle_slop": 0.0},
    "tree_0.1_0.1": {"brute": False, "bin_slop": 0.1, "angle_slop": 0.1},
    "tree_0.5_0.1": {"brute": False, "bin_slop": 0.5, "angle_slop": 0.1},
    "tree_1.0_0.1": {"brute": False, "bin_slop": 1.0, "angle_slop": 0.1},
    "tree_1.0_0.05": {"brute": False, "bin_slop": 1.0, "angle_slop": 0.05},
}


def sep_params(coords: str, metric: str, bin_type: str) -> dict[str, Any]:
    if coords == "flat":
        if bin_type == "TwoD":
            return {"min_sep": 0.2, "max_sep": 4.0, "nbins": 12, "sep_units": ""}
        return {"min_sep": 0.2, "max_sep": 4.5, "nbins": 12, "sep_units": ""}
    if coords == "spherical":
        return {"min_sep": 2.0, "max_sep": 240.0, "nbins": 12, "sep_units": "arcmin"}
    # coords == '3d'
    if metric == "Arc":
        return {"min_sep": 2.0, "max_sep": 240.0, "nbins": 12, "sep_units": "arcmin"}
    if metric == "Periodic":
        return {"min_sep": 0.2, "max_sep": 4.5, "nbins": 12, "sep_units": ""}
    return {"min_sep": 1.0, "max_sep": 25.0, "nbins": 12, "sep_units": ""}


def extra_params(case: dict[str, Any]) -> dict[str, Any]:
    coords = case["coords"]
    metric = case["metric"]
    out = dict(case)
    out.update(MODE_PARAMS[case["mode"]])
    out.update(sep_params(coords, metric, case["bin_type"]))

    if metric == "Periodic":
        out["xperiod"] = 10.0
        out["yperiod"] = 10.0
        out["zperiod"] = 10.0 if coords == "3d" else 0.0
        if coords == "3d":
            out["cat_kind"] = out.get("cat_kind", "periodic_box")
    else:
        out["xperiod"] = 0.0
        out["yperiod"] = 0.0
        out["zperiod"] = 0.0

    if case["rpar"] == "bounded":
        out["min_rpar"] = -15.0
        out["max_rpar"] = 15.0
    else:
        out["min_rpar"] = None
        out["max_rpar"] = None

    if metric in ("Euclidean", "Arc") and case["bin_type"] in ("Log", "Linear"):
        tags = set(out.get("tags", []))
        tags.add("core_cosmology")
        out["tags"] = sorted(tags)

    return out


def build() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    seed_counter = 1000

    def next_seed() -> int:
        nonlocal seed_counter
        seed_counter += 1
        return seed_counter

    # 1. Full kidspipe slice: spherical x {Euclidean, Arc} x Log x {GG, NG, NN, KK} x 5 modes (+ cross GG)
    kp_modes = ["exact_zero_slop", "tree_0.1_0.1", "tree_0.5_0.1", "tree_1.0_0.1", "tree_1.0_0.05"]
    for metric in ("Euclidean", "Arc"):
        for pt in ("GG", "NG", "NN", "KK"):
            kind = "cross" if pt == "NG" else "auto"
            for mode in kp_modes:
                cases.append(extra_params({
                    "id": f"kp_{metric.lower()}_{pt.lower()}_{kind}_{mode}",
                    "coords": "spherical",
                    "metric": metric,
                    "bin_type": "Log",
                    "pair_type": pt,
                    "mode": mode,
                    "kind": kind,
                    "weights": "random",
                    "rpar": "none",
                    "split_method": "mean",
                    "min_top": 3,
                    "max_top": 10,
                    "n": 2500,
                    "seed": next_seed(),
                    "cat_kind": "standard",
                    "tags": ["kidspipe", "core_cosmology"],
                }))
        # Also include cross GG in kidspipe
        cases.append(extra_params({
            "id": f"kp_{metric.lower()}_gg_cross_exact_zero_slop",
            "coords": "spherical",
            "metric": metric,
            "bin_type": "Log",
            "pair_type": "GG",
            "mode": "exact_zero_slop",
            "kind": "cross",
            "weights": "random",
            "rpar": "none",
            "split_method": "mean",
            "min_top": 3,
            "max_top": 10,
            "n": 2500,
            "seed": next_seed(),
            "cat_kind": "standard",
            "tags": ["kidspipe", "core_cosmology"],
        }))

    # 2. Compute already-covered pairs from kidspipe slice, then greedily cover remaining valid pairs
    axes_keys = ["coords", "metric", "bin_type", "pair_type", "mode", "kind", "weights", "rpar", "split_method"]
    req_pairs = expected_valid_pairs()
    covered: set[tuple[str, str, str, str]] = set()
    for c in cases:
        for i in range(len(axes_keys)):
            for j in range(i + 1, len(axes_keys)):
                k1, k2 = axes_keys[i], axes_keys[j]
                covered.add((k1, str(c[k1]), k2, str(c[k2])))

    # Greedy deterministic pairwise completion
    idx = 0
    while covered != req_pairs:
        uncovered = sorted(req_pairs - covered)
        target = uncovered[0]
        k1, v1, k2, v2 = target

        best_rec = None
        best_gain = -1
        # Search small deterministic neighborhood around target pair
        for c_coords in ([v1] if k1 == "coords" else ([v2] if k2 == "coords" else COORDS)):
            for c_metric in ([v1] if k1 == "metric" else ([v2] if k2 == "metric" else METRICS)):
                for c_bin in ([v1] if k1 == "bin_type" else ([v2] if k2 == "bin_type" else BIN_TYPES)):
                    for c_kind in ([v1] if k1 == "kind" else ([v2] if k2 == "kind" else KINDS)):
                        for c_rpar in ([v1] if k1 == "rpar" else ([v2] if k2 == "rpar" else RPARS)):
                            pt_candidates = [v1] if k1 == "pair_type" else ([v2] if k2 == "pair_type" else PAIR_TYPES)
                            for c_pt in pt_candidates:
                                base = {
                                    "coords": c_coords,
                                    "metric": c_metric,
                                    "bin_type": c_bin,
                                    "pair_type": c_pt,
                                    "mode": v1 if k1 == "mode" else (v2 if k2 == "mode" else MODES[idx % len(MODES)]),
                                    "kind": c_kind,
                                    "weights": v1 if k1 == "weights" else (v2 if k2 == "weights" else WEIGHTS[idx % len(WEIGHTS)]),
                                    "rpar": c_rpar,
                                    "split_method": v1 if k1 == "split_method" else (v2 if k2 == "split_method" else SPLIT_METHODS[idx % len(SPLIT_METHODS)]),
                                    "min_top": 3,
                                    "max_top": 10,
                                }
                                ok, _ = is_valid_combo(base)
                                if not ok:
                                    continue
                                for m_cand in ([base["mode"]] if (k1 == "mode" or k2 == "mode") else MODES):
                                    for w_cand in ([base["weights"]] if (k1 == "weights" or k2 == "weights") else WEIGHTS):
                                        for s_cand in ([base["split_method"]] if (k1 == "split_method" or k2 == "split_method") else SPLIT_METHODS):
                                            cand = dict(base, mode=m_cand, weights=w_cand, split_method=s_cand)
                                            gain = 0
                                            for i in range(len(axes_keys)):
                                                for j in range(i + 1, len(axes_keys)):
                                                    ak1, ak2 = axes_keys[i], axes_keys[j]
                                                    p = (ak1, str(cand[ak1]), ak2, str(cand[ak2]))
                                                    if p not in covered:
                                                        gain += 1
                                            if gain > best_gain:
                                                best_gain = gain
                                                best_rec = cand
                                if best_rec is not None and best_gain > 5:
                                    break
                        if best_rec is not None and best_gain > 5:
                            break
                    if best_rec is not None and best_gain > 8:
                        break
                if best_rec is not None and best_gain > 12:
                    break
            if best_rec is not None and best_gain > 15:
                break

        assert best_rec is not None, f"Could not cover pair {target}"
        idx += 1
        best_rec["id"] = f"pw_{idx:03d}_{best_rec['coords']}_{best_rec['metric'].lower()}_{best_rec['bin_type'].lower()}_{best_rec['pair_type'].lower()}"
        best_rec["n"] = 2000
        best_rec["seed"] = next_seed()
        best_rec["cat_kind"] = "periodic_box" if (best_rec["coords"] == "3d" and best_rec["metric"] == "Periodic") else "standard"
        best_rec["tags"] = ["pairwise"]
        cases.append(extra_params(best_rec))
        for i in range(len(axes_keys)):
            for j in range(i + 1, len(axes_keys)):
                ak1, ak2 = axes_keys[i], axes_keys[j]
                covered.add((ak1, str(best_rec[ak1]), ak2, str(best_rec[ak2])))

    # 3. Dedicated edge cases
    edge_specs = [
        {
            "id": "edge_duplicates_flat_gg",
            "coords": "flat", "metric": "Euclidean", "bin_type": "Log",
            "pair_type": "GG", "mode": "exact_zero_slop", "kind": "auto",
            "weights": "random", "rpar": "none", "split_method": "mean",
            "min_top": 3, "max_top": 10, "n": 3000, "seed": next_seed(),
            "cat_kind": "duplicates", "tags": ["edge", "core_cosmology"],
        },
        {
            "id": "edge_duplicates_sph_gg",
            "coords": "spherical", "metric": "Euclidean", "bin_type": "Log",
            "pair_type": "GG", "mode": "exact_zero_slop", "kind": "auto",
            "weights": "some_zero", "rpar": "none", "split_method": "median",
            "min_top": 3, "max_top": 10, "n": 3000, "seed": next_seed(),
            "cat_kind": "duplicates", "tags": ["edge", "core_cosmology"],
        },
        {
            "id": "edge_binedges_flat_log_gg",
            "coords": "flat", "metric": "Euclidean", "bin_type": "Log",
            "pair_type": "GG", "mode": "exact_zero_slop", "kind": "auto",
            "weights": "unit", "rpar": "none", "split_method": "mean",
            "min_top": 3, "max_top": 10, "n": 2400, "seed": next_seed(),
            "cat_kind": "bin_edges", "tags": ["edge", "core_cosmology"],
        },
        {
            "id": "edge_binedges_sph_arc_ng",
            "coords": "spherical", "metric": "Arc", "bin_type": "Linear",
            "pair_type": "NG", "mode": "exact_zero_slop", "kind": "cross",
            "weights": "random", "rpar": "none", "split_method": "mean",
            "min_top": 3, "max_top": 10, "n": 2400, "seed": next_seed(),
            "cat_kind": "bin_edges", "tags": ["edge", "core_cosmology"],
        },
        {
            "id": "edge_spherical_poles_antipodal_rawrap",
            "coords": "spherical", "metric": "Arc", "bin_type": "Log",
            "pair_type": "GG", "mode": "exact_zero_slop", "kind": "auto",
            "weights": "random", "rpar": "none", "split_method": "mean",
            "min_top": 3, "max_top": 10, "n": 2400, "seed": next_seed(),
            "cat_kind": "spherical_edge", "tags": ["edge", "core_cosmology"],
        },
        {
            "id": "edge_distinct_wpos_sph_gg",
            "coords": "spherical", "metric": "Euclidean", "bin_type": "Log",
            "pair_type": "GG", "mode": "tree_0.5_0.1", "kind": "auto",
            "weights": "distinct_wpos", "rpar": "none", "split_method": "mean",
            "min_top": 3, "max_top": 10, "n": 3000, "seed": next_seed(),
            "cat_kind": "standard", "tags": ["edge", "core_cosmology"],
        },
        {
            "id": "edge_patches_sph_gg",
            "coords": "spherical", "metric": "Euclidean", "bin_type": "Log",
            "pair_type": "GG", "mode": "tree_1.0_0.1", "kind": "auto",
            "weights": "random", "rpar": "none", "split_method": "mean",
            "min_top": 3, "max_top": 10, "n": 3000, "seed": next_seed(),
            "cat_kind": "patches", "npatch": 8, "tags": ["edge", "core_cosmology"],
        },
        {
            "id": "edge_mintop5_maxtop8_3d_gg",
            "coords": "3d", "metric": "Euclidean", "bin_type": "Log",
            "pair_type": "GG", "mode": "tree_0.5_0.1", "kind": "auto",
            "weights": "random", "rpar": "bounded", "split_method": "middle",
            "min_top": 5, "max_top": 8, "n": 3000, "seed": next_seed(),
            "cat_kind": "standard", "tags": ["edge", "core_cosmology"],
        },
        {
            "id": "edge_corr_only_nn_sph",
            "coords": "spherical", "metric": "Euclidean", "bin_type": "Log",
            "pair_type": "NN", "mode": "tree_1.0_0.1", "kind": "auto",
            "weights": "random", "rpar": "none", "split_method": "mean",
            "min_top": 3, "max_top": 10, "n": 3000, "seed": next_seed(),
            "cat_kind": "standard", "corr_only": True, "tags": ["edge", "core_cosmology"],
        },
    ]
    for spec in edge_specs:
        cases.append(extra_params(spec))

    # 4. Stress cases (1e5 - 2e5 points, plus 1000-bin tier-2 reduction check)
    stress_specs = [
        {
            "id": "stress_100k_1000bin_sph_euc_gg_exact",
            "coords": "spherical", "metric": "Euclidean", "bin_type": "Log",
            "pair_type": "GG", "mode": "exact_zero_slop", "kind": "auto",
            "weights": "random", "rpar": "none", "split_method": "mean",
            "min_top": 3, "max_top": 10, "n": 100000, "seed": next_seed(),
            "cat_kind": "standard", "tags": ["stress", "core_cosmology"],
            "override_sep": {"min_sep": 1.0, "max_sep": 60.0, "nbins": 1000, "sep_units": "arcmin"},
        },
        {
            "id": "stress_100k_1000bin_sph_euc_gg_tree",
            "coords": "spherical", "metric": "Euclidean", "bin_type": "Log",
            "pair_type": "GG", "mode": "tree_0.5_0.1", "kind": "auto",
            "weights": "random", "rpar": "none", "split_method": "mean",
            "min_top": 3, "max_top": 10, "n": 100000, "seed": next_seed(),
            "cat_kind": "standard", "tags": ["stress", "core_cosmology"],
            "override_sep": {"min_sep": 2.0, "max_sep": 300.0, "nbins": 1000, "sep_units": "arcmin"},
        },
        {
            "id": "stress_200k_sph_arc_ng_tree",
            "coords": "spherical", "metric": "Arc", "bin_type": "Log",
            "pair_type": "NG", "mode": "tree_1.0_0.1", "kind": "cross",
            "weights": "random", "rpar": "none", "split_method": "mean",
            "min_top": 3, "max_top": 10, "n": 200000, "seed": next_seed(),
            "cat_kind": "standard", "tags": ["stress", "core_cosmology"],
            "override_sep": {"min_sep": 2.0, "max_sep": 240.0, "nbins": 40, "sep_units": "arcmin"},
        },
    ]
    for spec in stress_specs:
        ovr = spec.pop("override_sep")
        ep = extra_params(spec)
        ep.update(ovr)
        cases.append(ep)

    return cases


def main() -> None:
    cases = build()
    out_path = Path("/home/anut/F-CUDA_corr/tests/matrix.yaml")
    payload = {
        "version": 1,
        "description": "TreeCorr 5.1.4 2-pt equivalence test matrix (pairwise covering + kidspipe + edge + stress)",
        "cases": cases,
    }
    out_path.write_text(yaml.safe_dump(payload, sort_keys=False))
    print(f"Wrote {len(cases)} cases to {out_path}")


if __name__ == "__main__":
    main()
