"""L1 equivalence comparator for fcorr vs TreeCorr oracle outputs."""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_LIB_PATH = Path(__file__).resolve().parents[1] / "build" / "libtie_check_q128.so"


def load_tie_lib(lib_path: Path = DEFAULT_LIB_PATH) -> ctypes.CDLL | None:
    if not lib_path.exists():
        return None
    lib = ctypes.CDLL(str(lib_path))
    lib.fc_is_boundary_tie_radial.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
    ]
    lib.fc_is_boundary_tie_radial.restype = ctypes.c_int
    lib.fc_is_boundary_tie_twod.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_double,
    ]
    lib.fc_is_boundary_tie_twod.restype = ctypes.c_int
    return lib


def is_boundary_tie_radial(
    lib: ctypes.CDLL,
    rsq: float,
    min_sep: float,
    max_sep: float,
    nbins: int,
    bin_size: float,
    is_log: bool,
) -> bool:
    return bool(
        lib.fc_is_boundary_tie_radial(
            float(rsq),
            float(min_sep),
            float(max_sep),
            int(nbins),
            float(bin_size),
            1 if is_log else 0,
        )
    )


def is_boundary_tie_twod(
    lib: ctypes.CDLL,
    dx: float,
    dy: float,
    min_sep: float,
    max_sep: float,
    nbins_1d: int,
    bin_size: float,
) -> bool:
    return bool(
        lib.fc_is_boundary_tie_twod(
            float(dx),
            float(dy),
            float(min_sep),
            float(max_sep),
            int(nbins_1d),
            float(bin_size),
        )
    )


def compare_array(
    ref: np.ndarray,
    cand: np.ndarray,
    *,
    rtol: float,
    scale_ref: np.ndarray | None = None,
) -> tuple[bool, float, str]:
    if ref.shape != cand.shape:
        return False, float("inf"), f"shape mismatch {ref.shape} vs {cand.shape}"
    if ref.size == 0:
        return True, 0.0, "empty"
    if not (np.all(np.isfinite(ref)) and np.all(np.isfinite(cand))):
        return False, float("inf"), "non-finite values"

    max_abs_diff = float(np.max(np.abs(cand - ref)))
    max_ref = float(np.max(np.abs(ref)))
    denom = max_ref
    used_scale = "self"

    if scale_ref is not None and scale_ref.size > 0:
        max_real = float(np.max(np.abs(scale_ref)))
        # For analytically ~0 imaginary arrays (e.g., auto xip_im), scale by max|real_part|
        if max_ref <= 1e-12 * max_real:
            denom = max_real
            used_scale = "real_part"

    if denom == 0.0:
        ok = max_abs_diff == 0.0
        rel = 0.0 if ok else float("inf")
        return ok, rel, f"zero_ref max_abs_diff={max_abs_diff:.3e}"

    rel = max_abs_diff / denom
    return rel <= rtol, rel, f"scale={used_scale}"


def compare_case(
    ref_npz: Path,
    cand_npz: Path,
    *,
    rtol: float,
    max_ties: int | None,
    max_tie_frac: float,
    tie_records: list[dict[str, Any]] | None,
    tie_lib: ctypes.CDLL | None,
) -> dict[str, Any]:
    ref = np.load(ref_npz)
    cand = np.load(cand_npz)

    pair_type = str(ref["pair_type"].item())
    bin_type = str(ref["bin_type"].item())
    kind = str(ref["kind"].item())
    spin_auto_xip_im = (
        kind == "auto" and pair_type in ("ZZ", "VV", "GG", "TT", "QQ")
    )

    errors: list[str] = []
    metrics: dict[str, float] = {}

    # Tree metadata parity
    for key in ("field1_nobj", "field2_nobj", "field1_ntop", "field2_ntop"):
        if int(ref[key]) != int(cand[key]):
            errors.append(f"{key}: {int(cand[key])} != {int(ref[key])}")
    for key in ("field1_size", "field2_size"):
        r_val = float(ref[key])
        c_val = float(cand[key])
        if r_val == 0.0:
            if c_val != 0.0:
                errors.append(f"{key}: {c_val} != 0.0")
        elif abs(c_val - r_val) / abs(r_val) > rtol:
            errors.append(f"{key}: {c_val} vs {r_val}")

    # npairs check
    ref_np = ref["npairs"]
    cand_np = cand["npairs"]
    total_pairs = int(np.sum(ref_np))
    np_diff = cand_np - ref_np
    diff_bins = np.flatnonzero(np_diff != 0)
    tie_count = 0
    if diff_bins.size > 0:
        abs_half = int(np.sum(np.abs(np_diff))) // 2
        n_diff_pairs = max(abs_half, int(np.max(np.abs(np_diff))))
        if max_ties == 0:
            errors.append(f"npairs mismatch in bins {diff_bins.tolist()} (diff={np_diff[diff_bins].tolist()})")
        elif tie_records is None or tie_lib is None:
            errors.append(f"npairs mismatch in bins {diff_bins.tolist()} without q128 tie verification")
        else:
            verified_ties = 0
            min_sep = float(ref["min_sep_nat"])
            max_sep = float(ref["max_sep_nat"])
            bs = float(ref["bin_size_nat"])
            nb_1d = int(ref["nbins_1d"])
            for rec in tie_records:
                if bin_type == "TwoD":
                    if is_boundary_tie_twod(tie_lib, rec["dx"], rec["dy"], min_sep, max_sep, nb_1d, bs):
                        verified_ties += 1
                else:
                    if is_boundary_tie_radial(
                        tie_lib, rec["rsq"], min_sep, max_sep, nb_1d, bs, bin_type == "Log"
                    ):
                        verified_ties += 1
            tie_count = verified_ties
            if verified_ties < n_diff_pairs:
                errors.append(f"unexplained npairs mismatch: verified_ties={verified_ties} < {n_diff_pairs}")
            elif max_ties is not None and verified_ties > max_ties:
                errors.append(f"tie count {verified_ties} > max_ties={max_ties}")
            elif total_pairs > 0 and (verified_ties / total_pairs) > max_tie_frac:
                errors.append(f"tie fraction {verified_ties / total_pairs:.3e} > {max_tie_frac:.3e}")

    # Float accumulator arrays
    for arr_name in ("weight", "meanr", "meanlogr", "xi0", "xi1", "xi2", "xi3"):
        scale_ref = None
        if arr_name == "xi1" and spin_auto_xip_im:
            scale_ref = ref["xi0"]
        elif arr_name == "xi1" and pair_type[0] in ("N", "K") and pair_type[1] in ("Z", "V", "G", "T", "Q"):
            scale_ref = ref["xi0"]
        elif arr_name == "xi3" and pair_type in ("ZZ", "VV", "GG", "TT", "QQ"):
            scale_ref = ref["xi2"]

        ok, rel, note = compare_array(ref[arr_name], cand[arr_name], rtol=rtol, scale_ref=scale_ref)
        metrics[arr_name] = rel
        if not ok:
            errors.append(f"{arr_name}: rel={rel:.3e} > rtol={rtol:.3e} ({note})")

    return {
        "case": ref_npz.stem,
        "pass": len(errors) == 0,
        "total_pairs": total_pairs,
        "tie_count": tie_count,
        "max_rel_err": max(metrics.values()) if metrics else 0.0,
        "array_rel_errs": metrics,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two L1 oracle/fcorr output directories")
    parser.add_argument("ref_dir")
    parser.add_argument("cand_dir")
    parser.add_argument("--rtol", type=float, default=1e-12)
    parser.add_argument("--max-ties", type=int, default=None)
    parser.add_argument("--max-tie-frac", type=float, default=1e-9)
    parser.add_argument("--ties-json", default=None)
    parser.add_argument("--tie-lib", default=str(DEFAULT_LIB_PATH))
    parser.add_argument("--cand-subset", action="store_true")
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    ref_dir = Path(args.ref_dir)
    cand_dir = Path(args.cand_dir)
    ref_files = sorted(p for p in ref_dir.glob("*.npz"))
    if args.cand_subset:
        ref_files = [p for p in ref_files if (cand_dir / p.name).exists()]
    if not ref_files:
        print(f"ERROR: no .npz files in {ref_dir}", file=sys.stderr)
        return 1

    ties_by_case = {}
    if args.ties_json:
        ties_by_case = json.loads(Path(args.ties_json).read_text())
    tie_lib = load_tie_lib(Path(args.tie_lib))

    results = []
    worst_rel = 0.0
    total_ties = 0
    failures = 0

    for rf in ref_files:
        cf = cand_dir / rf.name
        if not cf.exists():
            results.append({"case": rf.stem, "pass": False, "errors": [f"missing candidate {cf}"]})
            failures += 1
            continue
        res = compare_case(
            rf,
            cf,
            rtol=args.rtol,
            max_ties=args.max_ties,
            max_tie_frac=args.max_tie_frac,
            tie_records=ties_by_case.get(rf.stem),
            tie_lib=tie_lib,
        )
        results.append(res)
        worst_rel = max(worst_rel, res["max_rel_err"])
        total_ties += res["tie_count"]
        if not res["pass"]:
            failures += 1
            print(f"FAIL {res['case']}: {res['errors']}")

    summary = {
        "ref_dir": str(ref_dir),
        "cand_dir": str(cand_dir),
        "rtol": args.rtol,
        "cases_total": len(results),
        "cases_passed": len(results) - failures,
        "cases_failed": failures,
        "total_ties": total_ties,
        "worst_max_rel_err": worst_rel,
        "results": results,
    }
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=2) + "\n")

    print(
        f"Compare summary: passed={len(results) - failures}/{len(results)}, "
        f"total_ties={total_ties}, worst_rel_err={worst_rel:.3e}"
    )
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
