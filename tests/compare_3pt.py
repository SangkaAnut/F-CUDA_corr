"""L1 3-point equivalence comparator for fcorr vs TreeCorr oracle outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from compare import compare_array

IMAG_SCALE_PAIRS = {
    "zeta1": "zeta0",
    "zeta3": "zeta2",
    "zeta5": "zeta4",
    "zeta7": "zeta6",
    "weight_im": "weight",
}


def compare_3pt_case(ref_npz: Path, cand_npz: Path, rtol: float) -> dict[str, Any]:
    ref = np.load(ref_npz)
    cand = np.load(cand_npz)
    keys = sorted(set(ref.files) | set(cand.files))

    worst_rel = 0.0
    worst_key = ""
    ntri_mismatch = 0
    failures: list[dict[str, Any]] = []

    for k in keys:
        if k not in ref.files or k not in cand.files:
            failures.append({"key": k, "reason": "missing key"})
            continue
        r = ref[k]
        c = cand[k]
        if k == "ntri":
            diff = np.abs(c - r)
            bad = int(np.sum(diff > 0.0))
            ntri_mismatch = bad
            if bad > 0:
                failures.append({"key": "ntri", "mismatch_bins": bad, "max_diff": float(np.max(diff))})
            continue
        scale_key = IMAG_SCALE_PAIRS.get(k)
        scale_ref = ref[scale_key] if (scale_key and scale_key in ref.files and ref[scale_key].size > 0) else None
        ok, rel, note = compare_array(r, c, rtol=rtol, scale_ref=scale_ref)
        if rel > worst_rel:
            worst_rel = rel
            worst_key = k
        if not ok:
            failures.append({"key": k, "rel": rel, "note": note})

    return {
        "passed": len(failures) == 0,
        "worst_rel": worst_rel,
        "worst_key": worst_key,
        "ntri_mismatch_bins": ntri_mismatch,
        "failures": failures,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", type=Path, required=True)
    ap.add_argument("--cand-dir", type=Path, required=True)
    ap.add_argument("--rtol", type=float, default=1e-12)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    ref_files = sorted(args.ref_dir.glob("*.npz"))
    if not ref_files:
        print(f"ERROR: no .npz files in {args.ref_dir}", file=sys.stderr)
        return 2

    passed = 0
    failed = 0
    worst_rel = 0.0
    worst_case = ""
    worst_key = ""
    details: dict[str, Any] = {}

    for rf in ref_files:
        cid = rf.stem
        cf = args.cand_dir / rf.name
        if not cf.exists():
            failed += 1
            details[cid] = {"passed": False, "failures": [{"reason": "missing candidate npz"}]}
            continue
        res = compare_3pt_case(rf, cf, rtol=args.rtol)
        details[cid] = res
        if res["passed"]:
            passed += 1
        else:
            failed += 1
            print(f"FAIL {cid}: {res['failures'][:3]}")
        if res["worst_rel"] > worst_rel:
            worst_rel = res["worst_rel"]
            worst_case = cid
            worst_key = res["worst_key"]

    summary = {
        "ref_dir": str(args.ref_dir),
        "cand_dir": str(args.cand_dir),
        "rtol": args.rtol,
        "total": passed + failed,
        "passed": passed,
        "failed": failed,
        "worst_rel": worst_rel,
        "worst_case": worst_case,
        "worst_key": worst_key,
    }
    print(json.dumps(summary, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({"summary": summary, "cases": details}, indent=2))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
