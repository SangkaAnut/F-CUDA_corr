"""P12 verdict remediation regression suite for reports/CODE_REVIEW_P12_VERDICT.md (C1-C4).

Every test here exercises a *runtime* behaviour that was measured during the M1B probe, so no
test is skipped and none re-derives compile-time flags:

* C1 - the two ``!$omp parallel do`` bucket-pruning loops in ``dispatch_exact2_gpu`` must not
  corrupt results across ``OMP_NUM_THREADS``: exact ``npairs`` vs CPU, ``rtol <= 1e-13`` and
  bitwise identity between OMP 1, 8 and 22 (each run in its own interpreter).
* C2 - ``fcd_grow_i32`` must keep the *allocation* status (``istat2`` for the deallocations) and
  the driver OOM abort must not poison a later GPU run.
* C3 - raw C-ABI ``has_*`` / NULL-pointer hardening on both the CPU and GPU libraries.
* C4 - test-only ``FCORR_TEST_*`` hooks are ignored unless ``FCORR_ENABLE_TEST_HOOKS`` is set.
"""

from __future__ import annotations

import ctypes
import gc
import json
import logging
import math
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import fcorr
from fcorr.backend import _configure_capi, get_lib

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
GPU_LIB = BUILD / "libfcorr_gpu.so"
CPU_LIB = BUILD / "libfcorr_cpu_gfortran.so"
DEVICE_SOURCE = ROOT / "src" / "cuda" / "fcd_device.cuf"

_CTRL_ENV = (
    "FCORR_BACKEND",
    "FCORR_GPU_PRECISION",
    "FCORR_GPU_DETERMINISTIC",
    "FCORR_TEST_FR2_STACK_MAX",
    "FCORR_TEST_INIT_SPILL_CAP",
    "FCORR_TEST_MAX_SPILL_CAP",
    "FCORR_TEST_DET_HCAP",
    "FCORR_TEST_FORCE_CPU_FALLBACK",
    "FCORR_ENABLE_TEST_HOOKS",
)

# C1 workload: a 3D catalogue centred on (100, 150, 200) so normLsq (and therefore the Rperp /
# OldRperp bucket bounds) varies strongly from the inner to the outer tree cells.
C1_N = 8000
C1_CENTER = (100.0, 150.0, 200.0)
C1_NBINS = 8
C1_SEP = (0.5, 20.0)
C1_RPAR = (-15.0, 15.0)


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    """No fcorr backend and no control/test-hook env var leaks in or out of a test."""
    for name in _CTRL_ENV:
        monkeypatch.delenv(name, raising=False)
    if fcorr.active_backend() is not None:
        fcorr.uninstall()
    yield
    if fcorr.active_backend() is not None:
        fcorr.uninstall()
    gc.collect()


@pytest.fixture(autouse=True)
def _quiet_treecorr():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def _child_env(**extra) -> dict:
    env = dict(os.environ)
    for name in _CTRL_ENV:
        env.pop(name, None)
    pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT / "python") + (os.pathsep + pp if pp else "")
    env.update({k: str(v) for k, v in extra.items()})
    return env


def _run_child(code: str, timeout: float = 600, **env_extra) -> dict:
    """Run ``code`` in a fresh interpreter; its last stdout line must be one JSON object."""
    res = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=str(ROOT), env=_child_env(**env_extra), capture_output=True, text=True, timeout=timeout,
    )
    assert res.returncode == 0, (
        f"child failed rc={res.returncode}\nSTDOUT:\n{res.stdout[-3000:]}\nSTDERR:\n{res.stderr[-3000:]}"
    )
    return json.loads(res.stdout.strip().splitlines()[-1])


def _rel(a, b) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    if np.iscomplexobj(a) or np.iscomplexobj(b):
        a = np.concatenate([np.real(a).ravel(), np.imag(a).ravel()])
        b = np.concatenate([np.real(b).ravel(), np.imag(b).ravel()])
    den = float(np.max(np.abs(b))) if b.size else 0.0
    num = float(np.max(np.abs(a - b))) if a.size else 0.0
    return num if den == 0.0 else num / den


_CUDART = None


def _cudart() -> ctypes.CDLL:
    """The CUDA runtime already loaded by libfcorr_gpu.so (same soname => same instance)."""
    global _CUDART
    if _CUDART is None:
        for name in ("libcudart.so.13", "libcudart.so.12", "libcudart.so"):
            try:
                rt = ctypes.CDLL(name)
            except OSError:
                continue
            rt.cudaPeekAtLastError.restype = ctypes.c_int32
            _CUDART = rt
            break
        else:
            raise AssertionError("libcudart not loadable")  # environment problem, never a skip
    return _CUDART


def _peek() -> int:
    return int(_cudart().cudaPeekAtLastError())


def _stats(lib) -> dict:
    pv, ms, ts, gcnt = ctypes.c_int64(), ctypes.c_double(), ctypes.c_int64(), ctypes.c_int64()
    lib.fc_gpu_get_stats(ctypes.byref(pv), ctypes.byref(ms), ctypes.byref(ts), ctypes.byref(gcnt))
    return {"peak": int(pv.value), "max_ms": float(ms.value), "slices": int(ts.value), "calls": int(gcnt.value)}


# --------------------------------------------------------------------------------------------
# C1: GPU exact 2-pt Rperp/OldRperp OMP race stress
# --------------------------------------------------------------------------------------------
_C1_CHILD = """
import json, sys
import numpy as np, treecorr, fcorr

device = sys.argv[1]
if device == "gpu":
    fcorr.install(device="gpu", precision="fp64", deterministic=True)
else:
    fcorr.install(device="cpu", compiler="gfortran")

rng = np.random.default_rng(20241206)
n = %(n)d
cx, cy, cz = %(cx)r, %(cy)r, %(cz)r
# Radial spread of +-50 around the centre: |x|^2 sweeps ~2 orders of magnitude, so the
# Rperp/OldRperp bucket prune sees a very wide normLsq range.
x = cx + rng.uniform(-50.0, 50.0, n)
y = cy + rng.uniform(-50.0, 50.0, n)
z = cz + rng.uniform(-50.0, 50.0, n)
g1 = rng.normal(0.0, 0.2, n)
g2 = rng.normal(0.0, 0.2, n)
w = rng.uniform(0.5, 1.5, n)
cat = treecorr.Catalog(x=x, y=y, z=z, g1=g1, g2=g2, w=w)
lens = treecorr.Catalog(x=x[:2000], y=y[:2000], z=z[:2000], w=w[:2000])

def pack(c, keys):
    out = []
    for k in keys:
        v = np.asarray(getattr(c, k))
        out += [np.real(v).ravel(), np.imag(v).ravel()] if np.iscomplexobj(v) else [v.ravel()]
    return np.concatenate(out)

SPECS = [
    ("NN_auto", treecorr.NNCorrelation, "auto", ["npairs", "weight", "meanr", "meanlogr"]),
    ("NN_cross", treecorr.NNCorrelation, "cross", ["npairs", "weight", "meanr", "meanlogr"]),
    ("GG_auto", treecorr.GGCorrelation, "auto",
     ["npairs", "weight", "xip", "xim", "xip_im", "xim_im", "meanr"]),
    ("GG_cross", treecorr.GGCorrelation, "cross",
     ["npairs", "weight", "xip", "xim", "xip_im", "xim_im", "meanr"]),
    ("NG_cross", treecorr.NGCorrelation, "ng", ["npairs", "weight", "xi", "xi_im", "meanr"]),
]
res = {}
for name, cls, mode, keys in SPECS:
    for metric in %(metrics)r:
        for rpar in (None, %(rpar)r):
            kw = dict(min_sep=%(minsep)r, max_sep=%(maxsep)r, nbins=%(nbins)d, brute=True,
                      metric=metric)
            if rpar is not None:
                kw.update(min_rpar=rpar[0], max_rpar=rpar[1])
            c = cls(**kw)
            if mode == "ng":
                c.process(lens, cat)
            elif mode == "cross":
                c.process(cat, cat)
            else:
                c.process(cat)
            key = "%%s|%%s|%%s" %% (name, metric, rpar)
            res[key] = pack(c, keys).tolist()
print(json.dumps(res))
"""


def _c1_case_keys():
    keys = []
    for name in ("NN_auto", "NN_cross", "GG_auto", "GG_cross", "NG_cross"):
        for metric in ("Rperp", "OldRperp"):
            for rpar in (None, C1_RPAR):
                keys.append(f"{name}|{metric}|{rpar}")
    return keys


def _c1_child(device: str, omp: int) -> dict:
    code = _C1_CHILD % dict(
        n=C1_N, cx=C1_CENTER[0], cy=C1_CENTER[1], cz=C1_CENTER[2],
        metrics=("Rperp", "OldRperp"), rpar=C1_RPAR, minsep=C1_SEP[0], maxsep=C1_SEP[1],
        nbins=C1_NBINS,
    )
    res = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code), device],
        cwd=str(ROOT), env=_child_env(OMP_NUM_THREADS=omp), capture_output=True, text=True, timeout=900,
    )
    assert res.returncode == 0, (
        f"{device} OMP={omp} child failed rc={res.returncode}\n"
        f"STDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-3000:]}"
    )
    return json.loads(res.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(not GPU_LIB.is_file(), reason="build/libfcorr_gpu.so not built")
def test_c1_gpu_exact_rperp_omp_race_stress():
    """Rperp/OldRperp brute-force 2-pt across OMP 1/8/22 must be exact and bitwise identical.

    Before the C1 fix both bucket-pruning loops shared one ``ctx`` whose ``normLsq`` is written
    inside ``fc_metric_distsq``: the two loops could then disagree, over-run a row of the pair
    list (heap overflow on the last row) or drop valid pairs.  A 3D catalogue at
    (100, 150, 200) maximises that exposure because the bucket bounds depend on normLsq.
    """
    assert GPU_LIB.is_file() and CPU_LIB.is_file()

    cpu = _c1_child("cpu", 8)
    runs = {omp: _c1_child("gpu", omp) for omp in (1, 8, 22)}

    expected = _c1_case_keys()
    assert sorted(cpu) == sorted(expected), f"missing cases: {set(expected) ^ set(cpu)}"

    nbins = C1_NBINS
    total_pairs = 0
    for key in expected:
        ref = np.asarray(cpu[key], dtype=np.float64)
        # Every case must actually exercise the exact path (both auto and cross, bounded and not).
        assert ref[0:nbins].sum() > 0.0, f"{key}: CPU reference has no pairs"
        total_pairs += int(ref[0:nbins].sum())
        for omp in (1, 8, 22):
            got = np.asarray(runs[omp][key], dtype=np.float64)
            assert got.shape == ref.shape
            np.testing.assert_array_equal(
                got[0:nbins], ref[0:nbins], err_msg=f"{key} OMP={omp}: npairs differ from CPU"
            )
            r = _rel(got, ref)
            assert r <= 1e-13, f"{key} OMP={omp}: rel={r:.3e} > 1e-13"
    assert total_pairs > 0

    # OMP must not perturb a single bit of the deterministic GPU result.
    for key in expected:
        base = np.asarray(runs[1][key], dtype=np.float64)
        for omp in (8, 22):
            other = np.asarray(runs[omp][key], dtype=np.float64)
            assert np.array_equal(base, other), (
                f"{key}: OMP 1 vs {omp} not bitwise identical "
                f"(max|d|={float(np.max(np.abs(base - other))):.3e})"
            )


# --------------------------------------------------------------------------------------------
# C2: fcd_grow_i32 keeps the allocation status, and OOM aborts do not poison the next run
# --------------------------------------------------------------------------------------------
def _fortran_subroutine(text: str, name: str) -> str:
    pattern = re.compile(
        rf"^\s*subroutine\s+{name}\s*\(.*?^\s*end\s+subroutine\s+{name}\b",
        re.IGNORECASE | re.DOTALL | re.MULTILINE,
    )
    m = pattern.search(text)
    assert m is not None, f"subroutine {name} not found in {DEVICE_SOURCE}"
    return m.group(0)


def _assert_alloc_error_preserved(body: str, name: str) -> None:
    calls = list(re.finditer(r"call\s+fcd_check_cuda\s*\(([^)]+)\)", body, re.IGNORECASE))
    assert calls, f"{name}: expected at least one `call fcd_check_cuda(...)` site"
    guard_re = re.compile(
        r"^if\s*\(\s*rc\s*>=\s*0_i32\s*\)\s*rc\s*=\s*-100_i32\s*-\s*abs\(\s*istat\s*\)$",
        re.IGNORECASE,
    )
    for m in calls:
        next_stmt = ""
        for raw_line in body[m.end():].splitlines():
            stmt = raw_line.split("!", 1)[0].strip()
            if stmt:
                next_stmt = stmt
                break
        assert guard_re.match(next_stmt), (
            f"{name}: `call fcd_check_cuda({m.group(1).strip()})` is not immediately followed by "
            f"`if (rc >= 0_i32) rc = -100_i32 - abs(istat)` (found {next_stmt!r})"
        )
    assert re.search(r"buf%cap\s*=\s*0_i64", body), f"{name}: missing `buf%cap = 0_i64` on failure"


@pytest.mark.skipif(not GPU_LIB.is_file(), reason="build/libfcorr_gpu.so not built")
def test_c2_grow_i32_preserves_alloc_error():
    """Source audit of ``fcd_grow_i32``/``fcd_ensure_i32``/``fcd_ensure_dp`` plus a live OOM run.

    The driver path is verified functionally as well: nvfortran's device ``allocate(..., stat=)``
    aborts the process on driver OOM instead of returning ``stat /= 0``, so the checks are
    (1) the abort really happens, (2) a *fresh* process immediately afterwards gets a clean GPU
    correlation, and (3) rejected ``rc < 0`` C-ABI calls leave no sticky CUDA error behind.
    """
    src = DEVICE_SOURCE.read_text()
    grow = _fortran_subroutine(src, "fcd_grow_i32")
    ensure_i32 = _fortran_subroutine(src, "fcd_ensure_i32")
    ensure_dp = _fortran_subroutine(src, "fcd_ensure_dp")

    # fcd_grow_i32 stages into `tmp`, so the two deallocations must use istat2, never istat.
    decl = re.search(r"integer\(i32\)\s*::\s*([^\n!]*)", grow)
    assert decl is not None, "fcd_grow_i32 has no integer(i32) declaration line"
    assert "istat2" in decl.group(1), f"fcd_grow_i32 does not declare istat2: {decl.group(1)!r}"
    assert re.search(r"deallocate\(\s*tmp\s*,\s*stat\s*=\s*istat2\s*\)", grow), (
        "deallocate(tmp, stat=istat2) missing in fcd_grow_i32"
    )
    assert re.search(r"deallocate\(\s*buf%d\s*,\s*stat\s*=\s*istat2\s*\)", grow), (
        "deallocate(buf%d, stat=istat2) missing in fcd_grow_i32"
    )
    for target in ("tmp", r"buf%d"):
        bad = re.search(rf"deallocate\(\s*{target}\s*,\s*stat\s*=\s*istat\s*\)", grow)
        assert bad is None, f"fcd_grow_i32 clobbers istat on deallocate({target}): {bad.group(0)!r}"
    # The allocated arrays must report the *allocation* status.
    assert re.search(r"allocate\(\s*tmp\([^)]*\)\s*,\s*stat\s*=\s*istat\s*\)", grow)
    assert re.search(r"allocate\(\s*buf%d\([^)]*\)\s*,\s*stat\s*=\s*istat\s*\)", grow)

    for body, name in ((grow, "fcd_grow_i32"), (ensure_i32, "fcd_ensure_i32"),
                       (ensure_dp, "fcd_ensure_dp")):
        _assert_alloc_error_preserved(body, name)

    # ---- functional leg 1: the deterministic exact path asks for 64 x 64 MiB lanes at
    # nbins = 16_777_216 (> 34 GiB) and the driver OOM aborts the child process.
    oom_code = """
        import ctypes, math, sys
        import numpy as np
        sys.path.insert(0, %(py)r)
        from fcorr.backend import _configure_capi

        lib = _configure_capi(ctypes.CDLL(%(gpu)r))
        lib.fc_set_gpu_deterministic(1)
        n = 64
        rng = np.random.default_rng(1)
        x = np.ascontiguousarray(rng.uniform(0.0, 1.0, n))
        y = np.ascontiguousarray(rng.uniform(0.0, 1.0, n))
        z = np.zeros(n)
        w = np.ones(n)
        h = lib.fc_field_create(0, 1, n, x.ctypes.data, y.ctypes.data, z.ctypes.data, 0,
                                None, None, 0, 0, w.ctypes.data, None, 0,
                                0.0, 0.0, 2, 0, 1, 3, 10)      # brute=True
        sys.stderr.write("field handle=%%d\\n" %% h); sys.stderr.flush()
        nb = 16_777_216
        lo, hi = 0.5, 20.0
        out = np.zeros(nb)                                # one buffer, re-used for all slots
        p = out.ctypes.data
        rc = lib.fc_corr2_process_auto(0, 0, lo, hi, nb, math.log(hi / lo) / nb, 0.0, 0.0,
                                       -1e30, 1e30, 0.0, 0.0, 0.0, h, 1, 0,
                                       p, p, p, p, p, p, p, p)
        print("unexpected rc=%%d" %% rc)
    """ % dict(py=str(ROOT / "python"), gpu=str(GPU_LIB))
    oom = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(oom_code)], cwd=str(ROOT), env=_child_env(),
        capture_output=True, text=True, timeout=900,
    )
    assert oom.returncode != 0, f"device OOM did not abort the process (rc=0)\n{oom.stdout[-1000:]}"
    assert ("Out of memory" in oom.stderr) or ("cuMemAlloc" in oom.stderr), (
        f"no OOM signature on stderr:\n{oom.stderr[-3000:]}"
    )

    # ---- functional leg 2: a *fresh* process runs a valid GPU correlation with exact results.
    valid_code = """
        import ctypes, json, math, sys
        import numpy as np
        sys.path.insert(0, %(py)r)
        from fcorr.backend import _configure_capi

        path = sys.argv[1]
        nb = 8
        lo, hi = 0.5, 2.0
        lib = _configure_capi(ctypes.CDLL(path))
        n = 300
        rng = np.random.default_rng(7)
        x = np.ascontiguousarray(rng.uniform(0.0, 10.0, n))
        y = np.ascontiguousarray(rng.uniform(0.0, 10.0, n))
        z = np.zeros(n)
        w = rng.uniform(0.5, 1.5, n)
        h = lib.fc_field_create(1, 1, n, x.ctypes.data, y.ctypes.data, z.ctypes.data, 0,
                                None, None, 0, 0, w.ctypes.data, None, 0,
                                0.0, 0.0, 2, 0, 1, 3, 10)      # brute=True, KData
        out = [np.zeros(nb) for _ in range(5)]
        ps = [a.ctypes.data for a in out]
        rc = lib.fc_corr2_process_auto(1, 0, lo, hi, nb, math.log(hi / lo) / nb, 0.0, 0.0,
                                       -1e30, 1e30, 0.0, 0.0, 0.0, h, 1, 0,
                                       ps[0], None, None, None, ps[1], ps[2], ps[3], ps[4])
        lib.fc_field_free(h)
        print(json.dumps(dict(rc=int(rc), npairs=out[4].tolist(), weight=out[3].tolist())))
    """ % dict(py=str(ROOT / "python"))

    def _valid(path: Path) -> dict:
        res = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(valid_code), str(path)],
            cwd=str(ROOT), env=_child_env(), capture_output=True, text=True, timeout=900,
        )
        assert res.returncode == 0, f"valid child on {path.name} failed rc={res.returncode}\n{res.stderr[-3000:]}"
        return json.loads(res.stdout.strip().splitlines()[-1])

    gpu_ok = _valid(GPU_LIB)
    cpu_ok = _valid(CPU_LIB)
    assert gpu_ok["rc"] == 0 and cpu_ok["rc"] == 0, (gpu_ok["rc"], cpu_ok["rc"])
    np.testing.assert_array_equal(np.asarray(gpu_ok["npairs"]), np.asarray(cpu_ok["npairs"]))
    assert _rel(gpu_ok["weight"], cpu_ok["weight"]) <= 1e-13

    # ---- functional leg 3: rejected rc < 0 calls leave no sticky CUDA error on the live handle.
    lib = _configure_capi(ctypes.CDLL(str(GPU_LIB)))
    n = 64
    rng = np.random.default_rng(11)
    x = np.ascontiguousarray(rng.uniform(0.0, 1.0, n))
    y = np.ascontiguousarray(rng.uniform(0.0, 1.0, n))
    z = np.zeros(n)
    w = np.ones(n)
    h = lib.fc_field_create(0, 1, n, x.ctypes.data, y.ctypes.data, z.ctypes.data, 0,
                            None, None, 0, 0, w.ctypes.data, None, 0,
                            0.0, 0.0, 2, 0, 1, 3, 10)
    assert h >= 1
    try:
        buf = np.zeros(4096)
        p = buf.ctypes.data
        base = (0, 0, 0.5, 2.0)
        bad_calls = [
            lambda: lib.fc_corr2_process_auto(*base, 0, 0.5, 0.0, 0.0, -1e30, 1e30, 0.0, 0.0, 0.0,
                                              h, 1, 0, p, p, p, p, p, p, p, p),
            lambda: lib.fc_corr2_process_auto(*base, 8, 0.25, 0.0, 0.0, -1e30, 1e30, 0.0, 0.0, 0.0,
                                              h, 1, 0, p, p, p, p, None, p, p, p),
            lambda: lib.fc_corr2_process_auto(*base, 8, 0.25, 0.0, 0.0, -1e30, 1e30, 0.0, 0.0, 0.0,
                                              987654, 1, 0, p, p, p, p, p, p, p, p),
        ]
        for i, call in enumerate(bad_calls):
            rc = int(call())
            assert rc < 0, f"rejected call #{i} returned rc={rc}"
            assert _peek() == 0, f"rejected call #{i} left a sticky CUDA error"
        # Same handle, same context: a valid call still succeeds afterwards.
        rc = lib.fc_corr2_process_auto(*base, 8, 0.25, 0.0, 0.0, -1e30, 1e30, 0.0, 0.0, 0.0,
                                       h, 1, 0, p, p, p, p, p, p, p, p)
        assert int(rc) == 0, f"valid call after rejects returned rc={rc}"
        assert _peek() == 0
    finally:
        lib.fc_field_free(h)


# --------------------------------------------------------------------------------------------
# C3: raw C-ABI NULL-pointer guards on both libraries
# --------------------------------------------------------------------------------------------
_C3_N = 64
_C3_SENTINEL = 7.25
_C3_2PT_SLOTS = 8     # xi0..xi3, meanr, meanlogr, weight, npairs
_C3_3PT_SLOTS = 19    # z0..z7, md1, mld1, md2, mld2, md3, mld3, mu, mv, w, wi, nt


class _C3Rig:
    """Direct ctypes driver for the ``fc_corr*_process_*`` C ABI on one shared library."""

    def __init__(self, path: Path):
        self.lib = _configure_capi(ctypes.CDLL(str(path)))
        self.path = path
        rng = np.random.default_rng(1)
        self.x = np.ascontiguousarray(rng.uniform(0.0, 1.0, _C3_N))
        self.y = np.ascontiguousarray(rng.uniform(0.0, 1.0, _C3_N))
        self.z = np.ascontiguousarray(rng.uniform(0.0, 1.0, _C3_N))
        self.w = np.ones(_C3_N)
        self.d1 = np.ascontiguousarray(rng.normal(0.0, 0.2, _C3_N))
        self.d2 = np.ascontiguousarray(rng.normal(0.0, 0.2, _C3_N))
        self.handles = []

    # -- lifecycle ---------------------------------------------------------------------------
    def field(self, dtype: int) -> int:
        has_d = dtype > 1
        h = self.lib.fc_field_create(
            dtype, 1, _C3_N,
            self.x.ctypes.data, self.y.ctypes.data, self.z.ctypes.data, 0,
            self.d1.ctypes.data if has_d else None,
            self.d2.ctypes.data if has_d else None,
            1 if has_d else 0, 1 if has_d else 0,
            self.w.ctypes.data, None, 0,
            0.0, 0.0, 2, 0, 1, 3, 10,
        )
        assert h >= 1, f"{self.path.name}: field create for dtype={dtype} -> {h}"
        self.handles.append(h)
        return h

    def close(self) -> None:
        for h in reversed(self.handles):
            assert self.lib.fc_field_free(h) == 0
        self.handles.clear()

    # -- buffers -----------------------------------------------------------------------------
    @staticmethod
    def _slots(count: int, length: int):
        buf = np.full(count * length, _C3_SENTINEL)
        ptrs: list[int | None] = [buf.ctypes.data + i * length * 8 for i in range(count)]
        return buf, ptrs

    # -- 2-pt --------------------------------------------------------------------------------
    def corr2(self, kind: str, dtypes, handles, algo: int, nbins: int, ptrs):
        lo, hi = 0.5, 2.0
        binsize = math.log(hi / lo) / nbins
        if kind == "auto":
            return self.lib.fc_corr2_process_auto(
                dtypes, 0, lo, hi, nbins, binsize, 0.0, 0.0, -1e30, 1e30, 0.0, 0.0, 0.0,
                handles[0], 1, 0, *ptrs,
            )
        return self.lib.fc_corr2_process_cross(
            dtypes[0], dtypes[1], 0, lo, hi, nbins, binsize, 0.0, 0.0, -1e30, 1e30, 0.0, 0.0, 0.0,
            handles[0], handles[1], 1, 0, *ptrs,
        )

    def corr3(self, kind: str, dtypes, handles, nbins: int, nubins: int, ntot: int, ptrs):
        lo, hi = 0.5, 2.0
        binsize = math.log(hi / lo) / nbins
        geom = [
            lo, hi, nbins, binsize, 0.0, 0.0,
            0.1, 1.4, nubins, (1.4 - 0.1) / nubins, 0.0,
            -1.0, 1.0, 2, 1.0, 0.0,
            -1e30, 1e30, 0.0, 0.0, 0.0,
        ]
        bin_type = 4  # FC_LOGSAS
        if kind == "auto":
            return self.lib.fc_corr3_process_auto(dtypes[0], bin_type, *geom, handles[0], 1, 0, *ptrs)
        if kind == "cross12":
            return self.lib.fc_corr3_process_cross12(
                dtypes[0], dtypes[1], dtypes[2], bin_type, *geom,
                handles[0], handles[1], 0, 1, 0, *ptrs,
            )
        if kind == "cross21":
            return self.lib.fc_corr3_process_cross21(
                dtypes[0], dtypes[1], dtypes[2], bin_type, *geom,
                handles[0], handles[1], 0, 1, 0, *ptrs,
            )
        return self.lib.fc_corr3_process_cross(
            dtypes[0], dtypes[1], dtypes[2], bin_type, *geom,
            handles[0], handles[1], handles[2], 0, 1, 0, *ptrs,
        )


@pytest.mark.parametrize(
    "libname",
    [
        "libfcorr_cpu_gfortran.so",
        pytest.param(
            "libfcorr_gpu.so",
            marks=pytest.mark.skipif(
                not GPU_LIB.is_file(), reason="build/libfcorr_gpu.so not built"
            ),
        ),
    ],
)
def test_c3_capi_null_pointer_guards(libname):
    """A NULL pointer with the matching ``has_*`` flag must be rejected with ``-2``, not read."""
    path = BUILD / libname
    rig = _C3Rig(path)
    try:
        # ---- fc_field_create flags vs NULL pointers ---------------------------------------
        for flag, slot in (("has_z", "z"), ("has_d1", "d1"), ("has_d2", "d2"), ("has_wpos", "wpos")):
            kw = dict(z=None, has_z=0, d1=None, d2=None, has_d1=0, has_d2=0, wpos=None, has_wpos=0)
            kw[slot] = None
            kw[flag] = 1
            h = rig.lib.fc_field_create(
                0, 1, _C3_N,
                rig.x.ctypes.data, rig.y.ctypes.data, kw["z"], kw["has_z"],
                kw["d1"], kw["d2"], kw["has_d1"], kw["has_d2"],
                rig.w.ctypes.data, kw["wpos"], kw["has_wpos"],
                0.0, 0.0, 2, 0, 0, 3, 10,
            )
            assert int(h) == -2, f"{libname} {flag}=1 with {slot}=NULL -> {h}"

        h_n = rig.field(0)   # NData
        h_k = rig.field(1)   # KData
        h_g = rig.field(4)   # GData
        nb = 8

        # ---- fc_corr2_process_auto / _cross -----------------------------------------------
        def c2(kind, dtypes, handles, algo, drop):
            buf, ptrs = _C3Rig._slots(_C3_2PT_SLOTS, nb)
            for i in drop:
                ptrs[i] = None
            rc = int(rig.corr2(kind, dtypes, handles, algo, nb, ptrs))
            return rc, buf

        core = [4, 5, 6, 7]           # meanr, meanlogr, weight, npairs
        # NN (algo 0) requires all four scalar buffers; xi* may be NULL.
        for i, name in zip(core, ("meanr_p", "meanlogr_p", "weight_p", "npairs_p")):
            rc, buf = c2("auto", 0, [h_n], 0, [i])
            assert rc == -2, f"{libname} NN {name}=NULL -> {rc}"
            assert np.all(buf == _C3_SENTINEL), f"{libname} NN {name}=NULL wrote to outputs"
            rc, buf = c2("auto", 0, [h_n], 0, [0, 1, 2, 3])
            assert rc == 0, f"{libname} NN with xi0..xi3 NULL -> {rc}"
        # KK (algo 1): xi0 mandatory.
        rc, buf = c2("auto", 1, [h_k], 1, [0])
        assert rc == -2, f"{libname} KK xi0_p=NULL -> {rc}"
        assert np.all(buf == _C3_SENTINEL)
        rc, _ = c2("auto", 1, [h_k], 1, [1, 2, 3])
        assert rc == 0, f"{libname} KK xi1..xi3 NULL -> {rc}"
        # NG (algo 2, cross): xi0+xi1 mandatory.
        rc, buf = c2("cross", (0, 4), [h_n, h_g], 2, [1])
        assert rc == -2, f"{libname} NG xi1_p=NULL -> {rc}"
        assert np.all(buf == _C3_SENTINEL)
        rc, _ = c2("cross", (0, 4), [h_n, h_g], 2, [2, 3])
        assert rc == 0, f"{libname} NG xi2/xi3 NULL -> {rc}"
        # GG (algo 3): all four xi mandatory.
        for i, name in ((2, "xi2_p"), (3, "xi3_p")):
            rc, buf = c2("auto", 4, [h_g], 3, [i])
            assert rc == -2, f"{libname} GG {name}=NULL -> {rc}"
            assert np.all(buf == _C3_SENTINEL), f"{libname} GG {name}=NULL wrote to outputs"
        # GG cross also enforced.
        for i, name in ((2, "xi2_p"), (3, "xi3_p")):
            rc, _ = c2("cross", (4, 4), [h_g, h_g], 3, [i])
            assert rc == -2, f"{libname} GG cross {name}=NULL -> {rc}"
        rc, buf = c2("auto", 4, [h_g], 3, [])
        assert rc == 0, f"{libname} GG all xi valid -> {rc}"

        # ---- fc_corr3_process_{auto,cross12,cross21,cross} ---------------------------------
        nb3, nu = 4, 2
        ntot = nb3 * nb3 * nu      # LogSAS: nbins**2 * nubins == 32
        assert ntot == 32

        def c3(kind, dtypes, handles, drop, with_zeta=False):
            buf, ptrs = _C3Rig._slots(_C3_3PT_SLOTS, ntot)
            if not with_zeta:
                for i in range(8):
                    ptrs[i] = None
            for i in drop:
                ptrs[i] = None
            rc = int(rig.corr3(kind, dtypes, handles, nb3, nu, ntot, ptrs))
            return rc, buf

        # NNN has n_zeta == 0 (fc_multipole.f90:198-217), so zeta buffers may be NULL.
        for i, name in ((18, "nt_p"), (8, "md1_p")):
            rc, buf = c3("auto", (0,), [h_n], [i])
            assert rc == -2, f"{libname} NNN {name}=NULL -> {rc}"
            assert np.all(buf == _C3_SENTINEL), f"{libname} NNN {name}=NULL wrote to outputs"
        rc, buf = c3("auto", (0,), [h_n], [17, 0])   # wi_p and z0_p both NULL
        assert rc == 0, f"{libname} NNN wi_p/z0_p NULL -> {rc}"
        # Each corr3 entry point independently rejects a mandatory scalar buffer.
        for kind, handles in (("auto", [h_n]), ("cross12", [h_n, h_n]),
                              ("cross21", [h_n, h_n]), ("cross", [h_n, h_n, h_n])):
            dtypes = (0, 0, 0)
            rc, buf = c3(kind, dtypes, handles, [18])
            assert rc == -2, f"{libname} {kind} NNN nt_p=NULL -> {rc}"
            assert np.all(buf == _C3_SENTINEL), f"{libname} {kind} NNN nt_p=NULL wrote to outputs"
            rc, _ = c3(kind, dtypes, handles, [])
            assert rc == 0, f"{libname} {kind} NNN valid -> {rc}"

        # GGG has n_zeta == 8: every zeta buffer is mandatory, at every entry point.
        for kind, handles in (("auto", [h_g]), ("cross12", [h_g, h_g]),
                              ("cross21", [h_g, h_g]), ("cross", [h_g, h_g, h_g])):
            dtypes = (4, 4, 4)
            for i, name in ((0, "z0_p"), (7, "z7_p")):
                rc, buf = c3(kind, dtypes, handles, [i], with_zeta=True)
                assert rc == -2, f"{libname} {kind} GGG {name}=NULL -> {rc}"
                assert np.all(buf == _C3_SENTINEL), f"{libname} {kind} GGG {name}=NULL wrote to outputs"
            rc, _ = c3(kind, dtypes, handles, [], with_zeta=True)
            assert rc == 0, f"{libname} {kind} GGG valid -> {rc}"
    finally:
        rig.close()
        del rig
        gc.collect()


# --------------------------------------------------------------------------------------------
# C4: test-only env hooks are inert unless FCORR_ENABLE_TEST_HOOKS opts in
# --------------------------------------------------------------------------------------------
_C4_CHILD = """
import ctypes, json, sys
import numpy as np, treecorr, fcorr

fcorr.install(device=sys.argv[1], **({} if sys.argv[1] == "cpu" else dict(precision="fp64")))
lib = fcorr.backend.get_lib()
rng = np.random.default_rng(77)
n = 900
x = rng.uniform(0.0, 12.0, n)
y = rng.uniform(0.0, 12.0, n)
k = rng.normal(0.0, 0.3, n)
w = rng.uniform(0.5, 1.5, n)
cat = treecorr.Catalog(x=x, y=y, k=k, w=w)
st = {}
if sys.argv[1] == "gpu":
    lib.fc_gpu_reset_stats()
c = treecorr.NNNCorrelation(min_sep=0.5, max_sep=3.0, nbins=4, bin_type="LogSAS",
                            nphi_bins=3, min_phi=0.1, max_phi=1.4, bin_slop=0.0)
c.process(cat, algo="triangle")
arr = np.concatenate([np.asarray(c.ntri, dtype=np.float64).ravel(),
                      np.asarray(c.weight, dtype=np.float64).ravel(),
                      np.asarray(c.meand1, dtype=np.float64).ravel(),
                      np.asarray(c.meand2, dtype=np.float64).ravel(),
                      np.asarray(c.meand3, dtype=np.float64).ravel(),
                      np.asarray(c.meanphi, dtype=np.float64).ravel()])
out = dict(arr=arr.tolist(), ntri_sum=float(np.sum(c.ntri)))
if sys.argv[1] == "gpu":
    pv = ctypes.c_int64(); ms = ctypes.c_double(); ts = ctypes.c_int64(); gc_ = ctypes.c_int64()
    lib.fc_gpu_get_stats(ctypes.byref(pv), ctypes.byref(ms), ctypes.byref(ts), ctypes.byref(gc_))
    out.update(calls=int(gc_.value), slices=int(ts.value), max_ms=float(ms.value))
print(json.dumps(out))
"""


def _c4_child(device: str, **env_extra):
    res = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_C4_CHILD), device],
        cwd=str(ROOT), env=_child_env(OMP_NUM_THREADS=8, **env_extra),
        capture_output=True, text=True, timeout=900,
    )
    assert res.returncode == 0, (
        f"C4 {device} child failed rc={res.returncode}\n{res.stderr[-3000:]}"
    )
    return json.loads(res.stdout.strip().splitlines()[-1]), res.stderr


@pytest.mark.skipif(not GPU_LIB.is_file(), reason="build/libfcorr_gpu.so not built")
def test_c4_test_env_hooks_ignored_by_default():
    """``FCORR_TEST_FORCE_CPU_FALLBACK`` must be inert unless ``FCORR_ENABLE_TEST_HOOKS`` is on.

    All three legs run 3-pt GPU LogSAS NNN ``algo="triangle"`` in isolated interpreters with
    ``FCORR_BACKEND=gpu``.  With the gate closed the run must really execute on the GPU
    (``gpu_calls == 1``, ``total_slices > 0``) and print no CPU-recompute notice; with the gate
    open the hook fires, and because ``fcd_record_call()`` runs before the hook the call still
    counts, while no GPU slice is launched at all (``total_slices == 0``).
    """
    cpu_ref, _ = _c4_child("cpu")
    ref = np.asarray(cpu_ref["arr"], dtype=np.float64)
    assert cpu_ref["ntri_sum"] > 0.0, "CPU reference has no triangles"

    # (1) gate closed, in both spellings of "not enabled".
    for label, extra in (("unset", {}), ("=0", {"FCORR_ENABLE_TEST_HOOKS": "0"})):
        out, err = _c4_child("gpu", FCORR_BACKEND="gpu", FCORR_TEST_FORCE_CPU_FALLBACK="1", **extra)
        assert out["calls"] == 1, f"gate {label}: gpu_calls={out['calls']} (expected exactly 1)"
        assert out["slices"] > 0, f"gate {label}: no GPU slices launched (slices={out['slices']})"
        assert out["max_ms"] > 0.0, f"gate {label}: GPU slice timing not recorded"
        assert "recomputing on CPU" not in err, f"gate {label}: hook leaked through\n{err[-2000:]}"
        got = np.asarray(out["arr"], dtype=np.float64)
        assert _rel(got, ref) <= 1e-12, f"gate {label}: GPU result differs from CPU"

    # (2) gate open: the hook fires, on the GPU call that already counted, with no slices.
    out, err = _c4_child(
        "gpu", FCORR_BACKEND="gpu", FCORR_ENABLE_TEST_HOOKS="1", FCORR_TEST_FORCE_CPU_FALLBACK="1"
    )
    assert "recomputing on CPU" in err, f"hook did not fire with the gate open\n{err[-2000:]}"
    assert out["calls"] == 1, f"gpu_calls={out['calls']} (fcd_record_call runs before the hook)"
    assert out["slices"] == 0, f"hook still launched {out['slices']} GPU slices"
    got = np.asarray(out["arr"], dtype=np.float64)
    r = _rel(got, ref)
    assert r <= 1e-12, f"CPU fallback result differs from CPU reference (rel={r:.3e})"
