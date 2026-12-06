"""P12 post-review regression suite for reports/CODE_REVIEW_MEMLEAK_COMPAT.md (all 15 findings).

Each test names the finding(s) it covers.  GPU workloads run strictly sequentially (in-process or
in a child interpreter that this process waits for); none overlap.  Process-isolated children are
used where the check depends on process-global state (field-handle table, VRAM accounting,
interpreter start-up / sitecustomize, OMP_NUM_THREADS).
"""

from __future__ import annotations

import concurrent.futures as cf
import contextlib
import ctypes
import gc
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import fcorr
import fcorr.backend as fbackend
from fcorr.backend import _configure_capi, get_lib

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
GPU_LIB = BUILD / "libfcorr_gpu.so"
CPU_LIB = BUILD / "libfcorr_cpu_gfortran.so"
FCORR2_GPU = BUILD / "fcorr2_gpu"
FCORR3_GPU = BUILD / "fcorr3_gpu"

pytestmark = pytest.mark.skipif(not GPU_LIB.is_file(), reason="build/libfcorr_gpu.so not built")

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


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    """Every test starts and ends with no fcorr backend and no control/test-hook env vars."""
    for name in _CTRL_ENV:
        monkeypatch.delenv(name, raising=False)
    if fcorr.active_backend() is not None:
        fcorr.uninstall()
    yield
    if fcorr.active_backend() is not None:
        fcorr.uninstall()
    gc.collect()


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
            rt.cudaMemGetInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            rt.cudaMemGetInfo.restype = ctypes.c_int32
            _CUDART = rt
            break
        else:  # pragma: no cover - environment problem
            pytest.skip("libcudart not loadable")
    return _CUDART


def _peek() -> int:
    return int(_cudart().cudaPeekAtLastError())


def _stats(lib) -> dict:
    pv, ms, ts, gcnt = ctypes.c_int64(), ctypes.c_double(), ctypes.c_int64(), ctypes.c_int64()
    lib.fc_gpu_get_stats(ctypes.byref(pv), ctypes.byref(ms), ctypes.byref(ts), ctypes.byref(gcnt))
    return {"peak": int(pv.value), "max_ms": float(ms.value), "slices": int(ts.value), "calls": int(gcnt.value)}


def _rel(a, b) -> float:
    """max|a-b| / max|b| over real and imaginary parts (gate P12.3 metric)."""
    a = np.asarray(a)
    b = np.asarray(b)
    if np.iscomplexobj(a) or np.iscomplexobj(b):
        a = np.concatenate([np.real(a).ravel(), np.imag(a).ravel()])
        b = np.concatenate([np.real(b).ravel(), np.imag(b).ravel()])
    den = float(np.max(np.abs(b))) if b.size else 0.0
    num = float(np.max(np.abs(a - b))) if a.size else 0.0
    return num if den == 0.0 else num / den


_COUNT_KEYS = ("npairs", "ntri")


def _assert_match(got, ref, keys, rtol, what=""):
    for k in keys:
        a = getattr(got, k)
        b = getattr(ref, k)
        if k in _COUNT_KEYS:
            np.testing.assert_array_equal(a, b, err_msg=f"{what} {k}")
        else:
            r = _rel(a, b)
            assert r <= rtol, f"{what} {k}: rel={r:.3e} > {rtol:.0e}"


@contextlib.contextmanager
def _backend(device, **kw):
    if device == "cpu":
        fcorr.install(device="cpu", compiler="gfortran")
    else:
        fcorr.install(device=device, **kw)
    try:
        yield get_lib()
    finally:
        fcorr.uninstall()


def _child_env(**extra) -> dict:
    env = dict(os.environ)
    for name in _CTRL_ENV:
        env.pop(name, None)
    pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT / "python") + (os.pathsep + pp if pp else "")
    env.update({k: str(v) for k, v in extra.items()})
    return env


def _run_child(code: str, timeout: float = 300, **env_extra) -> dict:
    """Run `code` in a fresh interpreter; it must print one JSON object as its last stdout line."""
    # The prelude is written at column 0; appended bodies are indented for readability inside the
    # test module, so dedent only the tail.  (Dedenting the whole string would leave the tail
    # indented and silently fold it into the last prelude function.)
    if code.startswith(_CHILD_PRELUDE):
        body = textwrap.dedent(code[len(_CHILD_PRELUDE):])
        code = _CHILD_PRELUDE + "\n" + body
    else:
        code = textwrap.dedent(code)
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT), env=_child_env(**env_extra), capture_output=True, text=True, timeout=timeout,
    )
    assert res.returncode == 0, f"child failed rc={res.returncode}\nSTDOUT:\n{res.stdout[-3000:]}\nSTDERR:\n{res.stderr[-3000:]}"
    return json.loads(res.stdout.strip().splitlines()[-1])


_CHILD_PRELUDE = """
import ctypes, gc, json, logging
import numpy as np, treecorr, fcorr
from fcorr.backend import get_lib
logging.disable(logging.WARNING)
rt = ctypes.CDLL("libcudart.so.13")
def mem_free_mib():
    f = ctypes.c_size_t(); t = ctypes.c_size_t()
    rt.cudaMemGetInfo(ctypes.byref(f), ctypes.byref(t))
    return f.value / 2**20
def lru_fields(cat, attr):
    lru = getattr(cat, attr, None)
    return [] if lru is None else [l[3] for l in lru.cache.values() if l[3] is not None]
def peak_bytes():
    pv, ms, ts, gc_ = ctypes.c_int64(), ctypes.c_double(), ctypes.c_int64(), ctypes.c_int64()
    get_lib().fc_gpu_get_stats(ctypes.byref(pv), ctypes.byref(ms), ctypes.byref(ts), ctypes.byref(gc_))
    return int(pv.value)
"""


def _flat_cat_data(n, seed, box=50.0, tight_pairs=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, box, n)
    y = rng.uniform(0.0, box, n)
    if tight_pairs:
        x = np.concatenate([x, x[:tight_pairs] + rng.normal(0.0, 0.02, tight_pairs)])
        y = np.concatenate([y, y[:tight_pairs] + rng.normal(0.0, 0.02, tight_pairs)])
    m = len(x)
    return dict(x=x, y=y, k=rng.normal(0.0, 0.3, m), g1=rng.normal(0.0, 0.2, m),
                g2=rng.normal(0.0, 0.2, m), w=rng.uniform(0.5, 1.5, m))


@pytest.fixture(autouse=True)
def _quiet_treecorr():
    import logging
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


# --------------------------------------------------------------------------------------------
# Finding #1: frontier spill (odd stack_top) parity, fp64 and fp32
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_f01_frontier_spill_odd_stack_top_parity(monkeypatch, precision):
    """FCORR_TEST_FR2_STACK_MAX=1001 (odd) forces the host spill path (top-half d2h via
    fcd_d2h_i32_off, odd stack_top at the cap) thousands of times on a small catalog."""
    import treecorr

    d = _flat_cat_data(3000, seed=5)
    lens = _flat_cat_data(600, seed=6)
    kw = dict(min_sep=0.5, max_sep=20.0, nbins=12, bin_slop=0.3)
    specs = [
        ("NN", treecorr.NNCorrelation, ["npairs", "weight", "meanr", "meanlogr"], False),
        ("GG", treecorr.GGCorrelation, ["npairs", "weight", "xip", "xim", "xip_im", "xim_im", "meanr"], False),
        ("NG", treecorr.NGCorrelation, ["npairs", "weight", "xi", "xi_im", "meanr"], True),
    ]

    def run_all():
        cat = treecorr.Catalog(**d)
        cl = treecorr.Catalog(x=lens["x"], y=lens["y"], w=lens["w"])
        out = {}
        for name, cls, _, cross in specs:
            c = cls(**kw)
            c.process(cl, cat) if cross else c.process(cat)
            out[name] = c
        return out

    with _backend("cpu"):
        ref = run_all()

    with _backend("gpu", precision=precision) as lib:
        lib.fc_gpu_reset_stats()
        base = run_all()
        st_base = _stats(lib)
        monkeypatch.setenv("FCORR_ENABLE_TEST_HOOKS", "1")
        monkeypatch.setenv("FCORR_TEST_FR2_STACK_MAX", "1001")
        lib.fc_gpu_reset_stats()
        spilled = run_all()
        st_spill = _stats(lib)
        monkeypatch.delenv("FCORR_TEST_FR2_STACK_MAX")
        assert _peek() == 0

    # The capped stack must actually have streamed through many more (spill/refill) slices.
    assert st_spill["slices"] > 20 * st_base["slices"], (st_base, st_spill)
    assert st_spill["max_ms"] < 500.0
    rtol = 1e-12 if precision == "fp64" else 1e-5
    for name, _, keys, _ in specs:
        _assert_match(spilled[name], ref[name], keys, rtol, f"{precision} spilled {name} vs CPU")
        # Spilling must not lose or duplicate any stack entry: identical to the un-capped run.
        _assert_match(spilled[name], base[name], keys, 1e-12, f"{precision} spilled vs unspilled {name}")


# --------------------------------------------------------------------------------------------
# Findings #2 and #15: per-window peak VRAM, explicit scratch release, events re-created
# --------------------------------------------------------------------------------------------
def test_f02_f15_peak_vram_uninflated_and_release_gpu_scratch():
    import treecorr

    small = _flat_cat_data(40, seed=11, box=10.0)
    big = _flat_cat_data(60_000, seed=12, box=100.0)
    with _backend("gpu") as lib:
        keep = treecorr.Catalog(**small)          # stays alive => scratch is retained
        g0 = treecorr.GGCorrelation(min_sep=0.5, max_sep=5.0, nbins=5)
        g0.process(keep)

        cat_big = treecorr.Catalog(**big)
        lib.fc_gpu_reset_stats()
        gb = treecorr.GGCorrelation(min_sep=0.5, max_sep=30.0, nbins=20, bin_slop=0.1)
        gb.process(cat_big)
        big_peak = _stats(lib)["peak"]
        assert big_peak > 20 * 2**20, f"big run should grow scratch beyond 20 MiB, got {big_peak}"
        del gb, cat_big
        gc.collect()

        # Window reset: only the live (40-point) field caches count, not retained scratch.
        lib.fc_gpu_reset_stats()
        assert _stats(lib)["peak"] < 2**20

        lib.fc_gpu_reset_stats()
        g1 = treecorr.GGCorrelation(min_sep=0.5, max_sep=5.0, nbins=5)
        g1.process(keep)
        st2 = _stats(lib)
        lib.fc_gpu_reset_stats()
        t1 = treecorr.NNNCorrelation(min_sep=0.5, max_sep=5.0, nbins=3, bin_type="LogRUV")
        t1.process(keep)
        st3 = _stats(lib)
        assert st2["peak"] < 10 * 2**20, f"40-pt 2-pt peak inflated: {st2['peak']} B"
        assert st3["peak"] < 10 * 2**20, f"40-pt 3-pt peak inflated: {st3['peak']} B"
        assert st2["calls"] == 1 and st3["calls"] == 1

        # Explicit release returns the retained arena (> 64 MiB here) to the driver.
        free_before = _mem_free_mib()
        assert fcorr.release_gpu_scratch() is True
        free_after = _mem_free_mib()
        assert free_after - free_before > 64.0, (free_before, free_after)

        # Arena and timing events are lazily re-created; results unchanged.
        lib.fc_gpu_reset_stats()
        g2 = treecorr.GGCorrelation(min_sep=0.5, max_sep=5.0, nbins=5)
        g2.process(keep)
        st4 = _stats(lib)
        assert st4["calls"] == 1 and st4["slices"] >= 1 and st4["max_ms"] > 0.0
        _assert_match(g2, g1, ["npairs", "weight", "xip", "xim"], 1e-12, "after release")
        assert _peek() == 0


def _mem_free_mib() -> float:
    f, t = ctypes.c_size_t(), ctypes.c_size_t()
    assert _cudart().cudaMemGetInfo(ctypes.byref(f), ctypes.byref(t)) == 0
    return f.value / 2**20


def test_f02_f15_last_field_free_and_uninstall_return_vram():
    """Process-isolated: freeing the last live field (or uninstall()) gives all scratch + field
    VRAM back to the driver (cudaMemGetInfo), and field-VRAM accounting returns to exactly 0."""
    out = _run_child(_CHILD_PRELUDE + """
    rng = np.random.default_rng(12)
    n = 60000
    d = dict(x=rng.uniform(0, 100, n), y=rng.uniform(0, 100, n),
             g1=rng.normal(0, .2, n), g2=rng.normal(0, .2, n))
    fcorr.install(device="gpu")
    lib = get_lib()
    tiny = treecorr.Catalog(x=rng.uniform(0, 1, 8), y=rng.uniform(0, 1, 8))
    treecorr.NNCorrelation(min_sep=.1, max_sep=1, nbins=2).process(tiny)   # CUDA context up
    del tiny; gc.collect()
    m0 = mem_free_mib()
    cat = treecorr.Catalog(**d)
    gg = treecorr.GGCorrelation(min_sep=.5, max_sep=30., nbins=20, bin_slop=.1); gg.process(cat)
    ggg = treecorr.GGGCorrelation(min_sep=1., max_sep=10., nbins=5, max_n=10, bin_type="LogMultipole")
    ggg.process(cat)
    m1 = mem_free_mib()
    ref_np = gg.npairs.copy(); ref_xip = gg.xip.copy()
    del cat, gg, ggg; gc.collect()          # last live field -> automatic release
    m2 = mem_free_mib()
    lib.fc_gpu_reset_stats(); field_peak_after_free = peak_bytes()

    cat = treecorr.Catalog(**d)              # handle/scratch re-created seamlessly
    gg = treecorr.GGCorrelation(min_sep=.5, max_sep=30., nbins=20, bin_slop=.1); gg.process(cat)
    same = bool(np.array_equal(gg.npairs, ref_np)) and float(np.max(np.abs(gg.xip - ref_xip))) <= 1e-12 * float(np.max(np.abs(ref_xip)))
    m3 = mem_free_mib()
    fcorr.uninstall()                        # field still alive: uninstall releases the arena
    m4 = mem_free_mib()
    del cat, gg; gc.collect()                # pinned lib frees the field after uninstall
    m5 = mem_free_mib()
    print(json.dumps(dict(m0=m0, m1=m1, m2=m2, m3=m3, m4=m4, m5=m5, same=same,
                          field_peak_after_free=field_peak_after_free,
                          peek=int(rt.cudaPeekAtLastError()))))
    """)
    assert out["m0"] - out["m1"] > 64.0, out          # the workload really used VRAM
    assert out["m2"] >= out["m0"] - 8.0, out           # all of it returned on last-field free
    assert out["field_peak_after_free"] == 0, out      # field VRAM accounting back to 0 bytes
    assert out["same"], out
    assert out["m4"] - out["m3"] > 32.0, out           # uninstall() released the arena
    assert out["m5"] >= out["m0"] - 8.0, out           # ... and the orphaned field was freed too
    assert out["peek"] == 0


# --------------------------------------------------------------------------------------------
# Finding #12: fields finalized after uninstall() free their handle via the pinned library
# --------------------------------------------------------------------------------------------
def test_f12_post_uninstall_field_free_recycles_handles_and_vram():
    out = _run_child(_CHILD_PRELUDE + """
    rng = np.random.default_rng(1)
    n = 50000
    x = rng.uniform(0, 100, n); y = rng.uniform(0, 100, n)
    handles = []; mem = []; pinned = []
    for it in range(70):                      # > 64 = one field-pool / GPU-slot chunk
        fcorr.install(device="gpu")
        cat = treecorr.Catalog(x=x, y=y)
        nn = treecorr.NNCorrelation(min_sep=1., max_sep=10., nbins=5); nn.process(cat)
        flds = lru_fields(cat, "_nfields")
        hs = sorted(int(f.data._handle) for f in flds)
        handles.append(hs)
        fcorr.uninstall()
        pinned.append(all(f.data._lib is not None for f in flds))
        del cat, nn, flds; gc.collect()
        mem.append(mem_free_mib())
    print(json.dumps(dict(handles=handles, mem=mem, pinned=pinned)))
    """)
    handles = out["handles"]
    assert all(h for h in handles), "no field handles observed"
    assert all(h == handles[0] for h in handles), f"handle slots leaked: {handles[:3]} ... {handles[-3:]}"
    assert max(max(h) for h in handles) <= 2
    assert all(out["pinned"])
    # 70 leaked 50k-point fields would hold > 300 MiB of node VRAM.
    assert out["mem"][-1] >= out["mem"][4] - 16.0, out["mem"]


def test_f12_cross_library_fields_raise():
    import treecorr

    a = _flat_cat_data(300, seed=21, box=10.0)
    b = _flat_cat_data(300, seed=22, box=10.0)
    kw = dict(min_sep=0.5, max_sep=5.0, nbins=5)
    fcorr.install(device="cpu", compiler="gfortran")
    cat_a = treecorr.Catalog(x=a["x"], y=a["y"])
    cat_b = treecorr.Catalog(x=b["x"], y=b["y"])
    treecorr.NNCorrelation(**kw).process(cat_a, cat_b)     # cat_a now caches a CPU-library field
    fcorr.install(device="gpu")
    cat_c = treecorr.Catalog(x=b["x"], y=b["y"])            # GPU-library field
    with pytest.raises(RuntimeError, match="different loaded fcorr libraries"):
        treecorr.NNCorrelation(**kw).process(cat_a, cat_c)
    fcorr.uninstall()
    del cat_a, cat_b, cat_c
    gc.collect()


# --------------------------------------------------------------------------------------------
# Finding #3: fix_upstream_quirks=1 parity across CPU, GPU fp64 and GPU fp32
# --------------------------------------------------------------------------------------------
def test_f03_fix_upstream_quirks_parity_cpu_gpu64_gpu32():
    """2-pt Log (NN, GG; tree) and 3-pt LogSAS triangle (NNN, GGG) with fix_upstream_quirks=1.

    The catalog adds tight pairs so cell triples with s12 == 0 (two leaves) and s13 > 0 reach the
    Quirk #5 branch of the LogSAS stop test with min_phi=0.1, max_phi=1.2 (-minvsq = -0.131 vs
    maxvsq = 0.990).  That quirk only changes pruning, so the fixed and unfixed CPU results must
    also agree."""
    import treecorr

    d = _flat_cat_data(300, seed=11, box=10.0, tight_pairs=60)
    sas = dict(min_sep=0.3, max_sep=3.0, nbins=5, min_phi=0.1, max_phi=1.2, nphi_bins=6,
               bin_type="LogSAS", bin_slop=0.5)
    specs = [
        ("NN", treecorr.NNCorrelation, dict(min_sep=0.1, max_sep=5.0, nbins=10, bin_slop=0.5), {},
         ["npairs", "weight", "meanr", "meanlogr"]),
        ("GG", treecorr.GGCorrelation, dict(min_sep=0.1, max_sep=5.0, nbins=10, bin_slop=0.5), {},
         ["npairs", "weight", "xip", "xim", "xip_im", "xim_im", "meanr"]),
        ("NNN", treecorr.NNNCorrelation, sas, {"algo": "triangle"},
         ["ntri", "weight", "meand1", "meand2", "meand3", "meanphi"]),
        ("GGG", treecorr.GGGCorrelation, sas, {"algo": "triangle"},
         ["ntri", "weight", "gam0", "gam1", "gam2", "gam3", "meand2"]),
    ]

    def run(device, quirks, **kw):
        with _backend(device, **kw) as lib:
            lib.fc_set_fix_upstream_quirks(quirks)
            try:
                assert lib.fc_get_fix_upstream_quirks() == quirks
                cat = treecorr.Catalog(**d)
                out = {}
                for name, cls, ckw, pkw, _ in specs:
                    c = cls(**ckw)
                    c.process(cat, **pkw)
                    out[name] = c
                return out
            finally:
                lib.fc_set_fix_upstream_quirks(0)
                assert lib.fc_get_fix_upstream_quirks() == 0

    cpu1 = run("cpu", 1)
    cpu0 = run("cpu", 0)
    g64 = run("gpu", 1, precision="fp64")
    g32 = run("gpu", 1, precision="fp32")
    assert _peek() == 0
    for name, _, _, _, keys in specs:
        _assert_match(g64[name], cpu1[name], keys, 1e-12, f"quirks=1 GPU fp64 {name}")
        _assert_match(g32[name], cpu1[name], keys, 1e-5, f"quirks=1 GPU fp32 {name}")
        _assert_match(g32[name], g64[name], keys, 1e-5, f"quirks=1 fp32 vs fp64 {name}")
        _assert_match(cpu1[name], cpu0[name], keys, 1e-12, f"CPU quirks 1 vs 0 {name}")


# --------------------------------------------------------------------------------------------
# Finding #3 follow-up: fp32 LogRUV skinny (u -> 0) and near-isosceles (u -> 1) triangles
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bin_slop", [0.0, 0.5])
def test_f03_fp32_logruv_skinny_and_tied_triangles_exact_ntri(bin_slop):
    """fp32 used to compute v = (d1-d2)/d3 with catastrophic cancellation for tiny d3 and to
    sort near-tied sides in fp32, dropping/moving triangles (ntri off by 1-2, rel 3e-5 > 1e-5)."""
    import treecorr

    d = _flat_cat_data(300, seed=11, box=10.0, tight_pairs=60)
    kw = dict(min_sep=0.3, max_sep=3.0, nbins=5, bin_type="LogRUV", bin_slop=bin_slop)
    keys = ["ntri", "weight", "meand1", "meand2", "meand3", "meanu", "meanv"]
    with _backend("cpu"):
        ref = treecorr.NNNCorrelation(**kw)
        ref.process(treecorr.Catalog(x=d["x"], y=d["y"], w=d["w"]))
    with _backend("gpu", precision="fp32"):
        got = treecorr.NNNCorrelation(**kw)
        got.process(treecorr.Catalog(x=d["x"], y=d["y"], w=d["w"]))
    _assert_match(got, ref, keys, 1e-5, f"fp32 LogRUV bin_slop={bin_slop}")


# --------------------------------------------------------------------------------------------
# Findings #4 and #5: negative rc propagation (C API) and CLI exit status
# --------------------------------------------------------------------------------------------
def _make_field(lib, n=64, seed=1, brute=0):
    rng = np.random.default_rng(seed)
    x = np.ascontiguousarray(rng.uniform(0.0, 1.0, n))
    y = np.ascontiguousarray(rng.uniform(0.0, 1.0, n))
    z = np.zeros(n)
    w = np.ones(n)
    h = lib.fc_field_create(0, 1, n, x.ctypes.data, y.ctypes.data, z.ctypes.data, 0,
                            None, None, 0, 0, w.ctypes.data, None, 0,
                            0.0, 0.0, 2, 0, brute, 3, 10)
    return h, (x, y, z, w)


def _corr3_auto(lib, handle, nbins, buf):
    p = buf.ctypes.data
    return lib.fc_corr3_process_auto(
        0, 3, 0.05, 0.5, nbins, np.log(10.0) / max(nbins, 1), 0.05, 0.0,
        0.0, 1.0, 2, 0.5, 0.05, 0.0, 1.0, 2, 0.5, 0.05,
        -1e30, 1e30, 0.0, 0.0, 0.0,
        handle, 1, 0, *([p] * 19))


def _corr2_auto(lib, handle, nbins, buf):
    p = buf.ctypes.data
    return lib.fc_corr2_process_auto(0, 0, 0.05, 0.5, nbins, np.log(10.0) / max(nbins, 1), 0.05, 0.0,
                                     -1e30, 1e30, 0.0, 0.0, 0.0, handle, 1, 0, *([p] * 8))


def test_f04_invalid_capi_calls_return_negative_rc_without_touching_outputs():
    lib = _configure_capi(ctypes.CDLL(str(GPU_LIB)))
    h, keep = _make_field(lib)
    assert h >= 1
    try:
        sentinel = 7.25
        cases = [
            ("corr2 nbins=0", lambda b: _corr2_auto(lib, h, 0, b)),
            ("corr2 bad handle", lambda b: _corr2_auto(lib, 987654, 4, b)),
            ("corr2 cross bad handle", lambda b: lib.fc_corr2_process_cross(
                0, 0, 0, 0.05, 0.5, 4, np.log(10.0) / 4, 0.05, 0.0, -1e30, 1e30, 0.0, 0.0, 0.0,
                h, 987654, 1, 0, *([b.ctypes.data] * 8))),
            ("corr3 nbins=0", lambda b: _corr3_auto(lib, h, 0, b)),
            ("corr3 bad handle", lambda b: _corr3_auto(lib, 987654, 4, b)),
            ("corr3 freed handle", lambda b: _corr3_auto(lib, 0, 4, b)),
        ]
        for name, call in cases:
            buf = np.full(4096, sentinel)
            rc = int(call(buf))
            assert rc < 0, f"{name}: rc={rc}"
            assert np.all(buf == sentinel), f"{name}: output buffer modified on failure"
            assert _peek() == 0, f"{name}: sticky CUDA error"
        # The library state is not poisoned: valid calls still succeed on the same handle.
        buf = np.zeros(4096)
        assert int(_corr2_auto(lib, h, 4, buf)) == 0
        buf = np.zeros(4096)
        assert int(_corr3_auto(lib, h, 4, buf)) == 0
        assert _peek() == 0
    finally:
        assert lib.fc_field_free(h) == 0
        assert lib.fc_field_free(h) < 0           # double free is rejected, not a crash
    del keep


def _cli_workdir(tmp_path: Path) -> Path:
    rng = np.random.default_rng(1)
    n = 300
    np.savetxt(tmp_path / "cat.dat", np.column_stack([
        rng.uniform(0, 10, n), rng.uniform(0, 10, n),
        rng.normal(0, .2, n), rng.normal(0, .2, n), rng.normal(0, .2, n)]))
    common = "file_name = cat.dat\nx_col = 1\ny_col = 2\nk_col = 3\ng1_col = 4\ng2_col = 5\nverbose = 0\n"
    (tmp_path / "two.params").write_text(
        common + "min_sep = 0.5\nmax_sep = 5.0\nnbins = 6\nnn_file_name = out_nn.dat\ngg_file_name = out_gg.dat\n")
    (tmp_path / "three.params").write_text(
        common + "min_sep = 0.5\nmax_sep = 3.0\nnbins = 4\nmin_u = 0.2\nmax_u = 0.8\nnubins = 3\n"
        "min_v = 0.0\nmax_v = 0.6\nnvbins = 3\nnnn_file_name = out_nnn.dat\nggg_file_name = out_ggg.dat\n")
    return tmp_path


_CLIS = [
    pytest.param(FCORR2_GPU, "two.params", ("out_nn.dat", "out_gg.dat"), id="fcorr2_gpu"),
    pytest.param(FCORR3_GPU, "three.params", ("out_nnn.dat", "out_ggg.dat"), id="fcorr3_gpu"),
]


def _cli(exe, params, cwd, args=(), **env):
    return subprocess.run([str(exe), params, *args], cwd=str(cwd), env=_child_env(**env),
                          capture_output=True, text=True, timeout=300)


def _outputs_absent(cwd: Path, outs) -> bool:
    return not any((cwd / o).exists() for o in outs)


@pytest.mark.parametrize("exe,params,outs", _CLIS)
def test_f05_cli_negative_rc_exits_nonzero_without_output(tmp_path, exe, params, outs):
    wd = _cli_workdir(tmp_path)
    res = _cli(exe, params, wd, ["nbins=0"])           # C API returns rc = -2 (nbins <= 0)
    assert res.returncode != 0
    assert "failed with error code" in res.stderr
    assert _outputs_absent(wd, outs), "bogus output written on failure"
    res = _cli(exe, params, wd, ["gpu_precision=float32"])   # explicit invalid config key
    assert res.returncode != 0
    assert "invalid gpu_precision" in res.stderr
    assert _outputs_absent(wd, outs)


# --------------------------------------------------------------------------------------------
# Finding #14: CLI boolean/precision env parsing shared with Python
# --------------------------------------------------------------------------------------------
def _numeric_rows(path: Path) -> np.ndarray:
    return np.loadtxt(path, comments="#")


@pytest.mark.parametrize("exe,params,outs", _CLIS)
def test_f14_cli_env_parsing_yes_on_and_invalid_precision_warning(tmp_path, exe, params, outs):
    wd = _cli_workdir(tmp_path)

    def run_ok(**env):
        res = _cli(exe, params, wd, **env)
        assert res.returncode == 0, res.stderr
        data = {o: _numeric_rows(wd / o) for o in outs}
        for o in outs:
            (wd / o).unlink()
        return res, data

    _, ref = run_ok(FCORR_GPU_DETERMINISTIC="1")
    for val in ("yes", "on", "YES", " On "):
        res, data = run_ok(FCORR_GPU_DETERMINISTIC=val)
        assert "WARNING" not in res.stderr, (val, res.stderr)
        for o in outs:      # deterministic mode really enabled => bitwise identical files
            assert np.array_equal(data[o], ref[o]), (val, o)
    res, data = run_ok(FCORR_GPU_DETERMINISTIC="bogus")
    assert "WARNING" in res.stderr and "FCORR_GPU_DETERMINISTIC" in res.stderr
    res, data = run_ok(FCORR_GPU_PRECISION="float32", FCORR_GPU_DETERMINISTIC="1")
    assert "WARNING" in res.stderr and "FCORR_GPU_PRECISION" in res.stderr
    for o in outs:          # fell back to fp64 (deterministic) => identical to the reference
        assert np.array_equal(data[o], ref[o]), o
    res = _cli(exe, params, wd, ["gpu_precision=float32"])
    assert res.returncode != 0 and _outputs_absent(wd, outs)


# --------------------------------------------------------------------------------------------
# Finding #6: upload rollback / handle retry, VRAM accounting
# --------------------------------------------------------------------------------------------
def test_f06_repeated_uploads_handle_reuse_and_vram_accounting():
    out = _run_child(_CHILD_PRELUDE + """
    rng = np.random.default_rng(6)
    def data(n, seed):
        r = np.random.default_rng(seed)
        return dict(x=r.uniform(0, 20, n), y=r.uniform(0, 20, n), g1=r.normal(0, .2, n), g2=r.normal(0, .2, n))
    dA = data(3000, 1); dB = data(4500, 2)
    def corrs(cat):
        gt = treecorr.GGCorrelation(min_sep=.5, max_sep=5., nbins=6); gt.process(cat)          # tree nodes
        gm = treecorr.GGGCorrelation(min_sep=.5, max_sep=3., nbins=3, max_n=4, bin_type="LogMultipole")
        gm.process(cat)                                                                       # + sumsq
        ge = treecorr.GGCorrelation(min_sep=.5, max_sep=5., nbins=6, brute=True); ge.process(cat)  # exact
        return gt, gm, ge
    fcorr.install(device="cpu")
    refB = corrs(treecorr.Catalog(**dB))
    fcorr.uninstall()

    fcorr.install(device="gpu"); lib = get_lib()
    cat = treecorr.Catalog(**dA); cat.resize_cache(4)
    peaks = []
    for rep in range(3):                       # repeated tree + sumsq + exact use of the same handles
        corrs(cat)
        lib.fc_gpu_reset_stats(); peaks.append(peak_bytes())
    hA = sorted(int(f.data._handle) for f in lru_fields(cat, "_gfields"))
    del cat; gc.collect()
    lib.fc_gpu_reset_stats(); zero_after_free = peak_bytes()
    catB = treecorr.Catalog(**dB); catB.resize_cache(4)   # re-uses the freed handle / GPU slots
    gotB = corrs(catB)
    hB = sorted(int(f.data._handle) for f in lru_fields(catB, "_gfields"))
    ok = []
    for g, r in zip(gotB, refB):
        for k in ("npairs", "ntri"):
            if hasattr(g, k): ok.append(bool(np.array_equal(getattr(g, k), getattr(r, k))))
        for k in ("xip", "xim", "gam0", "weight"):
            if hasattr(g, k):
                a = np.asarray(getattr(g, k)); b = np.asarray(getattr(r, k))
                ok.append(float(np.max(np.abs(a - b))) <= 1e-12 * float(np.max(np.abs(b))))
    print(json.dumps(dict(peaks=peaks, zero_after_free=zero_after_free, hA=hA, hB=hB, ok=ok,
                          peek=int(rt.cudaPeekAtLastError()))))
    """)
    peaks = out["peaks"]
    assert peaks[0] > 0 and peaks[0] == peaks[1] == peaks[2], peaks   # no double-counted uploads
    assert out["zero_after_free"] == 0
    assert out["hA"] and set(out["hB"]) <= set(out["hA"]), (out["hA"], out["hB"])
    assert all(out["ok"]), out["ok"]
    assert out["peek"] == 0


# --------------------------------------------------------------------------------------------
# Finding #7: concurrent ThreadPoolExecutor GPU calls
# --------------------------------------------------------------------------------------------
def test_f07_threadpool_concurrent_gg_and_nnn_on_gpu():
    import treecorr

    d2 = _flat_cat_data(20_000, seed=71, box=50.0)
    d3 = _flat_cat_data(400, seed=72, box=10.0)
    gg_kw = dict(min_sep=0.5, max_sep=10.0, nbins=10, bin_slop=0.2)
    nnn_kw = dict(min_sep=0.5, max_sep=3.0, nbins=3, bin_type="LogRUV", nubins=3, nvbins=3)
    with _backend("gpu"):
        shared2 = treecorr.Catalog(**d2)
        shared3 = treecorr.Catalog(x=d3["x"], y=d3["y"], w=d3["w"])
        ref_gg = treecorr.GGCorrelation(**gg_kw)
        ref_gg.process(shared2)
        ref_nnn = treecorr.NNNCorrelation(**nnn_kw)
        ref_nnn.process(shared3)

        def job(i):
            if i % 2 == 0:
                cat = shared2 if i % 4 == 0 else treecorr.Catalog(**d2)       # shared + private fields
                c = treecorr.GGCorrelation(**gg_kw)
            else:
                cat = shared3 if i % 4 == 1 else treecorr.Catalog(x=d3["x"], y=d3["y"], w=d3["w"])
                c = treecorr.NNNCorrelation(**nnn_kw)
            c.process(cat)
            return i, c

        with cf.ThreadPoolExecutor(max_workers=6) as ex:
            results = list(ex.map(job, range(12)))
        assert _peek() == 0
        for i, c in results:
            if i % 2 == 0:
                _assert_match(c, ref_gg, ["npairs", "weight", "xip", "xim", "meanr"], 1e-12, f"thread {i} GG")
            else:
                _assert_match(c, ref_nnn, ["ntri", "weight", "meand2", "meanu", "meanv"], 1e-12, f"thread {i} NNN")


# --------------------------------------------------------------------------------------------
# Findings #8 and #9: deterministic=True bitwise repeatability and OMP 1 vs 8 invariance
# --------------------------------------------------------------------------------------------
_DET_CODE = _CHILD_PRELUDE + """
import sys
device = sys.argv[1] if len(sys.argv) > 1 else "gpu"
if device == "gpu":
    fcorr.install(device="gpu", deterministic=True)
    assert fcorr.get_gpu_deterministic() is True
else:
    fcorr.install(device="cpu")
rng = np.random.default_rng(909)
n2 = 2000
flat = dict(x=rng.uniform(0, 20, n2), y=rng.uniform(0, 20, n2))
sph = dict(ra=rng.uniform(10, 14, n2), dec=rng.uniform(-2, 2, n2), ra_units="deg", dec_units="deg")
g1 = rng.normal(0, .2, n2); g2 = rng.normal(0, .2, n2); w = rng.uniform(.5, 1.5, n2)
nl = 400
out = {}
def pack(c, keys):
    arrs = []
    for k in keys:
        v = np.asarray(getattr(c, k))
        arrs += [np.real(v).ravel(), np.imag(v).ravel()] if np.iscomplexobj(v) else [v.ravel().astype(np.float64)]
    return np.concatenate(arrs).tolist()
for geom, pos, kw in (("flat", flat, dict(min_sep=.3, max_sep=5., nbins=8)),
                      ("sph", sph, dict(min_sep=3., max_sep=60., nbins=8, sep_units="arcmin"))):
    src = treecorr.Catalog(g1=g1, g2=g2, w=w, **pos)
    lpos = {k: (v[:nl] if isinstance(v, np.ndarray) else v) for k, v in pos.items()}
    lens = treecorr.Catalog(w=w[:nl], **lpos)
    for mode, extra in (("tree", dict(bin_slop=0.2)), ("exact", dict(brute=True))):
        c = treecorr.NNCorrelation(**kw, **extra); c.process(src)
        out[f"NN_{geom}_{mode}"] = pack(c, ["npairs", "weight", "meanr", "meanlogr"])
        c = treecorr.NGCorrelation(**kw, **extra); c.process(lens, src)
        out[f"NG_{geom}_{mode}"] = pack(c, ["npairs", "weight", "xi", "xi_im", "meanr", "meanlogr"])
        c = treecorr.GGCorrelation(**kw, **extra); c.process(src)
        out[f"GG_{geom}_{mode}"] = pack(c, ["npairs", "weight", "xip", "xim", "xip_im", "xim_im", "meanr"])
n3 = 250
r3 = np.random.default_rng(31)
cat3 = treecorr.Catalog(x=r3.uniform(0, 10, n3), y=r3.uniform(0, 10, n3), g1=r3.normal(0, .2, n3),
                        g2=r3.normal(0, .2, n3), w=r3.uniform(.5, 1.5, n3))
for bt, kw, pkw in (("LogRUV", dict(min_u=.2, max_u=.8, nubins=3, min_v=0., max_v=.6, nvbins=3), {}),
                    ("LogSAS", dict(nphi_bins=5), dict(algo="triangle")),
                    ("LogMultipole", dict(max_n=4), {})):
    for nm, cls, keys in (("NNN", treecorr.NNNCorrelation, ["ntri", "weight", "meand2"]),
                          ("GGG", treecorr.GGGCorrelation, ["ntri", "weight", "gam0", "gam1", "gam2", "gam3"])):
        c = cls(min_sep=.5, max_sep=4., nbins=4, bin_type=bt, **kw); c.process(cat3, **pkw)
        out[f"{nm}_{bt}"] = pack(c, keys)
out["_peek"] = int(rt.cudaPeekAtLastError()) if device == "gpu" else 0
print(json.dumps(out))
"""


def _det_child(device: str, omp: int) -> dict:
    res = subprocess.run([sys.executable, "-c", textwrap.dedent(_DET_CODE), device], cwd=str(ROOT),
                         env=_child_env(OMP_NUM_THREADS=omp), capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stderr[-3000:]
    return json.loads(res.stdout.strip().splitlines()[-1])


def test_f08_f09_deterministic_bitwise_2pt_and_3pt_across_runs_and_omp_threads():
    r1a = _det_child("gpu", 1)
    r1b = _det_child("gpu", 1)
    r8 = _det_child("gpu", 8)
    cpu = _det_child("cpu", 8)
    assert r1a.pop("_peek") == 0 and r1b.pop("_peek") == 0 and r8.pop("_peek") == 0
    cpu.pop("_peek")
    assert sum(k.startswith(("NN_", "NG_", "GG_")) for k in r1a) == 12
    assert sum(k.startswith(("NNN_", "GGG_")) for k in r1a) == 6
    for k, va in r1a.items():
        a = np.array(va)
        b = np.array(r1b[k])
        c = np.array(r8[k])
        assert np.array_equal(a, b), f"{k}: run-to-run difference {np.max(np.abs(a - b)):.3e}"
        assert np.array_equal(a, c), f"{k}: OMP 1 vs 8 difference {np.max(np.abs(a - c)):.3e}"
        ref = np.array(cpu[k])
        r = float(np.max(np.abs(a - ref)) / max(np.max(np.abs(ref)), 1e-300))
        assert r <= 1e-12, f"{k}: deterministic GPU vs CPU rel={r:.3e}"


# --------------------------------------------------------------------------------------------
# Finding #10: deep-tree deterministic pre-expansion and 3-pt spill-cap overflow recovery
# --------------------------------------------------------------------------------------------
def _deep_cat_data():
    """Uniform field + a 0.05-wide clump + a geometrically shrinking spiral => deep, unbalanced tree.

    The tail must not be exactly collinear: for three exactly collinear points the sign of the
    triangle orientation cross product is a knife-edge, and TreeCorr's own ntri then depends on
    the traversal order of the tree (verified: upstream TreeCorr 5.1.4 gives different ntri for
    the same 30 collinear points in different input orders).  A fixed angular step keeps the tail
    hierarchically spaced (radius halves every step) while making every triangle non-degenerate,
    so the GPU/CPU comparison is well posed.
    """
    rng = np.random.default_rng(3)
    k = np.arange(30)
    r_tail = 1.5 * 0.5 ** k
    th_tail = 0.7 * k
    x = np.concatenate([rng.uniform(0, 8, 200), rng.normal(2, 0.05, 60),
                        6.0 + r_tail * np.cos(th_tail)])
    y = np.concatenate([rng.uniform(0, 8, 200), rng.normal(6, 0.05, 60),
                        3.0 + r_tail * np.sin(th_tail)])
    n = len(x)
    return dict(x=x, y=y, g1=rng.normal(0, .2, n), g2=rng.normal(0, .2, n), w=rng.uniform(.5, 1.5, n))


_F10_SPECS = [
    ("NNN_RUV", "NNNCorrelation", dict(min_sep=0.2, max_sep=4.0, nbins=4, bin_type="LogRUV", nubins=3, nvbins=3,
                                       bin_slop=0.0), {}, ["ntri", "weight", "meand2", "meanu", "meanv"]),
    ("GGG_SAS", "GGGCorrelation", dict(min_sep=0.2, max_sep=4.0, nbins=4, bin_type="LogSAS", nphi_bins=5),
     {"algo": "triangle"}, ["ntri", "weight", "gam0", "gam1", "gam2", "gam3", "meand2"]),
]


def _f10_run():
    import treecorr

    cat = treecorr.Catalog(**_deep_cat_data())
    out = {}
    for name, cls, kw, pkw, _ in _F10_SPECS:
        c = getattr(treecorr, cls)(**kw)
        c.process(cat, **pkw)
        out[name] = c
    return out


@pytest.fixture(scope="module")
def f10_cpu_ref():
    with _backend("cpu"):
        return _f10_run()


def test_f10_deterministic_host_preexpansion_deep_tree(monkeypatch, f10_cpu_ref):
    monkeypatch.setenv("FCORR_ENABLE_TEST_HOOKS", "1")
    monkeypatch.setenv("FCORR_TEST_DET_HCAP", "4")      # pre-expand every seed with h-sum > 4
    with _backend("gpu", deterministic=True) as lib:
        lib.fc_gpu_reset_stats()
        a = _f10_run()
        st = _stats(lib)
        b = _f10_run()
        assert _peek() == 0
    assert st["max_ms"] < 500.0
    for name, _, _, _, keys in _F10_SPECS:
        _assert_match(a[name], f10_cpu_ref[name], keys, 1e-12, f"det HCAP=4 {name} vs CPU")
        for k in keys:
            assert np.array_equal(np.asarray(getattr(a[name], k)), np.asarray(getattr(b[name], k))), (name, k)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_f10_spill_cap_growth_recovers_without_rc14(monkeypatch, precision, f10_cpu_ref, capfd):
    monkeypatch.setenv("FCORR_ENABLE_TEST_HOOKS", "1")
    monkeypatch.setenv("FCORR_TEST_INIT_SPILL_CAP", "64")    # tiny device spill queue => h_err /= 0
    with _backend("gpu", precision=precision) as lib:
        got = _f10_run()                                    # would raise "error code -14" before
        assert _peek() == 0
        assert _stats(lib)["max_ms"] < 500.0
    assert "recomputing on CPU" not in capfd.readouterr().err   # recovered on the GPU itself
    rtol = 1e-12 if precision == "fp64" else 1e-5
    for name, _, _, _, keys in _F10_SPECS:
        _assert_match(got[name], f10_cpu_ref[name], keys, rtol, f"{precision} spill-cap=64 {name}")


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_f10_spill_cap_ceiling_falls_back_to_cpu(monkeypatch, precision, f10_cpu_ref, capfd):
    # spill_cap == spill_cap_max means the queue cannot grow.  Spilling itself needs a *full*
    # per-thread DFS stack (64 entries), which no test-sized catalogue reaches, so the ceiling
    # branch is entered deterministically through the explicit force hook instead (same
    # precondition as production: acc untouched, GPU cannot finish -> notice + CPU recompute).
    monkeypatch.setenv("FCORR_ENABLE_TEST_HOOKS", "1")
    monkeypatch.setenv("FCORR_TEST_INIT_SPILL_CAP", "8")
    monkeypatch.setenv("FCORR_TEST_MAX_SPILL_CAP", "8")
    monkeypatch.setenv("FCORR_TEST_FORCE_CPU_FALLBACK", "1")
    with _backend("gpu", precision=precision):
        got = _f10_run()
        assert _peek() == 0
    assert "recomputing on CPU" in capfd.readouterr().err
    # The fallback recomputes on the *CPU* path, so this is exact for both precisions.
    for name, _, _, _, keys in _F10_SPECS:
        _assert_match(got[name], f10_cpu_ref[name], keys, 1e-12, f"{precision} CPU-fallback {name}")


# --------------------------------------------------------------------------------------------
# Findings #11 and #13: env resilience at start-up, explicit errors, older .so symbol binding
# --------------------------------------------------------------------------------------------
def test_f11_sitecustomize_invalid_env_warns_and_still_installs_gpu():
    res = subprocess.run(
        [sys.executable, "-c", textwrap.dedent("""
            import json, fcorr, treecorr
            print(json.dumps(dict(active=fcorr.active_backend(), prec=fcorr.get_gpu_precision(),
                                  det=fcorr.get_gpu_deterministic(),
                                  hooked=bool(getattr(treecorr._treecorr, "_is_fcorr_backend", False)))))
        """)],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120,
        env=_child_env(FCORR_BACKEND="gpu", FCORR_GPU_PRECISION="float32", FCORR_GPU_DETERMINISTIC="bogus"),
    )
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout.strip().splitlines()[-1])
    assert "RuntimeWarning" in res.stderr
    assert "FCORR_GPU_PRECISION" in res.stderr and "FCORR_GPU_DETERMINISTIC" in res.stderr
    assert out["active"] is not None and out["active"]["device"] == "gpu"
    assert out["prec"] == "fp64" and out["det"] is False and out["hooked"] is True


def test_f11_explicit_invalid_arguments_still_raise():
    with pytest.raises(ValueError):
        fcorr.install(device="gpu", precision="float32")
    with pytest.raises(ValueError):
        fcorr.install(device="gpu", deterministic="bogus")
    assert fcorr.active_backend() is None
    with _backend("gpu"):
        with pytest.raises(ValueError):
            fcorr.set_gpu_precision("float32")
        with pytest.raises(ValueError):
            fcorr.set_gpu_deterministic("maybe")
        assert fcorr.get_gpu_precision() == "fp64" and fcorr.get_gpu_deterministic() is False


_P12_SYMBOLS = ("fc_set_gpu_precision", "fc_get_gpu_precision", "fc_set_gpu_deterministic",
                "fc_get_gpu_deterministic", "fc_gpu_release_scratch")


class _OldLibProxy:
    """A CDLL stand-in for a pre-P12 library: identical, minus the optional P12 symbols."""

    def __init__(self, real):
        object.__setattr__(self, "_real", real)

    def __getattr__(self, name):
        if name in _P12_SYMBOLS:
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "_real"), name)


def test_f13_old_library_without_p12_symbols(monkeypatch):
    import treecorr

    real_cdll = ctypes.CDLL
    monkeypatch.setattr(fbackend.ctypes, "CDLL", lambda path, *a, **k: _OldLibProxy(real_cdll(path, *a, **k)))
    info = fcorr.install(device="gpu")                       # defaults: fp64, non-deterministic
    assert info["precision"] == "fp64" and info["deterministic"] is False
    assert not hasattr(get_lib(), "fc_gpu_release_scratch")
    assert fcorr.release_gpu_scratch() is False              # safe no-op
    c = treecorr.NNCorrelation(min_sep=0.5, max_sep=5.0, nbins=5)
    d = _flat_cat_data(200, seed=3, box=10.0)
    c.process(treecorr.Catalog(x=d["x"], y=d["y"]))
    assert c.npairs.sum() > 0
    for call in (lambda: fcorr.set_gpu_precision("fp32"), lambda: fcorr.set_gpu_deterministic(True),
                 lambda: fcorr.get_gpu_precision(), lambda: fcorr.get_gpu_deterministic()):
        with pytest.raises(RuntimeError, match="does not export"):
            call()
    fcorr.uninstall()                                         # must not touch the missing symbol
    for kw in (dict(precision="fp32"), dict(deterministic=True)):
        with pytest.raises(RuntimeError, match="does not export"):
            fcorr.install(device="gpu", **kw)
    del c
    gc.collect()
