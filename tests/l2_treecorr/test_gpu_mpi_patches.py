"""Offline 2-rank MPI + GPU patch parity test for fcorr."""

from __future__ import annotations

import ctypes
import numpy as np
from mpi4py import MPI
import treecorr
import fcorr


def assert_close(name: str, got: np.ndarray, ref: np.ndarray, rtol: float = 1e-12) -> None:
    """Assert relative closeness matching Gate P6 tolerances."""
    got_f = np.asarray(got, dtype=np.float64)
    ref_f = np.asarray(ref, dtype=np.float64)
    diff = np.abs(got_f - ref_f)
    scale = np.maximum(np.abs(ref_f), 1.0 if "npairs" in name else 1e-30)
    mask = (ref_f != 0.0) | (got_f != 0.0)
    rel = np.max(diff[mask] / scale[mask]) if np.any(mask) else 0.0
    if "npairs" in name:
        max_abs = float(np.max(diff))
        assert max_abs == 0.0, f"{name}: npairs max_abs={max_abs}, got={got_f}, ref={ref_f}"
    else:
        assert rel <= rtol, f"{name}: max rel={rel:.3e} > {rtol:.3e}"


def main() -> None:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    assert size >= 2, f"Expected >= 2 MPI ranks, got {size}"

    # Ensure GPU backend is active on every MPI rank.
    if fcorr.active_backend() is None or fcorr.active_backend().get("device") != "gpu":
        fcorr.install(device="gpu")
    lib = fcorr.get_lib()
    lib.fc_gpu_reset_stats()

    rng1 = np.random.default_rng(20260601)
    rng2 = np.random.default_rng(20260602)
    n1, n2 = 2500, 2200

    x1 = rng1.uniform(0.0, 200.0, n1)
    y1 = rng1.uniform(0.0, 200.0, n1)
    w1 = rng1.uniform(0.2, 2.0, n1)
    g1_1 = rng1.normal(0.0, 0.25, n1)
    g2_1 = rng1.normal(0.0, 0.25, n1)

    x2 = rng2.uniform(0.0, 200.0, n2)
    y2 = rng2.uniform(0.0, 200.0, n2)
    w2 = rng2.uniform(0.2, 2.0, n2)
    g1_2 = rng2.normal(0.0, 0.25, n2)
    g2_2 = rng2.normal(0.0, 0.25, n2)

    if rank == 0:
        cat_tmp = treecorr.Catalog(x=x1, y=y1, w=w1, g1=g1_1, g2=g2_1, npatch=4)
        centers = cat_tmp.patch_centers.copy()
    else:
        centers = None
    centers = comm.bcast(centers, root=0)

    cat1 = treecorr.Catalog(x=x1, y=y1, w=w1, g1=g1_1, g2=g2_1, patch_centers=centers)
    cat2 = treecorr.Catalog(x=x2, y=y2, w=w2, g1=g1_2, g2=g2_2, patch_centers=centers)

    cfg = dict(min_sep=2.0, max_sep=60.0, nbins=10, bin_slop=0.1, angle_slop=0.1)

    nn_mpi = treecorr.NNCorrelation(**cfg)
    nn_mpi.process(cat1, comm=comm)

    gg_mpi = treecorr.GGCorrelation(**cfg)
    gg_mpi.process(cat1, comm=comm)

    ng_mpi = treecorr.NGCorrelation(**cfg)
    ng_mpi.process(cat1, cat2, comm=comm)

    peak_vram = ctypes.c_int64()
    max_slice = ctypes.c_double()
    total_slices = ctypes.c_int64()
    gpu_calls = ctypes.c_int64()
    lib.fc_gpu_get_stats(
        ctypes.byref(peak_vram),
        ctypes.byref(max_slice),
        ctypes.byref(total_slices),
        ctypes.byref(gpu_calls),
    )
    assert gpu_calls.value >= 3, f"Rank {rank}: expected >=3 GPU calls, got {gpu_calls.value}"
    assert max_slice.value < 500.0, f"Rank {rank}: max_slice={max_slice.value:.2f} ms"

    all_calls = comm.gather(gpu_calls.value, root=0)
    comm.Barrier()

    # Compare on rank 0 against single-rank CPU backend using fresh CPU Catalog handles.
    if rank == 0:
        fcorr.install(device="cpu", compiler="gfortran")
        cat1_cpu = treecorr.Catalog(x=x1, y=y1, w=w1, g1=g1_1, g2=g2_1, patch_centers=centers)
        cat2_cpu = treecorr.Catalog(x=x2, y=y2, w=w2, g1=g1_2, g2=g2_2, patch_centers=centers)

        nn_cpu = treecorr.NNCorrelation(**cfg)
        nn_cpu.process(cat1_cpu)
        assert_close("NN npairs", nn_mpi.npairs, nn_cpu.npairs)
        assert_close("NN weight", nn_mpi.weight, nn_cpu.weight, rtol=1e-12)

        gg_cpu = treecorr.GGCorrelation(**cfg)
        gg_cpu.process(cat1_cpu)
        assert_close("GG npairs", gg_mpi.npairs, gg_cpu.npairs)
        assert_close("GG xip", gg_mpi.xip, gg_cpu.xip, rtol=1e-12)
        assert_close("GG xim", gg_mpi.xim, gg_cpu.xim, rtol=1e-12)
        assert_close("GG xip_im", gg_mpi.xip_im, gg_cpu.xip_im, rtol=1e-12)
        assert_close("GG xim_im", gg_mpi.xim_im, gg_cpu.xim_im, rtol=1e-12)

        ng_cpu = treecorr.NGCorrelation(**cfg)
        ng_cpu.process(cat1_cpu, cat2_cpu)
        assert_close("NG npairs", ng_mpi.npairs, ng_cpu.npairs)
        assert_close("NG xi", ng_mpi.xi, ng_cpu.xi, rtol=1e-12)
        assert_close("NG xi_im", ng_mpi.xi_im, ng_cpu.xi_im, rtol=1e-12)

        print(
            f"PASS 2-rank MPI+GPU patch test: ranks={size}, "
            f"gpu_calls_per_rank={all_calls}, max_slice_ms={max_slice.value:.2f}"
        )


if __name__ == "__main__":
    main()
