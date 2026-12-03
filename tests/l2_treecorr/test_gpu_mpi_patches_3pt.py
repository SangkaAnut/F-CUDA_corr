"""Offline 2-rank MPI + GPU 3-point patch parity test for fcorr."""

from __future__ import annotations

import ctypes
import numpy as np
from mpi4py import MPI
import treecorr
import fcorr


def assert_close(name: str, got: np.ndarray, ref: np.ndarray, rtol: float = 1e-12) -> None:
    got_a = np.asarray(got)
    ref_a = np.asarray(ref)
    if np.iscomplexobj(got_a) or np.iscomplexobj(ref_a):
        assert_close(f"{name}.real", np.real(got_a), np.real(ref_a), rtol=rtol)
        assert_close(f"{name}.imag", np.imag(got_a), np.imag(ref_a), rtol=rtol)
        return
    got_f = np.asarray(got_a, dtype=np.float64)
    ref_f = np.asarray(ref_a, dtype=np.float64)
    diff = np.abs(got_f - ref_f)
    scale = np.maximum(np.abs(ref_f), 1.0 if "ntri" in name else 1e-30)
    mask = (ref_f != 0.0) | (got_f != 0.0)
    rel = np.max(diff[mask] / scale[mask]) if np.any(mask) else 0.0
    if "raw_ntri" in name:
        max_abs = float(np.max(diff))
        assert max_abs == 0.0, f"{name}: ntri max_abs={max_abs}"
    else:
        assert rel <= rtol, f"{name}: max rel={rel:.3e} > {rtol:.3e}"


def main() -> None:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    assert size >= 2, f"Expected >= 2 MPI ranks, got {size}"

    if fcorr.active_backend() is None or fcorr.active_backend().get("device") != "gpu":
        fcorr.install(device="gpu")
    lib = fcorr.get_lib()
    lib.fc_gpu_reset_stats()

    rng = np.random.default_rng(20260903)
    n = 300
    x = rng.uniform(0.0, 100.0, n)
    y = rng.uniform(0.0, 100.0, n)
    w = rng.uniform(0.3, 1.8, n)
    k = rng.normal(0.0, 0.2, n)
    g1 = rng.normal(0.0, 0.2, n)
    g2 = rng.normal(0.0, 0.2, n)

    if rank == 0:
        cat_tmp = treecorr.Catalog(x=x, y=y, w=w, k=k, g1=g1, g2=g2, npatch=4)
        centers = cat_tmp.patch_centers.copy()
    else:
        centers = None
    centers = comm.bcast(centers, root=0)

    cat = treecorr.Catalog(x=x, y=y, w=w, k=k, g1=g1, g2=g2, patch_centers=centers)

    cfg_sas = dict(bin_type="LogSAS", min_sep=2.0, max_sep=40.0, nbins=5, nphi_bins=4, bin_slop=0.1)
    cfg_mp = dict(bin_type="LogMultipole", min_sep=2.0, max_sep=40.0, nbins=5, max_n=3, bin_slop=0.1)

    nnn_sas = treecorr.NNNCorrelation(**cfg_sas)
    nnn_sas.process(cat, comm=comm)

    kkk_sas = treecorr.KKKCorrelation(**cfg_sas)
    kkk_sas.process(cat, comm=comm)

    ggg_mp = treecorr.GGGCorrelation(**cfg_mp)
    ggg_mp.process(cat, comm=comm)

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

    if rank == 0:
        fcorr.install(device="cpu", compiler="gfortran")
        cat_cpu = treecorr.Catalog(x=x, y=y, w=w, k=k, g1=g1, g2=g2, patch_centers=centers)

        nnn_cpu = treecorr.NNNCorrelation(**cfg_sas)
        nnn_cpu.process(cat_cpu)
        assert_close("NNN LogSAS ntri", nnn_sas.ntri, nnn_cpu.ntri)
        assert_close("NNN LogSAS weight", nnn_sas.weight, nnn_cpu.weight, rtol=1e-12)

        kkk_cpu = treecorr.KKKCorrelation(**cfg_sas)
        kkk_cpu.process(cat_cpu)
        assert_close("KKK LogSAS ntri", kkk_sas.ntri, kkk_cpu.ntri)
        assert_close("KKK LogSAS zeta", kkk_sas.zeta, kkk_cpu.zeta, rtol=1e-12)

        ggg_cpu = treecorr.GGGCorrelation(**cfg_mp)
        ggg_cpu.process(cat_cpu)
        assert_close("GGG LogMultipole ntri", ggg_mp.ntri, ggg_cpu.ntri)
        for zname in ("gam0", "gam1", "gam2", "gam3"):
            assert_close(f"GGG LogMultipole {zname}", getattr(ggg_mp, zname), getattr(ggg_cpu, zname), rtol=1e-12)

        print(
            f"PASS 2-rank MPI+GPU 3-pt patch test: ranks={size}, "
            f"gpu_calls_per_rank={all_calls}, max_slice_ms={max_slice.value:.2f}, "
            f"peak_vram_mib={peak_vram.value/(1024*1024):.2f}"
        )


if __name__ == "__main__":
    main()
