from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
total = comm.allreduce(rank + 1, op=MPI.SUM)
expected = size * (size + 1) // 2
assert total == expected, f"Allreduce mismatch on rank {rank}: {total} != {expected}"
if rank == 0:
    print(f"PASS: smoke_mpi size={size} allreduce={total}")
