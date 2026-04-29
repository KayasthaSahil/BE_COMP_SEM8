"""
parallel_sort.py
----------------
Parallel Quicksort using MPI (mpi4py).

How to run:
    mpiexec -n 1 python parallel_sort.py   # 1 process (verify correctness)
    mpiexec -n 2 python parallel_sort.py   # 2 processes
    mpiexec -n 4 python parallel_sort.py   # 4 processes

The array size is controlled by the ARRAY_SIZE constant below.
For benchmarking across multiple sizes, use benchmark.py instead.
"""

import random
import heapq
from mpi4py import MPI


# ── Configuration ─────────────────────────────────────────────────────────────

import sys as _sys
ARRAY_SIZE = int(_sys.argv[1]) if len(_sys.argv) > 1 else 1_000_000


# ── Quicksort ─────────────────────────────────────────────────────────────────

def quicksort(arr):
    """Standard recursive quicksort. Returns a new sorted list."""
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr) // 2]
    left   = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right  = [x for x in arr if x > pivot]
    return quicksort(left) + middle + quicksort(right)


# ── k-way merge ───────────────────────────────────────────────────────────────

def kway_merge(sorted_chunks):
    """
    Merge a list of sorted lists into a single sorted list.
    Uses Python's heapq.merge which is an efficient O(N log k) k-way merge.
    """
    return list(heapq.merge(*sorted_chunks))


# ── Padding helper ────────────────────────────────────────────────────────────

def pad_array(arr, num_procs):
    """
    MPI_Scatter requires every chunk to be the same size.
    If len(arr) is not divisible by num_procs, pad with a sentinel value
    that will be stripped after gathering.
    Returns (padded_array, original_length).
    """
    original_length = len(arr)
    remainder = len(arr) % num_procs
    if remainder != 0:
        padding_needed = num_procs - remainder
        arr = arr + [None] * padding_needed   # None as sentinel
    return arr, original_length


def strip_padding(arr, original_length):
    """Remove sentinel padding added by pad_array."""
    return arr[:original_length]


# ── Main MPI logic ────────────────────────────────────────────────────────────

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()       # This process's ID (0 = master)
    size = comm.Get_size()       # Total number of processes

    # ── Step 1: Master generates the array ───────────────────────────────────
    original_length = None
    full_array = None

    if rank == 0:
        full_array = random.sample(range(ARRAY_SIZE * 10), ARRAY_SIZE)
        full_array, original_length = pad_array(full_array, size)
        chunk_size = len(full_array) // size
        chunks = [full_array[i * chunk_size : (i + 1) * chunk_size] for i in range(size)]
        print(f"[Master] Array size: {ARRAY_SIZE} | Processes: {size} | Chunk size per process: {chunk_size}")
    else:
        chunks = None

    # ── Step 2: Broadcast original_length so all processes know it ───────────
    original_length = comm.bcast(original_length, root=0)

    # ── Step 3: Scatter — distribute chunks to all processes ─────────────────
    comm.Barrier()                         # Synchronize before timing
    t_start = MPI.Wtime()                  # Start wall-clock timer

    local_chunk = comm.scatter(chunks, root=0)

    t_after_scatter = MPI.Wtime()

    # ── Step 4: Each process sorts its own chunk locally ─────────────────────
    # Remove any None sentinels from the chunk before sorting
    local_chunk = [x for x in local_chunk if x is not None]
    local_sorted = quicksort(local_chunk)

    t_after_sort = MPI.Wtime()

    # ── Step 5: Gather — collect sorted chunks back to master ─────────────────
    gathered = comm.gather(local_sorted, root=0)

    t_after_gather = MPI.Wtime()

    # ── Step 6: Master merges all sorted chunks ───────────────────────────────
    if rank == 0:
        final_sorted = kway_merge(gathered)
        t_end = MPI.Wtime()

        # Strip any leftover padding (already stripped per-chunk, but safety check)
        final_sorted = strip_padding(final_sorted, original_length)

        total_time       = t_end - t_start
        scatter_time     = t_after_scatter - t_start
        sort_time        = t_after_sort - t_after_scatter
        gather_time      = t_after_gather - t_after_sort
        merge_time       = t_end - t_after_gather

        print(f"\n[Master] Sorting complete.")
        print(f"  Total wall-clock time : {total_time:.6f} s")
        print(f"  Scatter time          : {scatter_time:.6f} s")
        print(f"  Local sort time       : {sort_time:.6f} s  (per process)")
        print(f"  Gather time           : {gather_time:.6f} s")
        print(f"  Merge time            : {merge_time:.6f} s")

        # Correctness check (disable for very large arrays to save time)
        if ARRAY_SIZE <= 500_000:
            assert final_sorted == sorted(final_sorted), "Merge correctness check failed!"
            print(f"  Correctness check     : PASSED")

        return total_time

    return None


if __name__ == "__main__":
    main()
