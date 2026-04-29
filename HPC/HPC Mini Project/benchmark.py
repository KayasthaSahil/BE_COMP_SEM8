"""
benchmark.py
------------
Runs sequential and parallel quicksort across all array sizes and
process counts, then writes a combined results.csv.

How to run:
    python benchmark.py

This script calls sequential_sort.py directly in-process,
and invokes parallel_sort.py as subprocess using mpiexec.

After this script completes, run:
    python plot_results.py
"""

import subprocess
import sys
import os
import csv
import time
import random

# Import the sequential sort function directly
from sequential_sort import quicksort, time_sort


# ── Configuration ─────────────────────────────────────────────────────────────

ARRAY_SIZES    = [10_000, 100_000, 500_000, 1_000_000]
PROCESS_COUNTS = [1, 2, 4]
RUNS           = 1          # How many trials to average per configuration


# ── Run sequential baseline ───────────────────────────────────────────────────

def run_sequential(array_sizes, runs):
    print("\n=== Sequential Quicksort ===")
    results = []
    for size in array_sizes:
        avg_time = time_sort(size, runs=runs)
        print(f"  Size {size:>10,} | Time: {avg_time:.4f} s")
        results.append({
            "array_size": size,
            "processes":  1,
            "time_sec":   round(avg_time, 6),
            "type":       "sequential"
        })
    return results


# ── Run parallel MPI (subprocess) ─────────────────────────────────────────────

def run_parallel_once(array_size, num_procs):
    """
    Launches parallel_sort.py with mpiexec and parses the total wall-clock
    time printed by the master process.
    Returns time in seconds (float) or None on failure.
    """
    env = os.environ.copy()
    env["ARRAY_SIZE_OVERRIDE"] = str(array_size)   # see note below

    cmd = [
        "mpiexec", "-n", str(num_procs),
        sys.executable, "parallel_sort_bench.py",  # see bench variant below
        str(array_size)
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, env=env)

    if result.returncode != 0:
        print(f"    [ERROR] mpiexec failed for size={array_size}, procs={num_procs}")
        print(f"    stderr: {result.stderr.strip()}")
        return None

    # Parse the line: "[Master] Total wall-clock time : X.XXXXXX s"
    for line in result.stdout.splitlines():
        if "Total wall-clock time" in line:
            try:
                return float(line.split(":")[1].strip().split(" ")[0])
            except (IndexError, ValueError):
                pass

    print(f"    [WARN] Could not parse time from output: {result.stdout.strip()}")
    return None


def run_parallel(array_sizes, process_counts, runs):
    print("\n=== Parallel Quicksort (MPI) ===")
    results = []

    # Write a thin benchmark variant of parallel_sort.py that accepts
    # array size as a command-line argument (avoids editing the main file)
    _write_bench_variant()

    for size in array_sizes:
        for procs in process_counts:
            if procs == 1:
                # Skip 1-process MPI run — sequential result covers this
                continue
            times = []
            for run in range(runs):
                t = run_parallel_once(size, procs)
                if t is not None:
                    times.append(t)
            if times:
                avg_time = sum(times) / len(times)
                print(f"  Size {size:>10,} | Procs {procs} | Time: {avg_time:.4f} s")
                results.append({
                    "array_size": size,
                    "processes":  procs,
                    "time_sec":   round(avg_time, 6),
                    "type":       "parallel"
                })
            else:
                print(f"  Size {size:>10,} | Procs {procs} | FAILED — skipped")

    return results


def _write_bench_variant():
    """
    Write parallel_sort_bench.py — identical to parallel_sort.py but
    reads ARRAY_SIZE from sys.argv[1] so benchmark.py can control it.
    """
    src = open("parallel_sort.py").read()
    # Replace the fixed ARRAY_SIZE with argv-driven value
    src = src.replace(
        "ARRAY_SIZE = 1_000_000   # Change this to test different sizes",
        "import sys as _sys\nARRAY_SIZE = int(_sys.argv[1]) if len(_sys.argv) > 1 else 1_000_000"
    )
    with open("parallel_sort_bench.py", "w") as f:
        f.write(src)


# ── Save results ──────────────────────────────────────────────────────────────

def save_results(results, path="report_data/results.csv"):
    os.makedirs("report_data", exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["array_size", "processes", "time_sec", "type"])
        writer.writeheader()
        writer.writerows(results)
    print(f"\nAll results saved to {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    all_results = []
    all_results += run_sequential(ARRAY_SIZES, runs=RUNS)
    all_results += run_parallel(ARRAY_SIZES, PROCESS_COUNTS, runs=RUNS)
    save_results(all_results)
    print("\nDone. Run  python plot_results.py  to generate graphs.")
