# Parallel Quicksort with MPI — Mini Project

---

## Prerequisites

### On Windows
1. Install MS-MPI: https://learn.microsoft.com/en-us/message-passing-interface/microsoft-mpi
2. Install Python packages:
   ```
   pip install mpi4py numpy matplotlib
   ```

### On Linux / macOS
```bash
sudo apt install libopenmpi-dev    # Ubuntu/Debian
brew install open-mpi              # macOS
pip install mpi4py numpy matplotlib
```

### Verify MPI is working
```bash
mpiexec -n 4 python -c "from mpi4py import MPI; print(f'Rank {MPI.COMM_WORLD.Get_rank()} ready')"
```
You should see 4 lines printed (rank 0, 1, 2, 3).

---

## Step-by-step Execution

### Step 1 — Test sequential sort (verify correctness)
```bash
python sequential_sort.py
```
Expected output: execution times for 4 array sizes, CSV saved in report_data/.

### Step 2 — Test parallel sort manually (verify correctness)
Start with a small array using 2 processes:
```bash
# Edit ARRAY_SIZE in parallel_sort.py to 10000 first, then:
mpiexec -n 2 python parallel_sort.py
```
You should see timing breakdown printed by master process.

Test with 4 processes:
```bash
mpiexec -n 4 python parallel_sort.py
```

### Step 3 — Run full benchmark (all sizes, all process counts)
```bash
python benchmark.py
```
This takes several minutes. Results saved to report_data/results.csv.

### Step 4 — Generate graphs
```bash
python plot_results.py
```
Three PNG graphs saved in report_data/:
- graph1_time_vs_size.png
- graph2_speedup.png
- graph3_efficiency.png

---

## File Overview

| File                  | Purpose                                          |
|-----------------------|--------------------------------------------------|
| sequential_sort.py    | Baseline quicksort, timed, saves CSV             |
| parallel_sort.py      | Core MPI program — scatter, sort, gather, merge  |
| benchmark.py          | Automates all experiments, writes results.csv    |
| plot_results.py       | Reads CSV, generates 3 graphs                    |
| report_data/          | All output files (CSV + PNG graphs)              |

---
