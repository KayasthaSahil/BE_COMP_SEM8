"""
plot_results.py
---------------
Reads report_data/results.csv and generates three publication-quality graphs:
  1. Execution time vs array size  (all process counts on one chart)
  2. Speedup vs number of processes (one line per array size)
  3. Parallel efficiency vs number of processes

Run after benchmark.py:
    python plot_results.py

Output graphs are saved in report_data/
"""

import csv
import os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# ── Load CSV ──────────────────────────────────────────────────────────────────

def load_results(path="report_data/results.csv"):
    results = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            results.append({
                "array_size": int(row["array_size"]),
                "processes":  int(row["processes"]),
                "time_sec":   float(row["time_sec"]),
                "type":       row["type"]
            })
    return results


def build_lookup(results):
    """Return dict: (array_size, processes) -> time_sec"""
    return {(r["array_size"], r["processes"]): r["time_sec"] for r in results}


# ── Plot 1: Execution time vs array size ──────────────────────────────────────

def plot_time_vs_size(lookup, array_sizes, process_counts, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))

    colors = {1: "#444441", 2: "#1D9E75", 4: "#534AB7"}
    labels = {1: "Sequential (1 proc)", 2: "Parallel — 2 procs", 4: "Parallel — 4 procs"}

    for procs in process_counts:
        times = [lookup.get((s, procs)) for s in array_sizes]
        valid = [(s, t) for s, t in zip(array_sizes, times) if t is not None]
        if not valid:
            continue
        xs, ys = zip(*valid)
        ax.plot(xs, ys, marker="o", linewidth=2, color=colors[procs], label=labels[procs])

    ax.set_xlabel("Array size (elements)", fontsize=12)
    ax.set_ylabel("Execution time (seconds)", fontsize=12)
    ax.set_title("Execution Time vs Array Size", fontsize=13, fontweight="normal")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.legend(frameon=True, fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_facecolor("#FAFAFA")
    fig.tight_layout()

    path = os.path.join(out_dir, "graph1_time_vs_size.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


# ── Plot 2: Speedup vs number of processes ────────────────────────────────────

def plot_speedup(lookup, array_sizes, process_counts, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))

    parallel_procs = [p for p in process_counts if p > 1]
    colors = ["#E85D24", "#1D9E75", "#534AB7", "#BA7517"]

    # Ideal speedup reference line
    ax.plot(parallel_procs, parallel_procs, linestyle="--", color="#B4B2A9",
            linewidth=1.5, label="Ideal speedup")

    for i, size in enumerate(array_sizes):
        t_seq = lookup.get((size, 1))
        if t_seq is None:
            continue
        speedups = []
        procs_axis = []
        for p in parallel_procs:
            t_par = lookup.get((size, p))
            if t_par is not None:
                speedups.append(t_seq / t_par)
                procs_axis.append(p)
        if speedups:
            ax.plot(procs_axis, speedups, marker="s", linewidth=2,
                    color=colors[i % len(colors)], label=f"N = {size:,}")

    ax.set_xlabel("Number of processes", fontsize=12)
    ax.set_ylabel("Speedup  S(p) = T_seq / T_par", fontsize=12)
    ax.set_title("Speedup vs Number of Processes", fontsize=13, fontweight="normal")
    ax.set_xticks(parallel_procs)
    ax.legend(frameon=True, fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_facecolor("#FAFAFA")
    fig.tight_layout()

    path = os.path.join(out_dir, "graph2_speedup.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


# ── Plot 3: Parallel efficiency ───────────────────────────────────────────────

def plot_efficiency(lookup, array_sizes, process_counts, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))

    parallel_procs = [p for p in process_counts if p > 1]
    colors = ["#E85D24", "#1D9E75", "#534AB7", "#BA7517"]

    # Ideal efficiency reference
    ax.axhline(y=1.0, linestyle="--", color="#B4B2A9", linewidth=1.5, label="Ideal efficiency (1.0)")

    for i, size in enumerate(array_sizes):
        t_seq = lookup.get((size, 1))
        if t_seq is None:
            continue
        efficiencies = []
        procs_axis = []
        for p in parallel_procs:
            t_par = lookup.get((size, p))
            if t_par is not None:
                speedup = t_seq / t_par
                efficiencies.append(speedup / p)
                procs_axis.append(p)
        if efficiencies:
            ax.plot(procs_axis, efficiencies, marker="^", linewidth=2,
                    color=colors[i % len(colors)], label=f"N = {size:,}")

    ax.set_xlabel("Number of processes", fontsize=12)
    ax.set_ylabel("Efficiency  E(p) = S(p) / p", fontsize=12)
    ax.set_title("Parallel Efficiency vs Number of Processes", fontsize=13, fontweight="normal")
    ax.set_xticks(parallel_procs)
    ax.set_ylim(0, 1.3)
    ax.legend(frameon=True, fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_facecolor("#FAFAFA")
    fig.tight_layout()

    path = os.path.join(out_dir, "graph3_efficiency.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    results = load_results()
    lookup  = build_lookup(results)

    array_sizes    = sorted(set(r["array_size"] for r in results))
    process_counts = sorted(set(r["processes"]  for r in results))

    out_dir = "report_data"
    os.makedirs(out_dir, exist_ok=True)

    print("Generating graphs...")
    plot_time_vs_size(lookup, array_sizes, process_counts, out_dir)
    plot_speedup(     lookup, array_sizes, process_counts, out_dir)
    plot_efficiency(  lookup, array_sizes, process_counts, out_dir)

    print("\nAll graphs saved in report_data/")
    print("Use them directly in your report and presentation.")
