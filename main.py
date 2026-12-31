"""CLI entry point for ML-Guided Cache Eviction experiments and plots."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

from cache_sim.experiments import run_all_experiments
from plotting.plots import generate_all_plots


def save_csv_summaries(results: dict, out_dir: Path) -> None:
    """Export flat CSV tables for easy inclusion in LaTeX/Word thesis reports."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Exp 1 CSV
    p1 = out_dir / "exp1_hit_ratio.csv"
    with p1.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["workload", "capacity_pct", "capacity_objs", "policy", "hit_ratio_pct", "eviction_us"],
        )
        writer.writeheader()
        for w in results["experiment_1"]["workloads"].values():
            writer.writerows(w["rows"])

    # Exp 2 CSV
    p2 = out_dir / "exp2_byte_hit_ratio.csv"
    with p2.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["capacity_pct", "capacity_mb", "policy", "byte_hit_ratio_pct", "object_hit_ratio_pct"],
        )
        writer.writeheader()
        writer.writerows(results["experiment_2"]["rows"])

    # Exp 3 CSV
    p3 = out_dir / "exp3_pool_overhead.csv"
    with p3.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["k", "hit_ratio_pct", "eviction_us", "avg_req_us"])
        writer.writeheader()
        writer.writerows(results["experiment_3"]["pool_rows"])

    p3m = out_dir / "exp3_memory_overhead.csv"
    with p3m.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["policy", "cached_objects", "total_bytes", "bytes_per_object"])
        writer.writeheader()
        writer.writerows(results["experiment_3"]["memory_rows"])

    # Exp 4 CSV
    p4 = out_dir / "exp4_concept_drift_summary.csv"
    with p4.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["policy", "overall_hr_pct", "retrain_count"])
        writer.writeheader()
        writer.writerows(results["experiment_4"]["summary"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ML-Guided Cache Eviction (Belady OPT Approximation) benchmarks."
    )
    parser.add_argument("--quick", action="store_true", help="Run faster smaller-scale traces.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory for CSV/JSON/PNG outputs.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    results = run_all_experiments(quick=args.quick, seed=args.seed)

    json_path = out_dir / "results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    save_csv_summaries(results, out_dir)

    plot_paths = generate_all_plots(results, out_dir)
    elapsed = time.perf_counter() - t0

    print(f"\nCompleted full evaluation in {elapsed:.1f}s")
    print(f"Saved JSON: {json_path}")
    print("Generated figures:")
    for p in plot_paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
