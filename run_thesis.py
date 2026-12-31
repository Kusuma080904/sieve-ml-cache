"""CLI entry point for the full M.Tech Thesis Contributions suite & real traces."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

from cache_sim.oracle import compute_next_use
from cache_sim.policies import (
    ARCCache,
    BeladyOPTCache,
    LFUCache,
    LRUCache,
    MLGuidedCache,
    SIEVECache,
    WTinyLFUCache,
)
from cache_sim.simulator import run_simulation
from cache_sim.sketches import build_sketched_training_dataset
from cache_sim.thesis_experiments import run_all_thesis_experiments
from cache_sim.trace_loader import load_csv_trace, load_msr_cambridge_trace, load_wikimedia_trace
from plotting.thesis_plots import generate_all_thesis_plots


def save_thesis_csvs(results: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "thesis_exp1_sketch_accuracy.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["workload", "variant", "hit_ratio_pct", "gap_vs_exact"])
        w.writeheader()
        w.writerows(results["exp1_sketch_ablation"]["accuracy_rows"])

    with (out_dir / "thesis_exp1_sketch_ram.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["num_unique", "exact_kb", "sketch_18_kb", "sketch_5_kb", "ratio_18_pct", "ratio_5_pct"],
        )
        w.writeheader()
        w.writerows(results["exp1_sketch_ablation"]["ram_rows"])

    with (out_dir / "thesis_exp2_pareto.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["family", "label", "hit_ratio_pct", "eviction_us"])
        w.writeheader()
        w.writerows(results["exp2_pareto_frontier"]["points"])

    with (out_dir / "thesis_exp3_drift_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["policy", "overall_hr_pct", "retrain_count"])
        w.writeheader()
        w.writerows(results["exp3_drift_adaptation"]["summary"])


def run_external_trace(trace_path: str, fmt: str, cap_pct: float, max_requests: int | None, seed: int) -> None:
    if fmt == "msr":
        trace = load_msr_cambridge_trace(trace_path, max_requests=max_requests)
        mode = "count"
    elif fmt == "wikimedia":
        trace = load_wikimedia_trace(trace_path, max_requests=max_requests)
        mode = "bytes"
    else:
        trace = load_csv_trace(trace_path, max_requests=max_requests)
        mode = "count"

    train_tr, test_tr = trace.split(0.4)
    if mode == "count":
        cap = max(16, int(round(test_tr.num_unique * cap_pct / 100.0)))
    else:
        cap = max(512 * 1024, int(round(test_tr.unique_total_bytes() * cap_pct / 100.0)))

    print(f"\nLoaded {trace.name}: total={len(trace):,}, unique={trace.num_unique:,}, cap={cap:,} ({mode})")
    sk_kw = {"cms_width": 2048, "cms_depth": 4, "bloom_slices": 8, "bloom_bits_per_slice": 1024}
    X_tr, y_tr = build_sketched_training_dataset(train_tr, sketch_kwargs=sk_kw, max_samples=40_000, seed=seed)
    from cache_sim.policies import ReuseDistanceModel

    model = ReuseDistanceModel(num_boost_round=55).fit(X_tr, y_tr)
    nxt = compute_next_use(test_tr.keys)

    pols = [
        LRUCache(cap, mode),
        LFUCache(cap, mode),
        ARCCache(cap, mode),
        WTinyLFUCache(cap, mode),
        SIEVECache(cap, mode),
        MLGuidedCache(
            cap,
            model,
            mode="lazy_pool",
            sample_size=32,
            lazy_sample_m=8,
            use_sketches=True,
            sketch_kwargs=sk_kw,
            capacity_mode=mode,
            byte_aware_scoring=(mode == "bytes"),
            drift_detection=True,
            drift_detector="page_hinkley",
            seed=seed,
            name="ML-Thesis (Full)",
        ),
        BeladyOPTCache(cap, nxt, mode),
    ]
    for pol in pols:
        m = run_simulation(pol, test_tr)
        print(f"  {m.policy_name:<20s}: ObjHR={m.hit_ratio_pct:6.2f}% | ByteHR={m.byte_hit_ratio_pct:6.2f}% | {m.eviction_overhead_us:6.1f} us/miss")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full M.Tech thesis contributions evaluation suite.")
    parser.add_argument("--quick", action="store_true", help="Run faster smaller-scale experiments.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output-dir", type=str, default="results", help="Output directory.")
    parser.add_argument("--trace", type=str, default=None, help="Optional real-world trace file path.")
    parser.add_argument("--format", choices=["csv", "msr", "wikimedia"], default="csv")
    parser.add_argument("--cap-pct", type=float, default=10.0, help="Cache capacity %% for --trace mode.")
    parser.add_argument("--max-requests", type=int, default=100_000, help="Max requests to load from --trace.")
    args = parser.parse_args()

    if args.trace:
        run_external_trace(args.trace, args.format, args.cap_pct, args.max_requests, args.seed)
        return

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    results = run_all_thesis_experiments(quick=args.quick, seed=args.seed)

    json_path = out_dir / "thesis_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    save_thesis_csvs(results, out_dir)
    plots = generate_all_thesis_plots(results, out_dir)

    print(f"\nCompleted full thesis evaluation in {time.perf_counter() - t0:.1f}s")
    print(f"Saved JSON: {json_path}")
    for p in plots:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
