"""Production tail-latency (p50/p95/p99/p99.9) & throughput benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from cache_sim.oracle import build_training_dataset
from cache_sim.policies import (
    ARCCache,
    LRUCache,
    MLGuidedCache,
    ReuseDistanceModel,
    SIEVECache,
    SIEVEMLCache,
    SIEVEMLv2Cache,
    WTinyLFUCache,
)
from cache_sim.workloads import generate_zipf_trace
from sieve_ml_clean.ml_evictor import HybridSIEVEML


def _measure_policy(policy, keys: list[int], sizes: list[int], warmup: int = 2_000) -> dict:
    n = len(keys)
    lat_us = np.empty(max(0, n - warmup), dtype=np.float64)
    hits = 0
    t_total_0 = time.perf_counter()
    for t in range(n):
        t0 = time.perf_counter_ns()
        h = policy.access(keys[t], sizes[t], t)
        t1 = time.perf_counter_ns()
        if t >= warmup:
            lat_us[t - warmup] = (t1 - t0) * 1e-3
            if h:
                hits += 1
    elapsed = time.perf_counter() - t_total_0
    return {
        "hit_ratio_pct": 100.0 * hits / max(1, len(lat_us)),
        "tput_rps": n / max(elapsed, 1e-9),
        "p50_us": float(np.percentile(lat_us, 50)),
        "p95_us": float(np.percentile(lat_us, 95)),
        "p99_us": float(np.percentile(lat_us, 99)),
        "p999_us": float(np.percentile(lat_us, 99.9)),
    }


def main() -> None:
    n_req = 12_000
    tr = generate_zipf_trace(n_req, 1_500, 0.90, variable_size=False, seed=42)
    train_tr, _ = tr.split(0.4)
    keys = tr.keys.tolist()
    sizes = tr.sizes.tolist()
    cap = 150

    X_tr, y_tr = build_training_dataset(train_tr, max_samples=10_000, seed=42)
    lrb_model = ReuseDistanceModel(num_boost_round=50).fit(X_tr, y_tr)

    policies = [
        ("SIEVE", SIEVECache(cap)),
        ("LRU", LRUCache(cap)),
        ("ARC", ARCCache(cap)),
        ("W-TinyLFU", WTinyLFUCache(cap)),
        ("SIEVE-ML (Ridge)", HybridSIEVEML(cap, filter_ratio=0.10, pool_k=16, backend="sgd", seed=42)),
        ("LRB-Style ML", MLGuidedCache(cap, lrb_model, mode="pool", sample_size=32, use_sketches=False, seed=42)),
        ("SIEVE-ML v1", SIEVEMLCache(cap, filter_ratio=0.08, pool_size_k=32, sample_size_m=16, warmup_samples=2_000, reservoir_size=4_000, seed=42)),
        ("SIEVE-ML v2", SIEVEMLv2Cache(cap, init_filter_ratio=0.08, pool_size_k=32, min_sample_m=8, warmup_samples=2_000, reservoir_size=4_000, seed=42)),
    ]

    results = {}
    print("\n=== Speed & Tail-Latency Benchmark (12,000 reqs, Zipf α=0.90, cap=150) ===")
    print(f"  {'Policy':<18s} | {'HR%':>6s} | {'Req/s':>10s} | {'p50':>8s} | {'p95':>8s} | {'p99':>8s} | {'p99.9':>8s}")
    print("  " + "-" * 78)
    for name, pol in policies:
        m = _measure_policy(pol, keys, sizes, warmup=2_000)
        results[name] = m
        print(
            f"  {name:<18s} | {m['hit_ratio_pct']:5.2f}% | {m['tput_rps']:10,.0f} | "
            f"{m['p50_us']:6.1f}µs | {m['p95_us']:6.1f}µs | {m['p99_us']:6.1f}µs | {m['p999_us']:6.1f}µs"
        )

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "speed_benchmark.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Plot 2-panel Tail Latency & Throughput
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4))
    names = list(results.keys())
    x = np.arange(len(names))

    # Left: p50 / p95 / p99 grouped bars (log scale)
    wb = 0.25
    ax1.bar(x - wb, [results[n]["p50_us"] for n in names], wb, color="#16A34A", label="p50 (median)")
    ax1.bar(x, [results[n]["p95_us"] for n in names], wb, color="#D97706", label="p95")
    ax1.bar(x + wb, [results[n]["p99_us"] for n in names], wb, color="#DC2626", label="p99 (tail)")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=24, ha="right")
    ax1.set_ylabel("Per-Request Latency (µs, log scale)")
    ax1.set_title("Per-Request Tail Latency (p50 / p95 / p99)")
    ax1.legend(frameon=True, loc="upper left")
    ax1.grid(True, which="both", axis="y", alpha=0.3)

    # Right: Throughput (req/s, log scale)
    tputs = [results[n]["tput_rps"] for n in names]
    cols = ["#16A34A", "#EF4444", "#9333EA", "#D97706", "#0891B2", "#DC2626", "#60A5FA", "#1D4ED8"]
    bars = ax2.bar(x, tputs, color=cols, width=0.6)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=24, ha="right")
    ax2.set_ylabel("Throughput (requests / sec, log scale)")
    ax2.set_title("End-to-End Throughput After Sketch Hot-Path Optimization")
    for b, v in zip(bars, tputs):
        label = f"{v/1000:.0f}k" if v >= 10_000 else f"{v:,.0f}"
        ax2.text(b.get_x() + b.get_width() / 2, v * 1.18, label, ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_ylim(min(tputs) * 0.5, max(tputs) * 2.5)
    ax2.grid(True, which="both", axis="y", alpha=0.3)

    fig.suptitle("Speed Upgrade: Optimized C-Backed Array Sketches & Kirsch-Mitzenmacher Hashing", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_dir / "speed_upgrade_tail_latency.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("\nSaved results/speed_upgrade_tail_latency.png and results/speed_benchmark.json")


if __name__ == "__main__":
    main()
