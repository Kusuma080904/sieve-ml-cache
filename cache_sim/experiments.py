"""Thesis evaluation suite covering all 4 core experiments plus memory profiling.

Experiments:
    1. Hit Ratio (%) vs. Cache Capacity (%) across Zipfian, Looping/Scan, and Mixed workloads
    2. Byte Hit Ratio (%) vs. Byte Capacity (%) on variable-sized CDN-like workloads
    3. Eviction Overhead (us/miss) & Hit Ratio vs. Sample Size k (Pool vs. Max-Heap) + tracemalloc
    4. Concept Drift Recovery under sudden workload shifts (Static vs. Adaptive Online Retraining)
"""

from __future__ import annotations

from typing import Dict, List
import numpy as np

from .features import FEATURE_NAMES
from .oracle import build_training_dataset, compute_next_use
from .policies import (
    ARCCache,
    BeladyOPTCache,
    LFUCache,
    LRUCache,
    MLGuidedCache,
    ReuseDistanceModel,
    SIEVECache,
)
from .simulator import profile_policy_memory, run_simulation
from .types import Trace
from .workloads import (
    generate_looping_scan_trace,
    generate_mixed_trace,
    generate_workload_shift_trace,
    generate_zipf_trace,
)


def _train_and_eval_model(train_trace: Trace, test_trace: Trace, seed: int = 42) -> tuple[ReuseDistanceModel, Dict[str, float]]:
    X_tr, y_tr = build_training_dataset(train_trace, max_samples=40_000, seed=seed)
    X_te, y_te = build_training_dataset(test_trace, max_samples=15_000, seed=seed + 1)
    model = ReuseDistanceModel(num_boost_round=60)
    model.fit(X_tr, y_tr)
    metrics = model.evaluate(X_te, y_te)
    model.train_metrics = metrics
    return model, metrics


def run_experiment_1_hit_ratio(
    num_requests: int = 50_000,
    seed: int = 42,
) -> Dict:
    """Hit Ratio (%) vs. Cache Capacity (%) across Zipfian, LoopScan, and Mixed traces."""
    print("\n=== Experiment 1: Hit Ratio vs. Cache Capacity ===")
    workload_specs = [
        {
            "key": "zipf",
            "title": "Zipfian (α = 0.90)",
            "trace": generate_zipf_trace(num_requests=num_requests, num_objects=1_500, alpha=0.90, variable_size=False, seed=seed),
            "cap_pcts": [1.0, 2.0, 5.0, 8.0, 12.0, 18.0, 25.0],
        },
        {
            "key": "loop",
            "title": "Looping + 10% Scan (L = 220)",
            "trace": generate_looping_scan_trace(num_requests=num_requests, loop_size=220, scan_noise_prob=0.10, noise_pool_size=3_000, variable_size=False, seed=seed),
            "cap_pcts": [2.0, 4.0, 6.0, 8.0, 10.0, 15.0],
        },
        {
            "key": "mixed",
            "title": "Mixed (Zipf α=0.85 + 25% Scan)",
            "trace": generate_mixed_trace(num_requests=num_requests, num_hot_objects=1_200, scan_ratio=0.25, scan_burst_len=200, alpha=0.85, variable_size=False, seed=seed),
            "cap_pcts": [1.0, 2.0, 4.0, 6.0, 10.0, 15.0, 20.0],
        },
    ]

    results = {}
    model_diagnostics = {}

    for spec in workload_specs:
        wkey = spec["key"]
        trace: Trace = spec["trace"]
        train_tr, test_tr = trace.split(train_ratio=0.4)
        print(f"  [{spec['title']}] train={len(train_tr):,}, test={len(test_tr):,}, unique={test_tr.num_unique:,}")

        model, eval_m = _train_and_eval_model(train_tr, test_tr, seed=seed)
        print(f"    Model log-dist: R²={eval_m['r2']:.3f}, MAE={eval_m['mae']:.3f}, Corr={eval_m['corr']:.3f}")
        model_diagnostics[wkey] = {
            "title": spec["title"],
            "metrics": eval_m,
            "feature_importance": model.feature_importance(),
        }

        next_use_test = compute_next_use(test_tr.keys)
        rows: List[Dict] = []

        for pct in spec["cap_pcts"]:
            cap = max(8, int(round(test_tr.num_unique * pct / 100.0)))
            policies = [
                LRUCache(cap),
                LFUCache(cap),
                ARCCache(cap),
                SIEVECache(cap),
                MLGuidedCache(cap, model=model, mode="pool", sample_size=32, seed=seed, name="ML-LightGBM (Pool k=32)"),
                BeladyOPTCache(cap, next_use=next_use_test),
            ]
            for pol in policies:
                m = run_simulation(pol, test_tr)
                rows.append({
                    "workload": wkey,
                    "capacity_pct": pct,
                    "capacity_objs": cap,
                    "policy": m.policy_name,
                    "hit_ratio_pct": m.hit_ratio_pct,
                    "eviction_us": m.eviction_overhead_us,
                })
        results[wkey] = {
            "title": spec["title"],
            "num_unique": test_tr.num_unique,
            "rows": rows,
        }

    return {"workloads": results, "model_diagnostics": model_diagnostics}


def run_experiment_2_byte_hit_ratio(
    num_requests: int = 50_000,
    seed: int = 42,
) -> Dict:
    """Byte Hit Ratio (%) vs. Byte Cache Capacity (%) for variable-sized objects."""
    print("\n=== Experiment 2: Byte Hit Ratio vs. Byte Capacity ===")
    trace = generate_zipf_trace(
        num_requests=num_requests,
        num_objects=1_500,
        alpha=0.90,
        variable_size=True,
        size_inverse_correlation=True,
        seed=seed,
    )
    train_tr, test_tr = trace.split(train_ratio=0.4)
    total_unique_bytes = test_tr.unique_total_bytes()
    print(f"  [CDN Zipf Variable Size] unique={test_tr.num_unique:,}, unique_MB={total_unique_bytes / (1024**2):.2f} MB")

    model, eval_m = _train_and_eval_model(train_tr, test_tr, seed=seed)
    print(f"    Model log-dist: R²={eval_m['r2']:.3f}, MAE={eval_m['mae']:.3f}, Corr={eval_m['corr']:.3f}")
    next_use_test = compute_next_use(test_tr.keys)

    cap_pcts = [1.0, 2.0, 5.0, 10.0, 15.0, 25.0, 35.0]
    rows: List[Dict] = []

    for pct in cap_pcts:
        cap_bytes = max(512 * 1024, int(round(total_unique_bytes * pct / 100.0)))
        policies = [
            LRUCache(cap_bytes, capacity_mode="bytes"),
            LFUCache(cap_bytes, capacity_mode="bytes"),
            ARCCache(cap_bytes, capacity_mode="bytes"),
            SIEVECache(cap_bytes, capacity_mode="bytes"),
            MLGuidedCache(
                cap_bytes,
                model=model,
                mode="pool",
                sample_size=32,
                capacity_mode="bytes",
                byte_aware_scoring=False,
                seed=seed,
                name="ML-LightGBM (Pool k=32)",
            ),
            MLGuidedCache(
                cap_bytes,
                model=model,
                mode="pool",
                sample_size=32,
                capacity_mode="bytes",
                byte_aware_scoring=True,
                seed=seed,
                name="ML-LightGBM (Byte-Aware)",
            ),
            BeladyOPTCache(cap_bytes, next_use=next_use_test, capacity_mode="bytes"),
        ]
        for pol in policies:
            m = run_simulation(pol, test_tr)
            rows.append({
                "capacity_pct": pct,
                "capacity_mb": cap_bytes / (1024.0 ** 2),
                "policy": m.policy_name,
                "byte_hit_ratio_pct": m.byte_hit_ratio_pct,
                "object_hit_ratio_pct": m.hit_ratio_pct,
            })

    return {
        "title": "CDN-like Variable-Size Zipfian (α=0.90)",
        "unique_mb": total_unique_bytes / (1024.0 ** 2),
        "rows": rows,
    }


def run_experiment_3_overhead_and_memory(
    num_requests: int = 35_000,
    seed: int = 42,
) -> Dict:
    """Eviction Overhead (us/miss) vs. Sample Size k (Pool vs. Max-Heap) + tracemalloc."""
    print("\n=== Experiment 3: Eviction Overhead (Pool k vs. Max-Heap) & Memory ===")
    trace = generate_zipf_trace(
        num_requests=num_requests,
        num_objects=1_500,
        alpha=0.90,
        variable_size=False,
        seed=seed,
    )
    train_tr, test_tr = trace.split(train_ratio=0.4)
    model, _ = _train_and_eval_model(train_tr, test_tr, seed=seed)
    cap = max(32, int(round(test_tr.num_unique * 0.10)))

    # Pool sweep across k
    k_values = [4, 8, 16, 32, 64, 128]
    pool_rows = []
    for k in k_values:
        pol = MLGuidedCache(cap, model=model, mode="pool", sample_size=k, seed=seed)
        m = run_simulation(pol, test_tr)
        pool_rows.append({
            "k": k,
            "hit_ratio_pct": m.hit_ratio_pct,
            "eviction_us": m.eviction_overhead_us,
            "avg_req_us": m.avg_request_us,
        })
        print(f"  Pool k={k:>3d}: HR={m.hit_ratio_pct:.2f}%, evict={m.eviction_overhead_us:.1f} us/miss")

    # Max-Heap ML comparison (use slightly smaller test slice if slow? No, 21k is ~1-2s)
    heap_pol = MLGuidedCache(cap, model=model, mode="heap", seed=seed)
    m_heap = run_simulation(heap_pol, test_tr)
    print(f"  Max-Heap : HR={m_heap.hit_ratio_pct:.2f}%, evict={m_heap.eviction_overhead_us:.1f} us/miss")

    # Heuristic baselines for reference
    baselines = {}
    for pol in (LRUCache(cap), SIEVECache(cap), ARCCache(cap)):
        bm = run_simulation(pol, test_tr)
        baselines[bm.policy_name] = {
            "hit_ratio_pct": bm.hit_ratio_pct,
            "eviction_us": bm.eviction_overhead_us,
        }

    # Memory profiling via tracemalloc (on a steady-state slice with 500 cached objects)
    mem_trace = generate_zipf_trace(num_requests=6_000, num_objects=600, alpha=0.75, variable_size=False, seed=seed)
    mem_cap = 500
    memory_rows = [
        profile_policy_memory(lambda: LRUCache(mem_cap), mem_trace),
        profile_policy_memory(lambda: LFUCache(mem_cap), mem_trace),
        profile_policy_memory(lambda: ARCCache(mem_cap), mem_trace),
        profile_policy_memory(lambda: SIEVECache(mem_cap), mem_trace),
        profile_policy_memory(lambda: MLGuidedCache(mem_cap, model=model, mode="pool", sample_size=32, name="ML-Pool (k=32)"), mem_trace),
        profile_policy_memory(lambda: MLGuidedCache(mem_cap, model=model, mode="heap", name="ML-Heap"), mem_trace),
    ]
    for mr in memory_rows:
        print(f"  Memory {mr['policy']:<16s}: {mr['bytes_per_object']:.1f} bytes/obj ({mr['cached_objects']} cached)")

    return {
        "capacity_objs": cap,
        "pool_rows": pool_rows,
        "heap": {
            "hit_ratio_pct": m_heap.hit_ratio_pct,
            "eviction_us": m_heap.eviction_overhead_us,
            "avg_req_us": m_heap.avg_request_us,
        },
        "baselines": baselines,
        "memory_rows": memory_rows,
    }


def run_experiment_4_concept_drift(
    phase_len: int = 18_000,
    seed: int = 42,
) -> Dict:
    """Concept Drift Recovery across Zipf -> Seq/Loop Scan -> Shifted Zipf."""
    print("\n=== Experiment 4: Concept Drift Recovery ===")
    trace = generate_workload_shift_trace(
        phase_lengths=(phase_len, phase_len, phase_len),
        num_objects=1_200,
        variable_size=False,
        seed=seed,
    )
    # Train initial ML models strictly on the first 40% of Phase 1 (before any shift!)
    init_len = int(phase_len * 0.4)
    init_trace = Trace(
        keys=trace.keys[:init_len].copy(),
        sizes=trace.sizes[:init_len].copy(),
        name="phase1_init",
    )
    X_tr, y_tr = build_training_dataset(init_trace, max_samples=20_000, seed=seed)

    static_model = ReuseDistanceModel(num_boost_round=50)
    static_model.fit(X_tr, y_tr)

    adaptive_model = ReuseDistanceModel(num_boost_round=50)
    adaptive_model.fit(X_tr, y_tr)

    cap = 160
    window_size = 1_000
    next_use_all = compute_next_use(trace.keys)

    policies = [
        LRUCache(cap),
        SIEVECache(cap),
        ARCCache(cap),
        MLGuidedCache(
            cap,
            model=static_model,
            mode="pool",
            sample_size=32,
            drift_detection=False,
            seed=seed,
            name="ML-LightGBM (Static)",
        ),
        MLGuidedCache(
            cap,
            model=adaptive_model,
            mode="pool",
            sample_size=32,
            drift_detection=True,
            drift_window=window_size,
            drift_drop_threshold=0.06,
            drift_patience=2,
            drift_cooldown=4_000,
            online_buffer_size=4_500,
            censor_horizon=2_500,
            distance_cap=30_000,
            seed=seed,
            name="ML-LightGBM (Adaptive)",
        ),
        BeladyOPTCache(cap, next_use=next_use_all),
    ]

    series = {}
    summary = []
    for pol in policies:
        m = run_simulation(pol, trace, window_size=window_size)
        series[m.policy_name] = {
            "positions": m.window_positions,
            "hit_ratios": m.window_hit_ratios,
            "retrain_events": m.retrain_events,
            "overall_hr_pct": m.hit_ratio_pct,
        }
        summary.append({
            "policy": m.policy_name,
            "overall_hr_pct": m.hit_ratio_pct,
            "retrain_count": len(m.retrain_events),
        })
        extra = f", retrains={len(m.retrain_events)} at {m.retrain_events}" if m.retrain_events else ""
        print(f"  {m.policy_name:<25s}: overall HR={m.hit_ratio_pct:.2f}%{extra}")

    return {
        "title": "Concept Drift: Zipf -> Seq/Loop Scan -> Shifted Zipf",
        "capacity_objs": cap,
        "window_size": window_size,
        "total_requests": len(trace),
        "phase_boundaries": trace.phase_boundaries,
        "series": series,
        "summary": summary,
    }


def run_all_experiments(quick: bool = False, seed: int = 42) -> Dict:
    """Execute the full benchmark suite and return a JSON-serializable dict."""
    n_main = 20_000 if quick else 50_000
    n_oh = 18_000 if quick else 35_000
    n_phase = 10_000 if quick else 18_000

    return {
        "feature_names": FEATURE_NAMES,
        "experiment_1": run_experiment_1_hit_ratio(num_requests=n_main, seed=seed),
        "experiment_2": run_experiment_2_byte_hit_ratio(num_requests=n_main, seed=seed),
        "experiment_3": run_experiment_3_overhead_and_memory(num_requests=n_oh, seed=seed),
        "experiment_4": run_experiment_4_concept_drift(phase_len=n_phase, seed=seed),
    }
