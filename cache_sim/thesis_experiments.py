"""Research-grade Thesis Evaluation Suite covering all 3 Novel Contributions.

Experiments:
    1. Sketch-Based Ghost History Ablation (CMS + Bloom Cascade vs. Exact Ghost Dict)
       - Hit Ratio gap across sketch budgets & workloads
       - Fixed O(1) RAM scaling vs. unbounded exact dict across N = 2k -> 40k unique keys
    2. Pareto Frontier: Hit Ratio (%) vs. Eviction Latency (us/miss)
       - Stateless Pool (m=k) vs. Persistent Lazy Pool (k, m) vs. Max-Heap vs. SOTA
    3. Drift-Aware Online Adaptation: ADWIN vs. Page-Hinkley + Local Belady Reservoir
       - 4-phase adversarial trace (Zipf -> Seq Scan -> Loop+Noise -> Shifted Zipf)
    4. Full Thesis Evaluation Matrix (8 policies x 7 benchmarks)
"""

from __future__ import annotations

import gc
import tracemalloc
from typing import Dict, List
import numpy as np

from .features import FeatureExtractor
from .oracle import build_training_dataset, compute_next_use
from .policies import (
    ARCCache,
    BeladyOPTCache,
    LFUCache,
    LRUCache,
    MLGuidedCache,
    ReuseDistanceModel,
    SIEVECache,
    WTinyLFUCache,
)
from .simulator import run_simulation
from .sketches import SketchedFeatureExtractor, build_sketched_training_dataset
from .types import Trace
from .workloads import (
    generate_looping_scan_trace,
    generate_mixed_trace,
    generate_zipf_trace,
)


def _train_model_exact(train_tr: Trace, seed: int = 42, rounds: int = 55) -> ReuseDistanceModel:
    X_tr, y_tr = build_training_dataset(train_tr, max_samples=30_000, seed=seed)
    return ReuseDistanceModel(num_boost_round=rounds).fit(X_tr, y_tr)


def _train_model_sketch(
    train_tr: Trace,
    sketch_kwargs: dict,
    seed: int = 42,
    rounds: int = 55,
) -> ReuseDistanceModel:
    X_tr, y_tr = build_sketched_training_dataset(
        train_tr, sketch_kwargs=sketch_kwargs, max_samples=30_000, seed=seed
    )
    return ReuseDistanceModel(num_boost_round=rounds).fit(X_tr, y_tr)


def _measure_ghost_ram_bytes(num_unique: int, sketch_kwargs: dict) -> tuple[int, int]:
    """Measure exact ghost-dict RAM vs. fixed sketch RAM for `num_unique` seen keys."""
    gc.collect()
    tracemalloc.start()
    b0, _ = tracemalloc.get_traced_memory()
    exact_ext = FeatureExtractor()
    for i in range(num_unique):
        exact_ext.observe(i, i, 4096)
    b1, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    exact_bytes = max(1, b1 - b0)

    sk_ext = SketchedFeatureExtractor(**sketch_kwargs)
    sketch_bytes = sk_ext.ghost_memory_bytes
    return int(exact_bytes), int(sketch_bytes)


def run_thesis_exp1_sketch_ablation(num_requests: int = 45_000, seed: int = 42) -> Dict:
    """Contribution 1: Accuracy and O(1) RAM scaling of CMS + Bloom Cascade sketches."""
    print("\n=== Thesis Exp 1: Sketch-Based Ghost History Ablation ===")
    sketch_configs = [
        {
            "label": "Sketch 5 KB",
            "kwargs": {"cms_width": 512, "cms_depth": 4, "bloom_slices": 8, "bloom_bits_per_slice": 512},
        },
        {
            "label": "Sketch 18 KB",
            "kwargs": {"cms_width": 2048, "cms_depth": 4, "bloom_slices": 8, "bloom_bits_per_slice": 1024},
        },
        {
            "label": "Sketch 68 KB",
            "kwargs": {"cms_width": 8192, "cms_depth": 4, "bloom_slices": 8, "bloom_bits_per_slice": 2048},
        },
    ]

    workloads = [
        ("zipf", "Zipfian (α=0.90)", generate_zipf_trace(num_requests, 1_500, alpha=0.90, variable_size=False, seed=seed), 150),
        ("loop", "Loop+Scan (L=220)", generate_looping_scan_trace(num_requests, 220, 0.10, 3_000, variable_size=False, seed=seed), 160),
        ("mixed", "Mixed (Zipf+25%Scan)", generate_mixed_trace(num_requests, 1_200, 0.25, 200, alpha=0.85, variable_size=False, seed=seed), 400),
    ]

    accuracy_rows: List[Dict] = []
    for wkey, wtitle, trace, cap in workloads:
        train_tr, test_tr = trace.split(0.4)
        exact_model = _train_model_exact(train_tr, seed=seed)
        m_exact = run_simulation(
            MLGuidedCache(cap, exact_model, mode="pool", sample_size=32, use_sketches=False, seed=seed, name="Exact Ghost Dict"),
            test_tr,
        )
        accuracy_rows.append({
            "workload": wtitle,
            "variant": "Exact Ghost Dict",
            "hit_ratio_pct": m_exact.hit_ratio_pct,
            "gap_vs_exact": 0.0,
        })
        print(f"  [{wtitle}] Exact={m_exact.hit_ratio_pct:.2f}%", end="")

        for cfg in sketch_configs:
            sk_model = _train_model_sketch(train_tr, cfg["kwargs"], seed=seed)
            m_sk = run_simulation(
                MLGuidedCache(
                    cap,
                    sk_model,
                    mode="pool",
                    sample_size=32,
                    use_sketches=True,
                    sketch_kwargs=cfg["kwargs"],
                    seed=seed,
                    name=cfg["label"],
                ),
                test_tr,
            )
            gap = m_sk.hit_ratio_pct - m_exact.hit_ratio_pct
            accuracy_rows.append({
                "workload": wtitle,
                "variant": cfg["label"],
                "hit_ratio_pct": m_sk.hit_ratio_pct,
                "gap_vs_exact": gap,
            })
            print(f" | {cfg['label']}={m_sk.hit_ratio_pct:.2f}% ({gap:+.2f}%)", end="")
        print()

    # Memory scaling vs. unique catalog size N (proving O(1) sub-linear RAM < 5%)
    default_sk = sketch_configs[1]["kwargs"]  # 18 KB fixed sketch
    small_sk = sketch_configs[0]["kwargs"]    # 5 KB fixed sketch
    catalog_sizes = [2_000, 5_000, 10_000, 20_000, 40_000]
    ram_rows: List[Dict] = []
    for n_u in catalog_sizes:
        exact_b, sk18_b = _measure_ghost_ram_bytes(n_u, default_sk)
        _, sk5_b = _measure_ghost_ram_bytes(n_u, small_sk)
        ram_rows.append({
            "num_unique": n_u,
            "exact_kb": exact_b / 1024.0,
            "sketch_18_kb": sk18_b / 1024.0,
            "sketch_5_kb": sk5_b / 1024.0,
            "ratio_18_pct": 100.0 * sk18_b / exact_b,
            "ratio_5_pct": 100.0 * sk5_b / exact_b,
        })
        print(
            f"  RAM N={n_u:>6,}: Exact={exact_b/1024:7.1f} KB | "
            f"Sk18={sk18_b/1024:5.1f} KB ({100*sk18_b/exact_b:4.2f}%) | "
            f"Sk5={sk5_b/1024:4.1f} KB ({100*sk5_b/exact_b:4.2f}%)"
        )

    return {
        "accuracy_rows": accuracy_rows,
        "ram_rows": ram_rows,
        "default_sketch_label": sketch_configs[1]["label"],
    }


def run_thesis_exp2_pareto_frontier(num_requests: int = 40_000, seed: int = 42) -> Dict:
    """Contribution 2: Pareto frontier of Hit Ratio vs. Eviction Latency (us/miss)."""
    print("\n=== Thesis Exp 2: Lazy Eviction Pool Pareto Frontier ===")
    trace = generate_zipf_trace(num_requests, num_objects=1_500, alpha=0.90, variable_size=False, seed=seed)
    train_tr, test_tr = trace.split(0.4)
    cap = 150
    sk_kw = {"cms_width": 2048, "cms_depth": 4, "bloom_slices": 8, "bloom_bits_per_slice": 1024}
    model = _train_model_sketch(train_tr, sk_kw, seed=seed)
    exact_model = _train_model_exact(train_tr, seed=seed)

    points: List[Dict] = []

    # Stateless random pool (m = k)
    for k in (4, 8, 16, 32, 64):
        m = run_simulation(
            MLGuidedCache(cap, model, mode="pool", sample_size=k, use_sketches=True, sketch_kwargs=sk_kw, seed=seed),
            test_tr,
        )
        points.append({
            "family": "Stateless Pool (m=k)",
            "label": f"k={k}",
            "hit_ratio_pct": m.hit_ratio_pct,
            "eviction_us": m.eviction_overhead_us,
        })
        print(f"  Stateless k={k:>2d}    : HR={m.hit_ratio_pct:.2f}%, {m.eviction_overhead_us:.1f} us/miss")

    # Persistent Lazy Eviction Pool (fixed pool k, small sample batch m)
    for k, sm in ((16, 2), (16, 4), (32, 4), (32, 8), (64, 4), (64, 8)):
        m = run_simulation(
            MLGuidedCache(
                cap,
                model,
                mode="lazy_pool",
                sample_size=k,
                lazy_sample_m=sm,
                use_sketches=True,
                sketch_kwargs=sk_kw,
                seed=seed,
            ),
            test_tr,
        )
        points.append({
            "family": "Lazy Pool (k, m)",
            "label": f"k={k},m={sm}",
            "hit_ratio_pct": m.hit_ratio_pct,
            "eviction_us": m.eviction_overhead_us,
        })
        print(f"  LazyPool (k={k:>2d},m={sm}): HR={m.hit_ratio_pct:.2f}%, {m.eviction_overhead_us:.1f} us/miss")

    # ML Max-Heap baseline (using exact model)
    m_heap = run_simulation(
        MLGuidedCache(cap, exact_model, mode="heap", use_sketches=False, seed=seed),
        test_tr,
    )
    points.append({
        "family": "ML Max-Heap",
        "label": "Heap",
        "hit_ratio_pct": m_heap.hit_ratio_pct,
        "eviction_us": m_heap.eviction_overhead_us,
    })
    print(f"  ML Max-Heap       : HR={m_heap.hit_ratio_pct:.2f}%, {m_heap.eviction_overhead_us:.1f} us/miss")

    # Classic & SOTA baselines
    for pol in (LRUCache(cap), LFUCache(cap), ARCCache(cap), WTinyLFUCache(cap), SIEVECache(cap)):
        bm = run_simulation(pol, test_tr)
        points.append({
            "family": "Heuristic SOTA",
            "label": bm.policy_name,
            "hit_ratio_pct": bm.hit_ratio_pct,
            "eviction_us": bm.eviction_overhead_us,
        })
        print(f"  {bm.policy_name:<18s}: HR={bm.hit_ratio_pct:.2f}%, {bm.eviction_overhead_us:.1f} us/miss")

    return {"capacity_objs": cap, "points": points}


def _generate_4phase_adversarial_trace(phase_len: int = 14_000, seed: int = 42) -> Trace:
    """4-phase drift trace: Zipf(0.95) -> Seq Scan -> Loop+Noise -> Shifted Zipf(1.05)."""
    rng = np.random.default_rng(seed)
    n_obj = 1_200

    # Phase 1: Zipf 0.95
    ranks = np.arange(1, n_obj + 1, dtype=np.float64)
    w1 = np.power(ranks, -0.95)
    p1 = rng.choice(n_obj, size=phase_len, replace=True, p=w1 / w1.sum()).astype(np.int32)

    # Phase 2: Pure sequential cold scan (zero reuse inside 2000-item blocks)
    p2 = np.array([n_obj + (i % 2_500) for i in range(phase_len)], dtype=np.int32)

    # Phase 3: Looping scan (L=200) with 10% one-hit noise
    p3 = np.empty(phase_len, dtype=np.int32)
    loop_off = n_obj + 3_000
    loop_cur = 0
    noise_cur = 0
    for i in range(phase_len):
        if rng.random() < 0.10:
            p3[i] = loop_off + 200 + (noise_cur % 3_000)
            noise_cur += 1
        else:
            p3[i] = loop_off + (loop_cur % 200)
            loop_cur += 1

    # Phase 4: Shifted Zipf 1.05 (permuted new keyspace)
    w4 = np.power(ranks, -1.05)
    raw4 = rng.choice(n_obj, size=phase_len, replace=True, p=w4 / w4.sum()).astype(np.int32)
    perm = rng.permutation(n_obj).astype(np.int32) + (loop_off + 3_500)
    p4 = perm[raw4]

    keys = np.concatenate([p1, p2, p3, p4])
    sizes = np.full(len(keys), 4096, dtype=np.int64)
    return Trace(
        keys=keys,
        sizes=sizes,
        name="4PhaseAdversarialDrift",
        phase_boundaries=[
            (0, "P1: Zipf (a=0.95)"),
            (phase_len, "P2: Seq Scan"),
            (2 * phase_len, "P3: Loop+Noise"),
            (3 * phase_len, "P4: Shifted Zipf"),
        ],
    )


def run_thesis_exp3_drift_adaptation(phase_len: int = 14_000, seed: int = 42) -> Dict:
    """Contribution 3: ADWIN vs. Page-Hinkley + Local Belady Reservoir Retraining."""
    print("\n=== Thesis Exp 3: ADWIN vs. Page-Hinkley Drift Adaptation ===")
    trace = _generate_4phase_adversarial_trace(phase_len=phase_len, seed=seed)
    init_len = int(phase_len * 0.4)
    init_tr = Trace(keys=trace.keys[:init_len].copy(), sizes=trace.sizes[:init_len].copy(), name="p1_init")

    sk_kw = {"cms_width": 2048, "cms_depth": 4, "bloom_slices": 8, "bloom_bits_per_slice": 1024}
    m_off = _train_model_exact(init_tr, seed=seed, rounds=50)
    m_adw = _train_model_sketch(init_tr, sk_kw, seed=seed, rounds=50)
    m_ph = _train_model_sketch(init_tr, sk_kw, seed=seed, rounds=50)

    cap = 160
    win = 1_000
    nxt = compute_next_use(trace.keys)

    policies = [
        LRUCache(cap),
        ARCCache(cap),
        WTinyLFUCache(cap),
        SIEVECache(cap),
        MLGuidedCache(cap, m_off, mode="pool", sample_size=32, drift_detection=False, seed=seed, name="ML-Offline (No Adapt)"),
        MLGuidedCache(
            cap,
            m_adw,
            mode="lazy_pool",
            sample_size=32,
            lazy_sample_m=8,
            use_sketches=True,
            sketch_kwargs=sk_kw,
            drift_detection=True,
            drift_detector="adwin",
            drift_cooldown=3_000,
            reservoir_size=3_500,
            seed=seed,
            name="ML-Thesis (ADWIN)",
        ),
        MLGuidedCache(
            cap,
            m_ph,
            mode="lazy_pool",
            sample_size=32,
            lazy_sample_m=8,
            use_sketches=True,
            sketch_kwargs=sk_kw,
            drift_detection=True,
            drift_detector="page_hinkley",
            drift_cooldown=3_000,
            reservoir_size=3_500,
            seed=seed,
            name="ML-Thesis (Page-Hinkley)",
        ),
        BeladyOPTCache(cap, next_use=nxt),
    ]

    series = {}
    summary = []
    for pol in policies:
        m = run_simulation(pol, trace, window_size=win)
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
        ev_str = f" (retrains={m.retrain_events})" if m.retrain_events else ""
        print(f"  {m.policy_name:<26s}: overall HR={m.hit_ratio_pct:.2f}%{ev_str}")

    return {
        "capacity_objs": cap,
        "window_size": win,
        "total_requests": len(trace),
        "phase_boundaries": trace.phase_boundaries,
        "series": series,
        "summary": summary,
    }


def run_thesis_exp4_full_matrix(num_requests: int = 35_000, seed: int = 42) -> Dict:
    """Full 8-policy x 7-workload comparison matrix."""
    print("\n=== Thesis Exp 4: Full 8-Policy Benchmark Matrix ===")
    sk_kw = {"cms_width": 2048, "cms_depth": 4, "bloom_slices": 8, "bloom_bits_per_slice": 1024}

    specs = [
        ("Zipf α=0.70", generate_zipf_trace(num_requests, 1_500, 0.70, False, seed), "count", 0.10),
        ("Zipf α=0.90", generate_zipf_trace(num_requests, 1_500, 0.90, False, seed), "count", 0.10),
        ("Zipf α=1.20", generate_zipf_trace(num_requests, 1_500, 1.20, False, seed), "count", 0.05),
        ("Loop+10%Scan", generate_looping_scan_trace(num_requests, 220, 0.10, 3_000, False, seed), "count", 0.05),
        ("Mixed+25%Scan", generate_mixed_trace(num_requests, 1_200, 0.25, 200, 0.85, False, seed), "count", 0.06),
        ("CDN ByteHR", generate_zipf_trace(num_requests, 1_500, 0.90, True, seed, size_inverse_correlation=True), "bytes", 0.12),
    ]

    policy_names = ["LRU", "LFU", "ARC", "W-TinyLFU", "SIEVE", "ML-Offline", "ML-Thesis (Full)", "Belady OPT"]
    matrix: Dict[str, Dict[str, float]] = {p: {} for p in policy_names}
    workloads_out = []

    for label, trace, cmode, pct in specs:
        train_tr, test_tr = trace.split(0.4)
        workloads_out.append(label)
        if cmode == "count":
            cap = max(16, int(round(test_tr.num_unique * pct)))
        else:
            cap = max(512 * 1024, int(round(test_tr.unique_total_bytes() * pct)))

        m_off = _train_model_exact(train_tr, seed=seed, rounds=50)
        m_th = _train_model_sketch(train_tr, sk_kw, seed=seed, rounds=50)
        nxt = compute_next_use(test_tr.keys)

        pols = [
            ("LRU", LRUCache(cap, cmode)),
            ("LFU", LFUCache(cap, cmode)),
            ("ARC", ARCCache(cap, cmode)),
            ("W-TinyLFU", WTinyLFUCache(cap, cmode)),
            ("SIEVE", SIEVECache(cap, cmode)),
            ("ML-Offline", MLGuidedCache(cap, m_off, mode="pool", sample_size=32, capacity_mode=cmode, seed=seed)),
            (
                "ML-Thesis (Full)",
                MLGuidedCache(
                    cap,
                    m_th,
                    mode="lazy_pool",
                    sample_size=32,
                    lazy_sample_m=8,
                    use_sketches=True,
                    sketch_kwargs=sk_kw,
                    capacity_mode=cmode,
                    byte_aware_scoring=(cmode == "bytes"),
                    drift_detection=True,
                    drift_detector="page_hinkley",
                    drift_cooldown=3_000,
                    reservoir_size=3_500,
                    seed=seed,
                ),
            ),
            ("Belady OPT", BeladyOPTCache(cap, nxt, cmode)),
        ]
        print(f"  [{label:<14s}]", end="")
        for pname, pol in pols:
            m = run_simulation(pol, test_tr)
            val = m.byte_hit_ratio_pct if cmode == "bytes" else m.hit_ratio_pct
            matrix[pname][label] = val
            print(f" {pname.split()[0]}={val:.1f}%", end="")
        print()

    return {
        "workloads": workloads_out,
        "policies": policy_names,
        "matrix": matrix,
    }


def run_all_thesis_experiments(quick: bool = False, seed: int = 42) -> Dict:
    n_s = 25_000 if quick else 45_000
    n_p = 20_000 if quick else 40_000
    n_d = 9_000 if quick else 14_000
    n_m = 20_000 if quick else 35_000

    return {
        "exp1_sketch_ablation": run_thesis_exp1_sketch_ablation(num_requests=n_s, seed=seed),
        "exp2_pareto_frontier": run_thesis_exp2_pareto_frontier(num_requests=n_p, seed=seed),
        "exp3_drift_adaptation": run_thesis_exp3_drift_adaptation(phase_len=n_d, seed=seed),
        "exp4_full_matrix": run_thesis_exp4_full_matrix(num_requests=n_m, seed=seed),
    }
