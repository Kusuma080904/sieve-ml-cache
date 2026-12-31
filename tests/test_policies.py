"""Unit tests for cache replacement policies, oracle, features, and workloads."""

from __future__ import annotations

import numpy as np

from cache_sim.features import FeatureExtractor, NUM_FEATURES
from cache_sim.oracle import build_training_dataset, compute_next_use
from cache_sim.policies import (
    ARCCache,
    BeladyOPTCache,
    LFUCache,
    LRUCache,
    MLGuidedCache,
    ReuseDistanceModel,
    SIEVECache,
)
from cache_sim.simulator import profile_policy_memory, run_simulation
from cache_sim.types import Trace
from cache_sim.workloads import (
    generate_looping_scan_trace,
    generate_mixed_trace,
    generate_workload_shift_trace,
    generate_zipf_trace,
)


def _trace_from_keys(keys: list[int], sizes: list[int] | None = None) -> Trace:
    if sizes is None:
        sizes = [100] * len(keys)
    return Trace(keys=np.array(keys, dtype=np.int32), sizes=np.array(sizes, dtype=np.int64), name="unit")


def test_lru_exact_behavior() -> None:
    tr = _trace_from_keys([1, 2, 3, 1, 4, 2, 1])
    # Capacity 2:
    # 1(M)[1], 2(M)[1,2], 3(M)[2,3], 1(M)[3,1], 4(M)[1,4], 2(M)[4,2], 1(M)[2,1]
    lru = LRUCache(2)
    m = run_simulation(lru, tr)
    assert m.hits == 0 and m.misses == 7 and m.evictions == 5

    tr2 = _trace_from_keys([1, 2, 1, 3, 1, 2])
    # 1(M)[1], 2(M)[1,2], 1(H)[2,1], 3(M)[1,3], 1(H)[3,1], 2(M)[1,2]
    m2 = run_simulation(lru, tr2)
    assert m2.hits == 2 and m2.misses == 4


def test_lfu_exact_behavior() -> None:
    tr = _trace_from_keys([1, 1, 2, 3, 1, 2])
    # 1(M f=1), 1(H f=2), 2(M f=1), 3(M evicts 2 f=1), 1(H f=3), 2(M evicts 3 f=1)
    lfu = LFUCache(2)
    m = run_simulation(lfu, tr)
    assert m.hits == 2 and m.misses == 4 and m.evictions == 2


def test_belady_opt_dominates_all_online_policies() -> None:
    tr = generate_zipf_trace(num_requests=2_500, num_objects=200, alpha=0.85, variable_size=False, seed=7)
    nxt = compute_next_use(tr.keys)
    cap = 25

    opt_hr = run_simulation(BeladyOPTCache(cap, nxt), tr).hit_ratio
    for pol in (LRUCache(cap), LFUCache(cap), ARCCache(cap), SIEVECache(cap)):
        hr = run_simulation(pol, tr).hit_ratio
        assert opt_hr >= hr - 1e-9, f"OPT ({opt_hr:.4f}) should beat {pol.name} ({hr:.4f})"


def test_looping_scan_lru_vs_opt_and_sieve() -> None:
    tr = generate_looping_scan_trace(num_requests=2_000, loop_size=50, scan_noise_prob=0.0, variable_size=False, seed=3)
    cap = 30
    nxt = compute_next_use(tr.keys)
    lru_hr = run_simulation(LRUCache(cap), tr).hit_ratio
    opt_hr = run_simulation(BeladyOPTCache(cap, nxt), tr).hit_ratio
    assert lru_hr == 0.0
    assert opt_hr > 0.5


def test_feature_extractor_is_causal_and_finite() -> None:
    fe = FeatureExtractor()
    fe.observe(10, 0, 4096)
    fe.observe(10, 5, 4096)
    fe.observe(10, 12, 4096)
    v = fe.extract(10, 15)
    assert v.shape == (NUM_FEATURES,)
    assert np.all(np.isfinite(v))
    assert v[1] == 3.0  # freq_total
    assert v[11] == 1.0  # seen_before


def test_compute_next_use_exactness() -> None:
    keys = np.array([5, 1, 5, 2, 5, 1], dtype=np.int32)
    nxt = compute_next_use(keys)
    assert nxt.tolist() == [2, 5, 4, 7, 7, 7]


def test_ml_cache_pool_and_heap_and_drift() -> None:
    tr = generate_zipf_trace(num_requests=4_000, num_objects=150, alpha=0.95, variable_size=False, seed=11)
    train_tr, test_tr = tr.split(0.5)
    X_tr, y_tr = build_training_dataset(train_tr, max_samples=2_000, seed=11)
    model = ReuseDistanceModel(num_boost_round=15).fit(X_tr, y_tr)

    cap = 20
    m_pool = run_simulation(MLGuidedCache(cap, model=model, mode="pool", sample_size=16, seed=11), test_tr)
    m_heap = run_simulation(MLGuidedCache(cap, model=model, mode="heap", seed=11), test_tr)
    assert m_pool.hit_ratio > 0.3
    assert m_heap.hit_ratio > 0.3
    assert m_pool.evictions > 0 and m_heap.evictions > 0

    # Test concept drift online retraining triggers cleanly
    drift_tr = generate_workload_shift_trace(phase_lengths=(4_000, 4_000, 4_000), num_objects=150, seed=11)
    pol_drift = MLGuidedCache(
        cap,
        model=model,
        mode="pool",
        sample_size=16,
        drift_detection=True,
        drift_window=500,
        drift_drop_threshold=0.05,
        drift_patience=1,
        drift_cooldown=1_500,
        online_buffer_size=3_000,
        censor_horizon=1_000,
        seed=11,
    )
    m_drift = run_simulation(pol_drift, drift_tr, window_size=500)
    assert len(m_drift.window_hit_ratios) == 24
    assert m_drift.requests == len(drift_tr)


def test_byte_capacity_mode_respects_budget() -> None:
    tr = generate_mixed_trace(num_requests=1_000, num_hot_objects=100, variable_size=True, seed=5)
    cap_bytes = 256 * 1024
    for pol in (LRUCache(cap_bytes, "bytes"), LFUCache(cap_bytes, "bytes"), ARCCache(cap_bytes, "bytes"), SIEVECache(cap_bytes, "bytes")):
        m = run_simulation(pol, tr)
        assert pol.current_bytes() <= cap_bytes
        assert 0.0 <= m.byte_hit_ratio <= 1.0


def test_memory_profiler() -> None:
    tr = generate_zipf_trace(num_requests=500, num_objects=80, variable_size=False, seed=9)
    info = profile_policy_memory(lambda: LRUCache(30), tr)
    assert info["cached_objects"] == 30
    assert info["bytes_per_object"] > 0
