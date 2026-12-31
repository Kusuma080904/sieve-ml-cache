"""Unit tests for the two-tier hybrid SIEVE-ML cache policy."""

from __future__ import annotations

from cache_sim.policies import SIEVEMLCache
from cache_sim.simulator import run_simulation
from cache_sim.workloads import generate_workload_shift_trace, generate_zipf_trace


def test_sieve_ml_cold_start_no_pretraining() -> None:
    tr = generate_zipf_trace(num_requests=6_000, num_objects=300, alpha=0.95, variable_size=False, seed=42)
    pol = SIEVEMLCache(
        capacity=50,
        filter_ratio=0.20,
        pool_size_k=16,
        sample_size_m=8,
        online_training=True,
        warmup_samples=1_500,
        reservoir_size=2_500,
        seed=42,
    )
    m = run_simulation(pol, tr)
    assert m.hit_ratio > 0.35
    assert len(pol.retrain_events) >= 1  # automatically trained online from zero pretraining!
    assert pol.fast_path_rejects > 0
    assert pol.slow_path_promotions > 0
    # Crucial claim: ML inference calls are strictly fewer than total cache misses
    assert pol.ml_inference_calls < m.misses


def test_sieve_ml_bytes_mode_respects_budget() -> None:
    tr = generate_zipf_trace(num_requests=4_000, num_objects=250, alpha=0.90, variable_size=True, seed=7)
    cap_bytes = 512 * 1024
    pol = SIEVEMLCache(
        capacity=cap_bytes,
        capacity_mode="bytes",
        byte_aware=True,
        warmup_samples=1_200,
        seed=7,
    )
    m = run_simulation(pol, tr)
    assert pol.current_bytes() <= cap_bytes
    assert 0.0 < m.byte_hit_ratio < 1.0


def test_sieve_ml_handles_concept_drift() -> None:
    tr = generate_workload_shift_trace(phase_lengths=(4_000, 4_000, 4_000), num_objects=200, seed=19)
    pol = SIEVEMLCache(
        capacity=40,
        warmup_samples=1_200,
        reservoir_size=2_000,
        drift_cooldown=1_500,
        background_retrain=True,
        seed=19,
    )
    m = run_simulation(pol, tr, window_size=1_000)
    assert m.requests == len(tr)
    assert len(m.window_hit_ratios) == 12
    assert len(pol.retrain_events) >= 1
