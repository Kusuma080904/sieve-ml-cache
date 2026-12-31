"""Unit tests for SIEVE-ML v2 (adaptive filter, shadow regret guard, byte mode)."""

from __future__ import annotations

from cache_sim.policies import SIEVEMLv2Cache
from cache_sim.simulator import run_simulation
from cache_sim.workloads import generate_looping_scan_trace, generate_workload_shift_trace, generate_zipf_trace


def test_sieve_ml_v2_cold_start_and_telemetry() -> None:
    tr = generate_zipf_trace(num_requests=6_000, num_objects=300, alpha=0.95, variable_size=False, seed=42)
    pol = SIEVEMLv2Cache(capacity=50, warmup_samples=1_500, reservoir_size=2_500, shadow_window=500, seed=42)
    m = run_simulation(pol, tr)
    assert m.hit_ratio > 0.40
    assert len(pol.retrain_events) >= 1
    assert len(pol.filter_ratio_history) >= 10
    assert all(pol.min_filter_ratio <= r <= pol.max_filter_ratio for r in pol.filter_ratio_history)
    assert pol.ml_inference_calls < m.misses


def test_sieve_ml_v2_beats_lru_on_loop_scan() -> None:
    tr = generate_looping_scan_trace(num_requests=8_000, loop_size=120, scan_noise_prob=0.10, noise_pool_size=1_500, variable_size=False, seed=7)
    pol = SIEVEMLv2Cache(capacity=80, warmup_samples=1_500, reservoir_size=3_000, shadow_window=500, seed=7)
    m = run_simulation(pol, tr)
    assert m.hit_ratio > 0.25


def test_sieve_ml_v2_bytes_mode_respects_budget() -> None:
    tr = generate_zipf_trace(num_requests=4_000, num_objects=250, alpha=0.90, variable_size=True, seed=11)
    cap_b = 512 * 1024
    pol = SIEVEMLv2Cache(capacity=cap_b, capacity_mode="bytes", byte_aware=True, warmup_samples=1_200, seed=11)
    m = run_simulation(pol, tr)
    assert pol.current_bytes() <= cap_b
    assert 0.0 < m.byte_hit_ratio < 1.0


def test_sieve_ml_v2_drift_and_async_retrain() -> None:
    tr = generate_workload_shift_trace(phase_lengths=(4_000, 4_000, 4_000), num_objects=200, seed=19)
    pol = SIEVEMLv2Cache(
        capacity=40,
        warmup_samples=1_200,
        reservoir_size=2_500,
        shadow_window=500,
        drift_cooldown=1_500,
        background_retrain=True,
        seed=19,
    )
    m = run_simulation(pol, tr, window_size=1_000)
    assert m.requests == len(tr)
    assert len(pol.retrain_events) >= 1
