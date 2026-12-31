"""Trace simulator and exact metadata memory profiler (via tracemalloc)."""

from __future__ import annotations

from dataclasses import dataclass
import time
import tracemalloc
from typing import Callable, Optional

from .policies.base import CachePolicy
from .types import CacheMetrics, Trace


@dataclass
class SimulationResult:
    """Wrapper pairing metrics with the executed policy instance (for inspection)."""

    metrics: CacheMetrics
    policy: CachePolicy


def run_simulation(
    policy: CachePolicy,
    trace: Trace,
    window_size: Optional[int] = None,
    warmup_requests: int = 0,
) -> CacheMetrics:
    """Execute `policy` across `trace` and return collected `CacheMetrics`.

    Parameters:
        policy: Instantiated `CachePolicy` (reset before starting).
        trace: Request sequence to replay.
        window_size: If set, records rolling window hit ratios every `window_size`
            requests (for concept drift / time-series plots).
        warmup_requests: Number of leading requests excluded from final hit/miss
            accounting (policy state still warms up on them).
    """
    policy.reset()
    keys_list = trace.keys.tolist()
    sizes_list = trace.sizes.tolist()
    n = len(keys_list)

    hits = 0
    misses = 0
    byte_hits = 0
    total_bytes = 0

    win_hits = 0
    win_count = 0
    window_hit_ratios = []
    window_positions = []

    t_start = time.perf_counter()
    for t in range(n):
        k = keys_list[t]
        s = sizes_list[t]
        is_hit = policy.access(k, s, t)

        if window_size is not None:
            win_count += 1
            if is_hit:
                win_hits += 1
            if win_count >= window_size:
                window_hit_ratios.append(100.0 * win_hits / win_count)
                window_positions.append(t + 1)
                win_hits = 0
                win_count = 0

        if t >= warmup_requests:
            total_bytes += s
            if is_hit:
                hits += 1
                byte_hits += s
            else:
                misses += 1

    elapsed = time.perf_counter() - t_start

    return CacheMetrics(
        policy_name=policy.name,
        workload_name=trace.name,
        capacity=policy.capacity,
        capacity_mode=policy.capacity_mode,
        requests=hits + misses,
        hits=hits,
        misses=misses,
        evictions=policy.evictions,
        byte_hits=byte_hits,
        total_bytes=total_bytes,
        elapsed_sec=elapsed,
        eviction_time_sec=policy.eviction_time_sec,
        retrain_events=list(policy.retrain_events),
        window_hit_ratios=window_hit_ratios,
        window_positions=window_positions,
    )


def profile_policy_memory(
    policy_factory: Callable[[], CachePolicy],
    trace: Trace,
) -> dict:
    """Measure heap memory footprint and bytes-per-cached-object via tracemalloc.

    Replays the trace inside an isolated tracemalloc window after gc.collect()
    and uses `get_traced_memory()` peak/current diff (excluding snapshot overhead)
    for accurate per-object metadata accounting.
    """
    import gc

    gc.collect()
    keys_list = trace.keys.tolist()
    sizes_list = trace.sizes.tolist()
    policy = policy_factory()

    tracemalloc.start()
    tracemalloc.reset_peak()
    cur_before, _ = tracemalloc.get_traced_memory()
    for t in range(len(keys_list)):
        policy.access(keys_list[t], sizes_list[t], t)
    cur_after, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    total_bytes = max(0, cur_after - cur_before)
    cached_objs = max(1, policy.current_objects())
    return {
        "policy": policy.name,
        "cached_objects": policy.current_objects(),
        "total_bytes": int(total_bytes),
        "bytes_per_object": float(total_bytes) / cached_objs,
    }
