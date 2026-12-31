"""Synthetic cache workload generators for controlled evaluation.

Workloads supported:
1. Zipfian distribution (alpha in [0.6, 1.2], customizable skew)
2. Looping / Sequential Scan (catastrophic regime for LRU)
3. Mixed Hot-Set + Scan noise (realistic web/storage interference)
4. Sudden Workload Shift (concept drift: Zipfian -> Scan -> Shifted Zipfian)
"""

from __future__ import annotations

from typing import Optional
import numpy as np

from .types import Trace


def _assign_object_sizes(
    num_objects: int,
    rng: np.random.Generator,
    variable_size: bool = True,
    uniform_size: int = 4096,
) -> np.ndarray:
    """Generate per-object byte sizes (log-normal heavy-tail for CDN-like realism)."""
    if not variable_size:
        return np.full(num_objects, uniform_size, dtype=np.int64)
    # Typical web/CDN object sizes spanning ~1 KB to ~512 KB (clipped)
    raw = rng.lognormal(mean=np.log(16 * 1024), sigma=1.35, size=num_objects)
    sizes = np.clip(raw, 1024, 512 * 1024).astype(np.int64)
    # Round to nearest 64 bytes for realism
    sizes = ((sizes + 63) // 64) * 64
    return sizes


def _sample_zipf_indices(
    num_requests: int,
    num_objects: int,
    alpha: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample bounded Zipfian object ranks in [0, num_objects - 1]."""
    ranks = np.arange(1, num_objects + 1, dtype=np.float64)
    weights = np.power(ranks, -alpha)
    probs = weights / weights.sum()
    return rng.choice(num_objects, size=num_requests, replace=True, p=probs).astype(np.int32)


def generate_zipf_trace(
    num_requests: int = 50_000,
    num_objects: int = 2_000,
    alpha: float = 0.9,
    variable_size: bool = True,
    seed: int = 42,
    size_inverse_correlation: bool = False,
) -> Trace:
    """Generate a stationary Zipfian workload.

    When size_inverse_correlation=True, smaller objects are slightly more popular
    (a well-known property of CDN/web caches that separates Hit Ratio from Byte Hit Ratio).
    """
    rng = np.random.default_rng(seed)
    keys = _sample_zipf_indices(num_requests, num_objects, alpha=alpha, rng=rng)
    obj_sizes = _assign_object_sizes(num_objects, rng, variable_size=variable_size)
    if variable_size and size_inverse_correlation:
        # Sort sizes ascending so hottest IDs (0, 1, ...) get smaller sizes on average
        # with mild jitter so the relationship is realistic rather than deterministic.
        obj_sizes = np.sort(obj_sizes)
        perm = np.argsort(np.arange(num_objects) + rng.normal(0, num_objects * 0.15, num_objects))
        obj_sizes = obj_sizes[perm]
    sizes = obj_sizes[keys]
    return Trace(
        keys=keys,
        sizes=sizes,
        name=f"Zipf(alpha={alpha:.2f})",
    )


def generate_looping_scan_trace(
    num_requests: int = 50_000,
    loop_size: int = 300,
    scan_noise_prob: float = 0.1,
    noise_pool_size: int = 5_000,
    variable_size: bool = True,
    seed: int = 42,
) -> Trace:
    """Generate a cyclic looping workload with optional one-hit scan noise.

    When cache capacity < loop_size, LRU suffers 0% hit ratio (Belady's anomaly /
    thrashing), whereas OPT achieves ((C - 1) / loop_size) and ML learns the loop!
    """
    rng = np.random.default_rng(seed)
    keys = np.empty(num_requests, dtype=np.int32)
    loop_cursor = 0
    noise_cursor = loop_size
    for i in range(num_requests):
        if rng.random() < scan_noise_prob:
            # One-time scan object (rarely reused)
            keys[i] = loop_size + ((noise_cursor - loop_size) % noise_pool_size)
            noise_cursor += 1
        else:
            keys[i] = loop_cursor % loop_size
            loop_cursor += 1

    total_objs = loop_size + noise_pool_size
    obj_sizes = _assign_object_sizes(total_objs, rng, variable_size=variable_size)
    sizes = obj_sizes[keys]
    return Trace(
        keys=keys,
        sizes=sizes,
        name=f"LoopScan(L={loop_size})",
    )


def generate_mixed_trace(
    num_requests: int = 50_000,
    num_hot_objects: int = 1_500,
    scan_ratio: float = 0.25,
    scan_burst_len: int = 250,
    alpha: float = 0.85,
    variable_size: bool = True,
    seed: int = 42,
) -> Trace:
    """Generate a Zipfian workload punctuated by periodic sequential scan bursts.

    Models storage/database servers where sequential table scans pollute a hot
    Zipfian working set.
    """
    rng = np.random.default_rng(seed)
    keys = np.empty(num_requests, dtype=np.int32)
    hot_samples = _sample_zipf_indices(num_requests, num_hot_objects, alpha=alpha, rng=rng)

    idx = 0
    hot_idx = 0
    next_scan_id = num_hot_objects
    # Place scan bursts roughly matching scan_ratio
    expected_gap = max(1, int(scan_burst_len * (1.0 - scan_ratio) / max(scan_ratio, 1e-6)))
    while idx < num_requests:
        gap = max(1, int(rng.exponential(expected_gap)))
        end_hot = min(num_requests, idx + gap)
        count = end_hot - idx
        keys[idx:end_hot] = hot_samples[hot_idx : hot_idx + count]
        hot_idx += count
        idx = end_hot

        if idx < num_requests:
            end_scan = min(num_requests, idx + scan_burst_len)
            burst_n = end_scan - idx
            keys[idx:end_scan] = np.arange(next_scan_id, next_scan_id + burst_n, dtype=np.int32)
            next_scan_id += burst_n
            idx = end_scan

    max_id = int(keys.max()) + 1
    obj_sizes = _assign_object_sizes(max_id, rng, variable_size=variable_size)
    sizes = obj_sizes[keys]
    return Trace(
        keys=keys,
        sizes=sizes,
        name=f"Mixed(alpha={alpha:.2f},scan={scan_ratio:.0%})",
    )


def generate_workload_shift_trace(
    phase_lengths: Optional[tuple[int, int, int]] = None,
    num_objects: int = 1_500,
    variable_size: bool = False,
    seed: int = 42,
) -> Trace:
    """Generate a non-stationary 3-phase trace for Concept Drift evaluation.

    Phases:
        1. Zipfian (alpha=0.95) on original popularity ranking
        2. Sequential / Looping Scan + cold pollution (catastrophic shift)
        3. Shifted Zipfian (alpha=1.05) with completely permuted object hotness
    """
    if phase_lengths is None:
        phase_lengths = (20_000, 20_000, 20_000)
    n1, n2, n3 = phase_lengths
    rng = np.random.default_rng(seed)

    # Phase 1: Zipfian alpha=0.95
    p1 = _sample_zipf_indices(n1, num_objects, alpha=0.95, rng=rng)

    # Phase 2: Sequential scan over a large range with short repeating sub-loops
    loop_len = 220
    p2 = np.empty(n2, dtype=np.int32)
    scan_offset = num_objects
    for i in range(n2):
        # 60% sequential cold scan, 40% tight loop on a new ID region
        if (i // 500) % 2 == 0:
            p2[i] = scan_offset + (i % 4000)
        else:
            p2[i] = scan_offset + 4000 + (i % loop_len)

    # Phase 3: Shifted Zipfian (completely inverted/permuted object popularity)
    raw_p3 = _sample_zipf_indices(n3, num_objects, alpha=1.05, rng=rng)
    perm = rng.permutation(num_objects).astype(np.int32)
    # Offset half the keys to introduce brand-new popular objects too
    shifted_ids = perm + (num_objects // 2)
    p3 = shifted_ids[raw_p3]

    keys = np.concatenate([p1, p2, p3])
    max_id = int(keys.max()) + 1
    obj_sizes = _assign_object_sizes(max_id, rng, variable_size=variable_size)
    sizes = obj_sizes[keys]

    return Trace(
        keys=keys,
        sizes=sizes,
        name="ConceptDrift(Zipf->Scan->ShiftedZipf)",
        phase_boundaries=[
            (0, "Phase 1: Zipf (a=0.95)"),
            (n1, "Phase 2: Seq/Loop Scan"),
            (n1 + n2, "Phase 3: Shifted Zipf (a=1.05)"),
        ],
    )
