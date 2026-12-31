"""Belady's OPT offline oracle and reuse-distance training label generator.

Computes exact next-access timestamps in O(N) time via a reverse scan over the trace,
and extracts strictly causal (X, y) supervised training datasets for imitating OPT.
"""

from __future__ import annotations

from typing import Tuple
import numpy as np

from .features import FeatureExtractor, NUM_FEATURES
from .types import Trace


def compute_next_use(keys: np.ndarray) -> np.ndarray:
    """Compute exact next request index for every position in O(N) time.

    Returns an int64 array `next_use` of length N where `next_use[i]` is the smallest
    j > i with keys[j] == keys[i], or `N + 1` if keys[i] is never requested again.
    """
    n = len(keys)
    sentinel = n + 1
    next_use = np.full(n, sentinel, dtype=np.int64)
    last_seen: dict[int, int] = {}
    keys_list = keys.tolist()
    for i in range(n - 1, -1, -1):
        k = keys_list[i]
        nxt = last_seen.get(k)
        if nxt is not None:
            next_use[i] = nxt
        last_seen[k] = i
    return next_use


def build_training_dataset(
    trace: Trace,
    distance_cap: int | None = None,
    subsample_rate: float = 1.0,
    max_samples: int = 80_000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate supervised (X, y) pairs to train an ML reuse-distance predictor.

    For each sampled request t:
        - X[i] contains strictly causal metadata features observed up to (and including) t.
        - y[i] = log1p(min(next_use[t] - t, distance_cap)) is the log-scaled true
          Belady forward reuse distance.

    Log-scaling makes regression well-conditioned across heavy-tailed Zipfian and
    scan workloads and removes the need to retrain per cache size.
    """
    n = len(trace)
    if n == 0:
        return np.empty((0, NUM_FEATURES), dtype=np.float32), np.empty((0,), dtype=np.float32)

    if distance_cap is None:
        # Large finite sentinel representing "never / very distant reuse"
        distance_cap = max(n, 10_000)

    next_use = compute_next_use(trace.keys)
    rng = np.random.default_rng(seed)

    # Track live next_use per key as we sweep forward so we can sample aged
    # (eviction-time) candidates in addition to freshly-accessed requests.
    # This eliminates train-test covariate shift on `log_recency` for Pool mode
    # while remaining strictly causal in features (X only reads past state).
    live_next_use: dict[int, int] = {}
    recent_pool: list[int] = []
    recent_pos: dict[int, int] = {}
    max_pool = 1024

    keys_list = trace.keys.tolist()
    sizes_list = trace.sizes.tolist()
    next_use_list = next_use.tolist()

    # Reserve half the samples for fresh accesses and half for aged candidates
    target_total = min(max_samples, max(1, int(n * subsample_rate)))
    fresh_target = max(1, target_total // 2)
    aged_target = max(0, target_total - fresh_target)

    if fresh_target >= n:
        fresh_mask = np.ones(n, dtype=bool)
    else:
        fresh_mask = np.zeros(n, dtype=bool)
        fresh_mask[rng.choice(n, size=fresh_target, replace=False)] = True

    if aged_target > 0:
        aged_indices = set(rng.choice(n, size=min(n, aged_target), replace=False).tolist())
    else:
        aged_indices = set()

    extractor = FeatureExtractor()
    alloc_rows = int(fresh_mask.sum()) + len(aged_indices)
    X = np.empty((alloc_rows, NUM_FEATURES), dtype=np.float32)
    y = np.empty((alloc_rows,), dtype=np.float32)
    fresh_list = fresh_mask.tolist()

    row = 0
    for t in range(n):
        k = keys_list[t]
        s = sizes_list[t]
        nxt = next_use_list[t]

        extractor.observe(k, t, s)
        live_next_use[k] = nxt
        if k not in recent_pos:
            if len(recent_pool) >= max_pool:
                evict_idx = int(rng.integers(0, max_pool))
                old_k = recent_pool[evict_idx]
                del recent_pos[old_k]
                recent_pool[evict_idx] = k
                recent_pos[k] = evict_idx
            else:
                recent_pos[k] = len(recent_pool)
                recent_pool.append(k)

        if fresh_list[t] and row < alloc_rows:
            extractor.extract_into(k, t, X, row)
            dist = nxt - t
            if dist > distance_cap:
                dist = distance_cap
            y[row] = np.log1p(dist)
            row += 1

        if t in aged_indices and recent_pool and row < alloc_rows:
            cand = recent_pool[int(rng.integers(0, len(recent_pool)))]
            # True forward distance from time `t` for a cached candidate
            # Note: since `cand` was last accessed at t_last <= t, its next access
            # strictly >= t (or future sentinel).
            cand_nxt = live_next_use[cand]
            dist = cand_nxt - t
            if dist < 0:
                dist = 0
            elif dist > distance_cap:
                dist = distance_cap
            extractor.extract_into(cand, t, X, row)
            y[row] = np.log1p(dist)
            row += 1

    return X[:row], y[:row]
