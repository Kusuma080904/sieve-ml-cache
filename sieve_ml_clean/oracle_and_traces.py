"""1. Data, Real Trace Loaders, Synthetic Workloads, and O(N) Belady OPT Oracle.

Clean, standalone module designed for M.Tech thesis walkthroughs and fast replay.
"""

from __future__ import annotations

import csv
import heapq
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


def compute_next_access(keys: np.ndarray) -> np.ndarray:
    """Compute exact next-access index for every request in O(N) time.

    Uses a single reverse pass with a hash map (`last_seen`). Positions whose
    key never appears again receive sentinel value `len(keys) + 1`.
    """
    n = len(keys)
    sentinel = n + 1
    next_access = np.full(n, sentinel, dtype=np.int64)
    last_seen: Dict[int, int] = {}
    keys_list = keys.tolist()
    for i in range(n - 1, -1, -1):
        k = keys_list[i]
        nxt = last_seen.get(k)
        if nxt is not None:
            next_access[i] = nxt
        last_seen[k] = i
    return next_access


def generate_zipf_workload(
    num_requests: int = 100_000,
    num_objects: int = 3_000,
    alpha: float = 0.90,
    variable_size: bool = False,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a Zipfian request stream with optional CDN-like log-normal sizes."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, num_objects + 1, dtype=np.float64)
    probs = np.power(ranks, -alpha)
    probs /= probs.sum()
    keys = rng.choice(num_objects, size=num_requests, replace=True, p=probs).astype(np.int32)

    if not variable_size:
        sizes = np.full(num_requests, 4096, dtype=np.int64)
    else:
        obj_sizes = np.clip(
            rng.lognormal(mean=np.log(16 * 1024), sigma=1.35, size=num_objects),
            1024,
            512 * 1024,
        ).astype(np.int64)
        # Mild inverse correlation (smaller CDN objects tend to be hotter)
        obj_sizes = np.sort(obj_sizes)
        perm = np.argsort(np.arange(num_objects) + rng.normal(0, num_objects * 0.15, num_objects))
        sizes = obj_sizes[perm][keys]

    return keys, sizes


def generate_scan_heavy_workload(
    num_requests: int = 100_000,
    num_hot: int = 2_000,
    scan_prob: float = 0.50,
    alpha: float = 0.90,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate Zipfian hot traffic polluted by cold one-hit-wonder scan traffic.

    Ideal for benchmarking how well the SIEVE fast-path blocks scan noise from
    triggering ML eviction inference.
    """
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, num_hot + 1, dtype=np.float64)
    probs = np.power(ranks, -alpha)
    probs /= probs.sum()
    hot_keys = rng.choice(num_hot, size=num_requests, replace=True, p=probs).astype(np.int32)

    is_scan = rng.random(num_requests) < scan_prob
    keys = hot_keys.copy()
    scan_count = int(is_scan.sum())
    keys[is_scan] = np.arange(num_hot, num_hot + scan_count, dtype=np.int32)
    sizes = np.full(num_requests, 4096, dtype=np.int64)
    return keys, sizes


def generate_drift_workload(
    phase_len: int = 25_000,
    num_objects: int = 1_500,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, list[Tuple[int, str]]]:
    """Generate a 3-phase workload shift: Zipf -> Loop+Scan -> Shifted Zipf."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, num_objects + 1, dtype=np.float64)

    # Phase 1: Zipf alpha=0.95
    w1 = np.power(ranks, -0.95)
    p1 = rng.choice(num_objects, size=phase_len, replace=True, p=w1 / w1.sum()).astype(np.int32)

    # Phase 2: Cyclic loop (L=210) with 10% one-hit scan noise
    p2 = np.empty(phase_len, dtype=np.int32)
    base2 = num_objects + 100
    lc = 0
    nc = 0
    for i in range(phase_len):
        if rng.random() < 0.10:
            p2[i] = base2 + 210 + nc
            nc += 1
        else:
            p2[i] = base2 + (lc % 210)
            lc += 1

    # Phase 3: Shifted Zipf alpha=1.05 on a brand-new permuted keyspace
    w3 = np.power(ranks, -1.05)
    raw3 = rng.choice(num_objects, size=phase_len, replace=True, p=w3 / w3.sum()).astype(np.int32)
    base3 = base2 + 210 + nc + 100
    perm = rng.permutation(num_objects).astype(np.int32) + base3
    p3 = perm[raw3]

    keys = np.concatenate([p1, p2, p3])
    sizes = np.full(len(keys), 4096, dtype=np.int64)
    boundaries = [
        (0, "Phase 1: Zipf (α=0.95)"),
        (phase_len, "Phase 2: Loop+Scan"),
        (2 * phase_len, "Phase 3: Shifted Zipf (α=1.05)"),
    ]
    return keys, sizes, boundaries


def load_trace(
    path: str | Path,
    fmt: str = "csv",
    max_requests: Optional[int] = None,
    block_size: int = 4096,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load a Wikimedia CDN, MSR Cambridge Block, or generic CSV trace."""
    p = Path(path)
    key_map: Dict[object, int] = {}
    keys = []
    sizes = []

    with p.open("r", encoding="utf-8", errors="ignore") as f:
        delim = "," if fmt != "wikimedia" else (" " if "," not in f.readline() else ",")
        f.seek(0)
        reader = csv.reader(f, delimiter=delim)
        for row in reader:
            if not row:
                continue
            if fmt == "msr" and len(row) >= 6:
                try:
                    disk, offset, length = int(row[2]), int(row[4]), max(block_size, int(row[5]))
                except ValueError:
                    continue
                start_blk = offset // block_size
                for b in range(max(1, min(64, (length + block_size - 1) // block_size))):
                    raw = (disk, start_blk + b)
                    kid = key_map.setdefault(raw, len(key_map))
                    keys.append(kid)
                    sizes.append(block_size)
                    if max_requests and len(keys) >= max_requests:
                        break
            elif len(row) >= 2:
                raw_k = row[1].strip()
                if raw_k.lower() in ("key", "url", "object", "object_id"):
                    continue
                sz = 4096
                if len(row) >= 3:
                    try:
                        sz = max(1, int(float(row[2].strip())))
                    except ValueError:
                        continue
                kid = key_map.setdefault(raw_k, len(key_map))
                keys.append(kid)
                sizes.append(sz)
            if max_requests and len(keys) >= max_requests:
                break

    return np.asarray(keys, dtype=np.int32), np.asarray(sizes, dtype=np.int64)


def run_belady_opt(
    keys: np.ndarray,
    sizes: np.ndarray,
    capacity: int,
    byte_mode: bool = False,
) -> Tuple[float, float]:
    """Run exact Belady's OPT via Max-Heap with lazy deletion.

    Returns (object_hit_ratio_pct, byte_hit_ratio_pct).
    """
    next_access = compute_next_access(keys)
    heap: list[Tuple[int, int, int]] = []
    versions: Dict[int, int] = {}
    in_cache: Dict[int, int] = {}
    used_bytes = 0

    hits = 0
    byte_hits = 0
    total_bytes = int(sizes.sum())
    kl = keys.tolist()
    sl = sizes.tolist()
    nl = next_access.tolist()

    for t in range(len(kl)):
        k, s, nxt = kl[t], sl[t], nl[t]
        if k in in_cache:
            hits += 1
            byte_hits += s
            ver = versions[k] + 1
            versions[k] = ver
            heapq.heappush(heap, (-nxt, ver, k))
            continue

        if byte_mode and s > capacity:
            continue

        if not byte_mode and len(in_cache) >= capacity:
            # Optimal bypass check
            while heap:
                neg_n, ver, cand = heap[0]
                if cand in in_cache and versions.get(cand) == ver:
                    if nxt >= -neg_n:
                        break
                    heapq.heappop(heap)
                    del in_cache[cand]
                    break
                heapq.heappop(heap)
            else:
                continue
            if len(in_cache) >= capacity:
                continue
        elif byte_mode:
            while used_bytes + s > capacity and in_cache:
                _, ver, victim = heapq.heappop(heap)
                if victim in in_cache and versions.get(victim) == ver:
                    used_bytes -= in_cache.pop(victim)

        ver = versions.get(k, 0) + 1
        versions[k] = ver
        in_cache[k] = s
        used_bytes += s
        heapq.heappush(heap, (-nxt, ver, k))

    n = max(1, len(kl))
    return 100.0 * hits / n, 100.0 * byte_hits / max(1, total_bytes)
