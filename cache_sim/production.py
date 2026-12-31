"""Production-ready, thread-safe drop-in SIEVE-ML cache library.

Provides:
- `ProductionCache`: Thread-safe `get` / `put` / `delete` / `clear` with TTL expiry,
  object-count or byte-capacity budgets, live p50/p95/p99 latency telemetry, and
  optional `SIEVEMLv2Cache` (default), `W-TinyLFU`, `SIEVE`, or `LRU` backends.
- `@cache.cached(ttl=...)`: Drop-in Python function memoization decorator.

Example:
    from cache_sim.production import ProductionCache

    cache = ProductionCache(capacity=1000, policy="sieve_ml_v2")
    cache.put("user:42", {"name": "Inchara"}, ttl=60.0)
    data = cache.get("user:42")

    @cache.cached(ttl=30.0)
    def expensive_query(user_id: int) -> dict:
        return {"id": user_id}
"""

from __future__ import annotations

from collections import deque
import functools
import hashlib
import sys
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from .policies import (
    LRUCache,
    SIEVECache,
    SIEVEMLv2Cache,
    WTinyLFUCache,
)


def _key_to_int(key: Any) -> int:
    """Deterministically map any hashable key to a positive 31-bit integer (int32-safe)."""
    if isinstance(key, int) and not isinstance(key, bool):
        return key & 0x7FFFFFFF
    digest = hashlib.blake2b(repr(key).encode("utf-8", errors="replace"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def _estimate_size_bytes(value: Any) -> int:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return max(1, len(value))
    if isinstance(value, str):
        return max(1, len(value.encode("utf-8", errors="ignore")))
    return max(64, sys.getsizeof(value))


class ProductionCache:
    """Thread-safe drop-in cache backed by SIEVE-ML v2 (or comparison baselines)."""

    def __init__(
        self,
        capacity: int = 200,
        capacity_mode: str = "count",
        policy: str = "sieve_ml_v2",
        default_ttl: Optional[float] = None,
        window_size: int = 200,
        max_windows: int = 60,
        seed: int = 42,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive.")
        if capacity_mode not in ("count", "bytes"):
            raise ValueError("capacity_mode must be 'count' or 'bytes'.")
        self.capacity = int(capacity)
        self.capacity_mode = capacity_mode
        self.policy_kind = policy.lower()
        self.default_ttl = default_ttl
        self.window_size = int(window_size)
        self._seed = seed
        self._lock = threading.RLock()

        self._store: Dict[int, Tuple[Any, int, Optional[float]]] = {}  # kid -> (value, size, expire_at)
        self._policy = self._make_policy(self.policy_kind)
        self._t = 0
        self.hits = 0
        self.misses = 0
        self.byte_hits = 0
        self.total_bytes_req = 0
        self.expired_count = 0

        self._latencies: Deque[float] = deque(maxlen=2_000)
        self._win_hits = 0
        self._win_count = 0
        self._win_history: Deque[float] = deque(maxlen=max_windows)
        self._win_x: Deque[int] = deque(maxlen=max_windows)

    def _make_policy(self, kind: str):
        if kind == "sieve_ml_v2":
            return SIEVEMLv2Cache(
                capacity=self.capacity,
                capacity_mode=self.capacity_mode,
                init_filter_ratio=0.08,
                pool_size_k=16,
                min_sample_m=8,
                warmup_samples=1_200,
                reservoir_size=2_500,
                shadow_window=400,
                drift_cooldown=1_500,
                background_retrain=False,
                seed=self._seed,
            )
        if kind == "sieve":
            return SIEVECache(capacity=self.capacity, capacity_mode=self.capacity_mode)
        if kind == "lru":
            return LRUCache(capacity=self.capacity, capacity_mode=self.capacity_mode)
        if kind == "wtinylfu":
            return WTinyLFUCache(capacity=self.capacity, capacity_mode=self.capacity_mode)
        raise ValueError(f"Unsupported policy: {kind}")

    def _record_window(self, hit: bool, lat_us: float) -> None:
        self._latencies.append(lat_us)
        self._win_count += 1
        if hit:
            self._win_hits += 1
        if self._win_count >= self.window_size:
            self._win_history.append(round(100.0 * self._win_hits / self._win_count, 2))
            self._win_x.append(self._t)
            self._win_hits = 0
            self._win_count = 0

    def _purge_expired_locked(self, kid: int, now: float) -> bool:
        rec = self._store.get(kid)
        if rec is None:
            return False
        _, _, exp = rec
        if exp is not None and now >= exp:
            del self._store[kid]
            self.expired_count += 1
            return True
        return False

    def _sync_store_locked(self) -> None:
        """Keep payload dict aligned with keys retained by the eviction policy."""
        live = self._policy.sizes
        if len(self._store) > len(live):
            stale = [k for k in self._store if k not in live]
            for sk in stale:
                del self._store[sk]

    def get(self, key: Any, default: Any = None, size_bytes: Optional[int] = None) -> Any:
        """Fetch key from cache without inserting on miss (updates policy only on hit)."""
        kid = _key_to_int(key)
        now = time.monotonic()
        with self._lock:
            t0 = time.perf_counter_ns()
            self._purge_expired_locked(kid, now)
            rec = self._store.get(kid)
            sz = size_bytes if size_bytes is not None else (rec[1] if rec is not None else 4096)

            if rec is not None and kid in self._policy.sizes:
                self._policy.access(kid, sz, self._t)
                self._t += 1
                self.hits += 1
                self.byte_hits += sz
                self.total_bytes_req += sz
                lat_us = (time.perf_counter_ns() - t0) * 1e-3
                self._record_window(True, lat_us)
                return rec[0]

            self._store.pop(kid, None)
            self._t += 1
            self.misses += 1
            self.total_bytes_req += sz
            lat_us = (time.perf_counter_ns() - t0) * 1e-3
            self._record_window(False, lat_us)
            return default

    def get_or_set(
        self,
        key: Any,
        factory: Callable[[], Any],
        ttl: Optional[float] = None,
        size_bytes: Optional[int] = None,
    ) -> Tuple[Any, bool]:
        """Single atomic cache access: calls underlying policy EXACTLY ONCE per request.

        Returns `(value, is_hit)`. Use this on read-through workloads (like CDNs,
        databases, and the live benchmark server) for exact hit-ratio accounting.
        """
        kid = _key_to_int(key)
        now = time.monotonic()
        with self._lock:
            t0 = time.perf_counter_ns()
            self._purge_expired_locked(kid, now)
            rec = self._store.get(kid)
            sz = size_bytes if size_bytes is not None else (rec[1] if rec is not None else 4096)

            was_hit = self._policy.access(kid, sz, self._t)
            self._t += 1
            self.total_bytes_req += sz

            if was_hit and rec is not None:
                self.hits += 1
                self.byte_hits += sz
                val = rec[0]
                is_hit = True
            else:
                val = factory()
                eff_sz = int(size_bytes) if size_bytes is not None else _estimate_size_bytes(val)
                eff_ttl = self.default_ttl if ttl is None else ttl
                exp = (now + eff_ttl) if (eff_ttl is not None and eff_ttl > 0) else None
                if kid in self._policy.sizes:
                    self._store[kid] = (val, eff_sz, exp)
                else:
                    self._store.pop(kid, None)
                self._sync_store_locked()
                self.misses += 1
                is_hit = False

            lat_us = (time.perf_counter_ns() - t0) * 1e-3
            self._record_window(is_hit, lat_us)
            return val, is_hit

    def put(
        self,
        key: Any,
        value: Any,
        ttl: Optional[float] = None,
        size_bytes: Optional[int] = None,
    ) -> bool:
        """Insert or update key/value in cache. Returns True if previously cached (hit)."""
        kid = _key_to_int(key)
        sz = int(size_bytes) if size_bytes is not None else _estimate_size_bytes(value)
        eff_ttl = self.default_ttl if ttl is None else ttl
        exp = (time.monotonic() + eff_ttl) if (eff_ttl is not None and eff_ttl > 0) else None

        with self._lock:
            t0 = time.perf_counter_ns()
            was_hit = self._policy.access(kid, sz, self._t)
            self._t += 1
            self.total_bytes_req += sz
            if was_hit and kid in self._store:
                self.hits += 1
                self.byte_hits += sz
            else:
                self.misses += 1

            # Store value only if policy retained the key (respects oversized byte skips)
            if kid in self._policy.sizes:
                self._store[kid] = (value, sz, exp)
            else:
                self._store.pop(kid, None)
            self._sync_store_locked()

            lat_us = (time.perf_counter_ns() - t0) * 1e-3
            self._record_window(was_hit, lat_us)
            return was_hit

    def delete(self, key: Any) -> bool:
        """Remove a key's payload from the cache."""
        kid = _key_to_int(key)
        with self._lock:
            removed = self._store.pop(kid, None) is not None
            self._policy.sizes.pop(kid, None)
            return removed

    def clear(self) -> None:
        """Clear all entries, metrics, and policy state."""
        with self._lock:
            self._store.clear()
            self._policy.reset()
            self._t = 0
            self.hits = 0
            self.misses = 0
            self.byte_hits = 0
            self.total_bytes_req = 0
            self.expired_count = 0
            self._latencies.clear()
            self._win_hits = 0
            self._win_count = 0
            self._win_history.clear()
            self._win_x.clear()

    def cached(self, ttl: Optional[float] = None) -> Callable:
        """Drop-in decorator for caching function return values."""

        def decorator(fn: Callable) -> Callable:
            @functools.wraps(fn)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                ck = (fn.__qualname__, args, tuple(sorted(kwargs.items())))
                sentinel = object()
                val = self.get(ck, default=sentinel)
                if val is not sentinel:
                    return val
                res = fn(*args, **kwargs)
                self.put(ck, res, ttl=ttl)
                return res

            return wrapper

        return decorator

    def stats(self) -> Dict[str, Any]:
        """Return thread-safe snapshot of live cache metrics and latency percentiles."""
        with self._lock:
            total = self.hits + self.misses
            lats = np.asarray(self._latencies, dtype=np.float64) if self._latencies else np.zeros(1)
            p = self._policy
            is_v2 = isinstance(p, SIEVEMLv2Cache)
            return {
                "policy": self.policy_kind,
                "policy_name": p.name,
                "capacity": self.capacity,
                "capacity_mode": self.capacity_mode,
                "requests": total,
                "hits": self.hits,
                "misses": self.misses,
                "hit_ratio_pct": round(100.0 * self.hits / total, 2) if total else 0.0,
                "byte_hit_ratio_pct": round(100.0 * self.byte_hits / self.total_bytes_req, 2) if self.total_bytes_req else 0.0,
                "evictions": p.evictions,
                "expired": self.expired_count,
                "cached_objects": len(self._store),
                "cached_bytes": p.current_bytes(),
                "p50_us": round(float(np.percentile(lats, 50)), 2),
                "p95_us": round(float(np.percentile(lats, 95)), 2),
                "p99_us": round(float(np.percentile(lats, 99)), 2),
                "ml_inference_calls": p.ml_inference_calls if is_v2 else 0,
                "fast_path_hits": p.fast_path_hits if is_v2 else 0,
                "fast_path_rejects": p.fast_path_rejects if is_v2 else 0,
                "slow_path_promotions": p.slow_path_promotions if is_v2 else 0,
                "fallback_evictions": p.fallback_evictions if is_v2 else 0,
                "filter_ratio_pct": round(100.0 * p.filter_ratio, 1) if is_v2 else 0.0,
                "ghost_ram_kb": round(p.extractor.ghost_memory_bytes / 1024.0, 1) if is_v2 else 0.0,
                "retrains": len(p.retrain_events) if is_v2 else 0,
                "retrain_events": list(p.retrain_events) if is_v2 else [],
                "window_x": list(self._win_x),
                "window_hrs": list(self._win_history),
            }
