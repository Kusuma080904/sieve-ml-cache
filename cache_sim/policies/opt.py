"""Belady's OPT (MIN) offline optimal cache policy using a Max-Heap.

Uses precomputed exact next-access timestamps (`next_use[t]`). Always evicts the
cached item whose next request occurs farthest in the future (or never).
Lazy deletion with per-key version tags keeps each eviction O(log N) amortized.

Note: Strictly optimal for uniform-size (object-count) caching. For variable-size
byte caching, farthest-next-access serves as the standard strong offline reference
ceiling (exact optimal variable-size offline caching is NP-hard).
"""

from __future__ import annotations

import heapq
import time
from typing import Dict, List, Tuple
import numpy as np

from .base import CachePolicy


class BeladyOPTCache(CachePolicy):
    """Exact Belady's OPT policy driven by a precomputed `next_use` array."""

    def __init__(
        self,
        capacity: int,
        next_use: np.ndarray,
        capacity_mode: str = "count",
        name: str = "Belady OPT",
    ) -> None:
        super().__init__(capacity=capacity, capacity_mode=capacity_mode, name=name)
        self._next_use: List[int] = next_use.tolist()
        self._heap: List[Tuple[int, int, int]] = []  # (-next_use, version, key)
        self._versions: Dict[int, int] = {}
        self._in_cache: set[int] = set()

    def reset(self) -> None:
        super().reset()
        self._heap.clear()
        self._versions.clear()
        self._in_cache.clear()

    def _evict_one(self) -> None:
        while self._heap:
            _, ver, victim = heapq.heappop(self._heap)
            if victim in self._in_cache and self._versions.get(victim) == ver:
                self._in_cache.remove(victim)
                self._record_remove(victim)
                self.evictions += 1
                return

    def _push_key(self, key: int, next_idx: int) -> None:
        ver = self._versions.get(key, 0) + 1
        self._versions[key] = ver
        heapq.heappush(self._heap, (-next_idx, ver, key))

    def access(self, key: int, size: int, timestamp: int) -> bool:
        nxt = self._next_use[timestamp]

        if key in self._in_cache:
            self._push_key(key, nxt)
            if self.capacity_mode == "bytes" and size != self.sizes.get(key, size):
                self._update_size(key, size)
                if self.used_bytes > self.capacity:
                    t0 = time.perf_counter()
                    while self.used_bytes > self.capacity and self._in_cache:
                        self._evict_one()
                    self.eviction_time_sec += time.perf_counter() - t0
            return True

        if self._too_large(size):
            return False

        # Belady's smart admission check for object-count mode:
        # If the incoming item is requested farther in the future than EVERY item
        # currently in the cache, do not evict a better item just to insert it.
        if not self._has_room(size):
            t0 = time.perf_counter()
            if self.capacity_mode == "count":
                # Peek valid max-heap top
                while self._heap:
                    neg_n, ver, cand = self._heap[0]
                    if cand in self._in_cache and self._versions.get(cand) == ver:
                        if nxt >= -neg_n:
                            # Incoming item is worse than every cached item; bypass
                            self.eviction_time_sec += time.perf_counter() - t0
                            return False
                        break
                    heapq.heappop(self._heap)
            while not self._has_room(size) and self._in_cache:
                self._evict_one()
            self.eviction_time_sec += time.perf_counter() - t0

        self._in_cache.add(key)
        self._push_key(key, nxt)
        self._record_insert(key, size)
        return False
