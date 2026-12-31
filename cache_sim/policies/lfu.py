"""O(1) Least Frequently Used (LFU) cache with LRU tie-breaking."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
import time
from typing import Dict

from .base import CachePolicy


class LFUCache(CachePolicy):
    """Exact O(1) LFU cache using frequency buckets of OrderedDicts.

    Ties among equal-frequency keys are broken in LRU order.
    """

    def __init__(self, capacity: int, capacity_mode: str = "count", name: str = "LFU") -> None:
        super().__init__(capacity=capacity, capacity_mode=capacity_mode, name=name)
        self._freq: Dict[int, int] = {}
        self._buckets: Dict[int, OrderedDict[int, None]] = defaultdict(OrderedDict)
        self._min_freq: int = 0

    def reset(self) -> None:
        super().reset()
        self._freq.clear()
        self._buckets.clear()
        self._min_freq = 0

    def _evict_one(self) -> None:
        if not self._buckets:
            return
        bucket = self._buckets.get(self._min_freq)
        if not bucket:
            # Occurs only after multi-object eviction in byte-capacity mode empties a bucket
            self._buckets.pop(self._min_freq, None)
            if not self._buckets:
                return
            self._min_freq = min(self._buckets.keys())
            bucket = self._buckets[self._min_freq]
        victim, _ = bucket.popitem(last=False)
        if not bucket:
            del self._buckets[self._min_freq]
        del self._freq[victim]
        self._record_remove(victim)
        self.evictions += 1

    def access(self, key: int, size: int, timestamp: int) -> bool:
        f = self._freq.get(key)
        if f is not None:
            bucket = self._buckets[f]
            del bucket[key]
            if not bucket:
                del self._buckets[f]
                if self._min_freq == f:
                    self._min_freq = f + 1
            nf = f + 1
            self._freq[key] = nf
            self._buckets[nf][key] = None
            if self.capacity_mode == "bytes" and size != self.sizes.get(key, size):
                self._update_size(key, size)
                if self.used_bytes > self.capacity:
                    t0 = time.perf_counter()
                    while self.used_bytes > self.capacity and self._freq:
                        self._evict_one()
                    self.eviction_time_sec += time.perf_counter() - t0
            return True

        if self._too_large(size):
            return False

        if not self._has_room(size):
            t0 = time.perf_counter()
            while not self._has_room(size) and self._freq:
                self._evict_one()
            self.eviction_time_sec += time.perf_counter() - t0

        self._freq[key] = 1
        self._buckets[1][key] = None
        self._min_freq = 1
        self._record_insert(key, size)
        return False
