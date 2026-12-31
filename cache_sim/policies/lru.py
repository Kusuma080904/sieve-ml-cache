"""O(1) Least Recently Used (LRU) cache using Python's OrderedDict."""

from __future__ import annotations

from collections import OrderedDict
import time

from .base import CachePolicy


class LRUCache(CachePolicy):
    """Exact O(1) LRU policy backed by a hash-linked OrderedDict."""

    def __init__(self, capacity: int, capacity_mode: str = "count", name: str = "LRU") -> None:
        super().__init__(capacity=capacity, capacity_mode=capacity_mode, name=name)
        self._order: OrderedDict[int, None] = OrderedDict()

    def reset(self) -> None:
        super().reset()
        self._order.clear()

    def access(self, key: int, size: int, timestamp: int) -> bool:
        if key in self._order:
            self._order.move_to_end(key)
            if self.capacity_mode == "bytes" and size != self.sizes.get(key, size):
                self._update_size(key, size)
                if self.used_bytes > self.capacity:
                    t0 = time.perf_counter()
                    while self.used_bytes > self.capacity and len(self._order) > 1:
                        victim, _ = self._order.popitem(last=False)
                        self._record_remove(victim)
                        self.evictions += 1
                    self.eviction_time_sec += time.perf_counter() - t0
            return True

        if self._too_large(size):
            return False

        if not self._has_room(size):
            t0 = time.perf_counter()
            while not self._has_room(size) and self._order:
                victim, _ = self._order.popitem(last=False)
                self._record_remove(victim)
                self.evictions += 1
            self.eviction_time_sec += time.perf_counter() - t0

        self._order[key] = None
        self._record_insert(key, size)
        return False
