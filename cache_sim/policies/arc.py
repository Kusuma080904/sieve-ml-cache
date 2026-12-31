"""Adaptive Replacement Cache (ARC) - Megiddo & Modha (FAST 2003).

Balances recency (T1) and frequency (T2) dynamically via ghost lists (B1, B2)
and an adaptive target parameter `p`.
"""

from __future__ import annotations

from collections import OrderedDict
import time

from .base import CachePolicy


class ARCCache(CachePolicy):
    """ARC policy supporting object-count mode and adapted byte-capacity mode.

    In byte-capacity mode, `p` tracks the target byte budget for T1 (using the
    classic ARC adaptation rule scaled by average object size ratios).
    """

    def __init__(self, capacity: int, capacity_mode: str = "count", name: str = "ARC") -> None:
        super().__init__(capacity=capacity, capacity_mode=capacity_mode, name=name)
        self._t1: OrderedDict[int, int] = OrderedDict()  # key -> size
        self._t2: OrderedDict[int, int] = OrderedDict()
        self._b1: OrderedDict[int, int] = OrderedDict()
        self._b2: OrderedDict[int, int] = OrderedDict()
        self._t1_bytes: int = 0
        self._t2_bytes: int = 0
        self._b1_bytes: int = 0
        self._b2_bytes: int = 0
        self._p: float = 0.0

    def reset(self) -> None:
        super().reset()
        self._t1.clear()
        self._t2.clear()
        self._b1.clear()
        self._b2.clear()
        self._t1_bytes = 0
        self._t2_bytes = 0
        self._b1_bytes = 0
        self._b2_bytes = 0
        self._p = 0.0

    def _t1_metric(self) -> int:
        return len(self._t1) if self.capacity_mode == "count" else self._t1_bytes

    def _t2_metric(self) -> int:
        return len(self._t2) if self.capacity_mode == "count" else self._t2_bytes

    def _b1_metric(self) -> int:
        return len(self._b1) if self.capacity_mode == "count" else self._b1_bytes

    def _b2_metric(self) -> int:
        return len(self._b2) if self.capacity_mode == "count" else self._b2_bytes

    def _replace(self, in_b2: bool) -> None:
        t1_m = self._t1_metric()
        if t1_m > 0 and (t1_m > self._p or (in_b2 and t1_m == self._p)):
            victim, vsize = self._t1.popitem(last=False)
            self._t1_bytes -= vsize
            self._record_remove(victim)
            self._b1[victim] = vsize
            self._b1_bytes += vsize
            self.evictions += 1
        elif self._t2:
            victim, vsize = self._t2.popitem(last=False)
            self._t2_bytes -= vsize
            self._record_remove(victim)
            self._b2[victim] = vsize
            self._b2_bytes += vsize
            self.evictions += 1
        elif self._t1:
            victim, vsize = self._t1.popitem(last=False)
            self._t1_bytes -= vsize
            self._record_remove(victim)
            self._b1[victim] = vsize
            self._b1_bytes += vsize
            self.evictions += 1

    def _trim_ghosts(self) -> None:
        while self._b1 and (self._t1_metric() + self._b1_metric() > self.capacity):
            _, gsize = self._b1.popitem(last=False)
            self._b1_bytes -= gsize
        while self._b2 and (
            self._t1_metric() + self._t2_metric() + self._b1_metric() + self._b2_metric()
            > 2 * self.capacity
        ):
            _, gsize = self._b2.popitem(last=False)
            self._b2_bytes -= gsize

    def access(self, key: int, size: int, timestamp: int) -> bool:
        # Case 1: Cache hit in T1 -> promote to MRU of T2
        if key in self._t1:
            old_size = self._t1.pop(key)
            self._t1_bytes -= old_size
            self._t2[key] = size
            self._t2_bytes += size
            self._update_size(key, size)
            return True

        # Case 2: Cache hit in T2 -> move to MRU of T2
        if key in self._t2:
            self._t2.move_to_end(key)
            if size != self._t2[key]:
                self._t2_bytes += size - self._t2[key]
                self._t2[key] = size
                self._update_size(key, size)
            return True

        if self._too_large(size):
            return False

        t0 = time.perf_counter()

        # Case 3: Ghost hit in B1 -> increase target p (favor recency)
        if key in self._b1:
            gsize = self._b1.pop(key)
            self._b1_bytes -= gsize
            b1_m = max(1, self._b1_metric() + (1 if self.capacity_mode == "count" else gsize))
            b2_m = self._b2_metric()
            delta = 1.0 if b1_m >= b2_m else (b2_m / b1_m)
            step = delta if self.capacity_mode == "count" else delta * size
            self._p = min(float(self.capacity), self._p + step)

            while not self._has_room(size) and (self._t1 or self._t2):
                self._replace(in_b2=False)
            self._t2[key] = size
            self._t2_bytes += size
            self._record_insert(key, size)
            self._trim_ghosts()
            self.eviction_time_sec += time.perf_counter() - t0
            return False

        # Case 4: Ghost hit in B2 -> decrease target p (favor frequency)
        if key in self._b2:
            gsize = self._b2.pop(key)
            self._b2_bytes -= gsize
            b2_m = max(1, self._b2_metric() + (1 if self.capacity_mode == "count" else gsize))
            b1_m = self._b1_metric()
            delta = 1.0 if b2_m >= b1_m else (b1_m / b2_m)
            step = delta if self.capacity_mode == "count" else delta * size
            self._p = max(0.0, self._p - step)

            while not self._has_room(size) and (self._t1 or self._t2):
                self._replace(in_b2=True)
            self._t2[key] = size
            self._t2_bytes += size
            self._record_insert(key, size)
            self._trim_ghosts()
            self.eviction_time_sec += time.perf_counter() - t0
            return False

        # Case 5: Complete miss (not in T1, T2, B1, B2)
        evicted_any = False
        if not self._has_room(size):
            evicted_any = True
            while not self._has_room(size) and (self._t1 or self._t2):
                self._replace(in_b2=False)
        self._trim_ghosts()

        self._t1[key] = size
        self._t1_bytes += size
        self._record_insert(key, size)
        if evicted_any:
            self.eviction_time_sec += time.perf_counter() - t0
        return False
