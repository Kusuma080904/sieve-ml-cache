"""W-TinyLFU cache policy (Einziger et al., ACM TOS 2017 / Caffeine architecture).

Combines:
1. Small Window LRU (`W`, ~1% of cache) to absorb recency bursts.
2. Main Segmented LRU (SLRU): Probation (`B`, ~20%) + Protected (`P`, ~80%).
3. TinyLFU Admission Filter backed by a fixed-memory aging `CountMinSketch`
   (`table >>= 1` every `reset_interval` accesses) comparing candidate vs. victim.
"""

from __future__ import annotations

from collections import OrderedDict
import time

from ..sketches import CountMinSketch
from .base import CachePolicy


class WTinyLFUCache(CachePolicy):
    """W-TinyLFU policy supporting object-count and byte-capacity modes."""

    def __init__(
        self,
        capacity: int,
        capacity_mode: str = "count",
        window_ratio: float = 0.01,
        protected_ratio: float = 0.80,
        cms_width: int = 0,
        cms_depth: int = 4,
        name: str = "W-TinyLFU",
    ) -> None:
        super().__init__(capacity=capacity, capacity_mode=capacity_mode, name=name)
        self.window_ratio = window_ratio
        self.protected_ratio = protected_ratio
        self._window_cap = max(1, int(round(capacity * window_ratio)))
        main_cap = max(1, capacity - self._window_cap)
        self._protected_cap = max(1, int(round(main_cap * protected_ratio)))
        self._probation_cap = max(1, main_cap - self._protected_cap)

        # Size CMS proportional to capacity in count mode, or fixed 2048 in bytes mode
        if cms_width <= 0:
            est_objs = capacity if capacity_mode == "count" else max(256, capacity // 8192)
            cms_width = max(256, min(8192, int(est_objs * 4)))
        reset_interval = max(1024, (capacity if capacity_mode == "count" else 1024) * 10)
        self._sketch = CountMinSketch(width=cms_width, depth=cms_depth, decay_interval=reset_interval)

        self._window: OrderedDict[int, int] = OrderedDict()
        self._probation: OrderedDict[int, int] = OrderedDict()
        self._protected: OrderedDict[int, int] = OrderedDict()
        self._w_bytes = 0
        self._prob_bytes = 0
        self._prot_bytes = 0

    def reset(self) -> None:
        super().reset()
        self._sketch.reset()
        self._window.clear()
        self._probation.clear()
        self._protected.clear()
        self._w_bytes = 0
        self._prob_bytes = 0
        self._prot_bytes = 0

    def _w_usage(self) -> int:
        return len(self._window) if self.capacity_mode == "count" else self._w_bytes

    def _prot_usage(self) -> int:
        return len(self._protected) if self.capacity_mode == "count" else self._prot_bytes

    def _demote_protected_if_needed(self) -> None:
        while self._protected and self._prot_usage() > self._protected_cap:
            dk, ds = self._protected.popitem(last=False)
            self._prot_bytes -= ds
            self._probation[dk] = ds
            self._prob_bytes += ds

    def _admit_from_window(self, cand_key: int, cand_size: int) -> None:
        # If there is still room overall, insert directly into probation
        if self._has_room(cand_size):
            self._probation[cand_key] = cand_size
            self._prob_bytes += cand_size
            self._record_insert(cand_key, cand_size)
            return

        # Otherwise compare TinyLFU sketch estimates of candidate vs. probation victim
        if self._probation:
            victim_key, victim_size = next(iter(self._probation.items()))
            if self._sketch.estimate(cand_key) >= self._sketch.estimate(victim_key):
                self._probation.pop(victim_key)
                self._prob_bytes -= victim_size
                self._record_remove(victim_key)
                self.evictions += 1

                # Ensure enough room for variable-sized objects
                while not self._has_room(cand_size) and self._probation:
                    vk, vs = self._probation.popitem(last=False)
                    self._prob_bytes -= vs
                    self._record_remove(vk)
                    self.evictions += 1
                while not self._has_room(cand_size) and self._protected:
                    vk, vs = self._protected.popitem(last=False)
                    self._prot_bytes -= vs
                    self._record_remove(vk)
                    self.evictions += 1

                if self._has_room(cand_size):
                    self._probation[cand_key] = cand_size
                    self._prob_bytes += cand_size
                    self._record_insert(cand_key, cand_size)
            else:
                # Candidate rejected by TinyLFU filter
                self.evictions += 1
        elif self._protected:
            while not self._has_room(cand_size) and self._protected:
                vk, vs = self._protected.popitem(last=False)
                self._prot_bytes -= vs
                self._record_remove(vk)
                self.evictions += 1
            if self._has_room(cand_size):
                self._probation[cand_key] = cand_size
                self._prob_bytes += cand_size
                self._record_insert(cand_key, cand_size)

    def access(self, key: int, size: int, timestamp: int) -> bool:
        self._sketch.increment(key, 1)

        # Hit in Window
        if key in self._window:
            self._window.move_to_end(key)
            if size != self._window[key]:
                self._w_bytes += size - self._window[key]
                self._window[key] = size
                self._update_size(key, size)
            return True

        # Hit in Protected
        if key in self._protected:
            self._protected.move_to_end(key)
            if size != self._protected[key]:
                self._prot_bytes += size - self._protected[key]
                self._protected[key] = size
                self._update_size(key, size)
            return True

        # Hit in Probation -> promote to Protected MRU
        if key in self._probation:
            old_s = self._probation.pop(key)
            self._prob_bytes -= old_s
            self._protected[key] = size
            self._prot_bytes += size
            self._update_size(key, size)
            self._demote_protected_if_needed()
            return True

        if self._too_large(size):
            return False

        # Miss: insert into Window LRU; if full, spill oldest to TinyLFU admission filter
        t0 = time.perf_counter()
        self._window[key] = size
        self._w_bytes += size
        self._record_insert(key, size)

        spilled = False
        while self._window:
            over_cap = (
                len(self.sizes) > self.capacity
                if self.capacity_mode == "count"
                else self.used_bytes > self.capacity
            )
            if not over_cap and self._w_usage() <= self._window_cap:
                break
            spilled = True
            wk, ws = self._window.popitem(last=False)
            self._w_bytes -= ws
            self._record_remove(wk)
            self._admit_from_window(wk, ws)

        if spilled:
            self.eviction_time_sec += time.perf_counter() - t0
        return False
