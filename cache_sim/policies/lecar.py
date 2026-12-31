"""LeCaR: Learning Cache Replacement (Vietri et al., USENIX HotStorage 2018).

Uses online regret minimization (multiplicative weights update) to dynamically
blend LRU and LFU eviction decisions in real time without offline trace training.

Algorithm:
    - Maintains a shared resident cache indexed by both LRU recency order and LFU
      frequency order.
    - Tracks recently evicted items in two ghost histories: `H_LRU` and `H_LFU`
      (capped at `capacity` entries each), storing the eviction timestamp.
    - On a miss in a ghost history, applies discounted multiplicative penalty:
          r = d^(t - t_evict),   W_policy *= exp(-learning_rate * r)
      where d = 0.005^(1 / capacity).
    - On eviction, samples LRU vs. LFU victim with probabilities (W_LRU, W_LFU).
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
import math
import random
import time
from typing import Dict

from .base import CachePolicy


class LeCaRCache(CachePolicy):
    """Exact online LeCaR cache supporting object-count and byte-capacity modes."""

    def __init__(
        self,
        capacity: int,
        capacity_mode: str = "count",
        learning_rate: float = 0.45,
        seed: int = 42,
        name: str = "LeCaR",
    ) -> None:
        super().__init__(capacity=capacity, capacity_mode=capacity_mode, name=name)
        self.learning_rate = float(learning_rate)
        self._seed = seed
        self._rng = random.Random(seed)
        # Discount factor per Vietri et al. (ATC 2018): 0.005^(1 / effective_capacity)
        eff_cap = max(1, capacity if capacity_mode == "count" else capacity // 8192)
        self._discount = 0.005 ** (1.0 / eff_cap)
        self._ghost_cap = max(16, eff_cap)

        # Shared resident tracking (both LRU order and LFU buckets)
        self._lru: OrderedDict[int, None] = OrderedDict()
        self._freq: Dict[int, int] = {}
        self._buckets: Dict[int, OrderedDict[int, None]] = defaultdict(OrderedDict)
        self._min_freq: int = 0

        # Ghost histories: key -> eviction_timestamp
        self._h_lru: OrderedDict[int, int] = OrderedDict()
        self._h_lfu: OrderedDict[int, int] = OrderedDict()

        # Expert weights (sum to 1.0)
        self._w_lru: float = 0.5
        self._w_lfu: float = 0.5

    def reset(self) -> None:
        super().reset()
        self._rng = random.Random(self._seed)
        self._lru.clear()
        self._freq.clear()
        self._buckets.clear()
        self._min_freq = 0
        self._h_lru.clear()
        self._h_lfu.clear()
        self._w_lru = 0.5
        self._w_lfu = 0.5

    def _increment_freq(self, key: int) -> None:
        f = self._freq.get(key)
        if f is None:
            self._freq[key] = 1
            self._buckets[1][key] = None
            self._min_freq = 1
            return
        b = self._buckets[f]
        del b[key]
        if not b:
            del self._buckets[f]
            if self._min_freq == f:
                self._min_freq = f + 1
        nf = f + 1
        self._freq[key] = nf
        self._buckets[nf][key] = None

    def _remove_from_freq(self, key: int) -> None:
        f = self._freq.pop(key, None)
        if f is None:
            return
        b = self._buckets.get(f)
        if b is not None:
            b.pop(key, None)
            if not b:
                del self._buckets[f]
                if self._min_freq == f and self._buckets:
                    self._min_freq = min(self._buckets.keys())

    def _evict_from_lru(self, timestamp: int) -> None:
        victim, _ = self._lru.popitem(last=False)
        self._remove_from_freq(victim)
        self._record_remove(victim)
        self._add_ghost(self._h_lru, victim, timestamp)
        self.evictions += 1

    def _evict_from_lfu(self, timestamp: int) -> None:
        if not self._buckets:
            return
        b = self._buckets.get(self._min_freq)
        if not b:
            self._buckets.pop(self._min_freq, None)
            if not self._buckets:
                return
            self._min_freq = min(self._buckets.keys())
            b = self._buckets[self._min_freq]
        victim, _ = b.popitem(last=False)
        if not b:
            del self._buckets[self._min_freq]
        del self._freq[victim]
        self._lru.pop(victim, None)
        self._record_remove(victim)
        self._add_ghost(self._h_lfu, victim, timestamp)
        self.evictions += 1

    def _add_ghost(self, ghost: OrderedDict[int, int], key: int, timestamp: int) -> None:
        if key in ghost:
            ghost.move_to_end(key)
        ghost[key] = timestamp
        while len(ghost) > self._ghost_cap:
            ghost.popitem(last=False)

    def _update_weights(self, key: int, timestamp: int) -> None:
        if key in self._h_lru:
            t_ev = self._h_lru.pop(key)
            age = max(0, timestamp - t_ev)
            reward = math.pow(self._discount, min(age, 50_000))
            self._w_lru *= math.exp(-self.learning_rate * reward)
        elif key in self._h_lfu:
            t_ev = self._h_lfu.pop(key)
            age = max(0, timestamp - t_ev)
            reward = math.pow(self._discount, min(age, 50_000))
            self._w_lfu *= math.exp(-self.learning_rate * reward)
        else:
            return

        total = self._w_lru + self._w_lfu
        if total <= 1e-12:
            self._w_lru = 0.5
            self._w_lfu = 0.5
        else:
            self._w_lru /= total
            self._w_lfu /= total

    def access(self, key: int, size: int, timestamp: int) -> bool:
        if key in self._lru:
            self._lru.move_to_end(key)
            self._increment_freq(key)
            if self.capacity_mode == "bytes" and size != self.sizes.get(key, size):
                self._update_size(key, size)
                if self.used_bytes > self.capacity:
                    t0 = time.perf_counter()
                    while self.used_bytes > self.capacity and self._lru:
                        if self._rng.random() < self._w_lru:
                            self._evict_from_lru(timestamp)
                        else:
                            self._evict_from_lfu(timestamp)
                    self.eviction_time_sec += time.perf_counter() - t0
            return True

        if self._too_large(size):
            return False

        self._update_weights(key, timestamp)

        if not self._has_room(size):
            t0 = time.perf_counter()
            while not self._has_room(size) and self._lru:
                if self._rng.random() < self._w_lru:
                    self._evict_from_lru(timestamp)
                else:
                    self._evict_from_lfu(timestamp)
            self.eviction_time_sec += time.perf_counter() - t0

        self._lru[key] = None
        self._increment_freq(key)
        self._record_insert(key, size)
        return False
