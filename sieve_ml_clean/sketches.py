"""2. ADSA Core: Aging Count-Min Sketch (uint16) + Rotating Bloom Filter.

Tracks approximate ghost frequencies and recent-seen status in fixed KB memory
(`O(1)` space independent of total unique objects seen in the stream).
"""

from __future__ import annotations

import numpy as np


class AgingCountMinSketch:
    """2D NumPy uint16 Count-Min Sketch with periodic bit-shift aging (`table >>= 1`)."""

    _SEEDS = (0x9E3779B9, 0xBF58476D, 0x94D049BB, 0xD6E8FEB8)

    def __init__(self, width: int = 2048, depth: int = 4, decay_interval: int = 8192) -> None:
        self.width = int(width)
        self.depth = int(depth)
        self.decay_interval = int(decay_interval)
        self.table = np.zeros((self.depth, self.width), dtype=np.uint16)
        self._ops = 0

    @property
    def memory_bytes(self) -> int:
        return int(self.table.nbytes)

    def _hash(self, key: int, row: int) -> int:
        x = (key * 2654435761 ^ self._SEEDS[row % len(self._SEEDS)]) & 0xFFFFFFFF
        x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
        return (x ^ (x >> 16)) % self.width

    def increment(self, key: int) -> int:
        self._ops += 1
        if self._ops >= self.decay_interval:
            self.table >>= 1
            self._ops = 0

        min_est = 65535
        table = self.table
        for r in range(self.depth):
            c = self._hash(key, r)
            v = int(table[r, c]) + 1
            if v > 65535:
                v = 65535
            table[r, c] = v
            if v < min_est:
                min_est = v
        return min_est

    def estimate(self, key: int) -> int:
        min_est = 65535
        table = self.table
        for r in range(self.depth):
            v = int(table[r, self._hash(key, r)])
            if v < min_est:
                min_est = v
        return min_est


class AgingBloomFilter:
    """Compact rotating two-generation Bloom Filter (fixed bytes, O(1) ops).

    Tracks whether a key appeared recently (within the last `epoch_len` to
    `2 * epoch_len` requests) without storing any object keys.
    """

    def __init__(self, num_bits: int = 8192, epoch_len: int = 4096) -> None:
        self.num_bits = int(num_bits)
        self.num_bytes = (self.num_bits + 7) // 8
        self.epoch_len = int(epoch_len)
        self._active = bytearray(self.num_bytes)
        self._prev = bytearray(self.num_bytes)
        self._ops = 0

    @property
    def memory_bytes(self) -> int:
        return 2 * self.num_bytes

    def _indices(self, key: int) -> tuple[int, int]:
        h1 = ((key * 2654435761) & 0xFFFFFFFF) % self.num_bits
        h2 = (((key ^ 0x5BD1E995) * 1597334677) & 0xFFFFFFFF) % self.num_bits
        return h1, h2

    def seen_recently(self, key: int) -> bool:
        i1, i2 = self._indices(key)
        a_hit = (self._active[i1 >> 3] & (1 << (i1 & 7))) and (self._active[i2 >> 3] & (1 << (i2 & 7)))
        if a_hit:
            return True
        return bool((self._prev[i1 >> 3] & (1 << (i1 & 7))) and (self._prev[i2 >> 3] & (1 << (i2 & 7))))

    def add(self, key: int) -> None:
        i1, i2 = self._indices(key)
        self._active[i1 >> 3] |= 1 << (i1 & 7)
        self._active[i2 >> 3] |= 1 << (i2 & 7)
        self._ops += 1
        if self._ops >= self.epoch_len:
            self._prev = self._active
            self._active = bytearray(self.num_bytes)
            self._ops = 0
