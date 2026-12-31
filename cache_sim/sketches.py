"""Sub-linear probabilistic data structures for Ghost History Tracking (Contribution 1).

Optimized hot-path implementation:
- Zero NumPy scalar boxing: `CountMinSketch` stores rows in compact C-backed
  `array('H')` / `array('I')` buffers (strictly `depth * width * itemsize` bytes).
- Kirsch-Mitzenmacher double hashing: computes byte indices & bitmasks ONCE per
  key across all `BloomFilterCascade` slices (8x fewer hash calls!).
- Inlined fast-path integer mixing + unrolled 4-row CMS fast path.
"""

from __future__ import annotations

from array import array
import math
from typing import List, Optional, Tuple
import numpy as np

from .features import NUM_FEATURES


_HASH_SEEDS = (
    0x9E3779B97F4A7C15,
    0xBF58476D1CE4E5B9,
    0x94D049BB133111EB,
    0xD6E8FEB86659FD93,
    0xA5A35625AA2B2B3D,
    0x517CC1B727220A95,
)
_MASK64 = 0xFFFFFFFFFFFFFFFF
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB


def _mix_hash(key: int, seed_idx: int) -> int:
    """Fast deterministic 64-bit integer hash (SplitMix64 finalizer)."""
    x = (key + _HASH_SEEDS[seed_idx % 6]) & _MASK64
    x = ((x ^ (x >> 30)) * _M1) & _MASK64
    x = ((x ^ (x >> 27)) * _M2) & _MASK64
    return x ^ (x >> 31)


class CountMinSketch:
    """Fixed-memory Count-Min Sketch with periodic bit-shift aging.

    Backed by compact Python `array` buffers (C uint16/uint32, zero NumPy
    scalar boxing overhead) for ~10x faster single-key updates and queries.
    """

    def __init__(
        self,
        width: int = 1024,
        depth: int = 4,
        decay_interval: int = 8_192,
        dtype=np.uint16,
    ) -> None:
        if width <= 0 or depth <= 0:
            raise ValueError("width and depth must be positive.")
        if depth > len(_HASH_SEEDS):
            raise ValueError(f"depth must be <= {len(_HASH_SEEDS)}.")
        self.width = int(width)
        self.depth = int(depth)
        self.decay_interval = int(decay_interval)
        self.dtype = np.dtype(dtype)
        self._max_val = int(np.iinfo(self.dtype).max)
        self._typecode = "H" if self.dtype.itemsize == 2 else "I"
        self._itemsize = self.dtype.itemsize
        self._is_pow2 = (self.width & (self.width - 1)) == 0
        self._mask = self.width - 1
        self._rows: List[array] = [
            array(self._typecode, [0]) * self.width for _ in range(self.depth)
        ]
        self._r4 = tuple(self._rows) if self.depth == 4 else None
        self._ops = 0

    @property
    def memory_bytes(self) -> int:
        """Exact backing counter array memory in bytes."""
        return self.depth * self.width * self._itemsize

    def reset(self) -> None:
        zeros = array(self._typecode, [0]) * self.width
        for r in range(self.depth):
            self._rows[r] = array(self._typecode, zeros)
        self._r4 = tuple(self._rows) if self.depth == 4 else None
        self._ops = 0

    def decay(self) -> None:
        """Halve all counters via bitwise right shift (periodic aging)."""
        tc = self._typecode
        for r in range(self.depth):
            self._rows[r] = array(tc, (v >> 1 for v in self._rows[r]))
        self._r4 = tuple(self._rows) if self.depth == 4 else None

    def increment(self, key: int, count: int = 1) -> int:
        """Increment key's sketched counters and return its updated min estimate."""
        ops = self._ops + 1
        if self.decay_interval > 0 and ops >= self.decay_interval:
            self.decay()
            self._ops = 0
        else:
            self._ops = ops

        max_v = self._max_val
        r4 = self._r4
        if r4 is not None and self._is_pow2:
            m = self._mask
            x = (key * 0x9E3779B97F4A7C15) & _MASK64
            x = ((x ^ (x >> 30)) * _M1) & _MASK64
            h = x ^ (x >> 31)
            h1 = h & 0xFFFFFFFF
            h2 = ((h >> 32) | 1) & 0xFFFFFFFF

            row0, row1, row2, row3 = r4
            c0 = h1 & m
            v0 = row0[c0] + count
            if v0 > max_v:
                v0 = max_v
            row0[c0] = v0

            c1 = (h1 + h2) & m
            v1 = row1[c1] + count
            if v1 > max_v:
                v1 = max_v
            row1[c1] = v1

            c2 = (h1 + 2 * h2) & m
            v2 = row2[c2] + count
            if v2 > max_v:
                v2 = max_v
            row2[c2] = v2

            c3 = (h1 + 3 * h2) & m
            v3 = row3[c3] + count
            if v3 > max_v:
                v3 = max_v
            row3[c3] = v3

            if v1 < v0:
                v0 = v1
            if v2 < v0:
                v0 = v2
            if v3 < v0:
                v0 = v3
            return v0

        w = self.width
        min_est = max_v
        x = (key * 0x9E3779B97F4A7C15) & _MASK64
        x = ((x ^ (x >> 30)) * _M1) & _MASK64
        h = x ^ (x >> 31)
        h1 = h & 0xFFFFFFFF
        h2 = ((h >> 32) | 1) & 0xFFFFFFFF
        rows = self._rows
        for r in range(self.depth):
            c = (h1 + r * h2) % w
            row = rows[r]
            v = row[c] + count
            if v > max_v:
                v = max_v
            row[c] = v
            if v < min_est:
                min_est = v
        return min_est

    def estimate(self, key: int) -> int:
        """Return conservative (minimum across rows) frequency estimate."""
        r4 = self._r4
        if r4 is not None and self._is_pow2:
            m = self._mask
            x = (key * 0x9E3779B97F4A7C15) & _MASK64
            x = ((x ^ (x >> 30)) * _M1) & _MASK64
            h = x ^ (x >> 31)
            h1 = h & 0xFFFFFFFF
            h2 = ((h >> 32) | 1) & 0xFFFFFFFF
            row0, row1, row2, row3 = r4
            v = row0[h1 & m]
            t = row1[(h1 + h2) & m]
            if t < v:
                v = t
            t = row2[(h1 + 2 * h2) & m]
            if t < v:
                v = t
            t = row3[(h1 + 3 * h2) & m]
            if t < v:
                v = t
            return v

        w = self.width
        min_est = self._max_val
        x = (key * 0x9E3779B97F4A7C15) & _MASK64
        x = ((x ^ (x >> 30)) * _M1) & _MASK64
        h = x ^ (x >> 31)
        h1 = h & 0xFFFFFFFF
        h2 = ((h >> 32) | 1) & 0xFFFFFFFF
        rows = self._rows
        for r in range(self.depth):
            t = rows[r][(h1 + r * h2) % w]
            if t < min_est:
                min_est = t
        return min_est


class BloomFilterCascade:
    """Rotating ring of Bloom-filter slices for approximate inter-arrival deltas.

    Uses Kirsch-Mitzenmacher double hashing: computes byte indices & bitmasks
    ONCE per key and reuses them across all `num_slices` ring slices (8x fewer hashes).
    """

    def __init__(
        self,
        num_slices: int = 8,
        bits_per_slice: int = 1024,
        epoch_len: int = 128,
        num_hashes: int = 2,
    ) -> None:
        self.num_slices = int(num_slices)
        self.num_bits = max(64, int(bits_per_slice))
        self.num_bytes = (self.num_bits + 7) // 8
        self.epoch_len = int(epoch_len)
        self.num_hashes = int(num_hashes)
        self._blank = b"\x00" * self.num_bytes
        self._slices: List[bytearray] = [bytearray(self.num_bytes) for _ in range(self.num_slices)]
        self._is_pow2 = (self.num_bits & (self.num_bits - 1)) == 0
        self._bit_mask = self.num_bits - 1
        self._head = 0
        self._epoch_ops = 0

    @property
    def memory_bytes(self) -> int:
        return self.num_slices * self.num_bytes

    def reset(self) -> None:
        blank = self._blank
        for sl in self._slices:
            sl[:] = blank
        self._head = 0
        self._epoch_ops = 0

    def query_and_add(self, key: int) -> Tuple[Optional[int], int]:
        """Query approximate age (requests) and slice-hit count, then insert key."""
        x = (key * 0xBF58476D1CE4E5B9) & _MASK64
        x = ((x ^ (x >> 27)) * _M2) & _MASK64
        h = x ^ (x >> 31)
        if self._is_pow2:
            bm = self._bit_mask
            i0 = h & bm
            i1 = (h >> 32) & bm
        else:
            nb = self.num_bits
            i0 = (h & 0xFFFFFFFF) % nb
            i1 = (h >> 32) % nb

        b0, m0 = i0 >> 3, 1 << (i0 & 7)
        b1, m1 = i1 >> 3, 1 << (i1 & 7)

        slices = self._slices
        ns = self.num_slices
        head = self._head
        el = self.epoch_len
        age_delta: Optional[int] = None
        hit_count = 0

        idx = head
        for age in range(ns):
            sl = slices[idx]
            if (sl[b0] & m0) and (sl[b1] & m1):
                hit_count += 1
                if age_delta is None:
                    age_delta = (self._epoch_ops >> 1) + 1 if age == 0 else age * el + (el >> 1)
            idx -= 1
            if idx < 0:
                idx = ns - 1

        head_sl = slices[head]
        head_sl[b0] |= m0
        head_sl[b1] |= m1

        ops = self._epoch_ops + 1
        if ops >= el:
            head += 1
            if head >= ns:
                head = 0
            self._head = head
            slices[head][:] = self._blank
            self._epoch_ops = 0
        else:
            self._epoch_ops = ops

        return age_delta, hit_count

    def query(self, key: int) -> Tuple[Optional[int], int]:
        """Read-only query of approximate age and persistence count."""
        x = (key * 0xBF58476D1CE4E5B9) & _MASK64
        x = ((x ^ (x >> 27)) * _M2) & _MASK64
        h = x ^ (x >> 31)
        if self._is_pow2:
            bm = self._bit_mask
            i0 = h & bm
            i1 = (h >> 32) & bm
        else:
            nb = self.num_bits
            i0 = (h & 0xFFFFFFFF) % nb
            i1 = (h >> 32) % nb

        b0, m0 = i0 >> 3, 1 << (i0 & 7)
        b1, m1 = i1 >> 3, 1 << (i1 & 7)

        slices = self._slices
        ns = self.num_slices
        el = self.epoch_len
        age_delta: Optional[int] = None
        hit_count = 0

        idx = self._head
        for age in range(ns):
            sl = slices[idx]
            if (sl[b0] & m0) and (sl[b1] & m1):
                hit_count += 1
                if age_delta is None:
                    age_delta = (self._epoch_ops >> 1) + 1 if age == 0 else age * el + (el >> 1)
            idx -= 1
            if idx < 0:
                idx = ns - 1
        return age_delta, hit_count


class _ResidentSketchMeta:
    """Minimal per-RESIDENT-object state (dropped immediately on eviction — no ghosts!)."""

    __slots__ = ("last_access", "d0", "d1", "d2", "d_count", "ewma_delta", "size")

    def __init__(self, timestamp: int, size: int) -> None:
        self.last_access: int = timestamp
        self.d0: float = 0.0
        self.d1: float = 0.0
        self.d2: float = 0.0
        self.d_count: int = 0
        self.ewma_delta: float = 0.0
        self.size: int = size


class SketchedFeatureExtractor:
    """Sub-linear ghost history feature extractor using optimized CMS + Bloom Cascade."""

    def __init__(
        self,
        cms_width: int = 1024,
        cms_depth: int = 4,
        short_decay_interval: int = 2_048,
        long_decay_interval: int = 16_384,
        bloom_slices: int = 8,
        bloom_bits_per_slice: int = 1024,
        bloom_fine_epoch: int = 64,
        bloom_coarse_epoch: int = 512,
        default_delta: float = 10_000.0,
    ) -> None:
        self.cms_short = CountMinSketch(
            width=cms_width,
            depth=cms_depth,
            decay_interval=short_decay_interval,
            dtype=np.uint16,
        )
        self.cms_long = CountMinSketch(
            width=cms_width,
            depth=cms_depth,
            decay_interval=long_decay_interval,
            dtype=np.uint16,
        )
        self.bloom_fine = BloomFilterCascade(
            num_slices=bloom_slices,
            bits_per_slice=bloom_bits_per_slice,
            epoch_len=bloom_fine_epoch,
        )
        self.bloom_coarse = BloomFilterCascade(
            num_slices=bloom_slices,
            bits_per_slice=bloom_bits_per_slice,
            epoch_len=bloom_coarse_epoch,
        )
        self.default_delta = float(default_delta)
        self.log_default_delta = math.log1p(default_delta)
        self.resident: dict[int, _ResidentSketchMeta] = {}

    @property
    def ghost_memory_bytes(self) -> int:
        return (
            self.cms_short.memory_bytes
            + self.cms_long.memory_bytes
            + self.bloom_fine.memory_bytes
            + self.bloom_coarse.memory_bytes
        )

    def reset(self) -> None:
        self.cms_short.reset()
        self.cms_long.reset()
        self.bloom_fine.reset()
        self.bloom_coarse.reset()
        self.resident.clear()

    def on_evict(self, key: int) -> None:
        self.resident.pop(key, None)

    def observe(self, key: int, timestamp: int, size: int) -> None:
        self.cms_short.increment(key, 1)
        self.cms_long.increment(key, 1)
        fine_delta, _ = self.bloom_fine.query_and_add(key)
        coarse_delta, _ = self.bloom_coarse.query_and_add(key)

        m = self.resident.get(key)
        if m is None:
            m = _ResidentSketchMeta(timestamp=timestamp, size=size)
            if fine_delta is not None:
                ed = float(fine_delta)
                m.d0 = ed
                m.ewma_delta = ed
                m.d_count = 1
            elif coarse_delta is not None:
                ed = float(coarse_delta)
                m.d0 = ed
                m.ewma_delta = ed
                m.d_count = 1
            self.resident[key] = m
            return

        delta = timestamp - m.last_access
        if delta < 0:
            delta = 0
        fdelta = float(delta)
        m.last_access = timestamp
        m.size = size
        m.d2 = m.d1
        m.d1 = m.d0
        m.d0 = fdelta
        if m.d_count == 0:
            m.ewma_delta = fdelta
            m.d_count = 1
        else:
            m.ewma_delta = 0.35 * fdelta + 0.65 * m.ewma_delta
            if m.d_count < 3:
                m.d_count += 1

    def extract_into(
        self,
        key: int,
        timestamp: int,
        out: np.ndarray,
        row: int,
    ) -> None:
        """Populate 12-feature row (single tuple slice write avoids 12 NumPy scalar calls)."""
        log1p = math.log1p
        sqrt = math.sqrt
        ldef = self.log_default_delta

        f_short = float(self.cms_short.estimate(key))
        f_long = float(self.cms_long.estimate(key))
        fine_d, fine_hits = self.bloom_fine.query(key)
        coarse_d, coarse_hits = self.bloom_coarse.query(key)

        m = self.resident.get(key)
        if m is not None:
            recency = timestamp - m.last_access
            if recency < 0:
                recency = 0
            size_val = m.size
            dc = m.d_count
            if dc == 0:
                ld1 = ld2 = ld3 = lmean = ldef
                lstd = 0.0
                trend = 0.0
            elif dc == 1:
                ld1 = ld2 = ld3 = log1p(m.d0)
                lmean = log1p(m.ewma_delta)
                lstd = 0.0
                trend = 0.0
            elif dc == 2:
                d0, d1 = m.d0, m.d1
                ld1 = log1p(d0)
                ld2 = ld3 = log1p(d1)
                lmean = log1p(m.ewma_delta)
                mean = 0.5 * (d0 + d1)
                lstd = log1p(sqrt(0.5 * ((d0 - mean) ** 2 + (d1 - mean) ** 2)))
                trend = ld1 - ld2
            else:
                d0, d1, d2 = m.d0, m.d1, m.d2
                ld1 = log1p(d0)
                ld2 = log1p(d1)
                ld3 = log1p(d2)
                lmean = log1p(m.ewma_delta)
                mean = (d0 + d1 + d2) * (1.0 / 3.0)
                lstd = log1p(sqrt(((d0 - mean) ** 2 + (d1 - mean) ** 2 + (d2 - mean) ** 2) * (1.0 / 3.0)))
                trend = ld1 - ld3
        else:
            approx_d = fine_d if fine_d is not None else (coarse_d if coarse_d is not None else self.default_delta)
            recency = int(approx_d)
            size_val = 4096
            ld1 = log1p(approx_d)
            ld2 = log1p(coarse_d) if coarse_d is not None else ld1
            ld3 = ld2
            lmean = 0.5 * (ld1 + ld2)
            lstd = abs(ld1 - ld2)
            trend = float(fine_hits - coarse_hits)

        seen_before = 1.0 if (f_long >= 2.0 or fine_hits > 0 or coarse_hits > 0) else 0.0

        out[row] = (
            log1p(recency),
            f_long + f_short,
            f_short,
            f_long,
            ld1,
            ld2,
            ld3,
            lmean,
            lstd,
            trend,
            log1p(size_val),
            seen_before,
        )

    def extract(self, key: int, timestamp: int) -> np.ndarray:
        buf = np.empty((1, NUM_FEATURES), dtype=np.float32)
        self.extract_into(key, timestamp, buf, 0)
        return buf[0]

    def extract_batch(self, keys: List[int], timestamp: int, out: np.ndarray | None = None) -> np.ndarray:
        n = len(keys)
        if out is None or out.shape[0] < n:
            buf = np.empty((n, NUM_FEATURES), dtype=np.float32)
        else:
            buf = out[:n]
        ext = self.extract_into
        for i in range(n):
            ext(keys[i], timestamp, buf, i)
        return buf


def build_sketched_training_dataset(
    trace,
    sketch_kwargs: Optional[dict] = None,
    distance_cap: Optional[int] = None,
    max_samples: int = 40_000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build (X, y) training data using `SketchedFeatureExtractor` + exact Belady labels."""
    from .oracle import compute_next_use

    n = len(trace)
    if n == 0:
        return np.empty((0, NUM_FEATURES), dtype=np.float32), np.empty((0,), dtype=np.float32)
    if distance_cap is None:
        distance_cap = max(n, 10_000)

    next_use = compute_next_use(trace.keys)
    rng = np.random.default_rng(seed)
    sk_ext = SketchedFeatureExtractor(**(sketch_kwargs or {}))

    live_next_use: dict[int, int] = {}
    recent_pool: list[int] = []
    recent_pos: dict[int, int] = {}
    max_pool = 1024

    target_total = min(max_samples, n)
    fresh_target = max(1, target_total // 2)
    aged_target = max(0, target_total - fresh_target)

    fresh_mask = np.zeros(n, dtype=bool)
    fresh_mask[rng.choice(n, size=min(n, fresh_target), replace=False)] = True
    aged_indices = set(rng.choice(n, size=min(n, aged_target), replace=False).tolist()) if aged_target > 0 else set()

    alloc = int(fresh_mask.sum()) + len(aged_indices)
    X = np.empty((alloc, NUM_FEATURES), dtype=np.float32)
    y = np.empty((alloc,), dtype=np.float32)

    keys_list = trace.keys.tolist()
    sizes_list = trace.sizes.tolist()
    next_list = next_use.tolist()
    fresh_list = fresh_mask.tolist()

    row = 0
    for t in range(n):
        k = keys_list[t]
        s = sizes_list[t]
        nxt = next_list[t]
        sk_ext.observe(k, t, s)
        live_next_use[k] = nxt
        if k not in recent_pos:
            if len(recent_pool) >= max_pool:
                ei = int(rng.integers(0, max_pool))
                old_k = recent_pool[ei]
                del recent_pos[old_k]
                recent_pool[ei] = k
                recent_pos[k] = ei
                sk_ext.on_evict(old_k)
            else:
                recent_pos[k] = len(recent_pool)
                recent_pool.append(k)

        if fresh_list[t] and row < alloc:
            sk_ext.extract_into(k, t, X, row)
            y[row] = math.log1p(min(nxt - t, distance_cap))
            row += 1

        if t in aged_indices and recent_pool and row < alloc:
            cand = recent_pool[int(rng.integers(0, len(recent_pool)))]
            dist = max(0, min(live_next_use[cand] - t, distance_cap))
            sk_ext.extract_into(cand, t, X, row)
            y[row] = math.log1p(dist)
            row += 1

    return X[:row], y[:row]
