"""Causal, lightweight metadata tracking and feature extraction.

All features are strictly derived from past requests (zero future leakage).
Each tracked object stores compact slots to minimize metadata memory overhead
per cached object (directly measurable with tracemalloc).
"""

from __future__ import annotations

import math
from typing import Dict, List
import numpy as np


FEATURE_NAMES: List[str] = [
    "log_recency",
    "freq_total",
    "edc_short",
    "edc_long",
    "log_delta_1",
    "log_delta_2",
    "log_delta_3",
    "log_mean_delta",
    "log_delta_std",
    "delta_trend",
    "log_size",
    "seen_before",
]

NUM_FEATURES = len(FEATURE_NAMES)


class ObjectMetadata:
    """Compact per-object state with a 3-slot circular buffer for inter-arrival deltas."""

    __slots__ = (
        "last_access",
        "freq",
        "edc_short",
        "edc_long",
        "d0",
        "d1",
        "d2",
        "d_count",
        "ewma_delta",
        "size",
        "last_feat",
    )

    def __init__(self, timestamp: int, size: int) -> None:
        self.last_access: int = timestamp
        self.freq: int = 1
        self.edc_short: float = 1.0
        self.edc_long: float = 1.0
        self.d0: float = 0.0
        self.d1: float = 0.0
        self.d2: float = 0.0
        self.d_count: int = 0
        self.ewma_delta: float = 0.0
        self.size: int = size
        self.last_feat: np.ndarray | None = None


class FeatureExtractor:
    """Maintains causal object metadata and extracts fixed-length ML feature vectors.

    Parameters:
        half_life_short: Decay half-life (in requests) for bursty recency-frequency.
        half_life_long: Decay half-life (in requests) for long-term popularity.
        default_delta: Fallback delta value for unseen/1-hit objects (log-scaled).
        max_tracked_ghosts: Optional cap on metadata table size to bound RAM
            (evicts oldest ghost entries only when exceeded).
    """

    def __init__(
        self,
        half_life_short: float = 64.0,
        half_life_long: float = 1024.0,
        default_delta: float = 10_000.0,
        ewma_alpha: float = 0.35,
    ) -> None:
        self.decay_short = -math.log(2.0) / half_life_short
        self.decay_long = -math.log(2.0) / half_life_long
        self.default_delta = float(default_delta)
        self.log_default_delta = math.log1p(default_delta)
        self.ewma_alpha = ewma_alpha
        self.meta: Dict[int, ObjectMetadata] = {}

    def reset(self) -> None:
        self.meta.clear()

    def observe(self, key: int, timestamp: int, size: int) -> ObjectMetadata:
        """Update causal metadata for key at request timestamp and return its record."""
        m = self.meta.get(key)
        if m is None:
            m = ObjectMetadata(timestamp=timestamp, size=size)
            self.meta[key] = m
            return m

        delta = timestamp - m.last_access
        if delta < 0:
            delta = 0
        m.last_access = timestamp
        m.freq += 1
        m.size = size

        # Exponentially decayed counters (Hawkeye / LRB style)
        m.edc_short = m.edc_short * math.exp(self.decay_short * delta) + 1.0
        m.edc_long = m.edc_long * math.exp(self.decay_long * delta) + 1.0

        # 3-slot circular shift of inter-arrival deltas (d0 = most recent)
        fdelta = float(delta)
        m.d2 = m.d1
        m.d1 = m.d0
        m.d0 = fdelta
        if m.d_count == 0:
            m.ewma_delta = fdelta
        else:
            m.ewma_delta = self.ewma_alpha * fdelta + (1.0 - self.ewma_alpha) * m.ewma_delta
        if m.d_count < 3:
            m.d_count += 1
        return m

    def extract_into(
        self,
        key: int,
        timestamp: int,
        out: np.ndarray,
        row: int,
    ) -> None:
        """Write current causal feature vector for `key` directly into `out[row]`."""
        m = self.meta.get(key)
        if m is None:
            out[row, 0] = self.log_default_delta
            out[row, 1] = 0.0
            out[row, 2] = 0.0
            out[row, 3] = 0.0
            out[row, 4] = self.log_default_delta
            out[row, 5] = self.log_default_delta
            out[row, 6] = self.log_default_delta
            out[row, 7] = self.log_default_delta
            out[row, 8] = 0.0
            out[row, 9] = 0.0
            out[row, 10] = 0.0
            out[row, 11] = 0.0
            return

        recency = max(0, timestamp - m.last_access)
        # Current decayed frequency evaluated at `timestamp`
        edc_s = m.edc_short * math.exp(self.decay_short * recency) if recency > 0 else m.edc_short
        edc_l = m.edc_long * math.exp(self.decay_long * recency) if recency > 0 else m.edc_long

        if m.d_count == 0:
            ld1 = self.log_default_delta
            ld2 = self.log_default_delta
            ld3 = self.log_default_delta
            lmean = self.log_default_delta
            lstd = 0.0
            trend = 0.0
            seen_before = 0.0
        else:
            ld1 = math.log1p(m.d0)
            ld2 = math.log1p(m.d1) if m.d_count >= 2 else ld1
            ld3 = math.log1p(m.d2) if m.d_count >= 3 else ld2
            lmean = math.log1p(m.ewma_delta)
            if m.d_count == 1:
                lstd = 0.0
                trend = 0.0
            elif m.d_count == 2:
                mean = 0.5 * (m.d0 + m.d1)
                var = 0.5 * ((m.d0 - mean) ** 2 + (m.d1 - mean) ** 2)
                lstd = math.log1p(math.sqrt(var))
                trend = ld1 - ld2
            else:
                mean = (m.d0 + m.d1 + m.d2) / 3.0
                var = ((m.d0 - mean) ** 2 + (m.d1 - mean) ** 2 + (m.d2 - mean) ** 2) / 3.0
                lstd = math.log1p(math.sqrt(var))
                trend = ld1 - ld3
            seen_before = 1.0

        out[row, 0] = math.log1p(recency)
        out[row, 1] = float(m.freq)
        out[row, 2] = edc_s
        out[row, 3] = edc_l
        out[row, 4] = ld1
        out[row, 5] = ld2
        out[row, 6] = ld3
        out[row, 7] = lmean
        out[row, 8] = lstd
        out[row, 9] = trend
        out[row, 10] = math.log1p(m.size)
        out[row, 11] = seen_before

    def extract(self, key: int, timestamp: int) -> np.ndarray:
        """Return a 1D float32 feature array for a single key."""
        buf = np.empty((1, NUM_FEATURES), dtype=np.float32)
        self.extract_into(key, timestamp, buf, 0)
        return buf[0]

    def extract_batch(self, keys: List[int], timestamp: int, out: np.ndarray | None = None) -> np.ndarray:
        """Extract features for a batch of candidate keys into a (len(keys), NUM_FEATURES) array."""
        n = len(keys)
        if out is None or out.shape[0] < n:
            buf = np.empty((n, NUM_FEATURES), dtype=np.float32)
        else:
            buf = out[:n]
        for i in range(n):
            self.extract_into(keys[i], timestamp, buf, i)
        return buf
