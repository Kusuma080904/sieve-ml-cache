"""Core data structures for cache trace representation and metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class Trace:
    """Compact representation of a sequence of cache object requests.

    Attributes:
        keys: Integer object IDs of length N.
        sizes: Integer byte sizes of length N (matching each request's object).
        name: Human-readable workload label.
        num_unique: Number of distinct object IDs in the trace.
        phase_boundaries: Optional list of (start_idx, label) tuples for drift traces.
    """

    keys: np.ndarray
    sizes: np.ndarray
    name: str
    num_unique: int = 0
    phase_boundaries: List[Tuple[int, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.keys = np.asarray(self.keys, dtype=np.int32)
        self.sizes = np.asarray(self.sizes, dtype=np.int64)
        if len(self.keys) != len(self.sizes):
            raise ValueError("keys and sizes must have the same length.")
        if self.num_unique <= 0 and len(self.keys) > 0:
            self.num_unique = int(len(np.unique(self.keys)))

    def __len__(self) -> int:
        return int(len(self.keys))

    @property
    def total_bytes(self) -> int:
        return int(self.sizes.sum())

    def unique_total_bytes(self) -> int:
        """Total bytes across distinct objects (using first observed size per key)."""
        seen = set()
        total = 0
        for k, s in zip(self.keys.tolist(), self.sizes.tolist()):
            if k not in seen:
                seen.add(k)
                total += s
        return total

    def split(self, train_ratio: float = 0.4) -> Tuple["Trace", "Trace"]:
        """Chronologically split trace into train and test traces."""
        if not (0.0 < train_ratio < 1.0):
            raise ValueError("train_ratio must lie strictly between 0 and 1.")
        idx = int(len(self.keys) * train_ratio)
        train = Trace(
            keys=self.keys[:idx].copy(),
            sizes=self.sizes[:idx].copy(),
            name=f"{self.name}_train",
        )
        test = Trace(
            keys=self.keys[idx:].copy(),
            sizes=self.sizes[idx:].copy(),
            name=f"{self.name}_test",
        )
        return train, test


@dataclass
class CacheMetrics:
    """Performance and overhead metrics collected during a simulation run."""

    policy_name: str
    workload_name: str
    capacity: int
    capacity_mode: str  # "count" or "bytes"
    requests: int
    hits: int
    misses: int
    evictions: int
    byte_hits: int
    total_bytes: int
    elapsed_sec: float
    eviction_time_sec: float
    retrain_events: List[int] = field(default_factory=list)
    window_hit_ratios: List[float] = field(default_factory=list)
    window_positions: List[int] = field(default_factory=list)
    memory_bytes_per_object: Optional[float] = None
    extra: Dict[str, float] = field(default_factory=dict)

    @property
    def hit_ratio(self) -> float:
        return self.hits / self.requests if self.requests > 0 else 0.0

    @property
    def hit_ratio_pct(self) -> float:
        return 100.0 * self.hit_ratio

    @property
    def byte_hit_ratio(self) -> float:
        return self.byte_hits / self.total_bytes if self.total_bytes > 0 else 0.0

    @property
    def byte_hit_ratio_pct(self) -> float:
        return 100.0 * self.byte_hit_ratio

    @property
    def eviction_overhead_us(self) -> float:
        """Average eviction latency per miss in microseconds."""
        return (1e6 * self.eviction_time_sec / self.misses) if self.misses > 0 else 0.0

    @property
    def avg_request_us(self) -> float:
        return (1e6 * self.elapsed_sec / self.requests) if self.requests > 0 else 0.0
