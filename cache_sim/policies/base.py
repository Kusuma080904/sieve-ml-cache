"""Abstract base interface for all cache replacement policies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List


class CachePolicy(ABC):
    """Unified interface supporting both object-count and byte-capacity modes.

    Subclasses implement:
        - `access(key, size, timestamp) -> bool` (returns True on hit, False on miss)
        - `current_objects() -> int`
        - `current_bytes() -> int`
        - `reset()`
    """

    def __init__(
        self,
        capacity: int,
        capacity_mode: str = "count",
        name: str = "Policy",
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive.")
        if capacity_mode not in ("count", "bytes"):
            raise ValueError("capacity_mode must be 'count' or 'bytes'.")
        self.capacity: int = int(capacity)
        self.capacity_mode: str = capacity_mode
        self.name: str = name
        self.evictions: int = 0
        self.eviction_time_sec: float = 0.0
        self.sizes: Dict[int, int] = {}
        self.used_bytes: int = 0
        self.retrain_events: List[int] = []

    def reset(self) -> None:
        """Reset internal policy state for a fresh simulation run."""
        self.evictions = 0
        self.eviction_time_sec = 0.0
        self.sizes.clear()
        self.used_bytes = 0
        self.retrain_events.clear()

    def _has_room(self, new_size: int) -> bool:
        if self.capacity_mode == "count":
            return len(self.sizes) < self.capacity
        return self.used_bytes + new_size <= self.capacity

    def _too_large(self, new_size: int) -> bool:
        return self.capacity_mode == "bytes" and new_size > self.capacity

    def _record_insert(self, key: int, size: int) -> None:
        self.sizes[key] = size
        self.used_bytes += size

    def _record_remove(self, key: int) -> int:
        old = self.sizes.pop(key, 0)
        self.used_bytes -= old
        return old

    def _update_size(self, key: int, new_size: int) -> None:
        old = self.sizes.get(key, 0)
        if old != new_size:
            self.sizes[key] = new_size
            self.used_bytes += new_size - old

    @abstractmethod
    def access(self, key: int, size: int, timestamp: int) -> bool:
        """Process a cache request. Returns True if hit, False if miss."""

    def current_objects(self) -> int:
        return len(self.sizes)

    def current_bytes(self) -> int:
        return self.used_bytes
