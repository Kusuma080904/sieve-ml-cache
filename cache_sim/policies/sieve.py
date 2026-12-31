"""SIEVE cache eviction policy (Zhang et al., NSDI 2024).

A modern, remarkably simple O(1) eviction algorithm that uses a single FIFO
queue, a per-object `visited` bit, and a roving eviction `hand` pointer.
SIEVE achieves strong scan resistance and quick demotion of one-hit wonders.
"""

from __future__ import annotations

import time
from typing import Dict, Optional

from .base import CachePolicy


class _Node:
    __slots__ = ("key", "visited", "prev", "next")

    def __init__(self, key: int) -> None:
        self.key: int = key
        self.visited: bool = False
        self.prev: Optional[_Node] = None  # closer to head (newest)
        self.next: Optional[_Node] = None  # closer to tail (oldest)


class SIEVECache(CachePolicy):
    """Exact NSDI'24 SIEVE implementation with doubly-linked list and hand pointer."""

    def __init__(self, capacity: int, capacity_mode: str = "count", name: str = "SIEVE") -> None:
        super().__init__(capacity=capacity, capacity_mode=capacity_mode, name=name)
        self._map: Dict[int, _Node] = {}
        self._head: Optional[_Node] = None  # newest
        self._tail: Optional[_Node] = None  # oldest
        self._hand: Optional[_Node] = None

    def reset(self) -> None:
        super().reset()
        self._map.clear()
        self._head = None
        self._tail = None
        self._hand = None

    def _insert_head(self, node: _Node) -> None:
        node.prev = None
        node.next = self._head
        if self._head is not None:
            self._head.prev = node
        else:
            self._tail = node
        self._head = node

    def _remove_node(self, node: _Node) -> None:
        if node.prev is not None:
            node.prev.next = node.next
        else:
            self._head = node.next
        if node.next is not None:
            node.next.prev = node.prev
        else:
            self._tail = node.prev
        node.prev = None
        node.next = None

    def _evict_one(self) -> None:
        o = self._hand if self._hand is not None else self._tail
        while o is not None and o.visited:
            o.visited = False
            o = o.prev if o.prev is not None else self._tail
        if o is None:
            return
        self._hand = o.prev if o.prev is not None else self._tail
        self._remove_node(o)
        if self._hand is o:
            self._hand = None
        del self._map[o.key]
        self._record_remove(o.key)
        self.evictions += 1

    def access(self, key: int, size: int, timestamp: int) -> bool:
        node = self._map.get(key)
        if node is not None:
            node.visited = True
            if self.capacity_mode == "bytes" and size != self.sizes.get(key, size):
                self._update_size(key, size)
                if self.used_bytes > self.capacity:
                    t0 = time.perf_counter()
                    while self.used_bytes > self.capacity and self._map:
                        self._evict_one()
                    self.eviction_time_sec += time.perf_counter() - t0
            return True

        if self._too_large(size):
            return False

        if not self._has_room(size):
            t0 = time.perf_counter()
            while not self._has_room(size) and self._map:
                self._evict_one()
            self.eviction_time_sec += time.perf_counter() - t0

        new_node = _Node(key)
        self._map[key] = new_node
        self._insert_head(new_node)
        self._record_insert(key, size)
        return False
