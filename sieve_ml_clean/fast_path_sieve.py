"""3. Fast-Path SIEVE Filter Layer (10-20% of Total Cache Capacity).

Absorbs recency hits and drops cold one-hit wonders / sequential scan noise in
O(1) time using a single `visited` bit and roving `hand` pointer. Only items
that prove reuse (visited=True OR sketch frequency >= 2) are promoted to the
ML-managed Slow-Path main cache.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple


class _Node:
    __slots__ = ("key", "size", "visited", "prev", "next")

    def __init__(self, key: int, size: int) -> None:
        self.key = key
        self.size = size
        self.visited = False
        self.prev: Optional[_Node] = None
        self.next: Optional[_Node] = None


class FastPathSIEVE:
    """Clean O(1) SIEVE queue acting as a front-end admission filter."""

    def __init__(self, capacity: int, byte_mode: bool = False) -> None:
        self.capacity = max(1, int(capacity))
        self.byte_mode = byte_mode
        self._map: Dict[int, _Node] = {}
        self._head: Optional[_Node] = None
        self._tail: Optional[_Node] = None
        self._hand: Optional[_Node] = None
        self.used_bytes = 0
        self.hits = 0

    def __len__(self) -> int:
        return len(self._map)

    def contains_and_touch(self, key: int) -> bool:
        """Return True on hit (and set visited=True) in O(1)."""
        node = self._map.get(key)
        if node is None:
            return False
        node.visited = True
        self.hits += 1
        return True

    def has_room(self, size: int) -> bool:
        if not self.byte_mode:
            return len(self._map) < self.capacity
        return self.used_bytes + size <= self.capacity

    def insert_head(self, key: int, size: int) -> None:
        node = _Node(key, size)
        node.next = self._head
        if self._head is not None:
            self._head.prev = node
        else:
            self._tail = node
        self._head = node
        self._map[key] = node
        self.used_bytes += size

    def pop_victim(self) -> Optional[Tuple[int, int, bool]]:
        """Evict one object at the SIEVE hand.

        Returns `(key, size, was_visited)` so the upper layer knows whether to
        promote it (`was_visited == True`) or check the sketch / drop it!
        """
        o = self._hand if self._hand is not None else self._tail
        if o is None:
            return None
        was_visited = o.visited
        next_o = o.prev if o.prev is not None else self._tail
        self._hand = next_o if next_o is not o else None

        if o.prev is not None:
            o.prev.next = o.next
        else:
            self._head = o.next
        if o.next is not None:
            o.next.prev = o.prev
        else:
            self._tail = o.prev
        del self._map[o.key]
        self.used_bytes -= o.size
        return o.key, o.size, was_visited
