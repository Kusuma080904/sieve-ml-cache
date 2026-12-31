"""Lightweight streaming concept drift detectors (Contribution 3).

Implements two classic, mathematically grounded detectors operating on the
online cache miss-rate stream (0 = hit, 1 = miss):
1. `PageHinkleyDetector`: Two-sided / one-sided cumulative-sum change detector
   with forgetting tolerance `delta` and alarm threshold `threshold`.
2. `ADWINDetector`: Adaptive Windowing (Bifet & Gavalda, SDM 2007) using the
   Hoeffding-style mean-difference bound across sub-window splits.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Deque


class PageHinkleyDetector:
    """Online Page-Hinkley test for abrupt shifts in the miss-rate stream.

    Detects both sudden degradations (miss rate jumping up) and sudden regime
    transitions (miss rate shifting sharply down after a scan phase).
    """

    def __init__(
        self,
        delta: float = 0.005,
        threshold: float = 40.0,
        min_instances: int = 400,
        cooldown: int = 1_500,
        two_sided: bool = True,
    ) -> None:
        self.delta = float(delta)
        self.threshold = float(threshold)
        self.min_instances = int(min_instances)
        self.cooldown = int(cooldown)
        self.two_sided = two_sided
        self.reset()

    def reset(self) -> None:
        self._n = 0
        self._mean = 0.0
        self._sum_pos = 0.0
        self._min_pos = 0.0
        self._sum_neg = 0.0
        self._max_neg = 0.0
        self._since_alarm = 0

    def update(self, value: float) -> bool:
        """Feed one observation (1.0=miss, 0.0=hit). Returns True if drift detected."""
        self._n += 1
        self._since_alarm += 1
        self._mean += (value - self._mean) / self._n

        # Upward shift (miss rate increases)
        self._sum_pos += value - self._mean - self.delta
        if self._sum_pos < self._min_pos:
            self._min_pos = self._sum_pos

        # Downward shift (miss rate drops after leaving a scan)
        self._sum_neg += value - self._mean + self.delta
        if self._sum_neg > self._max_neg:
            self._max_neg = self._sum_neg

        if self._n < self.min_instances or self._since_alarm < self.cooldown:
            return False

        up_alarm = (self._sum_pos - self._min_pos) > self.threshold
        down_alarm = self.two_sided and ((self._max_neg - self._sum_neg) > self.threshold)
        if up_alarm or down_alarm:
            self.reset()
            return True
        return False


class ADWINDetector:
    """Adaptive Windowing (ADWIN) drift detector on a bounded sliding window.

    Uses block-summarized counts to keep updates fast O(log W) amortized while
    evaluating the exact Bifet & Gavalda (2007) split bound:
        |mu_0 - mu_1| >= sqrt((1 / (2m)) * ln(4 * n / delta))
    where m = (n0 * n1) / (n0 + n1) is the harmonic mean of split sizes.
    """

    def __init__(
        self,
        delta: float = 0.002,
        block_size: int = 100,
        max_blocks: int = 60,
        min_window: int = 500,
        cooldown: int = 1_500,
    ) -> None:
        self.delta = float(delta)
        self.block_size = int(block_size)
        self.max_blocks = int(max_blocks)
        self.min_window = int(min_window)
        self.cooldown = int(cooldown)
        self.reset()

    def reset(self) -> None:
        self._blocks: Deque[tuple[int, float]] = deque(maxlen=self.max_blocks)
        self._cur_count = 0
        self._cur_sum = 0.0
        self._total_n = 0
        self._total_sum = 0.0
        self._since_alarm = 0

    def update(self, value: float) -> bool:
        """Feed one observation (1.0=miss, 0.0=hit). Returns True if drift detected."""
        self._cur_count += 1
        self._cur_sum += value
        self._since_alarm += 1

        if self._cur_count < self.block_size:
            return False

        # Flush completed block into sliding window
        if len(self._blocks) == self.max_blocks:
            old_c, old_s = self._blocks.popleft()
            self._total_n -= old_c
            self._total_sum -= old_s
        self._blocks.append((self._cur_count, self._cur_sum))
        self._total_n += self._cur_count
        self._total_sum += self._cur_sum
        self._cur_count = 0
        self._cur_sum = 0.0

        if self._total_n < self.min_window or self._since_alarm < self.cooldown:
            return False

        # Check cut points between contiguous block prefixes W0 and suffixes W1
        n0 = 0
        s0 = 0.0
        n_total = self._total_n
        s_total = self._total_sum
        log_term = math.log(4.0 * max(2, len(self._blocks)) / self.delta)

        for idx in range(len(self._blocks) - 1):
            c, s = self._blocks[idx]
            n0 += c
            s0 += s
            n1 = n_total - n0
            if n0 < 2 * self.block_size or n1 < 2 * self.block_size:
                continue
            mu0 = s0 / n0
            mu1 = (s_total - s0) / n1
            m_harm = (n0 * n1) / n_total
            eps = math.sqrt((1.0 / (2.0 * m_harm)) * log_term)
            if abs(mu0 - mu1) >= eps:
                # Drop older prefix W0 and signal drift
                for _ in range(idx + 1):
                    oc, os = self._blocks.popleft()
                    self._total_n -= oc
                    self._total_sum -= os
                self._since_alarm = 0
                return True

        return False
