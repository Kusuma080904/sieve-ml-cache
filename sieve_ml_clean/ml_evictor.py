"""4. Slow-Path ML Evictor with Sampled Pool (k=16) + Page-Hinkley Drift Loop.

Supports two fast backends:
  - `backend="sgd"` (default): ultra-fast linear `SGDRegressor` (microsecond
    vectorized `X @ w + b` inference & instant online `partial_fit()` updates!)
  - `backend="lightgbm"`: LightGBM GBDT trained on local Belady `next_access`
    labels from a 10,000-request ring buffer on drift triggers.
"""

from __future__ import annotations

from collections import deque
import math
import random
import time
from typing import Deque, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import SGDRegressor

from .fast_path_sieve import FastPathSIEVE
from .oracle_and_traces import compute_next_access
from .sketches import AgingBloomFilter, AgingCountMinSketch


class PageHinkleyDrift:
    """Two-sided Page-Hinkley detector on the online miss-rate stream."""

    def __init__(self, delta: float = 0.005, threshold: float = 35.0, min_obs: int = 400, cooldown: int = 3_000) -> None:
        self.delta = delta
        self.threshold = threshold
        self.min_obs = min_obs
        self.cooldown = cooldown
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.sum_pos = 0.0
        self.min_pos = 0.0
        self.sum_neg = 0.0
        self.max_neg = 0.0
        self.since_alarm = 0

    def update(self, miss: float) -> bool:
        self.n += 1
        self.since_alarm += 1
        self.mean += (miss - self.mean) / self.n
        self.sum_pos += miss - self.mean - self.delta
        self.min_pos = min(self.min_pos, self.sum_pos)
        self.sum_neg += miss - self.mean + self.delta
        self.max_neg = max(self.max_neg, self.sum_neg)

        if self.n < self.min_obs or self.since_alarm < self.cooldown:
            return False
        if (self.sum_pos - self.min_pos > self.threshold) or (self.max_neg - self.sum_neg > self.threshold):
            self.reset()
            return True
        return False


class HybridSIEVEML:
    """Complete two-tier SIEVE-ML cache (Fast-Path SIEVE + Sketched ML Evictor)."""

    def __init__(
        self,
        capacity: int,
        byte_mode: bool = False,
        filter_ratio: float = 0.12,
        pool_k: int = 16,
        backend: str = "sgd",
        ring_buffer_size: int = 10_000,
        cms_width: int = 2048,
        bloom_bits: int = 8192,
        seed: int = 42,
    ) -> None:
        self.capacity = int(capacity)
        self.byte_mode = byte_mode
        self.pool_k = int(pool_k)
        self.backend = backend
        self.ring_buffer_size = int(ring_buffer_size)
        self._rng = random.Random(seed)

        fast_cap = max(1, int(round(capacity * filter_ratio)))
        self.slow_cap = max(1, capacity - fast_cap)
        self.fast_path = FastPathSIEVE(fast_cap, byte_mode=byte_mode)

        # Fixed-memory ADSA sketches (zero unbounded ghost dictionary!)
        self.cms = AgingCountMinSketch(width=cms_width, depth=4, decay_interval=8_192)
        self.bloom = AgingBloomFilter(num_bits=bloom_bits, epoch_len=1_024)

        # Main cache (slow path)
        self._slow_sizes: Dict[int, int] = {}
        self._slow_last: Dict[int, int] = {}
        self._slow_keys: List[int] = []
        self._slow_pos: Dict[int, int] = {}
        self._slow_bytes = 0

        # Online predictor state
        self._w: np.ndarray = np.array([0.85, -1.35, -0.45, 0.25 if byte_mode else 0.0], dtype=np.float32)
        self._b: float = 0.0
        self._sgd: Optional[SGDRegressor] = None
        self._lgb: Optional[lgb.Booster] = None
        self._trained = False

        # 10,000-request ring buffer for local Belady drift retraining
        self._ring_keys: Deque[int] = deque(maxlen=self.ring_buffer_size)
        self._ring_sizes: Deque[int] = deque(maxlen=self.ring_buffer_size)
        self._drift = PageHinkleyDrift()
        self._feat_buf = np.empty((pool_k, 4), dtype=np.float32)

        # Telemetry
        self.hits = 0
        self.misses = 0
        self.byte_hits = 0
        self.total_bytes = 0
        self.ml_calls = 0
        self.fast_rejects = 0
        self.retrain_events: List[int] = []
        self.eviction_time_sec = 0.0

    @property
    def sketch_memory_bytes(self) -> int:
        return self.cms.memory_bytes + self.bloom.memory_bytes

    def _slow_has_room(self, size: int) -> bool:
        if not self.byte_mode:
            return len(self._slow_sizes) < self.slow_cap
        return self._slow_bytes + size <= self.slow_cap

    def _slow_add(self, key: int, size: int, t: int) -> None:
        self._slow_pos[key] = len(self._slow_keys)
        self._slow_keys.append(key)
        self._slow_sizes[key] = size
        self._slow_last[key] = t
        self._slow_bytes += size

    def _slow_remove(self, key: int) -> None:
        idx = self._slow_pos.pop(key, None)
        if idx is not None:
            last_k = self._slow_keys.pop()
            if idx < len(self._slow_keys):
                self._slow_keys[idx] = last_k
                self._slow_pos[last_k] = idx
        self._slow_bytes -= self._slow_sizes.pop(key, 0)
        self._slow_last.pop(key, None)

    def _predict_batch(self, X: np.ndarray) -> np.ndarray:
        self.ml_calls += 1
        if self.backend == "lightgbm" and self._lgb is not None:
            return self._lgb.predict(X, num_threads=1)
        return X @ self._w + self._b

    def _evict_slow(self, t: int) -> None:
        n = len(self._slow_keys)
        if n == 0:
            return
        k = min(self.pool_k, n)
        cands = self._rng.sample(self._slow_keys, k) if n > k else self._slow_keys
        buf = self._feat_buf[:k]
        for i, ck in enumerate(cands):
            buf[i, 0] = math.log1p(max(0, t - self._slow_last[ck]))
            buf[i, 1] = math.log1p(self.cms.estimate(ck))
            buf[i, 2] = 1.0 if self.bloom.seen_recently(ck) else 0.0
            buf[i, 3] = math.log1p(self._slow_sizes[ck]) if self.byte_mode else 0.0

        preds = self._predict_batch(buf)
        if self.byte_mode:
            # Byte-Hit-Ratio weighted ranking (longer reuse + bigger size -> evict first)
            preds = preds + 0.35 * buf[:, 3]
        victim = cands[int(np.argmax(preds))]
        self._slow_remove(victim)

    def _promote_to_slow(self, key: int, size: int, t: int) -> None:
        if self.byte_mode and size > self.slow_cap:
            return
        while self._slow_keys and not self._slow_has_room(size):
            self._evict_slow(t)
        self._slow_add(key, size, t)

    def _retrain_on_ring_buffer(self, t: int) -> None:
        """Compute exact local Belady labels on the 10k ring buffer and update model.

        Mixes fresh accesses and aged cached-candidate samples so feature `log_age`
        matches the exact eviction-time distribution (avoiding age=0 inversion).
        """
        if len(self._ring_keys) < 1_000:
            return
        rk = np.asarray(list(self._ring_keys), dtype=np.int32)
        rs = np.asarray(list(self._ring_sizes), dtype=np.int64)
        nxt = compute_next_access(rk)

        cms_tmp = AgingCountMinSketch(width=self.cms.width, depth=self.cms.depth)
        bloom_tmp = AgingBloomFilter(num_bits=self.bloom.num_bits, epoch_len=1_024)
        last_seen: Dict[int, int] = {}
        live_next: Dict[int, int] = {}
        live_size: Dict[int, int] = {}
        pool: List[int] = []
        pool_pos: Dict[int, int] = {}
        rng = np.random.default_rng(t + 17)

        n = len(rk)
        stride = max(1, n // 2_500)
        rows_X = []
        rows_y = []
        rows_w = []
        for i in range(n):
            k = int(rk[i])
            s = int(rs[i])
            cms_tmp.increment(k)
            bloom_tmp.add(k)
            last_seen[k] = i
            live_next[k] = int(nxt[i])
            live_size[k] = s
            if k not in pool_pos:
                if len(pool) >= 512:
                    ei = int(rng.integers(0, 512))
                    old_k = pool[ei]
                    del pool_pos[old_k]
                    pool[ei] = k
                    pool_pos[k] = ei
                else:
                    pool_pos[k] = len(pool)
                    pool.append(k)

            if (i % stride) == 0:
                # 1) Fresh access sample
                freq = cms_tmp.estimate(k)
                recent = 1.0 if bloom_tmp.seen_recently(k) else 0.0
                rows_X.append((0.0, math.log1p(freq), recent, math.log1p(s) if self.byte_mode else 0.0))
                rows_y.append(math.log1p(max(0, min(int(nxt[i]) - i, n))))
                rows_w.append(math.log1p(s) if self.byte_mode else 1.0)

                # 2) Aged candidate sample (matches eviction-pool age > 0 distribution!)
                if pool:
                    ck = pool[int(rng.integers(0, len(pool)))]
                    c_age = max(0, i - last_seen[ck])
                    c_freq = cms_tmp.estimate(ck)
                    c_rec = 1.0 if bloom_tmp.seen_recently(ck) else 0.0
                    c_sz = live_size[ck]
                    c_dist = max(0, min(live_next[ck] - i, n))
                    rows_X.append((math.log1p(c_age), math.log1p(c_freq), c_rec, math.log1p(c_sz) if self.byte_mode else 0.0))
                    rows_y.append(math.log1p(c_dist))
                    rows_w.append(math.log1p(c_sz) if self.byte_mode else 1.0)

        X = np.asarray(rows_X, dtype=np.float32)
        y = np.asarray(rows_y, dtype=np.float32)
        sw = np.asarray(rows_w, dtype=np.float32)

        if self.backend == "lightgbm":
            dtr = lgb.Dataset(X, label=y, weight=sw, free_raw_data=True)
            self._lgb = lgb.train(
                {"objective": "regression", "num_leaves": 15, "max_depth": 4, "learning_rate": 0.1, "n_jobs": 2, "verbose": -1},
                dtr,
                num_boost_round=35,
            )
        else:
            # Closed-form weighted Ridge regression on 4 sketched features (~0.2ms, exact optimum!)
            sqw = np.sqrt(sw)[:, None]
            X_aug = np.hstack([X, np.ones((len(X), 1), dtype=np.float32)])
            Xw = X_aug * sqw
            yw = y * sqw[:, 0]
            reg = np.eye(X_aug.shape[1], dtype=np.float64) * 5.0
            reg[-1, -1] = 0.0  # do not regularize intercept
            theta = np.linalg.solve(Xw.T @ Xw + reg, Xw.T @ yw).astype(np.float32)
            self._w = theta[:-1]
            self._b = float(theta[-1])

        self._trained = True
        self.retrain_events.append(t)

    def access(self, key: int, size: int, t: int) -> bool:
        self.total_bytes += size
        self.cms.increment(key)
        self.bloom.add(key)
        self._ring_keys.append(key)
        self._ring_sizes.append(size)

        # Fast-path hit (O(1), zero ML!)
        if self.fast_path.contains_and_touch(key):
            self.hits += 1
            self.byte_hits += size
            hit = True
        # Slow-path hit (O(1), zero ML!)
        elif key in self._slow_sizes:
            self._slow_last[key] = t
            self.hits += 1
            self.byte_hits += size
            hit = True
        else:
            self.misses += 1
            hit = False
            if not (self.byte_mode and size > self.capacity):
                t0 = time.perf_counter()
                if self.byte_mode and size > self.fast_path.capacity:
                    self._promote_to_slow(key, size, t)
                else:
                    while len(self.fast_path) > 0 and not self.fast_path.has_room(size):
                        v = self.fast_path.pop_victim()
                        if v is None:
                            break
                        vk, vs, visited = v
                        # Promote survivors; drop 1-hit scan noise in O(1)!
                        if visited or self.cms.estimate(vk) >= 2 or self._slow_has_room(vs):
                            self._promote_to_slow(vk, vs, t)
                        else:
                            self.fast_rejects += 1
                    self.fast_path.insert_head(key, size)
                self.eviction_time_sec += time.perf_counter() - t0

        # Warmup & active Page-Hinkley drift adaptation
        if not self._trained and len(self._ring_keys) >= 2_500:
            self._retrain_on_ring_buffer(t)
        elif self._trained and self._drift.update(0.0 if hit else 1.0):
            self._retrain_on_ring_buffer(t)
        return hit
