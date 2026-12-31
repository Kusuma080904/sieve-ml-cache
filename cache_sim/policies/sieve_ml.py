"""SIEVE-ML: Hybrid Fast-Path / Slow-Path Learned Cache Replacement.

Two-tier architecture combining NSDI'24 SIEVE with sub-linear sketch-backed
online imitation learning (zero offline pre-training required):

1. Fast Path (SIEVE Front-End, ~20% of capacity):
   - O(1) FIFO queue + 1 `visited` bit + roving `hand` pointer.
   - Serves hot recency bursts in O(1) with ZERO ML calls.
   - Drops one-hit wonders & sequential scan pollution (`visited == False`)
     immediately in O(1) without ever entering the main cache or calling ML.
   - Promotes ONLY reused survivors (`visited == True` evicted from SIEVE hand)
     to the ML-managed Slow Path.

2. Slow Path (Main Cache, ~80% of capacity):
   - Ghost history tracked solely in fixed O(1) `SketchedFeatureExtractor`
     (aging Count-Min Sketch + dual-resolution Bloom Filter Cascade).
   - Eviction ranking uses a persistent Redis-style Lazy Eviction Pool (or full
     pool) predicted by an incrementally trained LightGBM model.
   - Zero offline pre-training needed: starts with a fast analytical heuristic,
     populates a compact reservoir, trains online on exact local Belady `next_use`
     labels (with optional Byte-Hit-Ratio `log1p(size)` sample weighting), and
     retrains actively via **Page-Hinkley** concept drift detection.
"""

from __future__ import annotations

from collections import deque
import math
import random
import threading
import time
from typing import Deque, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np

from ..drift import PageHinkleyDetector
from ..features import FEATURE_NAMES, NUM_FEATURES
from ..oracle import compute_next_use
from ..sketches import SketchedFeatureExtractor
from .base import CachePolicy


class _SNode:
    __slots__ = ("key", "size", "visited", "prev", "next")

    def __init__(self, key: int, size: int) -> None:
        self.key: int = key
        self.size: int = size
        self.visited: bool = False
        self.prev: Optional[_SNode] = None
        self.next: Optional[_SNode] = None


def _build_weighted_sketch_dataset(
    keys: np.ndarray,
    sizes: np.ndarray,
    sketch_kwargs: dict,
    distance_cap: int,
    byte_weighted: bool,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact local Belady (X, y, weights) using sketched features."""
    n = len(keys)
    next_use = compute_next_use(keys)
    rng = np.random.default_rng(seed)
    sk_ext = SketchedFeatureExtractor(**sketch_kwargs)

    live_next: Dict[int, int] = {}
    recent_pool: List[int] = []
    recent_pos: Dict[int, int] = {}
    max_pool = 1024

    X = np.empty((n * 2, NUM_FEATURES), dtype=np.float32)
    y = np.empty((n * 2,), dtype=np.float32)
    w = np.empty((n * 2,), dtype=np.float32)

    keys_l = keys.tolist()
    sizes_l = sizes.tolist()
    next_l = next_use.tolist()

    row = 0
    for t in range(n):
        k = keys_l[t]
        s = sizes_l[t]
        nxt = next_l[t]
        sk_ext.observe(k, t, s)
        live_next[k] = nxt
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

        # Fresh sample
        sk_ext.extract_into(k, t, X, row)
        y[row] = math.log1p(min(nxt - t, distance_cap))
        w[row] = math.log1p(s) if byte_weighted else 1.0
        row += 1

        # Aged candidate sample (matches main-cache eviction distribution)
        if recent_pool and (t & 1) == 0:
            cand = recent_pool[int(rng.integers(0, len(recent_pool)))]
            dist = max(0, min(live_next[cand] - t, distance_cap))
            sk_ext.extract_into(cand, t, X, row)
            y[row] = math.log1p(dist)
            cm = sk_ext.resident.get(cand)
            cs = cm.size if cm is not None else 4096
            w[row] = math.log1p(cs) if byte_weighted else 1.0
            row += 1

    return X[:row], y[:row], w[:row]


class SIEVEMLCache(CachePolicy):
    """Two-tier SIEVE Fast-Path + Sketch-Backed Online ML Slow-Path cache."""

    def __init__(
        self,
        capacity: int,
        capacity_mode: str = "count",
        filter_ratio: float = 0.08,
        pool_size_k: int = 32,
        sample_size_m: int = 16,
        sketch_kwargs: Optional[dict] = None,
        byte_aware: bool = False,
        online_training: bool = True,
        warmup_samples: int = 2_000,
        reservoir_size: int = 4_000,
        ph_delta: float = 0.005,
        ph_threshold: float = 35.0,
        drift_cooldown: int = 3_000,
        distance_cap: int = 30_000,
        background_retrain: bool = False,
        initial_booster: Optional[lgb.Booster] = None,
        seed: int = 42,
        name: str = "SIEVE-ML",
    ) -> None:
        super().__init__(capacity=capacity, capacity_mode=capacity_mode, name=name)
        self.filter_ratio = float(filter_ratio)
        self._fast_cap = max(1, int(round(capacity * self.filter_ratio)))
        self._slow_cap = max(1, capacity - self._fast_cap)

        self.pool_size_k = int(pool_size_k)
        self.sample_size_m = int(sample_size_m)
        self.byte_aware = bool(byte_aware or capacity_mode == "bytes")
        self.online_training = bool(online_training)
        self.warmup_samples = int(warmup_samples)
        self.reservoir_size = int(reservoir_size)
        self.drift_cooldown = int(drift_cooldown)
        self.distance_cap = int(distance_cap)
        self.background_retrain = bool(background_retrain)
        self._seed = seed
        self._rng = random.Random(seed)

        self.sketch_kwargs = dict(sketch_kwargs) if sketch_kwargs else {
            "cms_width": 2048,
            "cms_depth": 4,
            "bloom_slices": 8,
            "bloom_bits_per_slice": 1024,
        }
        self.extractor = SketchedFeatureExtractor(**self.sketch_kwargs)
        self._initial_booster = initial_booster
        self._booster: Optional[lgb.Booster] = initial_booster

        # Fast Path (SIEVE doubly-linked list + hand pointer)
        self._fast_map: Dict[int, _SNode] = {}
        self._fast_head: Optional[_SNode] = None
        self._fast_tail: Optional[_SNode] = None
        self._fast_hand: Optional[_SNode] = None
        self._fast_bytes: int = 0

        # Slow Path (Main ML cache backed by swap-remove array + lazy eviction pool)
        self._slow_sizes: Dict[int, int] = {}
        self._slow_bytes: int = 0
        self._slow_keys: List[int] = []
        self._slow_pos: Dict[int, int] = {}
        self._lazy_pool: Dict[int, float] = {}
        self._feat_buf = np.empty((max(self.sample_size_m, 1), NUM_FEATURES), dtype=np.float32)

        # Online learning & Page-Hinkley drift detection
        self._ph = PageHinkleyDetector(delta=ph_delta, threshold=ph_threshold, cooldown=drift_cooldown)
        self._res_keys: Deque[int] = deque(maxlen=self.reservoir_size)
        self._res_sizes: Deque[int] = deque(maxlen=self.reservoir_size)
        self._retrain_lock = threading.Lock()
        self._retrain_thread: Optional[threading.Thread] = None
        self._initial_trained = initial_booster is not None

        # Research telemetry counters
        self.ml_inference_calls: int = 0
        self.fast_path_hits: int = 0
        self.slow_path_hits: int = 0
        self.fast_path_rejects: int = 0
        self.slow_path_promotions: int = 0
        self.slow_path_evictions: int = 0

    def reset(self) -> None:
        if self._retrain_thread is not None and self._retrain_thread.is_alive():
            self._retrain_thread.join(timeout=5.0)
        super().reset()
        self._rng = random.Random(self._seed)
        self.extractor.reset()
        self._booster = self._initial_booster
        self._initial_trained = self._initial_booster is not None

        self._fast_map.clear()
        self._fast_head = None
        self._fast_tail = None
        self._fast_hand = None
        self._fast_bytes = 0

        self._slow_sizes.clear()
        self._slow_bytes = 0
        self._slow_keys.clear()
        self._slow_pos.clear()
        self._lazy_pool.clear()

        self._ph.reset()
        self._res_keys.clear()
        self._res_sizes.clear()

        self.ml_inference_calls = 0
        self.fast_path_hits = 0
        self.slow_path_hits = 0
        self.fast_path_rejects = 0
        self.slow_path_promotions = 0
        self.slow_path_evictions = 0

    # --- Fast Path SIEVE helpers ---

    def _fast_usage(self) -> int:
        return len(self._fast_map) if self.capacity_mode == "count" else self._fast_bytes

    def _slow_usage(self) -> int:
        return len(self._slow_sizes) if self.capacity_mode == "count" else self._slow_bytes

    def _fast_insert_head(self, node: _SNode) -> None:
        node.prev = None
        node.next = self._fast_head
        if self._fast_head is not None:
            self._fast_head.prev = node
        else:
            self._fast_tail = node
        self._fast_head = node
        self._fast_map[node.key] = node
        self._fast_bytes += node.size
        self._record_insert(node.key, node.size)

    def _fast_remove_node(self, node: _SNode) -> None:
        if node.prev is not None:
            node.prev.next = node.next
        else:
            self._fast_head = node.next
        if node.next is not None:
            node.next.prev = node.prev
        else:
            self._fast_tail = node.prev
        node.prev = None
        node.next = None
        del self._fast_map[node.key]
        self._fast_bytes -= node.size
        self._record_remove(node.key)

    def _slow_has_room(self, size: int) -> bool:
        if self.capacity_mode == "count":
            return len(self._slow_sizes) < self._slow_cap
        return self._slow_bytes + size <= self._slow_cap

    def _fast_evict_one(self, timestamp: int) -> None:
        """Scan SIEVE hand: promote survivors (reused in fast-path OR CMS freq>=2 OR slow not full); drop cold 1-hit wonders!"""
        o = self._fast_hand if self._fast_hand is not None else self._fast_tail
        if o is None:
            return
        while o is not None and o.visited:
            o.visited = False
            next_o = o.prev if o.prev is not None else self._fast_tail
            pkey, psize = o.key, o.size
            self._fast_hand = next_o if next_o is not o else None
            self._fast_remove_node(o)
            self._promote_to_slow(pkey, psize, timestamp)
            self.slow_path_promotions += 1
            return

        # Candidate was not hit inside the tiny SIEVE window.
        # Check O(1) Aging Count-Min Sketch: promote if seen before (freq >= 2)
        # or if slow path still has unused capacity. Otherwise drop 1-hit scan noise in O(1)!
        self._fast_hand = o.prev if o.prev is not None else self._fast_tail
        ckey, csize = o.key, o.size
        self._fast_remove_node(o)
        if self._fast_hand is o:
            self._fast_hand = None

        cms_freq = self.extractor.cms_long.estimate(ckey)
        if cms_freq >= 2 or self._slow_has_room(csize):
            self._promote_to_slow(ckey, csize, timestamp)
            self.slow_path_promotions += 1
        else:
            self.extractor.on_evict(ckey)
            self.fast_path_rejects += 1
            self.evictions += 1

    # --- Slow Path ML helpers ---

    def _slow_add_key(self, key: int, size: int) -> None:
        if key not in self._slow_pos:
            self._slow_pos[key] = len(self._slow_keys)
            self._slow_keys.append(key)
        self._slow_sizes[key] = size
        self._slow_bytes += size
        self._record_insert(key, size)

    def _slow_remove_key(self, key: int) -> None:
        idx = self._slow_pos.pop(key, None)
        if idx is not None:
            last_idx = len(self._slow_keys) - 1
            last_key = self._slow_keys.pop()
            if idx < last_idx:
                self._slow_keys[idx] = last_key
                self._slow_pos[last_key] = idx
        old_s = self._slow_sizes.pop(key, 0)
        self._slow_bytes -= old_s
        self._lazy_pool.pop(key, None)
        self._record_remove(key)

    def _heuristic_predict(self, X_batch: np.ndarray) -> np.ndarray:
        """Zero-pretrain cold-start analytical score (higher => evict sooner)."""
        # Feature 3 = cms_long freq, Feature 2 = cms_short, Feature 4 = log_delta_1
        freq = np.maximum(X_batch[:, 3] + 0.5 * X_batch[:, 2], 1.0)
        log_delta = X_batch[:, 4]
        return log_delta - np.log1p(freq) * 1.4

    def _slow_evict_one(self, timestamp: int) -> None:
        n = len(self._slow_keys)
        if n == 0:
            return

        pool = self._lazy_pool
        if pool:
            stale = [k for k in pool if k not in self._slow_sizes]
            for sk in stale:
                del pool[sk]

        m = min(self.sample_size_m, n)
        cands = self._rng.sample(self._slow_keys, m) if n > m else self._slow_keys
        X_batch = self.extractor.extract_batch(cands, timestamp, out=self._feat_buf)

        if self._booster is not None:
            self.ml_inference_calls += 1
            preds = self._booster.predict(X_batch, num_threads=1)
        else:
            preds = self._heuristic_predict(X_batch)

        for i in range(len(cands)):
            ck = cands[i]
            p = float(preds[i])
            if p < 0.0:
                p = 0.0
            elif p > 20.0:
                p = 20.0
            dist = math.expm1(p)
            if self.byte_aware:
                dist *= math.log1p(self._slow_sizes.get(ck, 1))
            pool[ck] = float(timestamp) + dist

        if len(pool) > self.pool_size_k:
            top = sorted(pool.items(), key=lambda kv: kv[1], reverse=True)[: self.pool_size_k]
            self._lazy_pool = dict(top)
            pool = self._lazy_pool

        victim = max(pool.items(), key=lambda kv: kv[1])[0]
        self._slow_remove_key(victim)
        self.extractor.on_evict(victim)
        self.slow_path_evictions += 1
        self.evictions += 1

    def _promote_to_slow(self, key: int, size: int, timestamp: int) -> None:
        if size > self._slow_cap and self.capacity_mode == "bytes":
            self.extractor.on_evict(key)
            self.evictions += 1
            return
        while self._slow_keys and (
            (len(self._slow_sizes) >= self._slow_cap)
            if self.capacity_mode == "count"
            else (self._slow_bytes + size > self._slow_cap)
        ):
            self._slow_evict_one(timestamp)
        self._slow_add_key(key, size)

    # --- Online Local Belady Training + Page-Hinkley Drift ---

    def _trigger_online_train(self, timestamp: int) -> None:
        if len(self._res_keys) < 1_000:
            return
        keys_arr = np.asarray(list(self._res_keys), dtype=np.int32)
        sizes_arr = np.asarray(list(self._res_sizes), dtype=np.int64)
        sk_kw = dict(self.sketch_kwargs)
        dist_cap = self.distance_cap
        byte_w = self.byte_aware
        seed = self._seed + timestamp

        def _fit_and_swap() -> None:
            X, y, w = _build_weighted_sketch_dataset(
                keys_arr, sizes_arr, sk_kw, dist_cap, byte_w, seed
            )
            if len(X) < 100:
                return
            dtrain = lgb.Dataset(X, label=y, weight=w, feature_name=FEATURE_NAMES, free_raw_data=True)
            params = {
                "objective": "regression",
                "metric": "l2",
                "learning_rate": 0.09,
                "num_leaves": 23,
                "max_depth": 5,
                "min_child_samples": 15,
                "subsample": 0.85,
                "subsample_freq": 1,
                "colsample_bytree": 0.9,
                "n_jobs": 2,
                "verbose": -1,
                "seed": seed,
            }
            booster = lgb.train(params, dtrain, num_boost_round=40)
            with self._retrain_lock:
                self._booster = booster
                self._lazy_pool.clear()

        self.retrain_events.append(timestamp)
        if self.background_retrain:
            if self._retrain_thread is None or not self._retrain_thread.is_alive():
                self._retrain_thread = threading.Thread(target=_fit_and_swap, daemon=True)
                self._retrain_thread.start()
        else:
            _fit_and_swap()

    def _update_online(self, key: int, size: int, timestamp: int, hit: bool) -> None:
        if not self.online_training:
            return
        self._res_keys.append(key)
        self._res_sizes.append(size)
        if not self._initial_trained and len(self._res_keys) >= self.warmup_samples:
            self._initial_trained = True
            self._trigger_online_train(timestamp)
            return
        if self._initial_trained and self._ph.update(0.0 if hit else 1.0):
            self._trigger_online_train(timestamp)

    # --- Main Request Entry ---

    def access(self, key: int, size: int, timestamp: int) -> bool:
        self.extractor.observe(key, timestamp, size)

        # 1. Fast Path Hit (O(1), zero ML calls)
        node = self._fast_map.get(key)
        if node is not None:
            node.visited = True
            if self.capacity_mode == "bytes" and size != node.size:
                delta = size - node.size
                node.size = size
                self._fast_bytes += delta
                self._update_size(key, size)
                if self._fast_usage() > self._fast_cap:
                    t0 = time.perf_counter()
                    while self._fast_map and self._fast_usage() > self._fast_cap:
                        self._fast_evict_one(timestamp)
                    self.eviction_time_sec += time.perf_counter() - t0
            self.fast_path_hits += 1
            self._update_online(key, size, timestamp, hit=True)
            return True

        # 2. Slow Path Hit (O(1), zero ML calls; drops stale lazy-pool score)
        if key in self._slow_sizes:
            self._lazy_pool.pop(key, None)
            if self.capacity_mode == "bytes" and size != self._slow_sizes[key]:
                delta = size - self._slow_sizes[key]
                self._slow_sizes[key] = size
                self._slow_bytes += delta
                self._update_size(key, size)
                if self._slow_usage() > self._slow_cap:
                    t0 = time.perf_counter()
                    while self._slow_keys and self._slow_usage() > self._slow_cap:
                        self._slow_evict_one(timestamp)
                    self.eviction_time_sec += time.perf_counter() - t0
            self.slow_path_hits += 1
            self._update_online(key, size, timestamp, hit=True)
            return True

        # Reject objects larger than the entire cache
        if self._too_large(size):
            self.extractor.on_evict(key)
            self._update_online(key, size, timestamp, hit=False)
            return False

        # In byte mode, if single object exceeds fast-path slice, insert into slow path directly
        if self.capacity_mode == "bytes" and size > self._fast_cap:
            t0 = time.perf_counter()
            self._promote_to_slow(key, size, timestamp)
            self.eviction_time_sec += time.perf_counter() - t0
            self._update_online(key, size, timestamp, hit=False)
            return False

        # 3. Miss -> admit to Fast Path (SIEVE front-end)
        t0 = time.perf_counter()
        did_evict = False
        while self._fast_map and (
            (len(self._fast_map) >= self._fast_cap)
            if self.capacity_mode == "count"
            else (self._fast_bytes + size > self._fast_cap)
        ):
            did_evict = True
            self._fast_evict_one(timestamp)

        self._fast_insert_head(_SNode(key, size))
        if did_evict:
            self.eviction_time_sec += time.perf_counter() - t0

        self._update_online(key, size, timestamp, hit=False)
        return False
