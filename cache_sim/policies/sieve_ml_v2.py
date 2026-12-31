"""SIEVE-ML v2: Adaptive Two-Tier Learned Cache with Shadow Regret-Free Fallback.

Elevates SIEVE-ML v1 to close the Hit Ratio gap against LRB (NSDI'20) while
preserving fixed O(1) sketch RAM, zero offline pre-training, and SIEVE safety:

Four algorithmic upgrades over v1:
1. Dynamic Fast-Path Partitioning (ARC-inspired adaptive `filter_ratio`):
   - Tracks scan pressure (fraction of misses with CMS freq == 1) and whether
     fast-path-rejected keys return quickly via a tiny bounded rejection ghost.
   - Expands fast-path up to `max_filter_ratio` (0.25) under heavy scan noise;
     shrinks down to `min_filter_ratio` (0.02) on tight loops so ML gets ~98% RAM.
2. Full 12-Feature Fixed-Memory Sketches + Aged-Candidate Local Belady Labels:
   - Uses dual-aging CountMinSketch + dual-resolution BloomFilterCascade (zero
     unbounded ghost dict!) with 50/50 fresh + aged candidate training labels
     to eliminate covariate shift on `log_recency`.
3. Shadow-SIEVE Regret-Free Safe-Guard:
   - Runs a tiny metadata-only virtual SIEVE cache alongside SIEVE-ML v2.
   - If Shadow-SIEVE outperforms the main cache over a rolling window, switches
     temporarily to zero-ML SIEVE eviction and triggers a fresh local Belady
     retrain — guaranteeing worst-case resilience against model failure/drift.
4. Adaptive Pool Sampling (`m` scales with miss rate) + Byte-Weighted Loss:
   - High hit rate (easy regime) -> small `m=8` saves ML CPU.
   - High miss rate (hard loop/drift) -> larger `m=pool_size_k` maximizes precision.
"""

from __future__ import annotations

from collections import OrderedDict, deque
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


class _V2Node:
    __slots__ = ("key", "size", "visited", "prev", "next")

    def __init__(self, key: int, size: int) -> None:
        self.key: int = key
        self.size: int = size
        self.visited: bool = False
        self.prev: Optional[_V2Node] = None
        self.next: Optional[_V2Node] = None


class _ShadowSIEVE:
    """Lightweight metadata-only virtual SIEVE cache for regret-free safe-guarding."""

    def __init__(self, capacity: int, byte_mode: bool = False) -> None:
        self.capacity = max(1, int(capacity))
        self.byte_mode = byte_mode
        self._map: Dict[int, _V2Node] = {}
        self._head: Optional[_V2Node] = None
        self._tail: Optional[_V2Node] = None
        self._hand: Optional[_V2Node] = None
        self._bytes = 0

    def reset(self) -> None:
        self._map.clear()
        self._head = None
        self._tail = None
        self._hand = None
        self._bytes = 0

    def _remove(self, node: _V2Node) -> None:
        if node.prev is not None:
            node.prev.next = node.next
        else:
            self._head = node.next
        if node.next is not None:
            node.next.prev = node.prev
        else:
            self._tail = node.prev
        del self._map[node.key]
        self._bytes -= node.size

    def _evict_one(self) -> None:
        o = self._hand if self._hand is not None else self._tail
        while o is not None and o.visited:
            o.visited = False
            o = o.prev if o.prev is not None else self._tail
        if o is None:
            return
        self._hand = o.prev if o.prev is not None else self._tail
        self._remove(o)
        if self._hand is o:
            self._hand = None

    def access(self, key: int, size: int) -> bool:
        node = self._map.get(key)
        if node is not None:
            node.visited = True
            if self.byte_mode and size != node.size:
                self._bytes += size - node.size
                node.size = size
                while self._bytes > self.capacity and self._map:
                    self._evict_one()
            return True
        if self.byte_mode and size > self.capacity:
            return False
        while self._map and (
            (len(self._map) >= self.capacity) if not self.byte_mode else (self._bytes + size > self.capacity)
        ):
            self._evict_one()
        new_n = _V2Node(key, size)
        new_n.next = self._head
        if self._head is not None:
            self._head.prev = new_n
        else:
            self._tail = new_n
        self._head = new_n
        self._map[key] = new_n
        self._bytes += size
        return False


def _build_v2_dataset(
    keys: np.ndarray,
    sizes: np.ndarray,
    sketch_kwargs: dict,
    distance_cap: int,
    byte_weighted: bool,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact local Belady (X, y, w) with 50/50 fresh + aged candidate sampling."""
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

    kl = keys.tolist()
    sl = sizes.tolist()
    nl = next_use.tolist()

    # Exclude right-end censored region (last ~15% of window) so still-hot loop items
    # are never mislabeled with artificial sentinel distance `n + 1 - t`.
    label_end = max(1, int(n * 0.85))
    sentinel = n + 1

    row = 0
    for t in range(n):
        k, s, nxt = kl[t], sl[t], nl[t]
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

        if t >= label_end:
            continue

        # Fresh sample (keep only genuinely observed reuse or early cold misses)
        if nxt <= n or t < int(n * 0.5):
            sk_ext.extract_into(k, t, X, row)
            raw_d = (nxt - t) if nxt <= n else distance_cap
            y[row] = math.log1p(min(raw_d, distance_cap))
            w[row] = math.log1p(s) if byte_weighted else 1.0
            row += 1

        # Aged candidate sample (matches eviction-pool age > 0 distribution)
        if recent_pool:
            cand = recent_pool[int(rng.integers(0, len(recent_pool)))]
            cnxt = live_next[cand]
            if cnxt <= n or t < int(n * 0.5):
                raw_d = (cnxt - t) if cnxt <= n else distance_cap
                dist = max(0, min(raw_d, distance_cap))
                sk_ext.extract_into(cand, t, X, row)
                y[row] = math.log1p(dist)
                cm = sk_ext.resident.get(cand)
                cs = cm.size if cm is not None else 4096
                w[row] = math.log1p(cs) if byte_weighted else 1.0
                row += 1

    return X[:row], y[:row], w[:row]


class SIEVEMLv2Cache(CachePolicy):
    """Adaptive Two-Tier SIEVE-ML v2 with Shadow Regret-Free Safe-Guard."""

    def __init__(
        self,
        capacity: int,
        capacity_mode: str = "count",
        init_filter_ratio: float = 0.08,
        min_filter_ratio: float = 0.02,
        max_filter_ratio: float = 0.25,
        pool_size_k: int = 32,
        min_sample_m: int = 8,
        sketch_kwargs: Optional[dict] = None,
        byte_aware: bool = False,
        warmup_samples: int = 2_500,
        reservoir_size: int = 4_000,
        shadow_window: int = 1_000,
        regret_margin: float = 0.06,
        ph_delta: float = 0.005,
        ph_threshold: float = 35.0,
        drift_cooldown: int = 3_000,
        distance_cap: int = 30_000,
        enable_shadow_guard: bool = True,
        background_retrain: bool = False,
        seed: int = 42,
        name: str = "SIEVE-ML v2",
    ) -> None:
        super().__init__(capacity=capacity, capacity_mode=capacity_mode, name=name)
        self.init_filter_ratio = float(init_filter_ratio)
        self.min_filter_ratio = float(min_filter_ratio)
        self.max_filter_ratio = float(max_filter_ratio)
        self.filter_ratio = float(init_filter_ratio)
        self._update_tier_caps()

        self.pool_size_k = int(pool_size_k)
        self.min_sample_m = int(min_sample_m)
        self.byte_aware = bool(byte_aware or capacity_mode == "bytes")
        self.warmup_samples = int(warmup_samples)
        self.reservoir_size = int(reservoir_size)
        self.shadow_window = int(shadow_window)
        self.regret_margin = float(regret_margin)
        self.drift_cooldown = int(drift_cooldown)
        self.distance_cap = int(distance_cap)
        self.enable_shadow_guard = bool(enable_shadow_guard)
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
        self._booster: Optional[lgb.Booster] = None
        self._initial_trained = False

        # Fast-path SIEVE queue + tiny bounded ghost set (for dynamic filter sizing)
        self._fast_map: Dict[int, _V2Node] = {}
        self._fast_head: Optional[_V2Node] = None
        self._fast_tail: Optional[_V2Node] = None
        self._fast_hand: Optional[_V2Node] = None
        self._fast_bytes = 0
        self._rej_ghost_cap = max(32, min(256, capacity if capacity_mode == "count" else 256))
        self._rej_ghost: OrderedDict[int, None] = OrderedDict()

        # Slow-path ML main cache (swap-remove array + persistent lazy pool)
        self._slow_sizes: Dict[int, int] = {}
        self._slow_bytes = 0
        self._slow_keys: List[int] = []
        self._slow_pos: Dict[int, int] = {}
        self._lazy_pool: Dict[int, float] = {}
        # SIEVE FIFO fallback queue pointer over slow keys when in shadow fallback
        self._slow_visited: Dict[int, bool] = {}
        self._slow_order: Deque[int] = deque()
        self._feat_buf = np.empty((max(self.pool_size_k, 1), NUM_FEATURES), dtype=np.float32)

        # Online drift + shadow regret guard
        self._ph = PageHinkleyDetector(delta=ph_delta, threshold=ph_threshold, cooldown=drift_cooldown)
        self._shadow = _ShadowSIEVE(capacity=capacity, byte_mode=(capacity_mode == "bytes"))
        self._res_keys: Deque[int] = deque(maxlen=self.reservoir_size)
        self._res_sizes: Deque[int] = deque(maxlen=self.reservoir_size)
        self._retrain_lock = threading.Lock()
        self._retrain_thread: Optional[threading.Thread] = None

        self._win_n = 0
        self._win_hits = 0
        self._win_shadow_hits = 0
        self._win_rej_hits = 0
        self._win_cold_misses = 0
        self._win_misses = 0
        self._rolling_miss_rate = 0.5
        self._fallback_mode = False
        self._fallback_windows_left = 0
        self._last_retrain_t = -self.drift_cooldown

        # Telemetry
        self.ml_inference_calls = 0
        self.fast_path_hits = 0
        self.slow_path_hits = 0
        self.fast_path_rejects = 0
        self.slow_path_promotions = 0
        self.fallback_evictions = 0
        self.filter_ratio_history: List[float] = []

    def _update_tier_caps(self) -> None:
        self._fast_cap = max(1, int(round(self.capacity * self.filter_ratio)))
        self._slow_cap = max(1, self.capacity - self._fast_cap)

    def reset(self) -> None:
        if self._retrain_thread is not None and self._retrain_thread.is_alive():
            self._retrain_thread.join(timeout=5.0)
        super().reset()
        self._rng = random.Random(self._seed)
        self.filter_ratio = self.init_filter_ratio
        self._update_tier_caps()
        self.extractor.reset()
        self._booster = None
        self._initial_trained = False

        self._fast_map.clear()
        self._fast_head = None
        self._fast_tail = None
        self._fast_hand = None
        self._fast_bytes = 0
        self._rej_ghost.clear()

        self._slow_sizes.clear()
        self._slow_bytes = 0
        self._slow_keys.clear()
        self._slow_pos.clear()
        self._lazy_pool.clear()
        self._slow_visited.clear()
        self._slow_order.clear()

        self._ph.reset()
        self._shadow.reset()
        self._res_keys.clear()
        self._res_sizes.clear()

        self._win_n = 0
        self._win_hits = 0
        self._win_shadow_hits = 0
        self._win_rej_hits = 0
        self._win_cold_misses = 0
        self._win_misses = 0
        self._rolling_miss_rate = 0.5
        self._fallback_mode = False
        self._fallback_windows_left = 0
        self._last_retrain_t = -self.drift_cooldown

        self.ml_inference_calls = 0
        self.fast_path_hits = 0
        self.slow_path_hits = 0
        self.fast_path_rejects = 0
        self.slow_path_promotions = 0
        self.fallback_evictions = 0
        self.filter_ratio_history.clear()

    # --- Fast Path Helpers ---

    def _fast_usage(self) -> int:
        return len(self._fast_map) if self.capacity_mode == "count" else self._fast_bytes

    def _slow_usage(self) -> int:
        return len(self._slow_sizes) if self.capacity_mode == "count" else self._slow_bytes

    def _slow_has_room(self, size: int) -> bool:
        if self.capacity_mode == "count":
            return len(self._slow_sizes) < self._slow_cap
        return self._slow_bytes + size <= self._slow_cap

    def _fast_insert_head(self, node: _V2Node) -> None:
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

    def _fast_remove_node(self, node: _V2Node) -> None:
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

    def _record_reject_ghost(self, key: int) -> None:
        if key in self._rej_ghost:
            self._rej_ghost.move_to_end(key)
        else:
            self._rej_ghost[key] = None
            while len(self._rej_ghost) > self._rej_ghost_cap:
                self._rej_ghost.popitem(last=False)

    def _fast_evict_one(self, timestamp: int) -> None:
        o = self._fast_hand if self._fast_hand is not None else self._fast_tail
        if o is None:
            return
        if o.visited:
            o.visited = False
            next_o = o.prev if o.prev is not None else self._fast_tail
            pkey, psize = o.key, o.size
            self._fast_hand = next_o if next_o is not o else None
            self._fast_remove_node(o)
            self._promote_to_slow(pkey, psize, timestamp)
            self.slow_path_promotions += 1
            return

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
            self._record_reject_ghost(ckey)
            self.extractor.on_evict(ckey)
            self.fast_path_rejects += 1
            self.evictions += 1

    # --- Slow Path Helpers ---

    def _slow_add(self, key: int, size: int) -> None:
        if key not in self._slow_pos:
            self._slow_pos[key] = len(self._slow_keys)
            self._slow_keys.append(key)
        self._slow_sizes[key] = size
        self._slow_bytes += size
        self._slow_visited[key] = False
        self._slow_order.append(key)
        self._record_insert(key, size)

    def _slow_remove(self, key: int) -> None:
        idx = self._slow_pos.pop(key, None)
        if idx is not None:
            last_k = self._slow_keys.pop()
            if idx < len(self._slow_keys):
                self._slow_keys[idx] = last_k
                self._slow_pos[last_k] = idx
        self._slow_bytes -= self._slow_sizes.pop(key, 0)
        self._slow_visited.pop(key, None)
        self._lazy_pool.pop(key, None)
        self._record_remove(key)

    def _slow_evict_sieve_fallback(self) -> None:
        """Zero-ML O(1) SIEVE eviction used when Shadow Regret Guard activates."""
        while self._slow_order:
            cand = self._slow_order.popleft()
            if cand not in self._slow_sizes:
                continue
            if self._slow_visited.get(cand, False):
                self._slow_visited[cand] = False
                self._slow_order.append(cand)
                continue
            self._slow_remove(cand)
            self.extractor.on_evict(cand)
            self.fallback_evictions += 1
            self.evictions += 1
            return
        # Defensive fallback
        if self._slow_keys:
            victim = self._slow_keys[-1]
            self._slow_remove(victim)
            self.extractor.on_evict(victim)
            self.fallback_evictions += 1
            self.evictions += 1

    def _heuristic_predict(self, X_batch: np.ndarray) -> np.ndarray:
        freq = np.maximum(X_batch[:, 3] + 0.5 * X_batch[:, 2], 1.0)
        return X_batch[:, 4] - np.log1p(freq) * 1.4

    def _adaptive_sample_m(self) -> int:
        """Scale batch sample size `m` smoothly with rolling miss rate."""
        if self._rolling_miss_rate >= 0.45:
            return self.pool_size_k
        if self._rolling_miss_rate >= 0.25:
            return max(self.min_sample_m, self.pool_size_k // 2)
        return self.min_sample_m

    def _slow_evict_one(self, timestamp: int) -> None:
        if not self._slow_keys:
            return

        if self._fallback_mode:
            self._slow_evict_sieve_fallback()
            return

        pool = self._lazy_pool
        if pool:
            stale = [k for k in pool if k not in self._slow_sizes]
            for sk in stale:
                del pool[sk]

        n = len(self._slow_keys)
        m = min(self._adaptive_sample_m(), n)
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
        self._slow_remove(victim)
        self.extractor.on_evict(victim)
        self.evictions += 1

    def _promote_to_slow(self, key: int, size: int, timestamp: int) -> None:
        if self.capacity_mode == "bytes" and size > self._slow_cap:
            self.extractor.on_evict(key)
            self.evictions += 1
            return
        while self._slow_keys and not self._slow_has_room(size):
            self._slow_evict_one(timestamp)
        self._slow_add(key, size)

    # --- Online Local Belady Training + Adaptive Control Plane ---

    def _trigger_online_train(self, timestamp: int) -> None:
        if len(self._res_keys) < 1_000:
            return
        keys_arr = np.asarray(list(self._res_keys), dtype=np.int64)
        sizes_arr = np.asarray(list(self._res_sizes), dtype=np.int64)
        sk_kw = dict(self.sketch_kwargs)
        dist_cap = self.distance_cap
        byte_w = self.byte_aware
        seed = self._seed + timestamp

        def _fit_and_swap() -> None:
            X, y, w = _build_v2_dataset(keys_arr, sizes_arr, sk_kw, dist_cap, byte_w, seed)
            if len(X) < 100:
                return
            dtrain = lgb.Dataset(X, label=y, weight=w, feature_name=FEATURE_NAMES, free_raw_data=True)
            params = {
                "objective": "regression",
                "metric": "l2",
                "learning_rate": 0.08,
                "num_leaves": 31,
                "max_depth": 7,
                "min_child_samples": 10,
                "subsample": 0.85,
                "subsample_freq": 1,
                "colsample_bytree": 0.9,
                "n_jobs": 2,
                "verbose": -1,
                "seed": seed,
            }
            booster = lgb.train(params, dtrain, num_boost_round=65)
            with self._retrain_lock:
                self._booster = booster
                self._lazy_pool.clear()

        self.retrain_events.append(timestamp)
        self._last_retrain_t = timestamp
        if self.background_retrain:
            if self._retrain_thread is None or not self._retrain_thread.is_alive():
                self._retrain_thread = threading.Thread(target=_fit_and_swap, daemon=True)
                self._retrain_thread.start()
        else:
            _fit_and_swap()

    def _update_control_plane(self, key: int, size: int, timestamp: int, hit: bool, is_cold: bool) -> None:
        self._res_keys.append(key)
        self._res_sizes.append(size)
        shadow_hit = self._shadow.access(key, size)

        self._win_n += 1
        if hit:
            self._win_hits += 1
        else:
            self._win_misses += 1
            if is_cold:
                self._win_cold_misses += 1
            if key in self._rej_ghost:
                self._win_rej_hits += 1
        if shadow_hit:
            self._win_shadow_hits += 1

        # Cold-start online training (zero offline pre-training!)
        if not self._initial_trained and len(self._res_keys) >= self.warmup_samples:
            self._initial_trained = True
            self._trigger_online_train(timestamp)

        # Page-Hinkley drift trigger
        if self._initial_trained and self._ph.update(0.0 if hit else 1.0):
            if (timestamp - self._last_retrain_t) >= self.drift_cooldown:
                self._trigger_online_train(timestamp)

        if self._win_n < self.shadow_window:
            return

        hr = self._win_hits / self._win_n
        sh_hr = self._win_shadow_hits / self._win_n
        scan_rate = self._win_cold_misses / max(1, self._win_misses)
        rej_rate = self._win_rej_hits / max(1, self._win_misses)
        self._rolling_miss_rate = 0.5 * self._rolling_miss_rate + 0.5 * (1.0 - hr)

        # 1) Dynamic Fast-Path Sizing (ARC-inspired)
        if rej_rate >= 0.08:
            # Too many prematurely rejected recurrent items (e.g. tight loop) -> shrink filter!
            self.filter_ratio = max(self.min_filter_ratio, self.filter_ratio - 0.03)
        elif scan_rate >= 0.45 and rej_rate < 0.03:
            # Heavy one-hit scan pollution -> grow fast path to shield ML slow path!
            self.filter_ratio = min(self.max_filter_ratio, self.filter_ratio + 0.03)
        elif hr >= 0.50:
            # Healthy steady working set -> keep filter compact so ML controls ~94% capacity
            self.filter_ratio = max(0.04, self.filter_ratio - 0.01)
        self._update_tier_caps()
        self.filter_ratio_history.append(self.filter_ratio)

        # 2) Shadow-SIEVE Regret-Free Safe-Guard
        if self.enable_shadow_guard and self._initial_trained:
            if self._fallback_mode:
                self._fallback_windows_left -= 1
                if self._fallback_windows_left <= 0:
                    self._fallback_mode = False
            elif (sh_hr - hr) >= self.regret_margin:
                self._fallback_mode = True
                self._fallback_windows_left = 1
                if (timestamp - self._last_retrain_t) >= self.drift_cooldown:
                    self._trigger_online_train(timestamp)

        self._win_n = 0
        self._win_hits = 0
        self._win_shadow_hits = 0
        self._win_rej_hits = 0
        self._win_cold_misses = 0
        self._win_misses = 0

    # --- Main Request Entry ---

    def access(self, key: int, size: int, timestamp: int) -> bool:
        self.extractor.observe(key, timestamp, size)

        # 1. Fast-Path Hit (O(1), zero ML)
        node = self._fast_map.get(key)
        if node is not None:
            node.visited = True
            if self.capacity_mode == "bytes" and size != node.size:
                self._fast_bytes += size - node.size
                node.size = size
                self._update_size(key, size)
                while self._fast_map and self._fast_usage() > self._fast_cap:
                    self._fast_evict_one(timestamp)
            self.fast_path_hits += 1
            self._update_control_plane(key, size, timestamp, hit=True, is_cold=False)
            return True

        # 2. Slow-Path Hit (O(1), zero ML)
        if key in self._slow_sizes:
            self._slow_visited[key] = True
            self._lazy_pool.pop(key, None)
            if self.capacity_mode == "bytes" and size != self._slow_sizes[key]:
                self._slow_bytes += size - self._slow_sizes[key]
                self._slow_sizes[key] = size
                self._update_size(key, size)
                while self._slow_keys and self._slow_usage() > self._slow_cap:
                    self._slow_evict_one(timestamp)
            self.slow_path_hits += 1
            self._update_control_plane(key, size, timestamp, hit=True, is_cold=False)
            return True

        # Miss handling
        is_cold = self.extractor.cms_long.estimate(key) <= 1
        if self._too_large(size):
            self.extractor.on_evict(key)
            self._update_control_plane(key, size, timestamp, hit=False, is_cold=is_cold)
            return False

        if self.capacity_mode == "bytes" and size > self._fast_cap:
            t0 = time.perf_counter()
            self._promote_to_slow(key, size, timestamp)
            self.eviction_time_sec += time.perf_counter() - t0
            self._update_control_plane(key, size, timestamp, hit=False, is_cold=is_cold)
            return False

        t0 = time.perf_counter()
        did_evict = False
        while self._fast_map and (
            (len(self._fast_map) >= self._fast_cap)
            if self.capacity_mode == "count"
            else (self._fast_bytes + size > self._fast_cap)
        ):
            did_evict = True
            self._fast_evict_one(timestamp)

        self._fast_insert_head(_V2Node(key, size))
        if did_evict:
            self.eviction_time_sec += time.perf_counter() - t0

        self._update_control_plane(key, size, timestamp, hit=False, is_cold=is_cold)
        return False
