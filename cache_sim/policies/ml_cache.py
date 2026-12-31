"""ML-Guided Cache Eviction policy approximating Belady's OPT via LightGBM.

Key algorithmic & systems features:
1. Log-scaled forward reuse-distance regression using LightGBM Booster (fast raw C API).
2. Two eviction data structures:
   - mode="pool": Redis-style Sampled Eviction Pool of size k backed by a swap-remove
     array (`_keys_list` + `_pos_map`) for TRUE O(1) insert/delete and O(k) batch inference.
   - mode="heap": Max-Heap (`heapq`) with lazy deletion (version tags) storing negated
     predicted *next-use timestamp* = t + expm1(pred), which ages items automatically.
3. Optional causal Concept Drift Detection & Online Retraining:
   - Collects realized reuse distances (t - t_prev) online with zero future leakage.
   - Also censors long-unreused pending items (e.g., sequential scans) to `distance_cap`.
   - Monitors sliding-window hit ratio and retrains LightGBM when a sustained drop occurs.
"""

from __future__ import annotations

from collections import deque
import heapq
import math
import random
import threading
import time
from typing import Deque, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score

from ..drift import ADWINDetector, PageHinkleyDetector
from ..features import FEATURE_NAMES, FeatureExtractor, NUM_FEATURES
from ..oracle import build_training_dataset
from ..sketches import SketchedFeatureExtractor, build_sketched_training_dataset
from ..types import Trace
from .base import CachePolicy


class ReuseDistanceModel:
    """Wrapper around LightGBM Booster predicting log1p(reuse_distance)."""

    DEFAULT_PARAMS = {
        "objective": "regression",
        "metric": "l2",
        "learning_rate": 0.08,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 20,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.9,
        "n_jobs": 4,
        "verbose": -1,
        "seed": 42,
    }

    def __init__(
        self,
        num_boost_round: int = 60,
        params: Optional[dict] = None,
    ) -> None:
        self.num_boost_round = num_boost_round
        self.params = dict(self.DEFAULT_PARAMS)
        if params:
            self.params.update(params)
        self.booster: Optional[lgb.Booster] = None
        self.train_metrics: Dict[str, float] = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ReuseDistanceModel":
        """Train a LightGBM Booster on (X, y) where y = log1p(reuse_distance)."""
        if len(X) == 0:
            raise ValueError("Cannot train ReuseDistanceModel on empty dataset.")
        dtrain = lgb.Dataset(X, label=y, feature_name=FEATURE_NAMES, free_raw_data=False)
        self.booster = lgb.train(
            self.params,
            dtrain,
            num_boost_round=self.num_boost_round,
        )
        return self

    def fit_from_trace(
        self,
        trace: Trace,
        distance_cap: Optional[int] = None,
        subsample_rate: float = 1.0,
        max_samples: int = 60_000,
        seed: int = 42,
    ) -> "ReuseDistanceModel":
        """Generate Belady OPT labels offline from `trace` and train the model."""
        X, y = build_training_dataset(
            trace,
            distance_cap=distance_cap,
            subsample_rate=subsample_rate,
            max_samples=max_samples,
            seed=seed,
        )
        self.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict log1p(reuse_distance) for a batch of feature vectors."""
        if self.booster is None:
            raise RuntimeError("Model has not been trained yet.")
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return self.booster.predict(X, num_threads=1)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Compute MAE, RMSE, R^2, and Spearman-like ranking correlation on log targets."""
        preds = self.predict(X)
        mae = float(mean_absolute_error(y, preds))
        rmse = float(np.sqrt(np.mean((y - preds) ** 2)))
        r2 = float(r2_score(y, preds)) if len(y) > 1 else 0.0
        # Fast Pearson correlation on log distances
        if np.std(preds) > 1e-9 and np.std(y) > 1e-9:
            corr = float(np.corrcoef(y, preds)[0, 1])
        else:
            corr = 0.0
        return {"mae": mae, "rmse": rmse, "r2": r2, "corr": corr}

    def feature_importance(self) -> Dict[str, float]:
        """Return gain-based feature importance keyed by feature name."""
        if self.booster is None:
            return {}
        gains = self.booster.feature_importance(importance_type="gain")
        total = float(np.sum(gains)) or 1.0
        return {name: float(g) / total for name, g in zip(FEATURE_NAMES, gains)}


class MLGuidedCache(CachePolicy):
    """Online ML-Guided Cache policy using LightGBM reuse-distance prediction.

    Parameters:
        capacity: Cache capacity (objects or bytes depending on `capacity_mode`).
        model: Pre-trained `ReuseDistanceModel`.
        mode: Eviction data structure ("pool" or "heap").
        sample_size: Candidate sample size k for mode="pool".
        capacity_mode: "count" or "bytes".
        byte_aware_scoring: In byte-capacity mode, optionally normalize eviction score
            by object size (higher reuse_distance * size gets evicted first, similar
            to GDSF / LRB-byte).
        drift_detection: Enable sliding-window concept drift detection + online retraining.
        drift_window: Window size (requests) for computing live hit ratio.
        drift_drop_threshold: Relative/absolute hit ratio drop triggering retraining.
        drift_patience: Consecutive degraded windows required before retraining.
        drift_cooldown: Minimum requests between consecutive retraining events.
        online_buffer_size: Max recent causal samples kept for online retraining.
        censor_horizon: Time after which an unreused pending key is labeled as cold.
        distance_cap: Upper cap for reuse distances during online retraining.
        seed: Random seed for reproducible pool sampling.
    """

    def __init__(
        self,
        capacity: int,
        model: ReuseDistanceModel,
        mode: str = "pool",
        sample_size: int = 32,
        lazy_sample_m: int = 4,
        use_sketches: bool = False,
        sketch_kwargs: Optional[dict] = None,
        capacity_mode: str = "count",
        byte_aware_scoring: bool = False,
        drift_detection: bool = False,
        drift_detector: str = "window",
        drift_window: int = 1_000,
        drift_drop_threshold: float = 0.10,
        drift_patience: int = 2,
        drift_cooldown: int = 4_000,
        reservoir_size: int = 4_000,
        background_retrain: bool = False,
        online_buffer_size: int = 12_000,
        censor_horizon: int = 4_000,
        distance_cap: int = 40_000,
        seed: int = 42,
        name: Optional[str] = None,
    ) -> None:
        if mode not in ("pool", "lazy_pool", "heap"):
            raise ValueError("mode must be 'pool', 'lazy_pool', or 'heap'.")
        if drift_detector not in ("window", "adwin", "page_hinkley"):
            raise ValueError("drift_detector must be 'window', 'adwin', or 'page_hinkley'.")
        if sample_size <= 0 or lazy_sample_m <= 0:
            raise ValueError("sample_size and lazy_sample_m must be positive.")
        if name is None:
            if mode == "heap":
                name = "ML-LightGBM (Heap)"
            elif mode == "lazy_pool":
                name = f"ML-LazyPool (k={sample_size},m={lazy_sample_m})"
            else:
                name = f"ML-LightGBM (Pool k={sample_size})"
        super().__init__(capacity=capacity, capacity_mode=capacity_mode, name=name)

        self.model = model
        self.mode = mode
        self.sample_size = int(sample_size)
        self.lazy_sample_m = int(lazy_sample_m)
        self.use_sketches = use_sketches
        self.sketch_kwargs = dict(sketch_kwargs) if sketch_kwargs else {}
        self.byte_aware_scoring = byte_aware_scoring
        self._seed = seed
        self._rng = random.Random(seed)
        if use_sketches:
            self.extractor = SketchedFeatureExtractor(**self.sketch_kwargs)
        else:
            self.extractor = FeatureExtractor()

        # Swap-remove array for O(1) insert, O(1) delete, O(k) random sampling
        self._keys_list: List[int] = []
        self._pos_map: Dict[int, int] = {}

        # Persistent bounded eviction pool for mode="lazy_pool": key -> predicted_next_use
        self._lazy_pool: Dict[int, float] = {}

        # Max-heap state for mode="heap": (-predicted_next_use, version, key)
        self._heap: List[Tuple[float, int, int]] = []
        self._versions: Dict[int, int] = {}

        # Reusable batch feature buffer (avoids per-miss numpy allocation)
        buf_rows = max(sample_size, lazy_sample_m, 1)
        self._feat_buf = np.empty((buf_rows, NUM_FEATURES), dtype=np.float32)

        # Concept drift & online causal retraining state
        self.drift_detection = drift_detection
        self.drift_detector_type = drift_detector
        self.drift_window = drift_window
        self.drift_drop_threshold = drift_drop_threshold
        self.drift_patience = drift_patience
        self.drift_cooldown = drift_cooldown
        self.reservoir_size = int(reservoir_size)
        self.background_retrain = background_retrain
        self.online_buffer_size = online_buffer_size
        self.censor_horizon = censor_horizon
        self.distance_cap = distance_cap

        self._adwin = ADWINDetector(cooldown=drift_cooldown) if drift_detector == "adwin" else None
        self._ph = PageHinkleyDetector(cooldown=drift_cooldown) if drift_detector == "page_hinkley" else None
        self._reservoir_keys: Deque[int] = deque(maxlen=self.reservoir_size)
        self._reservoir_sizes: Deque[int] = deque(maxlen=self.reservoir_size)
        self._retrain_lock = threading.Lock()
        self._retrain_thread: Optional[threading.Thread] = None

        self._window_hits = 0
        self._window_count = 0
        self._baseline_hr: Optional[float] = None
        self._bad_windows = 0
        self._last_retrain_t = -drift_cooldown
        self._recent_X: Deque[np.ndarray] = deque(maxlen=online_buffer_size)
        self._recent_y: Deque[float] = deque(maxlen=online_buffer_size)
        self._pending: Dict[int, Tuple[int, np.ndarray]] = {}
        self._pending_order: Deque[Tuple[int, int]] = deque()  # (timestamp, key)
        self._in_shift_recovery = False
        self._shift_retrain_pending = False

    def reset(self) -> None:
        if self._retrain_thread is not None and self._retrain_thread.is_alive():
            self._retrain_thread.join(timeout=5.0)
        super().reset()
        self._rng = random.Random(self._seed)
        self.extractor.reset()
        self._keys_list.clear()
        self._pos_map.clear()
        self._lazy_pool.clear()
        self._heap.clear()
        self._versions.clear()

        if self._adwin is not None:
            self._adwin.reset()
        if self._ph is not None:
            self._ph.reset()
        self._reservoir_keys.clear()
        self._reservoir_sizes.clear()

        self._window_hits = 0
        self._window_count = 0
        self._baseline_hr = None
        self._bad_windows = 0
        self._last_retrain_t = -self.drift_cooldown
        self._recent_X.clear()
        self._recent_y.clear()
        self._pending.clear()
        self._pending_order.clear()
        self._in_shift_recovery = False
        self._shift_retrain_pending = False

    def _add_key_to_pool(self, key: int) -> None:
        if key not in self._pos_map:
            self._pos_map[key] = len(self._keys_list)
            self._keys_list.append(key)

    def _remove_key_from_pool(self, key: int) -> None:
        idx = self._pos_map.pop(key, None)
        if idx is None:
            return
        last_idx = len(self._keys_list) - 1
        last_key = self._keys_list.pop()
        if idx < last_idx:
            self._keys_list[idx] = last_key
            self._pos_map[last_key] = idx

    def _score_single(self, key: int, timestamp: int) -> float:
        """Predict next-use timestamp for heap mode (higher => evict sooner)."""
        self.extractor.extract_into(key, timestamp, self._feat_buf, 0)
        pred_log = float(self.model.predict(self._feat_buf[:1])[0])
        if pred_log < 0.0:
            pred_log = 0.0
        elif pred_log > 20.0:
            pred_log = 20.0
        pred_dist = math.expm1(pred_log)
        if self.byte_aware_scoring:
            # Blend predicted distance with log object size so huge cold objects go first
            obj_size = self.sizes.get(key, 1)
            pred_dist *= math.log1p(obj_size)
        return float(timestamp) + pred_dist

    def _push_heap(self, key: int, timestamp: int) -> None:
        score = self._score_single(key, timestamp)
        ver = self._versions.get(key, 0) + 1
        self._versions[key] = ver
        heapq.heappush(self._heap, (-score, ver, key))

    def _select_victim_pool(self, timestamp: int) -> Optional[int]:
        n = len(self._keys_list)
        if n == 0:
            return None
        k = self.sample_size
        if n <= k:
            candidates = self._keys_list
        else:
            # O(k) random sampling without replacement using Fisher-Yates index draw
            candidates = self._rng.sample(self._keys_list, k)

        X_batch = self.extractor.extract_batch(candidates, timestamp, out=self._feat_buf)
        preds = self.model.predict(X_batch)

        if self.byte_aware_scoring:
            best_idx = 0
            best_score = -1.0
            for i in range(len(candidates)):
                p = float(preds[i])
                if p < 0.0:
                    p = 0.0
                s = p * math.log1p(self.sizes.get(candidates[i], 1))
                if s > best_score:
                    best_score = s
                    best_idx = i
            return candidates[best_idx]

        best_idx = int(np.argmax(preds))
        return candidates[best_idx]

    def _select_victim_lazy_pool(self, timestamp: int) -> Optional[int]:
        """Persistent Redis-style eviction pool of size k with lazy m-item batch scoring.

        On each miss:
          1. Prune stale entries from `_lazy_pool` (keys evicted or re-accessed).
          2. Sample only `m = lazy_sample_m` random keys from the cache.
          3. Vectorized LightGBM prediction on just those `m` candidates.
          4. Merge into `_lazy_pool`, retaining the top `k = sample_size` highest
             predicted next-use candidates.
          5. Evict the single highest predicted next-use key from `_lazy_pool`.
        """
        n = len(self._keys_list)
        if n == 0:
            return None

        # Prune any key no longer cached
        pool = self._lazy_pool
        if pool:
            stale = [k for k in pool if k not in self.sizes]
            for sk in stale:
                del pool[sk]

        m = min(self.lazy_sample_m, n)
        candidates = self._rng.sample(self._keys_list, m) if n > m else self._keys_list
        X_batch = self.extractor.extract_batch(candidates, timestamp, out=self._feat_buf)
        preds = self.model.predict(X_batch)

        for i in range(len(candidates)):
            ck = candidates[i]
            p = float(preds[i])
            if p < 0.0:
                p = 0.0
            elif p > 20.0:
                p = 20.0
            score = float(timestamp) + math.expm1(p)
            if self.byte_aware_scoring:
                score = float(timestamp) + math.expm1(p) * math.log1p(self.sizes.get(ck, 1))
            pool[ck] = score

        # Keep pool bounded to size k = sample_size (highest predicted next-use scores)
        k = self.sample_size
        if len(pool) > k:
            # Drop lowest-score (safest-to-keep) candidates
            ordered = sorted(pool.items(), key=lambda kv: kv[1], reverse=True)[:k]
            self._lazy_pool = dict(ordered)
            pool = self._lazy_pool

        if not pool:
            return candidates[0]
        victim = max(pool.items(), key=lambda kv: kv[1])[0]
        del pool[victim]
        return victim

    def _select_victim_heap(self) -> Optional[int]:
        while self._heap:
            _, ver, key = heapq.heappop(self._heap)
            if key in self.sizes and self._versions.get(key) == ver:
                return key
        return None

    def _evict_one(self, timestamp: int) -> None:
        if self.mode == "pool":
            victim = self._select_victim_pool(timestamp)
            if victim is None:
                return
            self._remove_key_from_pool(victim)
        elif self.mode == "lazy_pool":
            victim = self._select_victim_lazy_pool(timestamp)
            if victim is None:
                return
            self._remove_key_from_pool(victim)
        else:
            victim = self._select_victim_heap()
            if victim is None:
                return
        self._record_remove(victim)
        if self.use_sketches:
            self.extractor.on_evict(victim)
        self.evictions += 1

    def _retrain_from_reservoir(self, timestamp: int) -> None:
        """Compute exact local Belady reuse distances on recent reservoir and swap model."""
        if len(self._reservoir_keys) < 1_000:
            return
        local_trace = Trace(
            keys=np.asarray(list(self._reservoir_keys), dtype=np.int32),
            sizes=np.asarray(list(self._reservoir_sizes), dtype=np.int64),
            name="online_reservoir",
        )
        use_sk = self.use_sketches
        sk_kw = dict(self.sketch_kwargs)
        dist_cap = self.distance_cap
        seed = self._seed + timestamp

        def _fit_and_swap() -> None:
            if use_sk:
                X_arr, y_arr = build_sketched_training_dataset(
                    local_trace,
                    sketch_kwargs=sk_kw,
                    distance_cap=dist_cap,
                    max_samples=len(local_trace),
                    seed=seed,
                )
            else:
                X_arr, y_arr = build_training_dataset(
                    local_trace,
                    distance_cap=dist_cap,
                    max_samples=len(local_trace),
                    seed=seed,
                )
            if len(X_arr) < 100:
                return
            new_model = ReuseDistanceModel(
                num_boost_round=40,
                params={
                    "num_leaves": 23,
                    "max_depth": 5,
                    "learning_rate": 0.1,
                    "min_child_samples": 15,
                    "n_jobs": 2,
                },
            )
            new_model.fit(X_arr, y_arr)
            with self._retrain_lock:
                self.model = new_model
                self._lazy_pool.clear()
                if self.mode == "heap":
                    self._heap.clear()
                    for ck in list(self.sizes.keys()):
                        self._push_heap(ck, timestamp)

        self.retrain_events.append(timestamp)
        self._last_retrain_t = timestamp
        if self.background_retrain:
            if self._retrain_thread is None or not self._retrain_thread.is_alive():
                self._retrain_thread = threading.Thread(target=_fit_and_swap, daemon=True)
                self._retrain_thread.start()
        else:
            _fit_and_swap()

    def _update_online_learning(self, key: int, size: int, timestamp: int, hit: bool) -> None:
        """Record causal history / reservoir and trigger drift adaptation."""
        if self.drift_detector_type in ("adwin", "page_hinkley"):
            self._reservoir_keys.append(key)
            self._reservoir_sizes.append(size)
            miss_val = 0.0 if hit else 1.0
            detector = self._adwin if self.drift_detector_type == "adwin" else self._ph
            if detector is not None and detector.update(miss_val):
                self._retrain_from_reservoir(timestamp)
            return

        # Default sliding-window detector with realized + censored reuse distances
        prev = self._pending.get(key)
        if prev is not None:
            t_prev, feat_prev = prev
            realized = min(timestamp - t_prev, self.distance_cap)
            self._recent_X.append(feat_prev)
            self._recent_y.append(math.log1p(realized))

        feat_now = self.extractor.extract(key, timestamp).copy()
        self._pending[key] = (timestamp, feat_now)
        self._pending_order.append((timestamp, key))

        cutoff = timestamp - self.censor_horizon
        censor_label = math.log1p(self.distance_cap)
        while self._pending_order and self._pending_order[0][0] <= cutoff:
            t_old, k_old = self._pending_order.popleft()
            rec = self._pending.get(k_old)
            if rec is not None and rec[0] == t_old:
                self._recent_X.append(rec[1])
                self._recent_y.append(censor_label)
                del self._pending[k_old]

        self._window_count += 1
        if hit:
            self._window_hits += 1
        if self._window_count < self.drift_window:
            return

        hr = self._window_hits / self._window_count
        self._window_hits = 0
        self._window_count = 0

        if self._baseline_hr is None:
            self._baseline_hr = hr
            return

        drop = self._baseline_hr - hr
        jump = hr - self._baseline_hr
        cooldown_ok = (timestamp - self._last_retrain_t) >= self.drift_cooldown
        if drop >= self.drift_drop_threshold and cooldown_ok:
            self._bad_windows += 1
            if self._bad_windows >= self.drift_patience and len(self._recent_X) >= 1_500:
                self._recent_X.clear()
                self._recent_y.clear()
                self._in_shift_recovery = True
                self._shift_retrain_pending = True
                self._last_retrain_t = timestamp - self.drift_cooldown
                self._bad_windows = 0
                self._baseline_hr = hr
                return
        elif jump >= 0.10 and self._in_shift_recovery and cooldown_ok:
            self._recent_X.clear()
            self._recent_y.clear()
            self._in_shift_recovery = False
            self._shift_retrain_pending = True
            self._baseline_hr = hr
            return
        else:
            self._bad_windows = 0
            self._baseline_hr = 0.75 * self._baseline_hr + 0.25 * hr

        if self._shift_retrain_pending and len(self._recent_X) >= 1_500:
            self._shift_retrain_pending = False
            self._retrain_online(timestamp, new_hr=hr)

    def _retrain_online(self, timestamp: int, new_hr: float) -> None:
        X_arr = np.vstack(list(self._recent_X)).astype(np.float32)
        y_arr = np.asarray(list(self._recent_y), dtype=np.float32)
        # Keep model lightweight so online retraining completes in ~100-200ms
        new_model = ReuseDistanceModel(
            num_boost_round=40,
            params={
                "num_leaves": 23,
                "max_depth": 5,
                "learning_rate": 0.1,
                "min_child_samples": 15,
            },
        )
        new_model.fit(X_arr, y_arr)
        self.model = new_model
        self.retrain_events.append(timestamp)
        self._last_retrain_t = timestamp
        self._bad_windows = 0
        self._baseline_hr = new_hr

        # Refresh heap priorities if operating in heap mode
        if self.mode == "heap":
            self._heap.clear()
            for k in list(self.sizes.keys()):
                self._push_heap(k, timestamp)

    def access(self, key: int, size: int, timestamp: int) -> bool:
        self.extractor.observe(key, timestamp, size)

        if key in self.sizes:
            if self.mode == "lazy_pool":
                # Item was just re-accessed; remove stale eviction candidacy
                self._lazy_pool.pop(key, None)
            elif self.mode == "heap":
                t0 = time.perf_counter()
                self._push_heap(key, timestamp)
                self.eviction_time_sec += time.perf_counter() - t0
            if self.capacity_mode == "bytes" and size != self.sizes[key]:
                self._update_size(key, size)
                if self.used_bytes > self.capacity:
                    t0 = time.perf_counter()
                    while self.used_bytes > self.capacity and self.sizes:
                        self._evict_one(timestamp)
                    self.eviction_time_sec += time.perf_counter() - t0
            if self.drift_detection:
                self._update_online_learning(key, size, timestamp, hit=True)
            return True

        if self._too_large(size):
            if self.use_sketches:
                self.extractor.on_evict(key)
            if self.drift_detection:
                self._update_online_learning(key, size, timestamp, hit=False)
            return False

        t0 = time.perf_counter()
        did_score_or_evict = False
        if not self._has_room(size):
            did_score_or_evict = True
            while not self._has_room(size) and self.sizes:
                self._evict_one(timestamp)

        self._record_insert(key, size)
        if self.mode in ("pool", "lazy_pool"):
            self._add_key_to_pool(key)
        else:
            did_score_or_evict = True
            self._push_heap(key, timestamp)
        if did_score_or_evict:
            self.eviction_time_sec += time.perf_counter() - t0

        if self.drift_detection:
            self._update_online_learning(key, size, timestamp, hit=False)
        return False
