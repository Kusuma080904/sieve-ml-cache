"""Unit tests for all 3 thesis contributions, W-TinyLFU, and real-world trace loaders."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from cache_sim.drift import ADWINDetector, PageHinkleyDetector
from cache_sim.policies import LeCaRCache, MLGuidedCache, ReuseDistanceModel, WTinyLFUCache
from cache_sim.simulator import run_simulation
from cache_sim.sketches import (
    BloomFilterCascade,
    CountMinSketch,
    SketchedFeatureExtractor,
    build_sketched_training_dataset,
)
from cache_sim.trace_loader import load_csv_trace, load_msr_cambridge_trace, load_wikimedia_trace
from cache_sim.workloads import generate_zipf_trace


def test_cms_counts_and_aging() -> None:
    cms = CountMinSketch(width=256, depth=4, decay_interval=1_000)
    for _ in range(10):
        cms.increment(42)
    est = cms.estimate(42)
    assert est >= 10  # CMS never underestimates before aging
    cms.decay()
    assert cms.estimate(42) == est // 2
    assert cms.memory_bytes == 256 * 4 * 2


def test_bloom_cascade_estimates_recent_delta() -> None:
    bc = BloomFilterCascade(num_slices=8, bits_per_slice=512, epoch_len=50)
    assert bc.query_and_add(7) == (None, 0)
    for i in range(100, 180):
        bc.query_and_add(i)
    delta, hits = bc.query_and_add(7)
    assert delta is not None and delta > 0
    assert hits >= 1


def test_sketched_extractor_drops_evicted_ghosts() -> None:
    ext = SketchedFeatureExtractor(cms_width=256, bloom_bits_per_slice=256)
    for t in range(100):
        ext.observe(t, t, 4096)
    assert len(ext.resident) == 100
    for t in range(100):
        ext.on_evict(t)
    assert len(ext.resident) == 0  # zero ghost dictionary entries retained!
    vec = ext.extract(42, 105)
    assert vec.shape == (12,)
    assert np.all(np.isfinite(vec))


def test_drift_detectors_fire_on_step_change() -> None:
    adwin = ADWINDetector(delta=0.005, block_size=50, min_window=200, cooldown=200)
    ph = PageHinkleyDetector(delta=0.005, threshold=25.0, min_instances=200, cooldown=200)

    adw_fired = False
    ph_fired = False
    for i in range(1_200):
        val = 0.1 if i < 600 else 0.9
        if adwin.update(val):
            adw_fired = True
        if ph.update(val):
            ph_fired = True
    assert adw_fired
    assert ph_fired


def test_wtinylfu_count_and_bytes_modes() -> None:
    tr = generate_zipf_trace(num_requests=2_000, num_objects=200, alpha=0.95, variable_size=False, seed=42)
    m_c = run_simulation(WTinyLFUCache(30, capacity_mode="count"), tr)
    assert 0.3 < m_c.hit_ratio < 1.0

    tr_b = generate_zipf_trace(num_requests=1_500, num_objects=150, alpha=0.9, variable_size=True, seed=42)
    pol_b = WTinyLFUCache(256 * 1024, capacity_mode="bytes")
    m_b = run_simulation(pol_b, tr_b)
    assert pol_b.current_bytes() <= 256 * 1024
    assert 0.0 < m_b.byte_hit_ratio < 1.0


def test_ml_lazy_pool_with_sketches_and_adwin() -> None:
    tr = generate_zipf_trace(num_requests=3_000, num_objects=120, alpha=0.95, variable_size=False, seed=13)
    train_tr, test_tr = tr.split(0.5)
    sk_kw = {"cms_width": 512, "cms_depth": 4, "bloom_slices": 8, "bloom_bits_per_slice": 512}
    X_tr, y_tr = build_sketched_training_dataset(train_tr, sketch_kwargs=sk_kw, max_samples=1_500, seed=13)
    model = ReuseDistanceModel(num_boost_round=15).fit(X_tr, y_tr)

    pol = MLGuidedCache(
        20,
        model=model,
        mode="lazy_pool",
        sample_size=16,
        lazy_sample_m=4,
        use_sketches=True,
        sketch_kwargs=sk_kw,
        drift_detection=True,
        drift_detector="adwin",
        reservoir_size=1_200,
        background_retrain=True,
        seed=13,
    )
    m = run_simulation(pol, test_tr)
    assert m.hit_ratio > 0.35
    assert len(pol.extractor.resident) <= 25  # bounded to live cache, no unbounded ghost dict


def test_real_world_trace_loaders(tmp_path: Path) -> None:
    # Generic CSV
    csv_f = tmp_path / "sample.csv"
    csv_f.write_text("ts,key,size\n1,/a,1024\n2,/b,2048\n3,/a,1024\n", encoding="utf-8")
    tr = load_csv_trace(csv_f)
    assert len(tr) == 3 and tr.num_unique == 2

    # Wikimedia whitespace
    wk_f = tmp_path / "wiki.txt"
    wk_f.write_text("100 url_1 4096\n101 url_2 8192\n102 url_1 4096\n", encoding="utf-8")
    tr_w = load_wikimedia_trace(wk_f)
    assert len(tr_w) == 3 and tr_w.num_unique == 2

    # MSR Cambridge block format
    msr_f = tmp_path / "hm_0.csv"
    msr_f.write_text("1,hm,0,Read,4096,8192,10\n2,hm,0,Write,4096,4096,5\n", encoding="utf-8")
    tr_m = load_msr_cambridge_trace(msr_f, block_size=4096)
    assert len(tr_m) == 3 and tr_m.num_unique == 2


def test_lecar_count_and_bytes_modes() -> None:
    tr = generate_zipf_trace(num_requests=2_000, num_objects=200, alpha=0.95, variable_size=False, seed=42)
    pol = LeCaRCache(30, capacity_mode="count", seed=42)
    m = run_simulation(pol, tr)
    assert 0.3 < m.hit_ratio < 1.0
    assert abs((pol._w_lru + pol._w_lfu) - 1.0) < 1e-6

    tr_b = generate_zipf_trace(num_requests=1_500, num_objects=150, alpha=0.9, variable_size=True, seed=42)
    pol_b = LeCaRCache(256 * 1024, capacity_mode="bytes", seed=42)
    m_b = run_simulation(pol_b, tr_b)
    assert pol_b.current_bytes() <= 256 * 1024
    assert 0.0 < m_b.byte_hit_ratio < 1.0
