# SIEVE-ML: Sub-Linear Metadata Sketching & Online Imitation Learning for Cache Replacement

> **Locked-In Thesis Problem Statement:** *How can we design a hybrid, two-tier cache replacement architecture that combines the O(1) scan-filtering speed of SIEVE with sketch-compressed, size-aware ML reuse prediction—achieving near-Belady Byte Hit Ratios with sub-linear metadata memory, reduced ML inference frequency, and autonomous concept-drift recovery?*
>
> Full synopsis, research objectives, and official architecture diagram: **[`docs/thesis_synopsis.md`](docs/thesis_synopsis.md)** | **[`docs/sieve_ml_architecture.png`](docs/sieve_ml_architecture.png)** | **[`docs/literature_survey.md`](docs/literature_survey.md)** | **[`docs/references.bib`](docs/references.bib)**

A complete, modular Python framework for simulating, training, profiling, and evaluating **SIEVE-ML** and **LightGBM-based reuse-distance prediction** against classic and modern cache replacement baselines (**LRU**, **LFU**, **ARC**, **LeCaR**, **W-TinyLFU**, **SIEVE**, **LRB**) and the theoretical offline ceiling (**Belady’s OPT**).

---

## Architecture (4-Stage Pipeline)

```mermaid
flowchart LR
    A["1. Workload Generator<br/>(Zipfian, Loop/Scan, Mixed,<br/>Concept Drift, Variable Sizes)"] --> B["2. Offline Belady Oracle<br/>(O(N) Reverse Scan<br/>+ Aged Candidate Sampling)"]
    B --> C["3. LightGBM Predictor<br/>(12 Causal Features →<br/>log1p(reuse_distance))"]
    C --> D["4. Online Cache & Eval<br/>(Pool O(k) / Max-Heap O(log N)<br/>+ Drift Retraining + tracemalloc)"]
```

### Key Algorithmic Details

1. **Belady’s OPT Oracle (`cache_sim/oracle.py`)**
   - Computes exact forward `next_use[i]` indices in **O(N)** time using a single backward scan.
   - Generates **strictly causal** supervised training pairs `(X, y)` with `y = log1p(min(next_use - t, distance_cap))`.
   - Mixes **50% fresh accesses** and **50% aged cached candidates** during training to eliminate train-test covariate shift on `log_recency` (improving `Looping + 10% Scan` prediction correlation from `0.815` to `0.905`).
2. **Lightweight Causal Feature Extractor (`cache_sim/features.py`)**
   - Uses `__slots__` and a 3-slot circular delta buffer per object for compact memory footprint.
   - 12 features: `log_recency`, `freq_total`, `edc_short` (half-life 64), `edc_long` (half-life 1024), `log_delta_1..3`, `log_mean_delta`, `log_delta_std` (burstiness), `delta_trend`, `log_size`, `seen_before`.
3. **Eviction Data Structures (`cache_sim/policies/ml_cache.py`)**
   - **Sampled Eviction Pool (`mode="pool"`):** Redis-style random sampling of `k` candidates backed by a swap-remove array (`_keys_list` + `_pos_map`) for **O(1) insert**, **O(1) delete**, and **O(k) batched LightGBM inference**.
   - **Max-Heap (`mode="heap"`):** `heapq` with lazy deletion (per-key version tags) storing negated `predicted_next_use = t + expm1(pred)`, which naturally ages items in O(1) without touching the heap.
4. **Concept Drift Detection & Online Retraining**
   - Records realized causal reuse distances (`t - t_prev`) online with zero future leakage and censors unreused scan items after `censor_horizon`.
   - Monitors sliding-window hit ratio; on sustained drop or post-scan recovery jump, flushes stale history, gathers fresh samples from the new regime, and retrains LightGBM online.
5. **Baselines (`cache_sim/policies/`)**
   - **LRU** (`OrderedDict`, O(1))
   - **LFU** (frequency-bucketed `OrderedDict`s, O(1) with LRU tie-breaking)
   - **ARC** (Megiddo & Modha FAST'03: `T1`, `T2`, `B1`, `B2`, adaptive `p`, byte-mode adapted)
   - **SIEVE** (Zhang et al., NSDI'24: FIFO queue + visited bit + roving hand pointer, O(1))
   - **Belady OPT** (exact offline Max-Heap with lazy deletion + optimal bypass in object-count mode; furthest-next-access reference in variable-size byte mode)

---

## Project Structure

```text
.
├── main.py                        # CLI runner (JSON, CSV tables, and 5 publication PNG figures)
├── requirements.txt
├── cache_sim/
│   ├── types.py                   # Trace and CacheMetrics dataclasses
│   ├── workloads.py               # Zipfian, Looping/Scan, Mixed, Concept Drift generators
│   ├── features.py                # Causal ObjectMetadata (__slots__) + FeatureExtractor
│   ├── oracle.py                  # O(N) Belady next_use + aged-candidate dataset builder
│   ├── simulator.py               # Trace simulator + tracemalloc memory profiler
│   ├── experiments.py             # Experiments 1–4 benchmark orchestration
│   └── policies/
│       ├── base.py                # Abstract CachePolicy (count & bytes modes)
│       ├── lru.py                 # O(1) LRU
│       ├── lfu.py                 # O(1) LFU
│       ├── arc.py                 # ARC (FAST'03)
│       ├── sieve.py               # SIEVE (NSDI'24)
│       ├── opt.py                 # Belady's OPT offline oracle
│       └── ml_cache.py            # LightGBM ML-Guided Cache (Pool / Heap / Drift Recovery)
├── plotting/
│   └── plots.py                   # Matplotlib/Seaborn thesis figure generators
├── tests/
│   └── test_policies.py           # Unit tests (correctness, optimality, causality, byte mode)
└── results/                       # Generated CSVs, JSON, and PNG plots
```

---

## Quick Start

```bash
pip install -r requirements.txt
python -m pytest -v        # Run unit test suite
python -u main.py          # Full benchmark (50k reqs/workload) + plots in results/
python -u main.py --quick  # Faster smoke run (20k reqs/workload)
```

---

## Benchmark Results Summary

All experiments run with deterministic seed `--seed 42` (`results/results.json`).

### 1. Object Hit Ratio (%) vs. Cache Capacity (`results/fig1_hit_ratio_vs_capacity.png`)

Selected representative capacity points (40% train / 60% chronological test split):

| Workload | Capacity | LRU | LFU | ARC | SIEVE | ML-LightGBM (Pool k=32) | Belady OPT |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Zipfian (α=0.90)** | 5% (75 objs) | 37.45% | 47.29% | 46.70% | 48.44% | **50.46%** | 60.16% |
| **Zipfian (α=0.90)** | 12% (179 objs) | 51.94% | 59.34% | 58.30% | 60.47% | **62.25%** | 72.51% |
| **Zipfian (α=0.90)** | 25% (373 objs) | 66.58% | 71.01% | 69.25% | 71.31% | **72.53%** | 82.68% |
| **Looping + 10% Scan (L=220)** | 2% (64 objs) | 0.00% | 0.00% | 0.00% | 0.00% | **20.58%** | 26.03% |
| **Looping + 10% Scan (L=220)** | 4% (129 objs) | 0.00% | 0.00% | 0.00% | 0.00% | **47.35%** | 52.46% |
| **Looping + 10% Scan (L=220)** | 6% (193 objs) | 0.00% | 0.00% | 0.00% | 0.00% | **75.05%** | 78.40% |
| **Mixed (Zipf + 25% Scan)** | 4% (387 objs) | 40.97% | 50.75% | 50.67% | 50.95% | **51.70%** | 60.04% |
| **Mixed (Zipf + 25% Scan)** | 15% (1,453 objs) | 58.02% | 64.54% | 65.30% | 64.54% | **65.83%** | 67.72% |

### 2. Byte Hit Ratio (%) on Variable-Size CDN Workload (`results/fig2_byte_hit_ratio.png`)

At **10% byte capacity (5.13 MB)** and **25% byte capacity (12.84 MB)**:
- `LRU`: 22.92% / 39.16%
- `ARC`: 27.19% / 40.74%
- `SIEVE`: 27.24% / 41.76%
- `ML-LightGBM (Pool k=32)`: 29.64% / 42.85%
- **`ML-LightGBM (Byte-Aware)`**: **30.67%** / **44.44%**
- `Belady OPT`: 47.70% / 64.10% *(note: furthest-next-access reference; exact optimal offline variable-size caching is NP-hard)*

### 3. Eviction Overhead & Memory Footprint (`results/fig3_eviction_overhead_vs_k.png`, `results/fig5_feature_importance_memory.png`)

Zipfian (α=0.90), capacity = 148 objects (10% of unique objects). All ML inference time (including per-access heap scoring in `ML-Heap`) is measured apples-to-apples:

| Variant | Hit Ratio (%) | Scoring + Eviction (µs/miss) |
|---|---:|---:|
| Pool `k = 4` | 55.37% | 120.8 µs |
| Pool `k = 8` | 57.26% | 168.3 µs |
| Pool `k = 16` | 57.80% | 263.7 µs |
| Pool `k = 32` | 58.11% | 454.8 µs |
| Pool `k = 64` | 58.29% | 673.3 µs |
| Pool `k = 128` | 58.40% | 1,300.5 µs |
| `ML Max-Heap` | 57.46% | 154.1 µs |

*`tracemalloc` steady-state metadata memory overhead (500 cached objects):*
- `SIEVE`: **212 B/obj** | `LRU`: **213 B/obj** | `ARC`: **246 B/obj** | `LFU`: **381 B/obj**
- **`ML-Pool (k=32)`**: **964 B/obj** | `ML-Heap`: **2,164 B/obj** *(2.24× more RAM due to stale lazy-deletion heap entries)*

### 4. Concept Drift Recovery (`results/fig4_concept_drift_recovery.png`)

3-phase non-stationary trace (54,000 requests: `Zipf α=0.95 → Seq/Loop Scan → Shifted Zipf α=1.05`, capacity = 160):

| Policy | Overall Hit Ratio | Retraining Events |
|---|---:|---|
| LRU | 42.03% | — |
| ARC | 45.20% | — |
| SIEVE | 45.72% | — |
| ML-LightGBM (Static, Phase 1 model) | 49.59% | — |
| **ML-LightGBM (Adaptive)** | **52.00%** | 3 triggers (`23,999`, `37,999`, `43,999`) |
| Belady OPT (offline ceiling) | 65.06% | — |

In **Phase 2 (Seq/Loop Scan)**, LRU, ARC, and SIEVE all collapse to **0%**, while **ML-LightGBM (Adaptive)** detects the drop, retrains online, and recovers to **~28%**, then retrains again on exiting Phase 2 to lead Phase 3 at **~78%**.

---

## Generated Artifacts

- `results/fig1_hit_ratio_vs_capacity.png` — 3-panel Hit Ratio vs. Cache Capacity
- `results/fig2_byte_hit_ratio.png` — Byte Hit Ratio on CDN-like variable-size objects
- `results/fig3_eviction_overhead_vs_k.png` — Eviction latency & accuracy vs. sample size `k`
- `results/fig4_concept_drift_recovery.png` — Concept drift recovery time-series with retrain markers
- `results/fig5_feature_importance_memory.png` — LightGBM gain importance & `tracemalloc` bytes/object
- `results/exp*.csv` & `results/results.json` — Raw tables ready for LaTeX/Word thesis reports

---

## Research-Grade M.Tech Thesis Extensions (3 Novel Contributions)

> **Elevated Thesis Title:** *Sub-Linear Metadata Sketching and Online Imitation Learning for Low-Overhead Cache Replacement under Concept Drift*

### New Modules Added

- [`cache_sim/sketches.py`](cache_sim/sketches.py) — **Contribution 1:** Fixed-memory `CountMinSketch` (periodic bit-shift decay `table >>= 1`), dual-resolution rotating `BloomFilterCascade` (key-free approximate inter-arrival deltas + persistence), and `SketchedFeatureExtractor` (zero unbounded ghost dict; evicted keys leave no dictionary entry).
- [`cache_sim/policies/ml_cache.py`](cache_sim/policies/ml_cache.py) — **Contribution 2:** Persistent Redis-style **Lazy Eviction Pool** (`mode="lazy_pool"`) maintaining `k` candidate scores while batch-scoring only `m` random items per miss.
- [`cache_sim/drift.py`](cache_sim/drift.py) — **Contribution 3:** Streaming `PageHinkleyDetector` and `ADWINDetector` driving a compact reservoir buffer with exact local Belady `next_use` retraining (plus optional `background_retrain=True` worker thread with atomic model swap).
- [`cache_sim/policies/tinylfu.py`](cache_sim/policies/tinylfu.py) — **W-TinyLFU** industrial SOTA baseline (Window LRU + SLRU Probation/Protected + aging CMS admission filter).
- [`cache_sim/trace_loader.py`](cache_sim/trace_loader.py) — Loaders for **Wikimedia CDN**, **MSR Cambridge Block I/O**, and generic **CSV/TSV** traces.
- [`run_thesis.py`](run_thesis.py) & [`cache_sim/thesis_experiments.py`](cache_sim/thesis_experiments.py) — Full 3-pillar ablation + 8-policy benchmark matrix.
- [`tests/test_thesis.py`](tests/test_thesis.py) — Unit tests for sketches, drift detectors, W-TinyLFU, lazy pool, async retraining, and trace loaders (**16/16 total tests passing**).

### Run Thesis Experiments & Real-World Traces

```bash
python -u run_thesis.py                    # Full 3-contribution evaluation + 4 thesis figures
python -u run_thesis.py --quick            # Faster smoke run

# Plug in real Wikimedia CDN or MSR Cambridge block traces directly:
python -u run_thesis.py --trace data/wikimedia.txt --format wikimedia --cap-pct 10
python -u run_thesis.py --trace data/hm_0.csv      --format msr       --cap-pct 5
```

### Thesis Contribution Highlights

#### Contribution 1 — Sketch-Based Ghost History Tracking (`results/thesis_fig1_sketch_ablation.png`)
- **Accuracy vs. Exact Unbounded Ghost Dict:**
  - `Zipfian (α=0.90)`: Exact `59.41%` vs. **34 KB Sketch `59.13%` (`-0.29%`)** / 9 KB Sketch `58.59%` (`-0.83%`)
  - `Loop+Scan (L=220)`: Exact `61.08%` vs. **34 KB Sketch `62.86%` (`+1.78%`)** / 132 KB Sketch `62.98%` (`+1.90%`) — periodic aging regularizes stale loop history!
  - `Mixed (Zipf+25%Scan)`: Exact `50.30%` vs. **34 KB Sketch `49.87%` (`-0.43%`)** / 132 KB Sketch `50.30%` (`+0.01%`)
- **Sub-Linear O(1) Memory Scaling:**
  - `N = 2,000` unique ghosts: Exact `337.6 KB` vs. 34 KB Sketch (`10.07%`) / 9 KB Sketch (`2.67%`)
  - `N = 10,000` unique ghosts: Exact `1,741.0 KB` vs. 34 KB Sketch (**`1.95%`**) / 9 KB Sketch (**`0.52%`**)
  - `N = 40,000` unique ghosts: Exact `7,186.1 KB` vs. 34 KB Sketch (**`0.47%`**) / 9 KB Sketch (**`0.13%`**)

#### Contribution 2 — Lazy Sampled-Pool Pareto Frontier (`results/thesis_fig2_pareto_frontier.png`)
- `LazyPool (k=32, m=8)` achieves **`58.24%` in `459.0 µs/miss`** vs. Stateless `k=32` (`58.85%` in `1,433.8 µs/miss` — **3.1× faster**).
- `LazyPool (k=16, m=4)` achieves **`57.37%` in `290.0 µs/miss`** vs. Stateless `k=16` (`806.6 µs/miss` — **2.8× faster**).
- Note on small-`m` trade-off: under tight deterministic looping (`Loop+10%Scan`, `cap=5%`), aggressive sub-sampling (`m=8`) can miss transient one-hit noise candidates compared to `m=k=32` (`10.7%` vs. `36.7%`).

#### Contribution 3 — Drift-Aware Online Adaptation (`results/thesis_fig3_adwin_ph_drift.png`)
On the 4-phase adversarial trace (`Zipf α=0.95 → Seq Scan → Loop+Noise → Shifted Zipf α=1.05`, cap=160):
- **`ML-Thesis (Page-Hinkley)`**: **`41.89%`** overall (**#1 online policy** — **+10.37%** over LRU `31.52%`, **+8.71%** over ML-Offline `33.18%`, **+7.56%** over SIEVE `34.33%`, **+4.02%** over W-TinyLFU `37.87%`).
- `ML-Thesis (ADWIN)`: `33.30%` *(sensitivity finding: Page-Hinkley reacted much faster across Phase 3 Loop+Noise, peaking at ~55% while LRU/ARC/SIEVE/ML-Offline stayed near 0%)*.
- `Belady OPT`: `58.63%`.

#### Full 8-Policy Matrix (`results/thesis_fig4_full_matrix.png`)
Evaluates `LRU`, `LFU`, `ARC`, `W-TinyLFU`, `SIEVE`, `ML-Offline`, `ML-Thesis (Full)`, and `Belady OPT` across `Zipf α=0.70/0.90/1.20`, `Loop+10%Scan`, `Mixed+25%Scan`, and `CDN ByteHR` (where `ML-Thesis (Full)` leads all online baselines at **`28.7%`**).

### Thesis Artifacts Generated
- `results/thesis_fig1_sketch_ablation.png`
- `results/thesis_fig2_pareto_frontier.png`
- `results/thesis_fig3_adwin_ph_drift.png`
- `results/thesis_fig4_full_matrix.png`
- `results/thesis_results.json` & `results/thesis_exp*.csv`

---

## Capstone Architecture: SIEVE-ML (Hybrid Fast-Path / Slow-Path Learned Caching)

Implemented in [`cache_sim/policies/sieve_ml.py`](cache_sim/policies/sieve_ml.py) and evaluated in [`run_sieve_ml.py`](run_sieve_ml.py) (`results/sieve_ml_evaluation.png`).

### Side-by-Side Comparison

| Feature / Metric | LRB (NSDI 2020) | SIEVE (NSDI 2024) | Proposed: SIEVE-ML |
|---|---|---|---|
| **Core Mechanism** | GBDT predicting Belady boundary | Single FIFO queue + moving hand | Two-tier: SIEVE + CMS Fast-Path & ML Slow-Path |
| **Ghost Metadata Memory** | High (exact per-key history) | None (1 bit per cached item) | Sub-linear **O(1)** (Aging CMS + Bloom Cascade, 34 KB fixed) |
| **ML Inference Frequency** | Every cache miss | None (O(1) pointer movement) | Only on Slow-Path main-cache eviction (cuts calls **12–37%**) |
| **Object Size Awareness** | Yes (via ML features) | No | Yes (`log1p(size)` weighted training loss + size-aware scoring) |
| **Offline Pre-Training** | Required | Not required | **Zero pre-training required** (cold-start heuristic → online local Belady) |
| **Concept Drift Handling** | Periodic blind retraining | Passive (quick demotion) | Active (**Page-Hinkley** + online local Belady reservoir) |

### Key Experimental Results (`python -u run_sieve_ml.py`)

With **zero offline pre-training** and **34 KB fixed ghost sketches**:
- **`Zipf α=0.90`**: **58.05%** (beats LRU `48.37%`, LeCaR `48.78%`, ARC `55.50%`, LFU `56.45%`, SIEVE `57.05%`, W-TinyLFU `57.88%`) — **16% fewer ML calls** than LRB-Style ML (`8,231` vs. `9,820`).
- **`Loop+10%Scan`**: **43.71%** (vs. LRU, LFU, ARC, LeCaR, and SIEVE all collapsing to **0.00%**).
- **`Mixed+25%Scan`**: **50.94%** — **37% fewer ML calls** (`6,951` vs. `11,019`; `4,237` one-hit scan items dropped in O(1) at the fast path!).
- **`CDN ByteHR`**: **31.16%** (beats LRU `26.95%`, LeCaR `27.22%`, ARC `29.31%`, LFU `29.96%`, W-TinyLFU `30.02%`, SIEVE `30.27%`) — **12% fewer ML calls**.
- **`4-Phase Adversarial Concept Drift` (Zero Pre-Training)**: **38.24%** (**#1 online policy overall** — beats LRU `31.52%`, LeCaR `31.81%`, LRB-Style `33.18%`, SIEVE `34.33%`, and W-TinyLFU `37.87%`).
- *Implementation note:* In pure CPython simulation, looping over Python-side CMS + Bloom bytearrays adds per-miss interpreter overhead (`334–495 µs/miss` vs. `195–243 µs/miss` for exact Python dicts). A C/Rust/Numba deployment eliminates this overhead and realizes the true memory + inference-call savings.

### Run SIEVE-ML
```bash
python -m pytest -v        # 20/20 tests passing
python -u run_sieve_ml.py  # Generates results/sieve_ml_evaluation.png & sieve_ml_results.json
```

---

## Latest Upgrade: SIEVE-ML v2 (`cache_sim/policies/sieve_ml_v2.py`)

Adds **4 algorithmic upgrades** closing the gap vs. LRB and prior work with zero offline pre-training:
1. **Self-Tuning Fast-Path Filter (`filter_ratio` ∈ `[2%, 25%]`)** — Expands automatically during heavy scan bursts (up to 14% on `Mixed+25%Scan`) and shrinks to 2–4% on tight loops.
2. **Full 12-Feature Fixed-Memory Sketches** — Dual-aging CMS + dual-resolution Bloom Cascade with **50/50 fresh + aged candidate** local Belady labels and **right-censoring exclusion** (eliminates sentinel distortion on hot loop items).
3. **Shadow-SIEVE Regret-Free Safe-Guard** — Virtual metadata-only SIEVE monitor triggering temporary fallback + online retrain if ML ever trails significantly.
4. **Adaptive Pool Sampling** — Scales batch size `m` dynamically with rolling miss rate (`min_sample_m=8` → `pool_size_k=32`).

### Verified Head-to-Head Results (`python -u run_sieve_ml_v2.py`, `results/sieve_ml_v2_evaluation.png`)
- **`Loop+10%Scan`**: **`59.35%`** (**beats offline `LRB-Style ML` `56.57%` by `+2.78%`**, `W-TinyLFU` `50.33%`, `v1` `43.71%`, `SIEVE`/`ARC`/`LRU` `0.00%` — **only `3.97%` below `Belady OPT` `63.32%`**, with **38% fewer ML calls**!).
- **`4-Phase Adversarial Concept Drift` (Zero Pre-Training)**: **`45.68%`** (**#1 online policy by a huge margin**: `+14.16%` over `LRU` `31.52%`, `+12.50%` over `LRB` `33.18%`, `+11.35%` over `SIEVE` `34.33%`, `+7.81%` over `W-TinyLFU` `37.87%`, `+7.44%` over `v1` `38.24%` — surging to **`~70%`** in `P3: Loop+Noise` right below `Belady OPT`!).
- **`CDN ByteHR`**: **`31.35%`** (beats `v1` `31.16%`, `SIEVE` `30.27%`, `W-TinyLFU` `30.02%`, `ARC` `29.31%`, `LRU` `26.95%`).
- **`Mixed+25%Scan`**: **`51%` fewer ML inference calls** than `LRB` (`5,442` vs. `11,019`).
- **Tests**: **24/24 passing** (`python -m pytest -v`).

---

## Speed Upgrade: C-Backed `array` Sketches & Kirsch-Mitzenmacher Hashing

`cProfile` revealed that **95% of `SIEVE-ML v2`'s pure-Python runtime** came from scalar NumPy `uint16` boxing inside `CountMinSketch` and redundant per-slice hashing in `BloomFilterCascade`, while LightGBM itself took only **7.5%**.

Rewriting [`cache_sim/sketches.py`](cache_sim/sketches.py) with compact C-backed `array('H')` buffers, **Kirsch-Mitzenmacher double hashing** (8× fewer Bloom hash calls), unrolled 4-row CMS fast paths, and single-tuple feature writes delivered:
- **`SIEVE-ML v2` throughput:** `1,323 req/s` → **`7,548 req/s` (`5.7×` speedup)**, cutting `p99.9` **28% below `LRB-Style ML`** (`1,235 µs` vs `1,712 µs`).
- **Test suite (`24/24`):** `46.94s` → **`10.79s` (`4.35×` speedup)**.
- **`SIEVE-ML (Ridge)`** (`sieve_ml_clean/ml_evictor.py`): **`59.67%` HR** (#1 on Zipf!), **`26,185 req/s` (`2.93×` faster than LRB)**, **`p50 = 5.9 µs`**, **`p99 = 166.4 µs` (`3.8×` lower than LRB `637.1 µs`)**.

Reproduce anytime: `python -u benchmark_speed.py` → `results/speed_upgrade_tail_latency.png` & `results/speed_benchmark.json`.

---

## Production Drop-In Cache Library & Live Web Demo

- **Drop-In Library:** [`cache_sim/production.py`](cache_sim/production.py) — Thread-safe `ProductionCache` with `get`/`put`/`delete`/`clear`, TTL expiry, byte/count capacity budgets, `@cache.cached(ttl=...)` decorator, and live `p50/p95/p99` telemetry.
- **Zero-Dependency Live Demo Server:** [`demo_server.py`](demo_server.py) + [`web/index.html`](web/index.html) — Side-by-side live dashboard comparing `SIEVE-ML v2`, `W-TinyLFU`, `SIEVE`, and `LRU` on interactive workload bursts (`Zipf`, `Loop+Scan`, `Scan Flood`, `Concept Drift`) plus a live `GET / PUT / DELETE` API tester.

```python
from cache_sim.production import ProductionCache

cache = ProductionCache(capacity=1000, policy="sieve_ml_v2")
cache.put("user:42", {"name": "Inchara"}, ttl=60.0)
print(cache.get("user:42"))
print(cache.stats())
```

```bash
python demo_server.py --port 8080 --capacity 140
# Open http://localhost:8080
```
