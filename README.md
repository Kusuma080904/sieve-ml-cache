# SIEVE-ML: Sub-Linear Metadata Sketching & Online Imitation Learning for Cache Replacement

> **Problem Statement:** *How can we design a hybrid, two-tier cache replacement architecture that combines the O(1) scan-filtering speed of SIEVE with sketch-compressed, size-aware ML reuse prediction—achieving near-Belady Byte Hit Ratios with sub-linear metadata memory, reduced ML inference frequency, and autonomous concept-drift recovery?*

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
3. **Sub-Linear Ghost Sketches (`cache_sim/sketches.py`)**
   - Replaces unbounded evicted-key dicts with a fixed-memory Aging `CountMinSketch` (periodic bit-shift decay) and dual-resolution rotating `BloomFilterCascade`.
4. **Eviction Data Structures (`cache_sim/policies/ml_cache.py`)**
   - **Sampled Eviction Pool (`mode="pool"` / `"lazy_pool"`):** Redis-style random sampling of `k` candidates backed by a swap-remove array for **O(1) insert**, **O(1) delete**, and **O(k) batched LightGBM inference**.
   - **Max-Heap (`mode="heap"`):** `heapq` with lazy deletion (per-key version tags) storing negated `predicted_next_use = t + expm1(pred)`, which naturally ages items in O(1) without touching the heap.
5. **Concept Drift Detection & Online Retraining**
   - Monitors rolling miss rate via sliding-window, **Page-Hinkley**, or **ADWIN** detectors (`cache_sim/drift.py`).
   - Computes exact local Belady reuse distances on a compact recent reservoir and retrains online with zero future leakage.
6. **Baselines (`cache_sim/policies/`)**
   - **LRU** (`OrderedDict`, O(1))
   - **LFU** (frequency-bucketed `OrderedDict`s, O(1) with LRU tie-breaking)
   - **ARC** (Megiddo & Modha FAST'03: `T1`, `T2`, `B1`, `B2`, adaptive `p`, byte-mode adapted)
   - **W-TinyLFU** (Einziger et al., ACM TOS'17: Window LRU + SLRU + aging CMS admission filter)
   - **SIEVE** (Zhang et al., NSDI'24: FIFO queue + visited bit + roving hand pointer, O(1))
   - **LeCaR** (Vietri et al., HotStorage'18: online regret minimization blending LRU & LFU)
   - **Belady OPT** (exact offline Max-Heap with lazy deletion + optimal bypass in count mode; furthest-next-access reference in variable-size byte mode)

---

## Quick Start

```bash
pip install -r requirements.txt
python -m pytest -v        # Run unit test suite
python -u main.py          # Full benchmark (50k reqs/workload) + plots in results/
python -u main.py --quick  # Faster smoke run (20k reqs/workload)
python -u run_thesis.py    # 3-contribution thesis experiments + plots
python -u run_sieve_ml_v2.py  # Adaptive SIEVE-ML v2 head-to-head benchmark
```

---

## Benchmark Results Summary

All experiments run with deterministic seed `--seed 42` (`results/results.json`).

### 1. Object Hit Ratio (%) vs. Cache Capacity (`results/fig1_hit_ratio_vs_capacity.png`)

![Hit Ratio vs Cache Capacity](results/fig1_hit_ratio_vs_capacity.png)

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

## Latest Upgrade: SIEVE-ML v2 (`cache_sim/policies/sieve_ml_v2.py`)

Adds **4 algorithmic upgrades** closing the gap vs. LRB and prior work with zero offline pre-training:
1. **Self-Tuning Fast-Path Filter (`filter_ratio` ∈ `[2%, 25%]`)** — Expands automatically during heavy scan bursts (up to 14% on `Mixed+25%Scan`) and shrinks to 2–4% on tight loops.
2. **Full 12-Feature Fixed-Memory Sketches** — Dual-aging CMS + dual-resolution Bloom Cascade with **50/50 fresh + aged candidate** local Belady labels and **right-censoring exclusion** (eliminates sentinel distortion on hot loop items).
3. **Shadow-SIEVE Regret-Free Safe-Guard** — Virtual metadata-only SIEVE monitor triggering temporary fallback + online retrain if ML ever trails significantly.
4. **Adaptive Pool Sampling** — Scales batch size `m` dynamically with rolling miss rate (`min_sample_m=8` → `pool_size_k=32`).

### Verified Head-to-Head Results (`python -u run_sieve_ml_v2.py`, `results/sieve_ml_v2_evaluation.png`)

![SIEVE-ML v2 Evaluation](results/sieve_ml_v2_evaluation.png)

![Ghost Metadata Memory vs Trace Length](results/killer2_memory_vs_trace_len.png)

| Policy | Zipf α=0.90 | Loop+10%Scan | Mixed+25%Scan | CDN ByteHR |
|---|---:|---:|---:|---:|
| LRU | 48.37% | 0.00% | 43.70% | 26.95% |
| LFU | 56.45% | 0.00% | 54.20% | 29.96% |
| ARC | 55.50% | 0.00% | 54.17% | 29.31% |
| LeCaR | 48.78% | 0.00% | 44.48% | 27.22% |
| W-TinyLFU | 57.88% | 50.33% | 54.07% | 30.02% |
| SIEVE | 57.05% | 0.00% | 54.21% | 30.27% |
| LRB-Style ML (offline exact) | 59.08% | 56.57% | 54.09% | 33.12% |
| **SIEVE-ML v1** | **58.05%** | 43.71% | 50.94% | 31.16% |
| **SIEVE-ML v2 (adaptive)** | 56.60% | **59.35%** | 49.71% | **31.35%** |
| Belady OPT (ceiling) | 69.45% | 63.32% | 62.52% | 52.74% |

- **`Loop+10%Scan`:** **`59.35%`** (**beats offline `LRB-Style ML` `56.57%` by `+2.78%`**, `W-TinyLFU` `50.33%`, `v1` `43.71%`, `SIEVE`/`ARC`/`LRU` `0.00%` — **only `3.97%` below `Belady OPT` `63.32%`**, with **38% fewer ML calls**!).
- **`4-Phase Adversarial Concept Drift` (Zero Pre-Training):** **`45.68%`** (**#1 online policy**: `+14.16%` over `LRU` `31.52%`, `+12.50%` over `LRB` `33.18%`, `+11.35%` over `SIEVE` `34.33%`, `+7.81%` over `W-TinyLFU` `37.87%`, `+7.44%` over `v1` `38.24%`).
- **`CDN ByteHR`:** **`31.35%`** (beats `v1` `31.16%`, `SIEVE` `30.27%`, `W-TinyLFU` `30.02%`, `ARC` `29.31%`, `LRU` `26.95%`).
- **`Mixed+25%Scan`:** **`51%` fewer ML inference calls** than `LRB` (`5,442` vs. `11,019`).
