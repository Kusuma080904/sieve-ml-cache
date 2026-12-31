# SIEVE-ML: Sub-Linear Metadata Sketching & Online Imitation Learning for Cache Replacement

> **Problem Statement:** *How can we design a hybrid, two-tier cache replacement architecture that combines the O(1) scan-filtering speed of SIEVE with sketch-compressed, size-aware ML reuse prediction—achieving near-Belady Byte Hit Ratios with sub-linear metadata memory, reduced ML inference frequency, and autonomous concept-drift recovery?*

A modular Python framework implementing, benchmarking, and profiling **SIEVE-ML (v1 & adaptive v2)** and **LightGBM-based reuse-distance prediction** against classic and modern cache replacement baselines (**LRU**, **LFU**, **ARC**, **LeCaR**, **W-TinyLFU**, **SIEVE**, **LRB-Style ML**) and the theoretical offline ceiling (**Belady’s OPT**).

---

## Project Structure

```text
sieve-ml-cache/
├── main.py                        # Core benchmark suite (fig1–fig5 + CSV/JSON)
├── run_thesis.py                  # 3-contribution thesis suite + real-world trace CLI
├── run_sieve_ml.py                # SIEVE-ML v1 vs. all 8 cited baselines
├── run_sieve_ml_v2.py             # Adaptive SIEVE-ML v2 vs. v1, LRB & baselines
├── benchmark_speed.py             # Throughput & p50/p95/p99/p99.9 tail-latency benchmark
├── requirements.txt
├── cache_sim/
│   ├── __init__.py
│   ├── types.py                   # Trace and CacheMetrics dataclasses
│   ├── workloads.py               # Zipfian, Looping/Scan, Mixed, Concept Drift generators
│   ├── trace_loader.py            # Wikimedia CDN, MSR Cambridge & CSV/TSV loaders
│   ├── features.py                # Exact causal ObjectMetadata (__slots__) + FeatureExtractor
│   ├── sketches.py                # C-backed array('H') Aging CMS + Bloom Filter Cascade (O(1) RAM)
│   ├── drift.py                   # Page-Hinkley and ADWIN streaming drift detectors
│   ├── oracle.py                  # O(N) Belady next_use + aged-candidate dataset builder
│   ├── simulator.py               # Trace simulator + tracemalloc memory profiler
│   ├── experiments.py             # Experiments 1–4 orchestration
│   ├── thesis_experiments.py      # 3-contribution ablation & 8-policy matrix
│   └── policies/
│       ├── __init__.py
│       ├── base.py                # Abstract CachePolicy (count & bytes modes)
│       ├── lru.py                 # O(1) LRU
│       ├── lfu.py                 # O(1) LFU
│       ├── arc.py                 # ARC (FAST'03)
│       ├── sieve.py               # SIEVE (NSDI'24)
│       ├── tinylfu.py             # W-TinyLFU (ACM TOS'17)
│       ├── lecar.py               # LeCaR (HotStorage'18)
│       ├── opt.py                 # Belady's OPT offline oracle
│       ├── ml_cache.py            # LightGBM ML Cache (Pool / Lazy Pool / Heap / Drift)
│       ├── sieve_ml.py            # Two-tier SIEVE-ML v1 (zero pre-training)
│       └── sieve_ml_v2.py         # Adaptive SIEVE-ML v2 (dynamic filter + shadow guard)
├── sieve_ml_clean/                # Clean standalone 4-file architecture walkthrough
│   ├── oracle_and_traces.py       # Synthetic/real loaders + O(N) Belady OPT
│   ├── sketches.py                # Aging uint16 CMS + rotating Bloom Filter
│   ├── fast_path_sieve.py         # O(1) SIEVE front-end filter
│   ├── ml_evictor.py              # HybridSIEVEML (closed-form Ridge / LightGBM + Page-Hinkley)
│   └── run_killer_graphs.py       # Generates killer1–killer4 defense figures
├── plotting/
│   ├── __init__.py
│   ├── plots.py                   # Core figures (fig1–fig5)
│   └── thesis_plots.py            # Contribution figures (thesis_fig1–thesis_fig4)
├── data/
│   ├── README.md                  # Official Wikimedia CDN & MSR Cambridge download guide
│   ├── sample_wikimedia.txt       # 10k-req format smoke-test trace
│   └── sample_msr.csv             # 10k-req format smoke-test trace
├── tests/
│   ├── test_policies.py           # LRU/LFU/ARC/SIEVE/OPT/ML correctness & optimality
│   ├── test_thesis.py             # Sketches, ADWIN/PH, W-TinyLFU, LeCaR, trace loaders
│   ├── test_sieve_ml.py           # SIEVE-ML v1 cold-start, bytes & drift tests
│   └── test_sieve_ml_v2.py        # SIEVE-ML v2 adaptive filter & shadow-guard tests
└── results/                       # Generated PNG plots, CSV tables, and JSON summaries
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Run unit test suite (24/24 tests passing)
python -m pytest -v

# 2. Run benchmarks & generate figures in results/
python -u main.py
python -u run_thesis.py
python -u run_sieve_ml.py
python -u run_sieve_ml_v2.py
python -u benchmark_speed.py
python -u sieve_ml_clean/run_killer_graphs.py

# 3. Run on a real-world Wikimedia CDN or MSR Cambridge block trace
python -u run_thesis.py --trace data/wikimedia.txt --format wikimedia --cap-pct 10 --max-requests 100000
python -u run_thesis.py --trace data/hm_0.csv      --format msr       --cap-pct 5  --max-requests 100000
```

---

## Key Verified Results

### 1. Sub-Linear Ghost Metadata (`results/thesis_fig1_sketch_ablation.png`, `results/killer2_memory_vs_trace_len.png`)
- **RAM savings:** Fixed **40 KB** Aging CMS + Bloom Cascade vs. **22.9 MB** exact ghost dictionary at 400k requests (**99.83% RAM saved**).
- **Accuracy vs. exact unbounded ghost dict:** Fixed **34 KB** sketch is within **−0.29%** (`Zipf α=0.90`), **−0.43%** (`Mixed+25%Scan`), and **+1.78%** (`Loop+Scan`, outperforming exact dicts via aging regularization).

### 2. SIEVE-ML v1 & Adaptive v2 vs. All Baselines (`results/sieve_ml_v2_evaluation.png`)

Zero offline pre-training, 34 KB fixed sketches (`seed=42`):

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

- **`Loop+10%Scan`:** `SIEVE-ML v2` hits **59.35%**, beating offline `LRB-Style ML` (**56.57%**) by **+2.78%** with **38% fewer ML calls**.
- **`Mixed+25%Scan`:** `SIEVE-ML v2` cuts ML inference calls by **51%** (`5,442` vs. `11,019`).
- **4-Phase Adversarial Concept Drift (`Zipf → Seq Scan → Loop+Noise → Shifted Zipf`):** `SIEVE-ML v2` leads all online policies at **45.68%** overall (`+14.16%` over `LRU` 31.52%, `+12.50%` over static `LRB` 33.18%, `+11.35%` over `SIEVE` 34.33%, `+7.81%` over `W-TinyLFU` 37.87%).

### 3. Speed & Tail Latency (`results/speed_upgrade_tail_latency.png`, `results/killer3_latency_throughput.png`)
Rewriting `cache_sim/sketches.py` with C-backed `array('H')` buffers and **Kirsch-Mitzenmacher double hashing** delivered:
- **`SIEVE-ML v2`:** `1,323` → **7,548 req/s (5.7× speedup)**; `p99.9` latency **28% lower** than `LRB-Style ML` (`1,235 µs` vs. `1,712 µs`).
- **`SIEVE-ML (Ridge)`:** **59.67% HR** (#1 on Zipf), **26,185 req/s (2.93× faster than LRB)**, **`p50 = 5.9 µs`**, **`p99 = 166.4 µs`** (**3.8× lower** than LRB `637.1 µs`).
- **Lazy Pool Pareto Frontier (`results/thesis_fig2_pareto_frontier.png`):** `LazyPool (k=32, m=8)` achieves **58.24%** in **459 µs/miss** vs. stateless `k=32` at **1,434 µs/miss** (**3.1× faster**).
