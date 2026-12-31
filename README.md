# SIEVE-ML: Sub-Linear Metadata Sketching & Online Imitation Learning for Cache Replacement

A modular Python framework implementing, benchmarking, and profiling **SIEVE-ML (v1 & adaptive v2)** and **LightGBM-based reuse-distance prediction** against classic and modern cache replacement baselines (**LRU**, **LFU**, **ARC**, **LeCaR**, **W-TinyLFU**, **SIEVE**, **LRB-Style ML**) and the theoretical offline ceiling (**Belady’s OPT**).

---

## Project Structure

```text
sieve-ml-cache/
├── main.py                        # Core benchmark suite (fig1–fig5 + CSV/JSON)
├── run_thesis.py                  # 3-pillar ablation suite + real-world trace CLI
├── run_sieve_ml.py                # SIEVE-ML v1 vs. all 8 baselines
├── run_sieve_ml_v2.py             # Adaptive SIEVE-ML v2 vs. v1, LRB & baselines
├── benchmark_speed.py             # Throughput & p50/p95/p99/p99.9 latency benchmark
├── requirements.txt
├── cache_sim/
│   ├── __init__.py
│   ├── types.py                   # Trace and CacheMetrics dataclasses
│   ├── workloads.py               # Zipfian, Looping/Scan, Mixed, Concept Drift generators
│   ├── trace_loader.py            # Wikimedia CDN, MSR Cambridge & CSV/TSV loaders
│   ├── features.py                # Exact causal ObjectMetadata (__slots__) + FeatureExtractor
│   ├── sketches.py                # Aging CMS + Bloom Filter Cascade (O(1) RAM)
│   ├── drift.py                   # Page-Hinkley and ADWIN streaming drift detectors
│   ├── oracle.py                  # O(N) Belady next_use + aged-candidate dataset builder
│   ├── simulator.py               # Trace simulator + tracemalloc memory profiler
│   ├── experiments.py             # Experiments 1–4 orchestration
│   ├── thesis_experiments.py      # Sketch, Pareto, drift & 8-policy matrix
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
├── sieve_ml_clean/                # Standalone 4-file architecture walkthrough
│   ├── oracle_and_traces.py
│   ├── sketches.py
│   ├── fast_path_sieve.py
│   ├── ml_evictor.py
│   └── run_killer_graphs.py
├── plotting/
│   ├── __init__.py
│   ├── plots.py
│   └── thesis_plots.py
├── data/
│   ├── README.md                  # Official Wikimedia CDN & MSR Cambridge links
│   ├── sample_wikimedia.txt       # 10k-req format smoke-test trace
│   └── sample_msr.csv             # 10k-req format smoke-test trace
├── tests/
│   ├── test_policies.py
│   ├── test_thesis.py
│   ├── test_sieve_ml.py
│   └── test_sieve_ml_v2.py
└── results/                       # Generated PNG plots, CSV tables, and JSON outputs
```

---

## Quick Start

```bash
pip install -r requirements.txt

# Run unit tests (24/24 passing)
python -m pytest -v

# Run benchmarks
python -u main.py
python -u run_thesis.py
python -u run_sieve_ml_v2.py
python -u sieve_ml_clean/run_killer_graphs.py

# Run on real Wikimedia CDN or MSR Cambridge block traces
python -u run_thesis.py --trace data/wikimedia.txt --format wikimedia --cap-pct 10 --max-requests 100000
python -u run_thesis.py --trace data/hm_0.csv      --format msr       --cap-pct 5  --max-requests 100000
```

---

## Benchmark Summary (`seed=42`)

| Policy | Zipf α=0.90 | Loop+10%Scan | Mixed+25%Scan | CDN ByteHR | 4-Phase Drift |
|---|---:|---:|---:|---:|---:|
| LRU | 48.37% | 0.00% | 43.70% | 26.95% | 31.52% |
| LFU | 56.45% | 0.00% | 54.20% | 29.96% | — |
| ARC | 55.50% | 0.00% | 54.17% | 29.31% | — |
| LeCaR | 48.78% | 0.00% | 44.48% | 27.22% | — |
| W-TinyLFU | 57.88% | 50.33% | 54.07% | 30.02% | 37.87% |
| SIEVE | 57.05% | 0.00% | 54.21% | 30.27% | 34.33% |
| LRB-Style ML (offline exact) | 59.08% | 56.57% | 54.09% | 33.12% | 33.18% |
| **SIEVE-ML v1** | **58.05%** | 43.71% | 50.94% | 31.16% | 38.24% |
| **SIEVE-ML v2 (adaptive)** | 56.60% | **59.35%** | 49.71% | **31.35%** | **45.68%** |
| Belady OPT (ceiling) | 69.45% | 63.32% | 62.52% | 52.74% | 58.63% |

- **Ghost Metadata RAM (400k reqs):** **40 KB** fixed sketch vs. **22.9 MB** exact dictionary (**99.83% reduction**).
