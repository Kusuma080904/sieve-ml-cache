# Literature Survey & Gap Analysis

Curated survey for the M.Tech CSE thesis:

> **"Sub-Linear Metadata Sketching and Online Imitation Learning for Low-Overhead Cache Replacement under Concept Drift"**

---

## Comparative Summary Matrix

| Paper | Venue | Core Idea | Key Limitation / Gap | How This Thesis / Repo Relates |
|---|---|---|---|---|
| **Hawkeye** (`jain2016hawkeye`) | ISCA 2016 | Uses OPTgen to reconstruct past Belady decisions and train a binary reuse predictor | Hardware PC-based features; does not generalize directly to variable-size software caches | Inspires causal offline Belady labeling (`cache_sim/oracle.py`) |
| **Glider** (`shi2019glider`) | MICRO 2019 | Offline LSTM discovers feature patterns, distilled into a fast online ISVM | Targets fixed-size hardware LLC lines; static offline training | Motivates pairing offline supervision with fast lightweight online predictors |
| **Parrot** (`liu2020parrot`) | ICML 2020 | Imitation learning (DAgger + Attention/LSTM) predicting reuse distances | Heavy neural inference latency per cache miss | Motivates vectorized tabular GBDT + lazy pool sampling (`mode="lazy_pool"`) |
| **LRB** (`song2020lrb`) | USENIX NSDI 2020 | LightGBM GBDT predicting relaxed Belady boundary with random candidate sampling | Unbounded ghost metadata dict; no explicit drift-triggered retraining | **Closest systems baseline**; extended with **CMS + Bloom Cascade** sketches & **Page-Hinkley/ADWIN** drift adaptation |
| **LeCaR** (`vietri2018lecar`) | USENIX HotStorage 2018 | Online regret minimization (multiplicative weights) blending LRU & LFU | Expressiveness capped at convex mixture of LRU and LFU | Implemented as online adaptive ML baseline (`cache_sim/policies/lecar.py`) |
| **W-TinyLFU** (`einziger2017tinylfu`) | ACM TOS 2017 | Aging Count-Min Sketch admission filter + Window LRU + SLRU | Static admission heuristic; cannot learn periodic looping patterns directly | Implemented baseline (`cache_sim/policies/tinylfu.py`) & inspires **Contribution 1** |
| **SIEVE** (`zhang2024sieve`) | USENIX NSDI 2024 | Single FIFO queue + visited bit + roving eviction hand pointer | Heuristic only; vulnerable to tight looping scans below working-set size | Implemented modern SOTA baseline (`cache_sim/policies/sieve.py`) |
| **Count-Min Sketch** (`cormode2005cms`) | J. Algorithms 2005 | Probabilistic frequency summary with (ε, δ) space-accuracy guarantees | Needs aging/decay for non-stationary streams | Core of `CountMinSketch` with bit-shift decay (`cache_sim/sketches.py`) |
| **ADWIN** (`bifet2007adwin`) | SDM 2007 | Adaptive sliding window test for streaming concept drift | Sensitive to window/block granularity under bursty cache misses | Implemented & compared vs. Page-Hinkley (`cache_sim/drift.py`) |

---

## Mapping to Repository Chapters

1. **Chapter 2 (Literature & Baselines)**
   - Classic: `LRUCache`, `LFUCache`
   - Industrial / Modern SOTA: `ARCCache`, `WTinyLFUCache`, `SIEVECache`
   - Lightweight Online Bandit ML: `LeCaRCache`
   - Offline Oracle: `BeladyOPTCache`
2. **Chapter 3 (Contribution 1 — Sub-Linear Ghost Sketching)**
   - `CountMinSketch` (Cormode & Muthukrishnan 2005 + TinyLFU aging) + `BloomFilterCascade` in [`cache_sim/sketches.py`](../cache_sim/sketches.py)
   - Experiment: `results/thesis_fig1_sketch_ablation.png` (within 0.3–0.4% HR at **0.47%** of exact dict RAM for 40k unique keys)
3. **Chapter 4 (Contribution 2 — Randomized Sampled-Pool Lazy Scoring)**
   - Persistent `k`-slot pool scoring only `m` random items per miss (`mode="lazy_pool"` in [`cache_sim/policies/ml_cache.py`](../cache_sim/policies/ml_cache.py)), bridging Parrot/LRB inference cost gaps
   - Experiment: `results/thesis_fig2_pareto_frontier.png` (**3.1× lower latency** at `k=32, m=8` vs. stateless `k=32`)
4. **Chapter 5 (Contribution 3 — Drift-Aware Online Adaptation)**
   - `ADWINDetector` (Bifet & Gavaldà 2007) vs. `PageHinkleyDetector` in [`cache_sim/drift.py`](../cache_sim/drift.py) with reservoir buffer and exact local Belady retraining
   - Experiment: `results/thesis_fig3_adwin_ph_drift.png` (Page-Hinkley achieves **41.89%** overall vs. ML-Offline **33.18%** and W-TinyLFU **37.87%**)

---

## BibTeX Citations

See [`docs/references.bib`](references.bib) for ready-to-import LaTeX / Overleaf entries matching every citation key above.
