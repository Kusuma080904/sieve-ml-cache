# M.Tech Thesis Synopsis: SIEVE-ML Architecture

> **Working Title:** *SIEVE-ML: Sub-Linear Metadata Sketching and Online Imitation Learning for Low-Overhead Cache Replacement under Concept Drift*

---

## 1. Problem Statement

Modern web Content Delivery Networks (CDNs), distributed key-value stores, and storage engines depend on in-memory caches to minimize backend latency and bandwidth consumption. While recent heuristic policies such as **SIEVE (NSDI 2024)** achieve high throughput and scan resistance through simple pointer-based eviction, they rely on single-bit metadata and remain blind to object sizes and multi-feature temporal reuse patterns—resulting in suboptimal Byte Hit Ratios on heterogeneous workloads.

Conversely, Machine Learning (ML)-guided policies such as **Learning Relaxed Belady / LRB (NSDI 2020)** approximate Belady’s theoretical Optimal (OPT) policy using Gradient Boosted Decision Trees, achieving higher hit ratios but introducing three severe systems bottlenecks that hinder real-world deployment:

1. **Unbounded Ghost Metadata Overhead:** Tracking exact per-key access histories for previously evicted ("ghost") objects scales linearly with the request universe, consuming substantial RAM that directly reduces usable cache capacity.
2. **Per-Miss ML Inference Latency:** Invoking ML inference on every cache miss—including transient one-hit-wonder and sequential scan requests—incurs excessive CPU overhead and degrades tail latency.
3. **Vulnerability to Concept Drift:** Static or periodically retrained predictors fail to adapt immediately when traffic distributions undergo sudden phase shifts, viral spikes, or diurnal workload transitions.

**Core Research Problem:** *How can we design a hybrid, two-tier cache replacement architecture that combines the O(1) scan-filtering speed of SIEVE with sketch-compressed, size-aware ML reuse prediction—achieving near-Belady Byte Hit Ratios with sub-linear metadata memory, reduced ML inference frequency, and autonomous concept-drift recovery?*

---

## 2. Research Objectives

1. **Two-Tier Fast-Path / Slow-Path Hybrid Architecture:** Design a decoupled caching framework where a small SIEVE Front-End Filter absorbs one-hit-wonder and scan traffic in O(1) time, promoting only recurrent objects to an ML-Managed Main Cache to substantially cut ML inference invocations.
2. **Sub-Linear Probabilistic Metadata Engine:** Replace linear ghost-entry hash tables with an Aging Count-Min Sketch (CMS) and bounded ring-buffer delta estimators to approximate historical object frequencies and inter-arrival gaps in fixed, sub-linear RAM.
3. **Size-Aware Sampled-Pool Reuse Prediction:** Train a lightweight predictor (LightGBM / fast linear Ridge) using a Byte-Hit-Ratio weighted objective over Belady’s OPT ground truth, performing batch inference over a randomized `k`-candidate eviction pool in O(1) amortized time.
4. **Active Concept-Drift Detection & Online Adaptation:** Integrate a Page-Hinkley statistical drift detector over the rolling miss-rate stream paired with a local reservoir Belady oracle (`W = 10,000`) to trigger non-blocking incremental model updates during workload shifts.
5. **Comparative Benchmarking:** Evaluate the proposed **SIEVE-ML** architecture in Python against classical (`LRU`, `LFU`), state-of-the-art heuristic (`ARC`, `W-TinyLFU`, `SIEVE`), online bandit (`LeCaR`), and pure ML (`LRB`) baselines across CDN, block storage, and synthetic adversarial traces.

---

## 3. Proposed Two-Tier SIEVE-ML Architecture

The system divides total cache capacity $C$ into a **Fast-Path Admission Filter** ($C_{\text{filter}} \approx 15\%$) and a **Slow-Path ML Main Cache** ($C_{\text{main}} \approx 85\%$), backed by two asynchronous control planes:

![Two-Tier SIEVE-ML Visual Architecture Diagram](sieve_ml_architecture.png)

### A. Data Plane (Request & Eviction Flow)
1. **Lookup & Fast-Path SIEVE Filter:** Incoming requests `(key, size)` update the Aging Count-Min Sketch in O(1) time. Hits in either tier set `visited = 1`. On a miss, the object enters the SIEVE FIFO Queue. When the filter is full, the moving SIEVE hand drops unvisited one-hit wonders immediately without invoking ML; recurrent objects (`visited == 1`, or sketch-confirmed repeat items with `CMS >= 2`) are promoted to the Main Cache.
2. **Slow-Path ML Main Cache:** When the Main Cache reaches capacity, `k` candidates (e.g., `k = 16`) are randomly sampled into an Eviction Pool. Their sketched features (decayed frequency, estimated inter-arrival delta, object size) are scored in a single vectorized batch, evicting the item maximizing $\text{Predicted Reuse Distance} \times \text{Object Size}$ (or log-weighted score).

### B. Metadata & Adaptation Control Planes
1. **Sub-Linear Metadata Plane:** A fixed-size 2D `uint16` Count-Min Sketch tracks approximate access counts across all keys with periodic bit-shift aging (`CMS >>= 1`) to prevent saturation and decay stale popularity, paired with a rotating Bloom Filter / Bloom Cascade for delta estimation.
2. **Drift & Online Oracle Plane:** A Page-Hinkley Drift Monitor continuously tracks the rolling miss rate while a circular buffer stores the most recent $W$ requests ($W = 10,000$). When a statistically significant shift is detected, the local $O(W)$ Belady Oracle computes exact reuse distances over the buffer to incrementally update the predictor.

---

## 4. Mapping Objectives to Codebase & Verified Evidence

| Objective | Primary Implementation | Evaluation Plot & Key Measured Result |
|---|---|---|
| **Obj. 1: Two-Tier Fast-Path / Slow-Path** | [`sieve_ml_clean/fast_path_sieve.py`](../sieve_ml_clean/fast_path_sieve.py), [`cache_sim/policies/sieve_ml.py`](../cache_sim/policies/sieve_ml.py) | [`killer3_latency_throughput.png`](../results/killer3_latency_throughput.png) — **2.7× lower latency** (`72.1` vs `197.0 µs/miss`), **2.0× higher throughput** vs LRB under 55% scan pollution; [`sieve_ml_evaluation.png`](../results/sieve_ml_evaluation.png) — **37% fewer ML calls** on `Mixed+25%Scan` |
| **Obj. 2: Sub-Linear Sketch Metadata** | [`sieve_ml_clean/sketches.py`](../sieve_ml_clean/sketches.py), [`cache_sim/sketches.py`](../cache_sim/sketches.py) | [`killer2_memory_vs_trace_len.png`](../results/killer2_memory_vs_trace_len.png) — **40 KB fixed vs. 22.9 MB** (`99.83%` saved at 400k reqs); [`thesis_fig1_sketch_ablation.png`](../results/thesis_fig1_sketch_ablation.png) — within **0.29%–0.43%** HR of exact dict |
| **Obj. 3: Size-Aware Sampled-Pool Prediction** | [`sieve_ml_clean/ml_evictor.py`](../sieve_ml_clean/ml_evictor.py), [`cache_sim/policies/ml_cache.py`](../cache_sim/policies/ml_cache.py) | [`killer1_hit_and_byte_hr.png`](../results/killer1_hit_and_byte_hr.png) — matches LRB & beats SIEVE by **+5–9% Object HR** and **+3–4% Byte HR**; [`thesis_fig2_pareto_frontier.png`](../results/thesis_fig2_pareto_frontier.png) — Lazy Pool **3.1× faster** than stateless `k=32` |
| **Obj. 4: Page-Hinkley Drift Adaptation** | [`cache_sim/drift.py`](../cache_sim/drift.py), [`sieve_ml_clean/ml_evictor.py`](../sieve_ml_clean/ml_evictor.py) | [`killer4_concept_drift.png`](../results/killer4_concept_drift.png) — recovers **0% → ~64%** in `Phase 2: Loop+Scan` (`54.5%` vs SIEVE `44.1%`); [`thesis_fig3_adwin_ph_drift.png`](../results/thesis_fig3_adwin_ph_drift.png) — **#1 online policy** (`41.89%` vs W-TinyLFU `37.87%`) |
| **Obj. 5: Comparative Benchmarking** | [`run_sieve_ml.py`](../run_sieve_ml.py), [`run_thesis.py`](../run_thesis.py), [`cache_sim/trace_loader.py`](../cache_sim/trace_loader.py) | [`sieve_ml_evaluation.png`](../results/sieve_ml_evaluation.png) & [`thesis_fig4_full_matrix.png`](../results/thesis_fig4_full_matrix.png) — 9 policies (`LRU`, `LFU`, `ARC`, `LeCaR`, `W-TinyLFU`, `SIEVE`, `LRB`, `SIEVE-ML`, `Belady OPT`) + **20/20 tests passing** |

See also: [`docs/literature_survey.md`](literature_survey.md) and [`docs/references.bib`](references.bib).
