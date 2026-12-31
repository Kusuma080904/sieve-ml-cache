# M.Tech Thesis Viva / Defense Q&A Cheat Sheet (`SIEVE-ML v2`)

Prepared with **exact verified numbers** from this repository (`28/28` pytest tests passing).

---

## Q1. Explain your entire project in one sentence.
> **SIEVE-ML** is a two-tier hybrid cache replacement system where a fast $O(1)$ **SIEVE** front-end filter drops one-hit-wonder traffic while a **fixed-memory sketch-backed ML predictor** approximates Belady’s optimal eviction policy for important objects and automatically retrains itself under concept drift.

## Q2. Why not just use Belady’s OPT?
Belady’s OPT evicts the item whose next request occurs farthest in the future, which requires **future knowledge** (impossible online). We only use Belady’s OPT **offline / over a past circular ring buffer ($W$)** via an $O(W)$ reverse hash-map scan (`compute_next_use`) to generate ground-truth supervised training labels.

## Q3. How do you actually improve on LRB (USENIX NSDI 2020)?
Three concrete systems bottlenecks in LRB:
1. **Ghost Metadata RAM:** LRB tracks exact evicted-key history ($O(N)$). Our Aging `CountMinSketch` + rotating `BloomFilterCascade` stays strictly $O(1)$: **40 KB fixed vs. 22.9 MB** at 400k requests (**99.83% RAM saved**), within **−0.29%** (Zipf) and **−0.43%** (Mixed) of exact ghost dicts (`thesis_fig1_sketch_ablation.png`, `killer2_memory_vs_trace_len.png`).
2. **ML Inference Frequency:** LRB invokes GBDT on every miss. Our SIEVE + CMS fast path drops cold one-hit wonders in $O(1)$, cutting ML calls by **38% on `Loop+10%Scan`** and **51% on `Mixed+25%Scan`** (`sieve_ml_v2_evaluation.png`).
3. **Concept Drift:** LRB relies on periodic blind retraining. Our **Page-Hinkley** detector + **Shadow-SIEVE** regret-free safe-guard achieves **45.68%** on 4-phase adversarial drift (vs. static LRB **33.18%** and LRU **31.52%**) with **zero offline pre-training**.

## Q4. How do you actually improve on SIEVE (USENIX NSDI 2024)?
SIEVE uses only **1 bit per object** and ignores **object sizes** and **multi-step temporal patterns**:
- On variable-size CDN workloads, **`SIEVE-ML v2`** beats SIEVE by **+3–4% Byte Hit Ratio** and **+5–9% Object Hit Ratio** (`killer1_hit_and_byte_hr.png`, `sieve_ml_v2_evaluation.png`).
- On `Loop+10%Scan` below working-set size, SIEVE collapses to **0.00%** while **`SIEVE-ML v2`** hits **59.35%** (even beating offline LRB’s **56.57%**!).

## Q5. Why did your `SIEVE-ML` initially drop to 0% on `Loop+Scan` and how did you fix it?
*(Great question showing genuine debugging depth!)*
Two real root causes we diagnosed and fixed:
1. **Strict admission bottleneck:** Requiring `visited == 1` inside a small front-end window dropped hot looping items before their 2nd hit (`prom = 0`). Allowing promotion when `visited == 1` **or** `CMS.estimate(key) >= 2` kept pure 1-hit scans rejected while letting loops reach the ML slow path (`0.00% → 43.71%`).
2. **Right-censoring label bug:** Still-hot loop items at the end of the training reservoir received artificial sentinel distance `n + 1 - t`, teaching the tree to invert recency (evicting hot loop items). Excluding the right-censored tail and mixing **50/50 fresh + aged candidates** lifted `Loop+10%Scan` from **43.71% → 59.35%**!

## Q6. What about Count-Min Sketch hash collisions and stale counts?
- By Cormode & Muthukrishnan (2005), CMS **never underestimates** before aging; with width $w$ and depth $d$, error exceeds $\varepsilon N$ with probability at most $\delta = e^{-d}$ (for $w = \lceil e/\varepsilon \rceil$, $d = \lceil \ln(1/\delta) \rceil$).
- To prevent counter saturation and stale popularity from dominating after workload shifts, we apply **periodic bit-shift aging (`table >>= 1`)** every decay interval (inspired by TinyLFU).

## Q7. Why use a Sampled Eviction Pool instead of a Max-Heap?
- A Max-Heap over $N$ items needs per-access re-scoring + lazy deletion, consuming **2,164 B/obj** vs. **964 B/obj** for `Pool (k=32)` (**2.24× less RAM**, `fig5_feature_importance_memory.png`).
- With our **Persistent Lazy Eviction Pool (`k=32, m=8`)**, you choose from 32 candidate scores while batch-predicting only 8 new items per miss — **3.1× faster** than stateless `k=32` (`thesis_fig2_pareto_frontier.png`).

## Q8. Why did Page-Hinkley beat ADWIN in your drift experiment?
On the 4-phase adversarial trace (`Zipf → Seq Scan → Loop+Noise → Shifted Zipf`), **Page-Hinkley** hit **41.89%** vs. **ADWIN 33.30%** (`thesis_fig3_adwin_ph_drift.png`). Page-Hinkley’s cumulative-sum test reacted promptly when exiting the scan phase into `Loop+Noise` (surging to ~55%), whereas ADWIN’s Hoeffding block bound was more conservative and fired less cleanly under bursty binary miss streams.

## Q9. Is your Python implementation fast enough for production?
Honest engineering answer:
- **Pure Python baseline** was bottlenecked at **1,323 req/s** — `cProfile` showed **95%** of time was scalar NumPy `uint16` boxing and redundant Bloom hashing, while LightGBM was only **7.5%**.
- After rewriting `cache_sim/sketches.py` with C-backed `array('H')` buffers and **Kirsch-Mitzenmacher double hashing**, `SIEVE-ML v2` jumped **5.7× to 7,548 req/s** (`p99.9` **28% lower** than LRB), and the lightweight closed-form **Ridge** backend hit **26,185 req/s** (**2.93× faster than LRB**, `p50 = 5.9 µs`, `p99 = 166.4 µs`, `59.67%` Zipf HR).
- **Future production path:** Porting the hot path (`SIEVE` + `CMS` + `Bloom` + quantized tree/Ridge) to **C++/Rust** pushes hit latency into sub-microsecond range (< 100 ns) while keeping Python only for asynchronous background retraining.

## Q10. What are the remaining limitations of this study?
Be transparent (committees love honesty!):
1. Current main benchmarks use **synthetic traces** (real-world **Wikimedia CDN** and **MSR Cambridge** loaders are implemented and smoke-tested, ready for full multi-million-request datasets).
2. In Python simulation, LightGBM-based `SIEVE-ML v2` is still slower than pure $O(1)$ C-like `SIEVE` (`743k req/s`) — the trade-off pays off primarily when **backend miss penalties are high** (e.g., disk/network I/O in ms, where 1–5% extra hit ratio saves orders of magnitude more latency than 10–100 µs of eviction CPU).
3. Exact optimal offline variable-size byte caching is NP-hard, so our byte-mode `Belady OPT` is a furthest-next-access reference ceiling rather than the exact global optimum.
4. `Mixed+25%Scan` hit ratio for `v2` (`49.71%`) slightly trailed `LRB` (`54.09%`) due to occasional conservative shadow-fallback switches (`1,829` fallback evictions), trading ~4% HR for **51% fewer ML calls**.

## Q11. What happens in the live demo if I run it in front of the committee?
```bash
python demo_server.py --port 8080 --capacity 140
```
Open `http://localhost:8080`:
- Click **`+2k Zipfian`**: `SIEVE-ML v2` hits **~57.5%** (beating `SIEVE` 56.9% and `LRU` 53.0%), triggers its first online retrain (`retrains = 1`), and drops **422** cold misses in $O(1)$.
- Click **`+2.5k Loop+Scan`**: `SIEVE-ML v2` pulls ahead to **#1 overall (`36.11%`)** vs. `W-TinyLFU` `33.56%`, `SIEVE` `25.29%`, and `LRU` `23.56%`.
- Test real thread-safe `PUT` / `GET` / `DELETE` with TTL directly at the bottom of the page.
