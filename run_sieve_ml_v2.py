"""Head-to-head benchmark: SIEVE-ML v2 vs. SIEVE-ML v1 vs. LRB vs. SIEVE & all baselines."""

from __future__ import annotations

import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from cache_sim.oracle import build_training_dataset, compute_next_use
from cache_sim.policies import (
    ARCCache,
    BeladyOPTCache,
    LFUCache,
    LRUCache,
    LeCaRCache,
    MLGuidedCache,
    ReuseDistanceModel,
    SIEVECache,
    SIEVEMLCache,
    SIEVEMLv2Cache,
    WTinyLFUCache,
)
from cache_sim.simulator import run_simulation
from cache_sim.thesis_experiments import _generate_4phase_adversarial_trace
from cache_sim.workloads import (
    generate_looping_scan_trace,
    generate_mixed_trace,
    generate_zipf_trace,
)


def main() -> None:
    t0 = time.perf_counter()
    seed = 42
    n_req = 40_000
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("Zipf α=0.90", generate_zipf_trace(n_req, 1_500, 0.90, False, seed), "count", 0.10),
        ("Loop+10%Scan", generate_looping_scan_trace(n_req, 220, 0.10, 3_000, False, seed), "count", 0.06),
        ("Mixed+25%Scan", generate_mixed_trace(n_req, 1_200, 0.25, 200, 0.85, False, seed), "count", 0.06),
        ("CDN ByteHR", generate_zipf_trace(n_req, 1_500, 0.90, True, seed, size_inverse_correlation=True), "bytes", 0.15),
    ]

    policy_names = ["LRU", "ARC", "W-TinyLFU", "SIEVE", "LRB-Style ML", "SIEVE-ML v1", "SIEVE-ML v2", "Belady OPT"]
    scores = {p: {} for p in policy_names}
    ml_calls = {}
    filter_histories = {}

    print("\n=== SIEVE-ML v2 Head-to-Head Benchmark (Zero Pre-Training) ===")
    for label, trace, cmode, pct in specs:
        train_tr, test_tr = trace.split(0.4)
        cap = (
            max(16, int(round(test_tr.num_unique * pct)))
            if cmode == "count"
            else max(512 * 1024, int(round(test_tr.unique_total_bytes() * pct)))
        )
        X_tr, y_tr = build_training_dataset(train_tr, max_samples=25_000, seed=seed)
        lrb_model = ReuseDistanceModel(num_boost_round=50).fit(X_tr, y_tr)
        nxt = compute_next_use(test_tr.keys)

        lrb_pol = MLGuidedCache(
            cap, lrb_model, mode="pool", sample_size=32, use_sketches=False,
            capacity_mode=cmode, byte_aware_scoring=(cmode == "bytes"), seed=seed,
        )
        v1_pol = SIEVEMLCache(
            cap, capacity_mode=cmode, filter_ratio=0.08, pool_size_k=32, sample_size_m=16,
            byte_aware=(cmode == "bytes"), warmup_samples=2_000, reservoir_size=4_000, seed=seed,
        )
        v2_pol = SIEVEMLv2Cache(
            cap, capacity_mode=cmode, init_filter_ratio=0.08, pool_size_k=32, min_sample_m=8,
            byte_aware=(cmode == "bytes"), warmup_samples=2_000, reservoir_size=4_000, seed=seed,
        )

        pols = [
            ("LRU", LRUCache(cap, cmode)),
            ("ARC", ARCCache(cap, cmode)),
            ("W-TinyLFU", WTinyLFUCache(cap, cmode)),
            ("SIEVE", SIEVECache(cap, cmode)),
            ("LRB-Style ML", lrb_pol),
            ("SIEVE-ML v1", v1_pol),
            ("SIEVE-ML v2", v2_pol),
            ("Belady OPT", BeladyOPTCache(cap, nxt, cmode)),
        ]
        print(f"\n  [{label}] cap={cap:,} ({cmode})")
        for pname, pol in pols:
            m = run_simulation(pol, test_tr)
            val = m.byte_hit_ratio_pct if cmode == "bytes" else m.hit_ratio_pct
            scores[pname][label] = val
            if pname == "LRB-Style ML":
                ml_calls.setdefault(label, {})["LRB-Style ML"] = m.misses
            elif pname == "SIEVE-ML v1":
                ml_calls.setdefault(label, {})["SIEVE-ML v1"] = v1_pol.ml_inference_calls
            elif pname == "SIEVE-ML v2":
                ml_calls.setdefault(label, {})["SIEVE-ML v2"] = v2_pol.ml_inference_calls
                filter_histories[label] = v2_pol.filter_ratio_history
                print(
                    f"    SIEVE-ML v2 : {val:5.2f}% | ML calls={v2_pol.ml_inference_calls:,} | "
                    f"retrains={len(v2_pol.retrain_events)}, fallback_ev={v2_pol.fallback_evictions:,}, "
                    f"final_filter={v2_pol.filter_ratio:.2f}"
                )
                continue
            print(f"    {pname:<12s}: {val:5.2f}%")

    # 4-Phase Adversarial Concept Drift
    print("\n=== 4-Phase Concept Drift (Zero Pre-Training) ===")
    drift_tr = _generate_4phase_adversarial_trace(phase_len=14_000, seed=seed)
    init_tr = drift_tr.split(0.10)[0]
    Xd, yd = build_training_dataset(init_tr, max_samples=10_000, seed=seed)
    lrb_d = ReuseDistanceModel(num_boost_round=50).fit(Xd, yd)
    nxt_d = compute_next_use(drift_tr.keys)
    cap_d = 160
    win = 1_000

    drift_pols = [
        ("LRU", LRUCache(cap_d)),
        ("W-TinyLFU", WTinyLFUCache(cap_d)),
        ("SIEVE", SIEVECache(cap_d)),
        ("LRB-Style ML", MLGuidedCache(cap_d, lrb_d, mode="pool", sample_size=32, drift_detection=False, seed=seed)),
        ("SIEVE-ML v1", SIEVEMLCache(cap_d, filter_ratio=0.08, pool_size_k=32, sample_size_m=16, warmup_samples=2_000, reservoir_size=4_000, seed=seed)),
        ("SIEVE-ML v2", SIEVEMLv2Cache(cap_d, init_filter_ratio=0.08, pool_size_k=32, min_sample_m=8, warmup_samples=2_000, reservoir_size=4_000, seed=seed)),
        ("Belady OPT", BeladyOPTCache(cap_d, nxt_d)),
    ]
    drift_series = {}
    for pname, pol in drift_pols:
        m = run_simulation(pol, drift_tr, window_size=win)
        drift_series[pname] = {
            "positions": m.window_positions,
            "hit_ratios": m.window_hit_ratios,
            "overall_hr_pct": m.hit_ratio_pct,
            "retrain_events": m.retrain_events,
        }
        print(f"  {pname:<13s}: overall={m.hit_ratio_pct:5.2f}% (retrains={len(m.retrain_events)})")

    payload = {
        "workloads": [s[0] for s in specs],
        "policies": policy_names,
        "scores": scores,
        "ml_calls": ml_calls,
        "filter_histories": filter_histories,
        "drift_phase_boundaries": drift_tr.phase_boundaries,
        "drift_total": len(drift_tr),
        "drift_series": drift_series,
    }
    (out_dir / "sieve_ml_v2_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Render clean 4-panel figure
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 11.2))
    w_labels = [s[0] for s in specs]

    # Panel A: Hit Ratio Matrix
    ax = axes[0, 0]
    mat = np.array([[scores[p][w] for w in w_labels] for p in policy_names], dtype=float)
    sns.heatmap(mat, annot=True, fmt=".1f", cmap="YlGnBu", xticklabels=w_labels, yticklabels=policy_names,
                cbar_kws={"label": "Hit Ratio / Byte HR (%)"}, linewidths=0.6, ax=ax)
    ax.set_title("A. SIEVE-ML v2 vs. v1 & All Baselines")

    # Panel B: ML Inference Calls Comparison
    ax = axes[0, 1]
    x = np.arange(len(w_labels))
    wb = 0.26
    c_lrb = [ml_calls[w]["LRB-Style ML"] / 1000.0 for w in w_labels]
    c_v1 = [ml_calls[w]["SIEVE-ML v1"] / 1000.0 for w in w_labels]
    c_v2 = [ml_calls[w]["SIEVE-ML v2"] / 1000.0 for w in w_labels]
    ax.bar(x - wb, c_lrb, wb, color="#DC2626", label="LRB-Style ML (every miss)")
    ax.bar(x, c_v1, wb, color="#60A5FA", label="SIEVE-ML v1")
    ax.bar(x + wb, c_v2, wb, color="#1D4ED8", label="SIEVE-ML v2 (adaptive + guard)")
    ax.set_xticks(x)
    ax.set_xticklabels(w_labels, rotation=8)
    ax.set_ylabel("LightGBM Predict Calls (thousands)")
    ax.set_title("B. ML Inference Calls (LRB vs. v1 vs. v2)")
    ax.legend(frameon=True, loc="upper right")
    ax.grid(True, axis="y", alpha=0.35)

    # Panel C: Dynamic Fast-Path Filter Ratio Evolution
    ax = axes[1, 0]
    fcols = {"Zipf α=0.90": "#2563EB", "Loop+10%Scan": "#16A34A", "Mixed+25%Scan": "#DC2626", "CDN ByteHR": "#9333EA"}
    for lbl, hist in filter_histories.items():
        if hist:
            ax.plot(range(1, len(hist) + 1), [100.0 * r for r in hist], lw=2.3, marker="o", ms=3.5,
                    color=fcols.get(lbl, "#64748B"), label=lbl)
    ax.set_xlabel("Adaptation Window Index (1,000 reqs / window)")
    ax.set_ylabel("Adaptive Fast-Path Filter Size (%)")
    ax.set_ylim(0, 28)
    ax.set_title("C. Self-Tuning Fast-Path Filter Ratio (ARC-Inspired)")
    ax.legend(frameon=True, loc="best")
    ax.grid(True, alpha=0.35)

    # Panel D: 4-Phase Adversarial Drift Recovery
    ax = axes[1, 1]
    dstyles = {
        "Belady OPT":   {"color": "#111827", "ls": "--", "lw": 2.2},
        "SIEVE-ML v2":  {"color": "#1D4ED8", "ls": "-",  "lw": 2.6},
        "SIEVE-ML v1":  {"color": "#60A5FA", "ls": "-.", "lw": 1.9},
        "W-TinyLFU":    {"color": "#D97706", "ls": ":",  "lw": 1.8},
        "SIEVE":        {"color": "#16A34A", "ls": "-",  "lw": 1.6},
        "LRB-Style ML": {"color": "#DC2626", "ls": "-.", "lw": 1.7},
        "LRU":          {"color": "#EF4444", "ls": ":",  "lw": 1.4},
    }
    pcols = ["#EEF2FF", "#FEF3C7", "#ECFDF5", "#F3E8FF"]
    for idx, (st, lbl) in enumerate(drift_tr.phase_boundaries):
        end = drift_tr.phase_boundaries[idx + 1][0] if idx + 1 < len(drift_tr.phase_boundaries) else len(drift_tr)
        ax.axvspan(st / 1000.0, end / 1000.0, color=pcols[idx % len(pcols)], alpha=0.5, zorder=0)
        if idx > 0:
            ax.axvline(st / 1000.0, color="#374151", ls="--", lw=1.0, alpha=0.7)
        ax.text((st + end) / 2000.0, 96.5, lbl, ha="center", va="top", fontsize=7.6, fontweight="bold")
    for pname, info in drift_series.items():
        st = dstyles[pname]
        ax.plot([p / 1000.0 for p in info["positions"]], info["hit_ratios"],
                label=f"{pname} ({info['overall_hr_pct']:.1f}%)",
                color=st["color"], ls=st["ls"], lw=st["lw"])
    ax.set_ylim(-2, 102)
    ax.set_xlim(0, len(drift_tr) / 1000.0)
    ax.set_xlabel("Request Index (thousands)")
    ax.set_ylabel("Rolling Hit Ratio (%)")
    ax.set_title("D. 4-Phase Drift Recovery: v2 vs. v1 & Baselines")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.0, frameon=True)
    ax.grid(True, alpha=0.3)

    fig.suptitle("SIEVE-ML v2 Evaluation: Adaptive Filter + Shadow Regret-Free Safe-Guard", fontsize=14.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.subplots_adjust(hspace=0.38, bottom=0.11)
    fig.savefig(out_dir / "sieve_ml_v2_evaluation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"\nCompleted SIEVE-ML v2 benchmark in {time.perf_counter() - t0:.1f}s")
    print("Saved results/sieve_ml_v2_evaluation.png and results/sieve_ml_v2_results.json")


if __name__ == "__main__":
    main()
