"""Focused benchmark & 4-panel figure evaluating SIEVE-ML vs. all baselines."""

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

    policy_names = ["LRU", "LFU", "ARC", "LeCaR", "W-TinyLFU", "SIEVE", "LRB-Style ML", "SIEVE-ML", "Belady OPT"]
    scores = {p: {} for p in policy_names}
    ml_calls = {}
    miss_latency = {}

    print("\n=== SIEVE-ML vs. All Cited Baselines ===")
    for label, trace, cmode, pct in specs:
        train_tr, test_tr = trace.split(0.4)
        cap = (
            max(16, int(round(test_tr.num_unique * pct)))
            if cmode == "count"
            else max(512 * 1024, int(round(test_tr.unique_total_bytes() * pct)))
        )

        # LRB-Style ML baseline: offline exact metadata + stateless pool k=32
        X_tr, y_tr = build_training_dataset(train_tr, max_samples=25_000, seed=seed)
        lrb_model = ReuseDistanceModel(num_boost_round=50).fit(X_tr, y_tr)
        nxt = compute_next_use(test_tr.keys)

        lrb_pol = MLGuidedCache(
            cap,
            lrb_model,
            mode="pool",
            sample_size=32,
            use_sketches=False,
            capacity_mode=cmode,
            byte_aware_scoring=(cmode == "bytes"),
            seed=seed,
            name="LRB-Style ML",
        )
        # SIEVE-ML: ZERO offline pre-training! Trains online purely from live stream
        sieve_ml_pol = SIEVEMLCache(
            cap,
            capacity_mode=cmode,
            filter_ratio=0.08,
            pool_size_k=32,
            sample_size_m=16,
            byte_aware=(cmode == "bytes"),
            online_training=True,
            warmup_samples=2_000,
            reservoir_size=4_000,
            seed=seed,
            name="SIEVE-ML",
        )

        pols = [
            ("LRU", LRUCache(cap, cmode)),
            ("LFU", LFUCache(cap, cmode)),
            ("ARC", ARCCache(cap, cmode)),
            ("LeCaR", LeCaRCache(cap, cmode, seed=seed)),
            ("W-TinyLFU", WTinyLFUCache(cap, cmode)),
            ("SIEVE", SIEVECache(cap, cmode)),
            ("LRB-Style ML", lrb_pol),
            ("SIEVE-ML", sieve_ml_pol),
            ("Belady OPT", BeladyOPTCache(cap, nxt, cmode)),
        ]

        print(f"\n  [{label}] cap={cap:,} ({cmode})")
        for pname, pol in pols:
            m = run_simulation(pol, test_tr)
            val = m.byte_hit_ratio_pct if cmode == "bytes" else m.hit_ratio_pct
            scores[pname][label] = val
            if pname in ("LRB-Style ML", "SIEVE-ML"):
                miss_latency.setdefault(label, {})[pname] = m.eviction_overhead_us
            if pname == "LRB-Style ML":
                ml_calls.setdefault(label, {})["LRB-Style ML"] = m.misses
            elif pname == "SIEVE-ML":
                ml_calls.setdefault(label, {})["SIEVE-ML"] = sieve_ml_pol.ml_inference_calls
                red = m.misses / max(1, sieve_ml_pol.ml_inference_calls)
                print(
                    f"    SIEVE-ML     : {val:5.2f}% | ML calls={sieve_ml_pol.ml_inference_calls:,} "
                    f"vs LRB {ml_calls[label]['LRB-Style ML']:,} ({red:.1f}x reduction!) | "
                    f"fast_rej={sieve_ml_pol.fast_path_rejects:,}, prom={sieve_ml_pol.slow_path_promotions:,} | "
                    f"{m.eviction_overhead_us:.1f} us/miss"
                )
                continue
            print(f"    {pname:<13s}: {val:5.2f}% | {m.eviction_overhead_us:6.1f} us/miss")

    # 4-Phase Adversarial Concept Drift (ZERO offline pretraining for SIEVE-ML!)
    print("\n=== SIEVE-ML 4-Phase Concept Drift (Zero Pre-Training) ===")
    drift_tr = _generate_4phase_adversarial_trace(phase_len=14_000, seed=seed)
    init_tr = drift_tr.split(0.10)[0]
    X_d, y_d = build_training_dataset(init_tr, max_samples=10_000, seed=seed)
    lrb_d_model = ReuseDistanceModel(num_boost_round=50).fit(X_d, y_d)
    nxt_d = compute_next_use(drift_tr.keys)
    cap_d = 160
    win = 1_000

    drift_pols = [
        ("LRU", LRUCache(cap_d)),
        ("LeCaR", LeCaRCache(cap_d, seed=seed)),
        ("W-TinyLFU", WTinyLFUCache(cap_d)),
        ("SIEVE", SIEVECache(cap_d)),
        ("LRB-Style ML", MLGuidedCache(cap_d, lrb_d_model, mode="pool", sample_size=32, drift_detection=False, seed=seed, name="LRB-Style ML")),
        ("SIEVE-ML", SIEVEMLCache(cap_d, filter_ratio=0.08, pool_size_k=32, sample_size_m=16, online_training=True, warmup_samples=2_000, reservoir_size=4_000, seed=seed)),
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
        ev = f" (retrains={len(m.retrain_events)})" if m.retrain_events else ""
        print(f"  {pname:<14s}: overall={m.hit_ratio_pct:5.2f}%{ev}")

    payload = {
        "workloads": [s[0] for s in specs],
        "policies": policy_names,
        "scores": scores,
        "ml_calls": ml_calls,
        "miss_latency": miss_latency,
        "drift_phase_boundaries": drift_tr.phase_boundaries,
        "drift_total": len(drift_tr),
        "drift_series": drift_series,
    }
    (out_dir / "sieve_ml_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    plot_sieve_ml_figure(payload, out_dir / "sieve_ml_evaluation.png")
    print(f"\nCompleted SIEVE-ML benchmark in {time.perf_counter() - t0:.1f}s")
    print(f"Saved {out_dir / 'sieve_ml_evaluation.png'} and results/sieve_ml_results.json")


def plot_sieve_ml_figure(data: dict, fig_path: Path) -> None:
    """Render the clean 4-panel SIEVE-ML evaluation figure from saved JSON results."""
    w_labels = data["workloads"]
    policy_names = data["policies"]
    scores = data["scores"]
    ml_calls = data["ml_calls"]
    miss_latency = data["miss_latency"]
    drift_series = data["drift_series"]
    bounds = data["drift_phase_boundaries"]
    total = data["drift_total"]

    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 11.4))

    # Panel A: Full 9-policy heatmap
    ax = axes[0, 0]
    mat = np.array([[scores[p][w] for w in w_labels] for p in policy_names], dtype=float)
    sns.heatmap(
        mat,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        xticklabels=w_labels,
        yticklabels=policy_names,
        cbar_kws={"label": "Hit Ratio / Byte HR (%)"},
        linewidths=0.6,
        ax=ax,
    )
    ax.set_title("A. Hit Ratio Matrix: SIEVE-ML (Zero Pre-Train) vs. 8 Baselines")

    # Panel B: ML Inference Call Reduction
    ax = axes[0, 1]
    x = np.arange(len(w_labels))
    w_bar = 0.35
    lrb_c = [ml_calls[w]["LRB-Style ML"] / 1000.0 for w in w_labels]
    sml_c = [ml_calls[w]["SIEVE-ML"] / 1000.0 for w in w_labels]
    ax.bar(x - w_bar / 2, lrb_c, w_bar, color="#DC2626", label="LRB-Style ML (every miss)")
    ax.bar(x + w_bar / 2, sml_c, w_bar, color="#2563EB", label="SIEVE-ML (slow-path evict only)")
    for i in range(len(w_labels)):
        pct = 100.0 * (1.0 - sml_c[i] / max(lrb_c[i], 1e-6))
        ax.text(
            x[i] + w_bar / 2,
            sml_c[i] + 0.25,
            f"-{pct:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#1D4ED8",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(w_labels, rotation=8)
    ax.set_ylabel("LightGBM Predict Calls (thousands)")
    ax.set_ylim(0, max(lrb_c) * 1.24)
    ax.set_title("B. ML Inference Call Reduction via SIEVE + CMS Fast-Path")
    ax.legend(frameon=True, loc="upper right")
    ax.grid(True, axis="y", alpha=0.35)

    # Panel C: Per-miss latency (truthful Python simulation timing)
    ax = axes[1, 0]
    lrb_l = [miss_latency[w]["LRB-Style ML"] for w in w_labels]
    sml_l = [miss_latency[w]["SIEVE-ML"] for w in w_labels]
    ax.bar(x - w_bar / 2, lrb_l, w_bar, color="#DC2626", label="LRB-Style ML (exact dict, k=32)")
    ax.bar(x + w_bar / 2, sml_l, w_bar, color="#2563EB", label="SIEVE-ML (Python sketch + m=16)")
    for i in range(len(w_labels)):
        ax.text(x[i] - w_bar / 2, lrb_l[i] + 10, f"{lrb_l[i]:.0f}", ha="center", va="bottom", fontsize=8.2, color="#991B1B")
        ax.text(x[i] + w_bar / 2, sml_l[i] + 10, f"{sml_l[i]:.0f}", ha="center", va="bottom", fontsize=8.2, color="#1D4ED8")
    ax.set_xticks(x)
    ax.set_xticklabels(w_labels, rotation=8)
    ax.set_ylabel("Scoring + Eviction Time (µs / miss)")
    ax.set_ylim(0, max(lrb_l + sml_l) * 1.22)
    ax.set_title("C. Pure-Python Per-Miss Timing (Sketch Lookup vs. Exact Dict)")
    ax.legend(frameon=True, loc="upper right")
    ax.grid(True, axis="y", alpha=0.35)

    # Panel D: 4-Phase Adversarial Drift Recovery
    ax = axes[1, 1]
    dstyles = {
        "Belady OPT":   {"color": "#111827", "ls": "--", "lw": 2.2},
        "SIEVE-ML":     {"color": "#2563EB", "ls": "-",  "lw": 2.4},
        "W-TinyLFU":    {"color": "#D97706", "ls": ":",  "lw": 1.8},
        "SIEVE":        {"color": "#16A34A", "ls": "-",  "lw": 1.6},
        "LeCaR":        {"color": "#9333EA", "ls": "-.", "lw": 1.6},
        "LRB-Style ML": {"color": "#DC2626", "ls": "-.", "lw": 1.7},
        "LRU":          {"color": "#EF4444", "ls": ":",  "lw": 1.4},
    }
    pcols = ["#EEF2FF", "#FEF3C7", "#ECFDF5", "#F3E8FF"]
    for idx, (st, lbl) in enumerate(bounds):
        end = bounds[idx + 1][0] if idx + 1 < len(bounds) else total
        ax.axvspan(st / 1000.0, end / 1000.0, color=pcols[idx % len(pcols)], alpha=0.5, zorder=0)
        if idx > 0:
            ax.axvline(st / 1000.0, color="#374151", ls="--", lw=1.0, alpha=0.7)
        ax.text((st + end) / 2000.0, 96.5, lbl, ha="center", va="top", fontsize=7.6, fontweight="bold")
    for pname, info in drift_series.items():
        st = dstyles[pname]
        ax.plot(
            [p / 1000.0 for p in info["positions"]],
            info["hit_ratios"],
            label=f"{pname} ({info['overall_hr_pct']:.1f}%)",
            color=st["color"],
            ls=st["ls"],
            lw=st["lw"],
        )
    ax.set_ylim(-2, 102)
    ax.set_xlim(0, total / 1000.0)
    ax.set_xlabel("Request Index (thousands)")
    ax.set_ylabel("Rolling Hit Ratio (%)")
    ax.set_title("D. 4-Phase Drift Recovery (SIEVE-ML: Zero Pre-Training)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.0, frameon=True)
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        "SIEVE-ML Evaluation: Two-Tier Fast-Path / Slow-Path Hybrid Learned Cache",
        fontsize=14.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.subplots_adjust(hspace=0.38, bottom=0.11)
    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
