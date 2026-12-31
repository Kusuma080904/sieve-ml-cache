"""Publication-quality plots for M.Tech thesis defense and evaluation.

Generates:
    1. fig1_hit_ratio_vs_capacity.png      - 3-panel Hit Ratio (%) vs. Cache Capacity (%)
    2. fig2_byte_hit_ratio.png             - Byte Hit Ratio (%) vs. Byte Capacity (%)
    3. fig3_eviction_overhead_vs_k.png     - Dual-panel Eviction Latency (µs) & Hit Ratio vs. Pool Size k
    4. fig4_concept_drift_recovery.png     - Time-series Hit Ratio across sudden workload shifts + retrain markers
    5. fig5_feature_importance_memory.png  - LightGBM gain feature importance & tracemalloc memory/object
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


# Consistent color & marker palette across all thesis figures
POLICY_STYLES: Dict[str, dict] = {
    "Belady OPT":               {"color": "#111827", "ls": "--", "marker": "*", "lw": 2.4, "ms": 9, "zorder": 6},
    "ML-LightGBM (Pool k=32)":  {"color": "#2563EB", "ls": "-",  "marker": "o", "lw": 2.5, "ms": 7, "zorder": 5},
    "ML-LightGBM (Byte-Aware)": {"color": "#0891B2", "ls": "-",  "marker": "D", "lw": 2.3, "ms": 6, "zorder": 5},
    "ML-LightGBM (Adaptive)":   {"color": "#2563EB", "ls": "-",  "marker": None, "lw": 2.4, "zorder": 5},
    "ML-LightGBM (Static)":     {"color": "#DC2626", "ls": "-.", "marker": None, "lw": 2.0, "zorder": 4},
    "SIEVE":                    {"color": "#16A34A", "ls": "-",  "marker": "^", "lw": 1.9, "ms": 6, "zorder": 3},
    "ARC":                      {"color": "#9333EA", "ls": "-",  "marker": "s", "lw": 1.9, "ms": 5.5, "zorder": 3},
    "LFU":                      {"color": "#D97706", "ls": ":",  "marker": "v", "lw": 1.8, "ms": 5.5, "zorder": 2},
    "LRU":                      {"color": "#EF4444", "ls": ":",  "marker": "x", "lw": 1.8, "ms": 6, "zorder": 2},
}


def _apply_theme() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "legend.fontsize": 9.2,
        "figure.dpi": 140,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
    })


def _style_for(policy_name: str) -> dict:
    return POLICY_STYLES.get(
        policy_name,
        {"color": "#64748B", "ls": "-", "marker": "o", "lw": 1.6, "ms": 5, "zorder": 2},
    )


def plot_fig1_hit_ratio(exp1: Dict, out_path: Path) -> None:
    """3-panel Hit Ratio (%) vs. Cache Capacity (%) across Zipf, LoopScan, and Mixed."""
    workloads = exp1["workloads"]
    order = ["zipf", "loop", "mixed"]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), sharey=False)

    legend_handles = {}
    for ax, key in zip(axes, order):
        w = workloads[key]
        rows = w["rows"]
        # Group by policy preserving consistent order
        by_policy: Dict[str, List[tuple]] = {}
        for r in rows:
            by_policy.setdefault(r["policy"], []).append((r["capacity_pct"], r["hit_ratio_pct"]))

        for pol_name, pts in by_policy.items():
            pts.sort(key=lambda x: x[0])
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            st = _style_for(pol_name)
            (line,) = ax.plot(
                xs,
                ys,
                label=pol_name,
                color=st["color"],
                linestyle=st["ls"],
                marker=st["marker"],
                linewidth=st["lw"],
                markersize=st.get("ms", 6),
                zorder=st.get("zorder", 2),
            )
            legend_handles.setdefault(pol_name, line)

        ax.set_title(w["title"])
        ax.set_xlabel("Cache Capacity (% of Unique Objects)")
        ax.set_ylabel("Object Hit Ratio (%)")
        ax.grid(True, alpha=0.35)

    fig.legend(
        handles=list(legend_handles.values()),
        labels=list(legend_handles.keys()),
        loc="upper center",
        ncol=6,
        frameon=True,
        bbox_to_anchor=(0.5, 1.07),
    )
    fig.suptitle(
        "Figure 1: Cache Hit Ratio vs. Cache Capacity across Dynamic Workloads",
        y=1.14,
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig2_byte_hit_ratio(exp2: Dict, out_path: Path) -> None:
    """Byte Hit Ratio (%) vs. Byte Capacity (%) for variable-sized CDN-like objects."""
    rows = exp2["rows"]
    by_policy: Dict[str, List[tuple]] = {}
    for r in rows:
        by_policy.setdefault(r["policy"], []).append((r["capacity_pct"], r["byte_hit_ratio_pct"]))

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    for pol_name, pts in by_policy.items():
        pts.sort(key=lambda x: x[0])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        st = _style_for(pol_name)
        ax.plot(
            xs,
            ys,
            label=pol_name,
            color=st["color"],
            linestyle=st["ls"],
            marker=st["marker"],
            linewidth=st["lw"],
            markersize=st.get("ms", 6),
            zorder=st.get("zorder", 2),
        )

    ax.set_title(f"Figure 2: Byte Hit Ratio vs. Cache Size — {exp2['title']}")
    ax.set_xlabel("Cache Capacity (% of Total Unique Object Bytes)")
    ax.set_ylabel("Byte Hit Ratio (%)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(True, alpha=0.35)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig3_overhead(exp3: Dict, out_path: Path) -> None:
    """Dual-panel: Eviction Overhead (µs/miss) and Hit Ratio (%) vs. Sample Size k."""
    pool_rows = exp3["pool_rows"]
    ks = [r["k"] for r in pool_rows]
    lat = [r["eviction_us"] for r in pool_rows]
    hrs = [r["hit_ratio_pct"] for r in pool_rows]
    heap = exp3["heap"]
    baselines = exp3["baselines"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1))

    # Left: Total ML + Eviction Overhead (µs per miss, apples-to-apples!) vs k
    ax1.plot(ks, lat, marker="o", color="#2563EB", lw=2.4, ms=7, label="ML Sampled Pool (k)")
    ax1.axhline(heap["eviction_us"], color="#DC2626", ls="--", lw=2.0, label=f"ML Max-Heap ({heap['eviction_us']:.1f} µs)")
    if "ARC" in baselines:
        ax1.axhline(baselines["ARC"]["eviction_us"], color="#9333EA", ls=":", lw=1.7, label=f"ARC ({baselines['ARC']['eviction_us']:.1f} µs)")
    if "SIEVE" in baselines:
        ax1.axhline(baselines["SIEVE"]["eviction_us"], color="#16A34A", ls=":", lw=1.7, label=f"SIEVE ({baselines['SIEVE']['eviction_us']:.1f} µs)")

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ks)
    ax1.set_xticklabels([str(k) for k in ks])
    ax1.set_title("Scoring + Eviction Overhead per Miss vs. k")
    ax1.set_xlabel("Candidate Sample Size (k, log₂ scale)")
    ax1.set_ylabel("Total Eviction + Scoring Time (µs / miss)")
    ax1.legend(frameon=True, loc="best")
    ax1.grid(True, alpha=0.35)

    # Right: Hit Ratio (%) vs k
    ax2.plot(ks, hrs, marker="o", color="#2563EB", lw=2.4, ms=7, label="ML Sampled Pool (k)")
    ax2.axhline(heap["hit_ratio_pct"], color="#DC2626", ls="--", lw=2.0, label=f"ML Max-Heap ({heap['hit_ratio_pct']:.2f}%)")
    if "ARC" in baselines:
        ax2.axhline(baselines["ARC"]["hit_ratio_pct"], color="#9333EA", ls=":", lw=1.7, label=f"ARC ({baselines['ARC']['hit_ratio_pct']:.2f}%)")
    if "LRU" in baselines:
        ax2.axhline(baselines["LRU"]["hit_ratio_pct"], color="#EF4444", ls="-.", lw=1.5, label=f"LRU ({baselines['LRU']['hit_ratio_pct']:.2f}%)")

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(ks)
    ax2.set_xticklabels([str(k) for k in ks])
    ax2.set_title("Hit Ratio Accuracy vs. Sample Size k")
    ax2.set_xlabel("Candidate Sample Size (k, log₂ scale)")
    ax2.set_ylabel("Object Hit Ratio (%)")
    ax2.legend(frameon=True, loc="lower right")
    ax2.grid(True, alpha=0.35)

    fig.suptitle(
        f"Figure 3: Sampled Eviction Pool Trade-off (Capacity = {exp3['capacity_objs']} objects)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4_concept_drift(exp4: Dict, out_path: Path) -> None:
    """Rolling Hit Ratio (%) across sudden workload shifts with retrain markers."""
    series = exp4["series"]
    boundaries = exp4["phase_boundaries"]
    total = exp4["total_requests"]

    fig, ax = plt.subplots(figsize=(12.8, 5.6))

    # Subtle phase background shading
    phase_colors = ["#EEF2FF", "#FEF3C7", "#ECFDF5"]
    for idx, (start, label) in enumerate(boundaries):
        end = boundaries[idx + 1][0] if idx + 1 < len(boundaries) else total
        ax.axvspan(start / 1000.0, end / 1000.0, color=phase_colors[idx % len(phase_colors)], alpha=0.55, zorder=0)
        if idx > 0:
            ax.axvline(start / 1000.0, color="#374151", ls="--", lw=1.3, alpha=0.75, zorder=1)
        ax.text(
            (start + end) / 2000.0,
            97.5,
            label,
            ha="center",
            va="top",
            fontsize=9.5,
            fontweight="bold",
            color="#1F2937",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.8, edgecolor="none"),
        )

    retrain_plotted = False
    for pol_name, info in series.items():
        xs = [p / 1000.0 for p in info["positions"]]
        ys = info["hit_ratios"]
        st = _style_for(pol_name)
        ax.plot(
            xs,
            ys,
            label=f"{pol_name} (avg {info['overall_hr_pct']:.1f}%)",
            color=st["color"],
            linestyle=st["ls"],
            linewidth=st["lw"],
            zorder=st.get("zorder", 3),
        )
        # Mark online retraining trigger timestamps
        for rt in info.get("retrain_events", []):
            ax.axvline(
                rt / 1000.0,
                color="#0EA5E9",
                ls=":",
                lw=1.8,
                alpha=0.95,
                label="Online Retrain Trigger" if not retrain_plotted else None,
                zorder=4,
            )
            retrain_plotted = True

    ax.set_ylim(-2, 102)
    ax.set_xlim(0, total / 1000.0)
    ax.set_title(
        f"Figure 4: Concept Drift Recovery Under Sudden Workload Shifts (Window = {exp4['window_size']:,} reqs, Cap = {exp4['capacity_objs']})"
    )
    ax.set_xlabel("Request Index (thousands)")
    ax.set_ylabel("Rolling Hit Ratio (%)")
    ax.legend(loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, -0.16))
    ax.grid(True, alpha=0.3)
    fig.subplots_adjust(bottom=0.23)
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig5_diagnostics(exp1: Dict, exp3: Dict, out_path: Path) -> None:
    """Dual-panel: LightGBM feature importance (gain) & tracemalloc memory overhead."""
    diag = exp1["model_diagnostics"]["zipf"]
    imp = diag["feature_importance"]
    sorted_imp = sorted(imp.items(), key=lambda kv: kv[1], reverse=False)
    feat_names = [k for k, _ in sorted_imp]
    feat_vals = [100.0 * v for _, v in sorted_imp]

    mem_rows = exp3["memory_rows"]
    mem_names = [r["policy"] for r in mem_rows]
    mem_vals = [r["bytes_per_object"] for r in mem_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # Left: Feature Importance
    bars1 = ax1.barh(feat_names, feat_vals, color="#2563EB", alpha=0.88)
    ax1.set_title(
        f"LightGBM Feature Importance (Gain %)\nZipf Test R²={diag['metrics']['r2']:.3f}, Corr={diag['metrics']['corr']:.3f}"
    )
    ax1.set_xlabel("Normalized Gain Importance (%)")
    for b, v in zip(bars1, feat_vals):
        ax1.text(v + 0.4, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.3)
    ax1.set_xlim(0, max(feat_vals) * 1.18 if feat_vals else 10)
    ax1.grid(True, axis="x", alpha=0.35)

    # Right: Memory Overhead per cached object
    colors2 = ["#EF4444", "#D97706", "#9333EA", "#16A34A", "#2563EB", "#0891B2"][: len(mem_names)]
    bars2 = ax2.barh(mem_names, mem_vals, color=colors2, alpha=0.88)
    ax2.set_title("Metadata Memory Overhead per Cached Object\n(Measured via Python tracemalloc)")
    ax2.set_xlabel("Bytes per Cached Object")
    for b, v in zip(bars2, mem_vals):
        ax2.text(v + max(mem_vals) * 0.015, b.get_y() + b.get_height() / 2, f"{v:.0f} B", va="center", fontsize=8.8)
    ax2.set_xlim(0, max(mem_vals) * 1.20 if mem_vals else 100)
    ax2.grid(True, axis="x", alpha=0.35)

    fig.suptitle("Figure 5: Model Interpretability & Systems Memory Footprint", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def generate_all_plots(all_results: Dict, output_dir: Path) -> List[Path]:
    """Generate all 5 thesis figures and return their file paths."""
    _apply_theme()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        output_dir / "fig1_hit_ratio_vs_capacity.png",
        output_dir / "fig2_byte_hit_ratio.png",
        output_dir / "fig3_eviction_overhead_vs_k.png",
        output_dir / "fig4_concept_drift_recovery.png",
        output_dir / "fig5_feature_importance_memory.png",
    ]
    plot_fig1_hit_ratio(all_results["experiment_1"], paths[0])
    plot_fig2_byte_hit_ratio(all_results["experiment_2"], paths[1])
    plot_fig3_overhead(all_results["experiment_3"], paths[2])
    plot_fig4_concept_drift(all_results["experiment_4"], paths[3])
    plot_fig5_diagnostics(all_results["experiment_1"], all_results["experiment_3"], paths[4])
    return paths
