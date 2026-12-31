"""Publication-grade figures for the 3 novel M.Tech thesis contributions."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def _apply_theme() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.0,
        "figure.dpi": 140,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
    })


def plot_thesis_fig1_sketch_ablation(exp1: Dict, out_path: Path) -> None:
    """Contribution 1: Hit ratio fidelity & O(1) RAM scaling of CMS + Bloom Cascade."""
    acc_rows = exp1["accuracy_rows"]
    ram_rows = exp1["ram_rows"]

    # Map historical label names to exact total sketch bytes (CMS + Bloom Cascade)
    exact_label_map = {
        "Sketch 5 KB": "Sketch 9 KB",
        "Sketch 18 KB": "Sketch 34 KB",
        "Sketch 68 KB": "Sketch 132 KB",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4))

    # Left: Grouped bars — Hit Ratio across workloads & sketch sizes
    workloads = list(dict.fromkeys(r["workload"] for r in acc_rows))
    variants = list(dict.fromkeys(r["variant"] for r in acc_rows))
    x = np.arange(len(workloads))
    width = 0.19
    colors = ["#111827", "#60A5FA", "#2563EB", "#1D4ED8"]

    for idx, var in enumerate(variants):
        vals = [
            next(r["hit_ratio_pct"] for r in acc_rows if r["workload"] == w and r["variant"] == var)
            for w in workloads
        ]
        disp_label = exact_label_map.get(var, var)
        bars = ax1.bar(
            x + (idx - (len(variants) - 1) / 2) * width,
            vals,
            width=width,
            label=disp_label,
            color=colors[idx % len(colors)],
        )
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6)

    ax1.set_xticks(x)
    ax1.set_xticklabels(workloads)
    ax1.set_ylabel("Object Hit Ratio (%)")
    ax1.set_ylim(0, max(r["hit_ratio_pct"] for r in acc_rows) * 1.24)
    ax1.set_title("Hit Ratio: Exact Ghost Dict vs. Fixed Sketches")
    ax1.legend(frameon=True, loc="upper center", ncol=2, fontsize=8.5)
    ax1.grid(True, axis="y", alpha=0.35)

    # Right: Ghost Metadata RAM scaling vs unique catalog size N
    ns = [r["num_unique"] / 1000.0 for r in ram_rows]
    exact_kb = [r["exact_kb"] for r in ram_rows]
    sk18_kb = [r["sketch_18_kb"] for r in ram_rows]
    sk5_kb = [r["sketch_5_kb"] for r in ram_rows]

    ax2.plot(ns, exact_kb, marker="o", lw=2.4, color="#DC2626", label="Exact Unbounded Ghost Dict (O(N))")
    ax2.plot(ns, sk18_kb, marker="s", lw=2.3, color="#2563EB", label="CMS + Bloom Cascade 34 KB (O(1))")
    ax2.plot(ns, sk5_kb, marker="^", lw=2.0, ls="--", color="#16A34A", label="CMS + Bloom Cascade 9 KB (O(1))")
    ax2.set_yscale("log")
    ax2.set_xlabel("Total Unique Ghost Objects Seen (thousands)")
    ax2.set_ylabel("Ghost Metadata RAM (KB, log scale)")
    ax2.set_title("Sub-Linear O(1) Memory Scaling vs. Unbounded Dict")
    ax2.legend(frameon=True, loc="center right")
    ax2.grid(True, which="both", alpha=0.3)

    # Annotate final RAM ratio at largest N
    last = ram_rows[-1]
    ax2.annotate(
        f"{last['ratio_18_pct']:.2f}% of exact RAM",
        xy=(ns[-1], sk18_kb[-1]),
        xytext=(ns[-1] * 0.56, sk18_kb[-1] * 2.8),
        arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.2),
        fontsize=8.8,
        fontweight="bold",
        color="#1D4ED8",
    )

    fig.suptitle(
        "Contribution 1: Sketch-Based Ghost History Tracking (Accuracy vs. O(1) Memory)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_thesis_fig2_pareto(exp2: Dict, out_path: Path) -> None:
    """Contribution 2: Pareto frontier of Hit Ratio vs. Eviction Latency (µs/miss)."""
    pts = exp2["points"]
    fig, ax = plt.subplots(figsize=(10.6, 6.0))

    family_styles = {
        "Stateless Pool (m=k)": {"color": "#64748B", "marker": "o", "s": 78},
        "Lazy Pool (k, m)":     {"color": "#2563EB", "marker": "D", "s": 100},
        "ML Max-Heap":          {"color": "#DC2626", "marker": "s", "s": 115},
        "Heuristic SOTA":       {"color": "#16A34A", "marker": "^", "s": 98},
    }

    # Hand-tuned offsets to prevent any label overlap
    offsets = {
        "k=16,m=2": (7, -2),
        "k=16,m=4": (-62, 10),
        "k=32,m=4": (-64, -4),
        "k=64,m=4": (-58, -14),
        "k=32,m=8": (-26, -15),
        "k=64,m=8": (6, -13),
        "k=4":      (7, -3),
        "k=8":      (7, -5),
        "k=16":     (-24, 9),
        "k=32":     (-4, 9),
        "k=64":     (-12, 9),
        "Heap":     (-2, 9),
    }

    for fam, st in family_styles.items():
        group = [p for p in pts if p["family"] == fam]
        if not group:
            continue
        xs = [p["eviction_us"] for p in group]
        ys = [p["hit_ratio_pct"] for p in group]
        ax.scatter(xs, ys, label=fam, color=st["color"], marker=st["marker"], s=st["s"], zorder=4, edgecolors="white", linewidth=0.7)
        if fam in ("Stateless Pool (m=k)", "Lazy Pool (k, m)"):
            order = np.argsort(xs)
            ax.plot([xs[i] for i in order], [ys[i] for i in order], color=st["color"], ls="--" if "Stateless" in fam else "-", lw=1.7, alpha=0.85, zorder=3)
        for p in group:
            dx, dy = offsets.get(p["label"], (6, 4))
            ax.annotate(
                p["label"],
                (p["eviction_us"], p["hit_ratio_pct"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.9,
                color="#1F2937",
            )

    ax.set_xscale("log")
    ax.set_xlabel("Scoring + Eviction Latency (µs / miss, log scale)")
    ax.set_ylabel("Object Hit Ratio (%)")
    ax.set_title(
        f"Contribution 2: Pareto Frontier — Hit Ratio vs. Latency (Capacity = {exp2['capacity_objs']} objects)"
    )
    ax.legend(frameon=True, loc="lower right")
    ax.grid(True, which="both", alpha=0.35)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_thesis_fig3_drift(exp3: Dict, out_path: Path) -> None:
    """Contribution 3: 4-phase ADWIN vs. Page-Hinkley drift recovery time series."""
    series = exp3["series"]
    bounds = exp3["phase_boundaries"]
    total = exp3["total_requests"]

    styles = {
        "Belady OPT":                {"color": "#111827", "ls": "--", "lw": 2.3, "zorder": 6},
        "ML-Thesis (ADWIN)":         {"color": "#2563EB", "ls": "-",  "lw": 2.5, "zorder": 5},
        "ML-Thesis (Page-Hinkley)":  {"color": "#0891B2", "ls": "-",  "lw": 2.2, "zorder": 5},
        "ML-Offline (No Adapt)":     {"color": "#DC2626", "ls": "-.", "lw": 1.9, "zorder": 4},
        "SIEVE":                     {"color": "#16A34A", "ls": "-",  "lw": 1.6, "zorder": 3},
        "W-TinyLFU":                 {"color": "#D97706", "ls": ":",  "lw": 1.8, "zorder": 3},
        "ARC":                       {"color": "#9333EA", "ls": ":",  "lw": 1.6, "zorder": 2},
        "LRU":                       {"color": "#EF4444", "ls": ":",  "lw": 1.5, "zorder": 2},
    }

    fig, ax = plt.subplots(figsize=(13.6, 5.8))
    phase_colors = ["#EEF2FF", "#FEF3C7", "#ECFDF5", "#F3E8FF"]
    for idx, (start, label) in enumerate(bounds):
        end = bounds[idx + 1][0] if idx + 1 < len(bounds) else total
        ax.axvspan(start / 1000.0, end / 1000.0, color=phase_colors[idx % len(phase_colors)], alpha=0.55, zorder=0)
        if idx > 0:
            ax.axvline(start / 1000.0, color="#374151", ls="--", lw=1.2, alpha=0.75, zorder=1)
        ax.text(
            (start + end) / 2000.0,
            97.5,
            label,
            ha="center",
            va="top",
            fontsize=9.2,
            fontweight="bold",
            color="#1F2937",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.82, edgecolor="none"),
        )

    adw_marked = False
    for pol_name, info in series.items():
        xs = [p / 1000.0 for p in info["positions"]]
        ys = info["hit_ratios"]
        st = styles.get(pol_name, {"color": "#64748B", "ls": "-", "lw": 1.5, "zorder": 2})
        ax.plot(
            xs,
            ys,
            label=f"{pol_name} ({info['overall_hr_pct']:.1f}%)",
            color=st["color"],
            linestyle=st["ls"],
            linewidth=st["lw"],
            zorder=st["zorder"],
        )
        if pol_name == "ML-Thesis (ADWIN)":
            for rt in info.get("retrain_events", []):
                ax.axvline(
                    rt / 1000.0,
                    color="#2563EB",
                    ls=":",
                    lw=1.7,
                    alpha=0.9,
                    label="ADWIN Retrain Trigger" if not adw_marked else None,
                    zorder=4,
                )
                adw_marked = True

    ax.set_ylim(-2, 102)
    ax.set_xlim(0, total / 1000.0)
    ax.set_xlabel("Request Index (thousands)")
    ax.set_ylabel("Rolling Hit Ratio (%)")
    ax.set_title(
        f"Contribution 3: 4-Phase Adversarial Drift Recovery (ADWIN & Page-Hinkley + Local Belady Reservoir, Cap={exp3['capacity_objs']})"
    )
    ax.legend(loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, -0.15))
    ax.grid(True, alpha=0.3)
    fig.subplots_adjust(bottom=0.24)
    fig.savefig(out_path)
    plt.close(fig)


def plot_thesis_fig4_matrix(exp4: Dict, out_path: Path) -> None:
    """Complete 8-policy x 6-workload heatmap matrix."""
    workloads = exp4["workloads"]
    policies = exp4["policies"]
    matrix = exp4["matrix"]

    data = np.array([[matrix[p][w] for w in workloads] for p in policies], dtype=float)
    fig, ax = plt.subplots(figsize=(11.8, 5.8))
    sns.heatmap(
        data,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        xticklabels=workloads,
        yticklabels=policies,
        cbar_kws={"label": "Hit Ratio / Byte Hit Ratio (%)"},
        linewidths=0.6,
        ax=ax,
    )
    ax.set_title("Thesis Evaluation Matrix: Hit Ratio (%) Across Classic, SOTA, ML, and Belady OPT")
    ax.set_xlabel("Workload Regime")
    ax.set_ylabel("Replacement Policy")
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def generate_all_thesis_plots(results: Dict, out_dir: Path) -> List[Path]:
    _apply_theme()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        out_dir / "thesis_fig1_sketch_ablation.png",
        out_dir / "thesis_fig2_pareto_frontier.png",
        out_dir / "thesis_fig3_adwin_ph_drift.png",
        out_dir / "thesis_fig4_full_matrix.png",
    ]
    plot_thesis_fig1_sketch_ablation(results["exp1_sketch_ablation"], paths[0])
    plot_thesis_fig2_pareto(results["exp2_pareto_frontier"], paths[1])
    plot_thesis_fig3_drift(results["exp3_drift_adaptation"], paths[2])
    plot_thesis_fig4_matrix(results["exp4_full_matrix"], paths[3])
    return paths
