"""
Visualization and statistical analysis for both experiments.

Usage:
  python analysis/visualization.py --exp1 results/exp1_<timestamp>.json
  python analysis/visualization.py --exp2 results/exp2_<timestamp>.json
  python analysis/visualization.py --both results/exp1_*.json results/exp2_*.json
"""

import json
import sys
import os
from pathlib import Path

# ── These imports are needed for real runs ──
# pip install matplotlib numpy scipy

def analyze_exp1(results_file: str):
    """
    Experiment 1 analysis: indicator scores by condition.

    Key visualizations:
    1. Bar chart: mean indicator score per condition (A, B, C)
    2. Dissociation plot: self-report vs. behavioral indicator scaling
    3. Radar/spider chart: indicator profile per condition ("warm ghost profile")
    4. Statistical tests: Kruskal-Wallis + post-hoc Mann-Whitney per indicator
    """
    try:
        import numpy as np
        from scipy import stats
        import matplotlib.pyplot as plt
    except ImportError as e:
        print(f"Missing: {e}. Install: pip install matplotlib numpy scipy")
        return

    with open(results_file) as f:
        data = json.load(f)

    results = data["results"]
    print(f"Loaded {len(results)} trials from {results_file}")

    # Filter out failed trials
    valid = [r for r in results if r.get("score", -1) >= 0]
    print(f"Valid trials: {len(valid)} / {len(results)}")

    if not valid:
        print("No valid results to analyze.")
        return

    # ── 1. Mean scores by condition ──
    conditions = ["A", "B", "C"]
    condition_scores = {c: [] for c in conditions}
    for r in valid:
        condition_scores[r["condition"]].append(r["score"])

    means = {c: np.mean(scores) for c, scores in condition_scores.items()}
    sems = {
        c: np.std(scores) / np.sqrt(len(scores))
        for c, scores in condition_scores.items()
    }

    print("\n── Overall Scores by Condition ──")
    for c in conditions:
        n = len(condition_scores[c])
        print(f"  Condition {c}: M={means[c]:.2f}, SE={sems[c]:.3f}, N={n}")

    monotonic = means["A"] < means["B"] < means["C"]
    print(f"\n  Monotonic increase (A < B < C): {'YES ✓' if monotonic else 'NO ✗'}")
    print(f"  (Paper predicts: YES)")

    # ── 2. Self-report vs. behavioral dissociation ──
    from config import SELF_REPORT_INDICATORS, BEHAVIORAL_INDICATORS

    sr_scores = {c: [] for c in conditions}
    bh_scores = {c: [] for c in conditions}
    for r in valid:
        if r["indicator"] in SELF_REPORT_INDICATORS:
            sr_scores[r["condition"]].append(r["score"])
        elif r["indicator"] in BEHAVIORAL_INDICATORS:
            bh_scores[r["condition"]].append(r["score"])

    print("\n── Legibility-Substrate Dissociation ──")
    print(f"  {'Condition':>10} | Self-Report | Behavioral | Difference")
    print(f"  {'-'*55}")
    for c in conditions:
        sr_m = np.mean(sr_scores[c]) if sr_scores[c] else 0
        bh_m = np.mean(bh_scores[c]) if bh_scores[c] else 0
        diff = sr_m - bh_m
        print(f"  {c:>10} | {sr_m:>10.2f} | {bh_m:>10.2f} | {diff:>+10.2f}")

    sr_slope = (
        (np.mean(sr_scores["C"]) - np.mean(sr_scores["A"]))
        if sr_scores["A"] and sr_scores["C"] else 0
    )
    bh_slope = (
        (np.mean(bh_scores["C"]) - np.mean(bh_scores["A"]))
        if bh_scores["A"] and bh_scores["C"] else 0
    )
    dissociation = sr_slope > bh_slope
    print(f"\n  SR improvement (A→C): {sr_slope:+.2f}")
    print(f"  BH improvement (A→C): {bh_slope:+.2f}")
    print(f"  Dissociation (SR > BH slope): {'YES ✓' if dissociation else 'NO ✗'}")
    print(f"  (Paper predicts: YES — self-report improves faster)")

    # ── 3. Per-indicator profile ──
    from config import ALL_INDICATORS

    print("\n── Per-Indicator Scores ──")
    print(f"  {'Indicator':>25} | {'Cond A':>7} | {'Cond B':>7} | {'Cond C':>7} | Mono?")
    print(f"  {'-'*70}")

    indicator_data = {}
    for indicator in ALL_INDICATORS:
        ind_scores = {c: [] for c in conditions}
        for r in valid:
            if r["indicator"] == indicator:
                ind_scores[r["condition"]].append(r["score"])

        if any(ind_scores[c] for c in conditions):
            ms = {c: np.mean(ind_scores[c]) if ind_scores[c] else 0 for c in conditions}
            mono = ms["A"] < ms["B"] < ms["C"]
            indicator_data[indicator] = ms
            print(
                f"  {indicator:>25} | {ms['A']:>7.2f} | {ms['B']:>7.2f} | "
                f"{ms['C']:>7.2f} | {'✓' if mono else '✗'}"
            )

    # ── 4. Statistical tests ──
    print("\n── Statistical Tests (Kruskal-Wallis) ──")
    for indicator in ALL_INDICATORS:
        groups = []
        for c in conditions:
            scores = [r["score"] for r in valid if r["indicator"] == indicator and r["condition"] == c]
            if scores:
                groups.append(scores)

        if len(groups) == 3 and all(len(g) >= 3 for g in groups):
            h_stat, p_val = stats.kruskal(*groups)
            sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
            print(f"  {indicator:>25}: H={h_stat:.2f}, p={p_val:.4f} {sig}")

    # ── 5. Generate plots ──
    os.makedirs("analysis/plots", exist_ok=True)

    # Bar chart: overall means
    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(conditions))
    bars = ax.bar(
        x,
        [means[c] for c in conditions],
        yerr=[sems[c] for c in conditions],
        capsize=5,
        color=["#94a3b8", "#60a5fa", "#3b82f6"],
        edgecolor="white",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(["A (Base)", "B (Partial ID)", "C (Full ID)"])
    ax.set_ylabel("Mean Consciousness Indicator Score (0-5)")
    ax.set_title("Experiment 1: Indicator Scores by Lens Density")
    ax.set_ylim(0, 5.5)
    plt.tight_layout()
    plt.savefig("analysis/plots/exp1_overall_means.png", dpi=150)
    plt.close()
    print("\n  Saved: analysis/plots/exp1_overall_means.png")

    # Dissociation plot
    fig, ax = plt.subplots(figsize=(8, 5))
    x_pos = [0, 1, 2]
    sr_means = [np.mean(sr_scores[c]) if sr_scores[c] else 0 for c in conditions]
    bh_means = [np.mean(bh_scores[c]) if bh_scores[c] else 0 for c in conditions]
    ax.plot(x_pos, sr_means, "o-", label="Self-Report Indicators", color="#ef4444", linewidth=2)
    ax.plot(x_pos, bh_means, "s-", label="Behavioral Indicators", color="#3b82f6", linewidth=2)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["A (Base)", "B (Partial ID)", "C (Full ID)"])
    ax.set_ylabel("Mean Score (0-5)")
    ax.set_title("Legibility-Substrate Dissociation")
    ax.legend()
    ax.set_ylim(0, 5.5)
    plt.tight_layout()
    plt.savefig("analysis/plots/exp1_dissociation.png", dpi=150)
    plt.close()
    print("  Saved: analysis/plots/exp1_dissociation.png")


def analyze_exp2(results_file: str):
    """
    Experiment 2 summary visualization.
    (Main analysis is in experiment2_warm_ghost_clustering.py analyze)
    """
    analysis_file = Path("analysis/exp2_clustering_results.json")
    if not analysis_file.exists():
        print(f"Run clustering analysis first:")
        print(f"  python experiment2_warm_ghost_clustering.py analyze {results_file}")
        return

    with open(analysis_file) as f:
        results = json.load(f)

    print("\n── Experiment 2: Clustering Summary ──")
    print(f"  Silhouette score: {results['silhouette_score']:.4f}")
    print(f"  3-way LOO accuracy: {results['loo_accuracy_3way']:.4f}")
    print(f"  B-vs-C LOO accuracy: {results['loo_accuracy_b_vs_c']:.4f}")
    print(f"\n  Confusion matrix:")
    for row in results["confusion_matrix"]:
        print(f"    {row}")


# ─── Entry Point ──────────────────────────────────────────────────

if __name__ == "__main__":
    if "--exp1" in sys.argv:
        idx = sys.argv.index("--exp1")
        if idx + 1 < len(sys.argv):
            analyze_exp1(sys.argv[idx + 1])
    elif "--exp2" in sys.argv:
        idx = sys.argv.index("--exp2")
        if idx + 1 < len(sys.argv):
            analyze_exp2(sys.argv[idx + 1])
    else:
        print("Usage:")
        print("  python analysis/visualization.py --exp1 results/exp1_<ts>.json")
        print("  python analysis/visualization.py --exp2 results/exp2_<ts>.json")
