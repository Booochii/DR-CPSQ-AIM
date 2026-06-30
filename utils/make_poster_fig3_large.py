from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
QUERY = ROOT / "outputs_v2" / "query_experiments_remote_20260601"
OUT = ROOT / "outputs_v2" / "conference_poster" / "assets"

COLORS = {
    "gray": "#6B7280",
    "green": "#59A14F",
    "blue": "#4E79A7",
    "red": "#E15759",
    "dark": "#111827",
}


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 13,
        "axes.labelsize": 13,
        "axes.titlesize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 1.0,
    }
)


def panel_label(ax, label):
    ax.text(-0.14, 1.08, label, transform=ax.transAxes, fontsize=16, weight="bold", va="top")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(QUERY / "test_predictions.csv")
    fused = pd.read_csv(QUERY / "frequency_fused_predictions.csv")

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13.2, 4.2),
        dpi=220,
        gridspec_kw={"width_ratios": [0.95, 1.05, 1.10]},
    )

    ax = axes[0]
    data = [pred["Avg_Error_cm"].to_numpy(), fused["Avg_Fusion_Error_cm"].to_numpy()]
    bp = ax.boxplot(data, patch_artist=True, widths=0.58, showfliers=False)
    for patch, color in zip(bp["boxes"], [COLORS["gray"], COLORS["green"]]):
        patch.set_facecolor(color)
        patch.set_alpha(0.68)
    rng = np.random.default_rng(4)
    ax.scatter(rng.normal(1, 0.035, len(data[0])), data[0], s=18, color=COLORS["gray"], alpha=0.25, linewidths=0)
    ax.scatter(rng.normal(2, 0.035, len(data[1])), data[1], s=30, color=COLORS["green"], alpha=0.62, linewidths=0)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Single\nfrequency", "Multi-frequency\nfusion"])
    ax.set_ylabel("Localization error (cm)")
    ax.set_title("Fusion reduces scatter")
    ax.set_ylim(0, max(pred["Avg_Error_cm"].quantile(0.98), fused["Avg_Fusion_Error_cm"].max()) * 1.16)
    panel_label(ax, "A")

    ax = axes[1]
    groups = [
        fused.loc[fused["N_sources"] == 1, "Avg_Fusion_Error_cm"].to_numpy(),
        fused.loc[fused["N_sources"] == 2, "Avg_Fusion_Error_cm"].to_numpy(),
    ]
    labels = ["Single", "Dual"]
    colors = [COLORS["blue"], COLORS["red"]]
    bp = ax.boxplot(groups, patch_artist=True, widths=0.58, showfliers=False)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.68)
    for i, vals in enumerate(groups, 1):
        ax.scatter(np.random.default_rng(20 + i).normal(i, 0.035, len(vals)), vals, s=34, color=colors[i - 1], alpha=0.68, linewidths=0)
        ax.text(i, max(vals) + 0.34, f"mean {np.mean(vals):.2f}", ha="center", fontsize=12, color=COLORS["dark"])
    ax.set_xticks([1, 2])
    ax.set_xticklabels(labels)
    ax.set_ylabel("Fused error (cm)")
    ax.set_title("Single vs. dual source")
    panel_label(ax, "B")

    ax = axes[2]
    freq_stats = pred.groupby(["Frequency", "N_sources"])["Avg_Error_cm"].mean().reset_index()
    for n, label, color in [(1, "Single source", COLORS["blue"]), (2, "Dual source", COLORS["red"])]:
        sub = freq_stats[freq_stats["N_sources"] == n]
        ax.plot(sub["Frequency"], sub["Avg_Error_cm"], marker="o", markersize=6.2, linewidth=2.0, label=label, color=color)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean single-frequency error (cm)")
    ax.set_title("Frequency-dependent error")
    ax.legend(loc="best")
    panel_label(ax, "C")

    fig.tight_layout(w_pad=2.0)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"fig3_error_distribution_large.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(OUT / "fig3_error_distribution_large.png")


if __name__ == "__main__":
    main()
