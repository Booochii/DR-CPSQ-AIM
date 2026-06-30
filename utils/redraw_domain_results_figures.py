from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DR = ROOT / "outputs_v2" / "domain_randomization"
CR = ROOT / "outputs_v2" / "computer_review"
OUT = ROOT / "outputs_v2" / "latex_manuscript" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

COL = {
    "blue": "#4E79A7",
    "blue_light": "#A8C4DD",
    "red": "#D96868",
    "red_light": "#E9B1B1",
    "green": "#5A9B6E",
    "green_light": "#B7D5BF",
    "gold": "#D5A84B",
    "gray": "#6B7280",
    "gray_light": "#D7DCE1",
    "dark": "#20242A",
}

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
        "legend.fontsize": 7,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def save(fig, stem):
    for ext in ("pdf", "svg", "png"):
        kwargs = {"dpi": 600} if ext == "png" else {}
        fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight", **kwargs)
    plt.close(fig)


def label(ax, text):
    ax.text(
        -0.12,
        1.08,
        text,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        va="top",
    )


def training_figure():
    hist = pd.read_csv(
        DR / "domain_randomized_no_time" / "training_history.csv"
    )
    best = int(hist["val_err_cm"].idxmin())
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.65), gridspec_kw={"wspace": 0.32})

    ax = axes[0]
    ax.plot(hist.epoch, hist.train_err_cm, color=COL["gray"], lw=1.3, label="Training")
    ax.plot(hist.epoch, hist.val_err_cm, color=COL["green"], lw=1.6, label="Validation")
    ax.scatter(
        hist.loc[best, "epoch"],
        hist.loc[best, "val_err_cm"],
        s=30,
        color=COL["red"],
        zorder=4,
    )
    ax.axvline(hist.loc[best, "epoch"], color=COL["red"], ls=":", lw=0.9)
    ax.annotate(
        f"selected epoch {int(hist.loc[best, 'epoch'])}\n"
        f"{hist.loc[best, 'val_err_cm']:.2f} cm",
        xy=(hist.loc[best, "epoch"], hist.loc[best, "val_err_cm"]),
        xytext=(-72, 28),
        textcoords="offset points",
        arrowprops={"arrowstyle": "-", "color": COL["red"], "lw": 0.8},
        fontsize=7,
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Localization error (cm)")
    ax.set_title("Domain-randomized training", loc="left", fontweight="bold")
    ax.legend(loc="upper right")
    label(ax, "a")

    ax = axes[1]
    gap = hist.val_err_cm - hist.train_err_cm
    window = 15
    smooth = gap.rolling(window, center=True, min_periods=1).mean()
    ax.fill_between(hist.epoch, 0, gap, color=COL["blue_light"], alpha=0.35)
    ax.plot(hist.epoch, smooth, color=COL["blue"], lw=1.5, label=f"{window}-epoch mean")
    ax.axhline(0, color=COL["dark"], lw=0.7)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation - training error (cm)")
    ax.set_title("Generalization gap", loc="left", fontweight="bold")
    ax.legend(loc="upper left")
    label(ax, "b")
    save(fig, "training_dynamics_source_query")


def frequency_figure():
    pred = pd.read_csv(
        DR / "domain_randomized_no_time" / "test_predictions.csv"
    )
    grouped = pred.groupby(["Frequency", "N_sources"])["Avg_Error_cm"]
    mean = grouped.mean().unstack()
    p90 = grouped.quantile(0.90).unstack()
    all_mean = pred.groupby("Frequency")["Avg_Error_cm"].mean()
    reliability = 1.0 / (all_mean + 1e-8)
    reliability /= reliability.max()
    freqs = mean.index.to_numpy()

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.55), gridspec_kw={"wspace": 0.42})
    ax = axes[0]
    ax.plot(freqs, mean[1], "o-", color=COL["blue"], lw=1.5, ms=3.8, label="Single source")
    ax.plot(freqs, mean[2], "s-", color=COL["red"], lw=1.5, ms=3.6, label="Dual source")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean error (cm)")
    display_ticks = np.array([200, 1000, 2000, 3000])
    ax.set_xticks(display_ticks)
    ax.tick_params(axis="x", rotation=0)
    ax.set_title("Frequency-wise localization", loc="left", fontweight="bold")
    ax.legend(loc="upper right")
    label(ax, "a")

    ax = axes[1]
    ax.plot(freqs, p90[1], "o-", color=COL["blue"], lw=1.5, ms=3.8)
    ax.plot(freqs, p90[2], "s-", color=COL["red"], lw=1.5, ms=3.6)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("P90 error (cm)")
    ax.set_xticks(display_ticks)
    ax.tick_params(axis="x", rotation=0)
    ax.set_title("Upper-tail error", loc="left", fontweight="bold")
    label(ax, "b")

    ax = axes[2]
    order = np.arange(len(freqs))
    ax.barh(order, reliability.loc[freqs], color=COL["green"], height=0.62)
    ax.set_yticks(order, [f"{int(f)}" for f in freqs])
    ax.set_xlabel("Relative reliability")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_xlim(0, 1.08)
    ax.set_title("Empirical reliability", loc="left", fontweight="bold")
    label(ax, "c")
    save(fig, "fig_frequency_reliability")


def main_results_figure():
    pred = pd.read_csv(
        DR / "domain_randomized_no_time" / "test_predictions.csv"
    )
    fused = pd.read_csv(
        DR / "domain_randomized_no_time" / "frequency_fused_predictions.csv"
    )
    rng = np.random.default_rng(17)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.15, 3.15),
        gridspec_kw={"wspace": 0.40, "width_ratios": [1.05, 1.0, 1.18]},
    )

    ax = axes[0]
    raw = pred["Avg_Error_cm"].to_numpy()
    fused_all = fused["Avg_Fusion_Error_cm"].to_numpy()
    bp = ax.boxplot([raw, fused_all], patch_artist=True, widths=0.52, showfliers=False)
    for patch, color in zip(bp["boxes"], [COL["gray_light"], COL["green_light"]]):
        patch.set_facecolor(color)
        patch.set_edgecolor(COL["dark"])
    ax.scatter(rng.normal(1, 0.045, len(raw)), raw, color=COL["gray"], s=7, alpha=0.20)
    ax.scatter(rng.normal(2, 0.045, len(fused_all)), fused_all, color=COL["green"], s=18, alpha=0.65)
    ax.set_xticks([1, 2], ["Single-\nfrequency", "Multi-frequency\nfusion"])
    ax.set_ylabel("Localization error (cm)")
    ax.set_title("Fusion reduces dispersion", loc="left", fontweight="bold")
    ax.set_ylim(0, 12.5)
    label(ax, "a")

    ax = axes[1]
    single = fused.loc[fused.N_sources == 1, "Avg_Fusion_Error_cm"].to_numpy()
    dual = fused.loc[fused.N_sources == 2, "Avg_Fusion_Error_cm"].to_numpy()
    bp = ax.boxplot([single, dual], patch_artist=True, widths=0.52, showfliers=False)
    for patch, color in zip(bp["boxes"], [COL["blue_light"], COL["red_light"]]):
        patch.set_facecolor(color)
        patch.set_edgecolor(COL["dark"])
    ax.scatter(rng.normal(1, 0.045, len(single)), single, color=COL["blue"], s=20, alpha=0.70)
    ax.scatter(rng.normal(2, 0.045, len(dual)), dual, color=COL["red"], s=20, alpha=0.70)
    ax.set_xticks([1, 2], [f"Single (n={len(single)})", f"Dual (n={len(dual)})"])
    ax.set_ylabel("Fused localization error (cm)")
    ax.set_title("Error by source count", loc="left", fontweight="bold")
    ax.set_ylim(0, 11.2)
    ax.text(1, 10.55, f"mean {single.mean():.2f}", ha="center", fontsize=7)
    ax.text(2, 10.55, f"mean {dual.mean():.2f}", ha="center", fontsize=7)
    label(ax, "b")

    ax = axes[2]
    freq_stats = pred.groupby(["Frequency", "N_sources"])["Avg_Error_cm"].mean().unstack()
    freqs = freq_stats.index.to_numpy()
    ax.plot(freqs, freq_stats[1], "o-", color=COL["blue"], lw=1.5, ms=3.8, label="Single source")
    ax.plot(freqs, freq_stats[2], "s-", color=COL["red"], lw=1.5, ms=3.6, label="Dual source")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean single-frequency error (cm)")
    ax.set_xticks([200, 1000, 2000, 3000])
    ax.set_title("Frequency-dependent error", loc="left", fontweight="bold")
    ax.legend(loc="upper right")
    label(ax, "c")
    save(fig, "error_distribution")


def comparison_figure():
    summary = pd.read_csv(CR / "all_experiment_summary.csv").set_index("run_name")
    baselines = pd.read_csv(CR / "baselines" / "baseline_summary.csv")
    repeats = pd.read_csv(DR / "evaluation" / "domain_randomization_repeats.csv")

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.15, 2.75),
        gridspec_kw={"wspace": 0.62, "width_ratios": [1.05, 1.22, 1.0]},
    )

    ax = axes[0]
    labels = ["No ECP", "Fixed slots", "+ synthetic time", "Frequency-only"]
    values = [
        summary.loc["ablation_no_ecp", "fusion_mean_error_cm"],
        summary.loc["ablation_fixed_slots", "fusion_mean_error_cm"],
        summary.loc["full_ecp_time", "fusion_mean_error_cm"],
        summary.loc["ablation_no_time", "fusion_mean_error_cm"],
    ]
    colors = [COL["gray_light"], COL["gray_light"], COL["gold"], COL["blue"]]
    ax.bar(np.arange(4), values, color=colors, width=0.68)
    ax.set_xticks(np.arange(4), labels, rotation=34, ha="right")
    ax.set_ylabel("Clean fused error (cm)")
    ax.set_ylim(0, 4.55)
    ax.set_title("Architecture components", loc="left", fontweight="bold")
    for i, v in enumerate(values):
        ax.text(i, v + 0.07, f"{v:.2f}", ha="center", fontsize=6.8)
    label(ax, "a")

    ax = axes[1]
    base = baselines.sort_values("mean_error_cm")
    baseline_names = {
        "knn_k3": "kNN (k=3)",
        "matched_field_dictionary": "Matched field",
        "mlp": "MLP",
        "ridge": "Ridge",
    }
    names = ["Proposed"] + [baseline_names.get(x, x.replace("_", " ")) for x in base.method]
    vals = [summary.loc["ablation_no_time", "fusion_mean_error_cm"]] + base.mean_error_cm.tolist()
    ax.barh(np.arange(len(names)), vals, color=[COL["blue"]] + [COL["gray_light"]] * len(base))
    ax.set_yticks(np.arange(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("Mean error (cm)")
    ax.set_title("Oracle-count baselines", loc="left", fontweight="bold")
    for i, v in enumerate(vals):
        ax.text(v + 0.13, i, f"{v:.2f}", va="center", fontsize=6.5)
    ax.set_xlim(0, 12.8)
    label(ax, "b")

    ax = axes[2]
    clean = repeats[repeats.condition == "clean"].set_index("model")
    rand = repeats[repeats.condition == "randomized"].groupby("model").mean(numeric_only=True)
    x = np.arange(2)
    width = 0.34
    controlled = [clean.loc["baseline", "mean_error_cm"], rand.loc["baseline", "mean_error_cm"]]
    domain = [clean.loc["domain_randomized", "mean_error_cm"], rand.loc["domain_randomized", "mean_error_cm"]]
    ax.bar(x - width / 2, controlled, width, color=COL["blue"], label="Idealized")
    ax.bar(x + width / 2, domain, width, color=COL["green"], label="Domain-randomized")
    ax.set_xticks(x, ["Clean", "Perturbed"])
    ax.set_ylabel("Mean error (cm)")
    ax.set_ylim(0, 5.1)
    ax.set_title("Robustness trade-off", loc="left", fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98), borderaxespad=0.0)
    label(ax, "c")
    save(fig, "model_comparison")


def main():
    training_figure()
    frequency_figure()
    main_results_figure()
    comparison_figure()
    print(f"Updated figures written to {OUT}")


if __name__ == "__main__":
    main()
