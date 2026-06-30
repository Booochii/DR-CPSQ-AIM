from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs_v2" / "computer_review"
OUT = ROOT / "outputs_v2" / "latex_manuscript" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "legend.frameon": False,
    }
)


def save(fig, name):
    for ext in ("pdf", "svg", "png"):
        kwargs = {"dpi": 500} if ext == "png" else {}
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", **kwargs)
    plt.close(fig)


summary = pd.read_csv(DATA / "all_experiment_summary.csv")

ablation_order = [
    "ablation_no_time",
    "full_ecp_time",
    "ablation_no_ecp",
    "ablation_fixed_slots",
    "loss_no_aux",
    "loss_low_aux",
    "loss_high_aux",
]
ablation_labels = [
    "Frequency-only\n(final)",
    "+ synthetic time",
    "No cross-panel\nattention",
    "Fixed output\nslots",
    "No auxiliary\nlosses",
    "Low auxiliary\nweights",
    "High auxiliary\nweights",
]
abl = summary.set_index("run_name").loc[ablation_order]
base = pd.read_csv(DATA / "baselines" / "baseline_summary.csv").sort_values("mean_error_cm")

fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.75), gridspec_kw={"wspace": 0.38})
colors = ["#2F6B8A"] + ["#9EB6C3"] * (len(abl) - 1)
axes[0].bar(np.arange(len(abl)), abl["fusion_mean_error_cm"], color=colors, width=0.72)
axes[0].set_xticks(np.arange(len(abl)), ablation_labels, rotation=28, ha="right")
axes[0].set_ylabel("Fused mean error (cm)")
axes[0].set_ylim(0, 4.6)
axes[0].set_title("a  Component and loss ablations", loc="left", fontweight="bold")
for i, value in enumerate(abl["fusion_mean_error_cm"]):
    axes[0].text(i, value + 0.08, f"{value:.2f}", ha="center", fontsize=7)

model_value = float(abl.iloc[0]["fusion_mean_error_cm"])
methods = ["Proposed"] + base["method"].tolist()
values = [model_value] + base["mean_error_cm"].tolist()
axes[1].barh(np.arange(len(methods)), values, color=["#2F6B8A"] + ["#C9B7A5"] * len(base))
axes[1].set_yticks(np.arange(len(methods)), [m.replace("_", " ") for m in methods])
axes[1].invert_yaxis()
axes[1].set_xlabel("Mean error (cm)")
axes[1].set_xlim(0, 12.8)
axes[1].set_title("b  Comparison with oracle-count baselines", loc="left", fontweight="bold")
for i, value in enumerate(values):
    axes[1].text(value + 0.15, i, f"{value:.2f}", va="center", fontsize=7)
save(fig, "fig_review_ablation_baselines")


cv = summary[summary["run_name"].str.startswith("cv_fold")].copy()
cv["fold"] = cv["cv_fold"].astype(int)
fig, ax = plt.subplots(figsize=(4.9, 2.75))
x = cv["fold"].to_numpy()
ax.plot(x, cv["fusion_mean_error_cm"], "o-", color="#2F6B8A", lw=1.8, label="All scenes")
ax.plot(x, cv["fusion_single_mean_cm"], "s--", color="#4C956C", lw=1.4, label="Single source")
ax.plot(x, cv["fusion_dual_mean_cm"], "^--", color="#C75C5C", lw=1.4, label="Dual source")
mean = cv["fusion_mean_error_cm"].mean()
sd = cv["fusion_mean_error_cm"].std(ddof=1)
ax.axhspan(mean - sd, mean + sd, color="#2F6B8A", alpha=0.10)
ax.axhline(mean, color="#2F6B8A", alpha=0.45, lw=1)
ax.set_xticks(x, [f"Fold {i + 1}" for i in x])
ax.set_ylabel("Fused mean error (cm)")
ax.set_ylim(2, 8.3)
ax.set_title("Five-fold scene-level cross-validation", fontweight="bold")
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
ax.text(
    0.98,
    0.92,
    f"Overall: {mean:.2f} ± {sd:.2f} cm",
    transform=ax.transAxes,
    va="top",
    ha="right",
    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.5},
)
save(fig, "fig_review_cross_validation")


rob = pd.read_csv(DATA / "robustness" / "robustness_summary.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.55), gridspec_kw={"wspace": 0.42})

snr = rob[rob["perturbation"] == "snr_db"].sort_values("level")
axes[0].errorbar(
    snr["level"],
    snr["mean_error_cm"],
    yerr=snr["between_repeat_sd_cm"],
    marker="o",
    color="#2F6B8A",
    capsize=2,
)
axes[0].axhline(rob.loc[rob["perturbation"] == "clean", "mean_error_cm"].iloc[0], ls="--", color="#777777")
axes[0].set_xlabel("SNR (dB)")
axes[0].set_ylabel("Mean error (cm)")
axes[0].set_title("a  Additive noise", loc="left", fontweight="bold")

drop = rob[rob["perturbation"] == "sensor_dropout"].sort_values("level")
axes[1].bar(drop["level"].astype(int).astype(str), drop["mean_error_cm"], color="#C75C5C")
axes[1].errorbar(
    np.arange(len(drop)),
    drop["mean_error_cm"],
    yerr=drop["between_repeat_sd_cm"],
    fmt="none",
    ecolor="#333333",
    capsize=2,
)
axes[1].set_xlabel("Dropped sensors")
axes[1].set_title("b  Sensor loss", loc="left", fontweight="bold")

gain = rob[rob["perturbation"] == "gain_std"].sort_values("level")
phase = rob[rob["perturbation"] == "phase_deg"].sort_values("level")
axes[2].plot(gain["level"] * 100, gain["mean_error_cm"], "o-", color="#4C956C", label="Gain variation")
axes[2].plot(phase["level"], phase["mean_error_cm"], "s-", color="#B07AA1", label="Phase error")
axes[2].set_xlabel("Perturbation level (%) / (degree)")
axes[2].set_title("c  Calibration errors", loc="left", fontweight="bold")
axes[2].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.52, 1.18), ncol=2, borderaxespad=0.0)
for ax in axes:
    ax.set_ylim(3.0, 8.2)
save(fig, "fig_review_robustness")
