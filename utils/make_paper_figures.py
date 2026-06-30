import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs_v2" / "paper_figures"
QUERY = ROOT / "outputs_v2" / "query_experiments_remote_20260601"
HEATMAP = ROOT / "outputs_v2" / "heatmap_experiments_remote_20260601"
PAIR = ROOT / "outputs_v2" / "pair_weight_experiments_remote_20260529"
PRESENT = ROOT / "outputs_v2" / "presentation_summary" / "internal_time_residual_analysis"
DATA = ROOT / "4cm" / "scan2" / "processed"


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "legend.frameon": False,
        "figure.dpi": 150,
    }
)

COLORS = {
    "blue": "#4E79A7",
    "orange": "#F28E2B",
    "green": "#59A14F",
    "red": "#E15759",
    "purple": "#B07AA1",
    "gray": "#6B7280",
    "lightgray": "#E5E7EB",
    "dark": "#111827",
}


def ensure_out():
    OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name, png=True):
    ensure_out()
    base = OUT / name
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    if png:
        fig.savefig(base.with_suffix(".png"), dpi=450, bbox_inches="tight")
    plt.close(fig)


def panel_label(ax, label):
    if hasattr(ax, "text2D"):
        ax.text2D(-0.12, 1.08, label, transform=ax.transAxes, fontsize=9, weight="bold", va="top")
    else:
        ax.text(-0.12, 1.08, label, transform=ax.transAxes, fontsize=9, weight="bold", va="top")


def clean_scenario_label(s):
    return str(s).replace("Single ", "S ").replace("Double ", "D ")


def load_core():
    summary = pd.read_csv(QUERY / "summary.csv").iloc[0]
    pred = pd.read_csv(QUERY / "test_predictions.csv")
    fused = pd.read_csv(QUERY / "frequency_fused_predictions.csv")
    hist = pd.read_csv(QUERY / "training_history.csv")
    heatmap = pd.read_csv(HEATMAP / "heatmap_comparison_chinese.csv")
    pair = pd.read_csv(PAIR / "pair_weight_comparison_chinese.csv")
    return summary, pred, fused, hist, heatmap, pair


def fig_workflow_schematic():
    fig, ax = plt.subplots(figsize=(7.2, 2.25))
    ax.set_axis_off()
    items = [
        ("COMSOL torso-lung\nacoustic simulation", 0.02, "#DDEAF7"),
        ("Dual-planar vest\n48 sensors", 0.21, "#E8F2E4"),
        ("Frequency-domain\nsensor response", 0.40, "#F9E7D2"),
        ("Crackle-like\ntime waveform", 0.40, "#F6DDE3"),
        ("Frequency-time\nresidual fusion", 0.61, "#EEE7F4"),
        ("Source-query\nset decoder", 0.80, "#E4EEF3"),
    ]
    y = 0.50
    w = 0.155
    h = 0.48
    for text, x, color in items:
        box = FancyBboxPatch(
            (x, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.018,rounding_size=0.035",
            facecolor=color,
            edgecolor="#4B5563",
            linewidth=0.8,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=7.2, color=COLORS["dark"])
    arrows = [(0.175, 0.21), (0.365, 0.40), (0.555, 0.61), (0.765, 0.80)]
    for x0, x1 in arrows:
        ax.add_patch(
            FancyArrowPatch(
                (x0, y),
                (x1, y),
                arrowstyle="-|>",
                mutation_scale=8,
                linewidth=0.9,
                color="#4B5563",
            )
        )
    ax.add_patch(
        FancyArrowPatch((0.555, 0.36), (0.61, 0.43), arrowstyle="-|>", mutation_scale=8, linewidth=0.9, color="#4B5563")
    )
    ax.text(0.965, 0.50, "3D source\ncoordinates", ha="center", va="center", fontsize=7.2)
    ax.add_patch(FancyArrowPatch((0.955, 0.50), (0.925, 0.50), arrowstyle="<|-", mutation_scale=8, linewidth=0.9, color="#4B5563"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    save(fig, "fig1_workflow_schematic")


def fig_method_performance():
    _, _, _, _, heatmap, _ = load_core()
    query = pd.read_csv(QUERY / "summary.csv").iloc[0]
    methods = [
        ("Baseline\ncoord. slots", 4.0217, 2.78, 6.35),
        ("Single-channel\nheatmap", 5.11, 3.13, 8.82),
        ("Two-channel\nheatmap", 4.30, 2.34, 7.98),
        ("Source-query\ndecoder", query["fusion_mean_error_cm"], query["fusion_mean_n1_cm"], query["fusion_mean_n2_cm"]),
    ]
    df = pd.DataFrame(methods, columns=["Method", "Overall", "Single source", "Dual source"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.55), gridspec_kw={"width_ratios": [1.05, 1.0]})

    ax = axes[0]
    x = np.arange(len(df))
    ax.bar(x, df["Overall"], color=[COLORS["gray"], COLORS["orange"], COLORS["purple"], COLORS["green"]], width=0.62)
    ax.set_ylabel("Mean fused error (cm)")
    ax.set_xticks(x)
    ax.set_xticklabels(df["Method"], rotation=22, ha="right")
    ax.set_ylim(0, max(df["Overall"]) * 1.28)
    for i, v in enumerate(df["Overall"]):
        ax.text(i, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
    panel_label(ax, "a")

    ax = axes[1]
    width = 0.34
    ax.bar(x - width / 2, df["Single source"], width, color=COLORS["blue"], label="Single source")
    ax.bar(x + width / 2, df["Dual source"], width, color=COLORS["red"], label="Dual source")
    ax.set_ylabel("Mean fused error (cm)")
    ax.set_xticks(x)
    ax.set_xticklabels(df["Method"], rotation=22, ha="right")
    ax.set_ylim(0, max(df["Dual source"]) * 1.25)
    ax.legend(loc="upper left")
    panel_label(ax, "b")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig2_model_comparison")


def fig_raw_vs_fused_and_frequency():
    _, pred, fused, _, _, _ = load_core()
    pred = pred.copy()
    pred["Source type"] = np.where(pred["N_sources"] == 1, "Single", "Dual")
    fused = fused.copy()
    fused["Source type"] = np.where(fused["N_sources"] == 1, "Single", "Dual")

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45), gridspec_kw={"width_ratios": [0.95, 1.1, 1.05]})

    ax = axes[0]
    data = [
        pred["Avg_Error_cm"].to_numpy(),
        fused["Avg_Fusion_Error_cm"].to_numpy(),
    ]
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False)
    for patch, color in zip(bp["boxes"], [COLORS["gray"], COLORS["green"]]):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    ax.scatter(np.random.default_rng(4).normal(1, 0.035, len(data[0])), data[0], s=7, color=COLORS["gray"], alpha=0.22, linewidths=0)
    ax.scatter(np.random.default_rng(5).normal(2, 0.035, len(data[1])), data[1], s=13, color=COLORS["green"], alpha=0.55, linewidths=0)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Single\nfrequency", "Multi-frequency\nfusion"])
    ax.set_ylabel("Localization error (cm)")
    ax.set_ylim(0, max(pred["Avg_Error_cm"].quantile(0.98), fused["Avg_Fusion_Error_cm"].max()) * 1.12)
    panel_label(ax, "a")

    ax = axes[1]
    groups = []
    labels = []
    colors = []
    for n, label, color in [(1, "Single", COLORS["blue"]), (2, "Dual", COLORS["red"])]:
        groups.append(fused.loc[fused["N_sources"] == n, "Avg_Fusion_Error_cm"].to_numpy())
        labels.append(label)
        colors.append(color)
    bp = ax.boxplot(groups, patch_artist=True, widths=0.55, showfliers=False)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    for i, vals in enumerate(groups, 1):
        ax.scatter(np.random.default_rng(10 + i).normal(i, 0.035, len(vals)), vals, s=18, color=colors[i - 1], alpha=0.65, linewidths=0)
        ax.text(i, max(vals) + 0.22, f"mean {np.mean(vals):.2f}", ha="center", fontsize=6.2)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(labels)
    ax.set_ylabel("Fused error (cm)")
    panel_label(ax, "b")

    ax = axes[2]
    freq_stats = pred.groupby(["Frequency", "N_sources"])["Avg_Error_cm"].mean().reset_index()
    for n, label, color in [(1, "Single", COLORS["blue"]), (2, "Dual", COLORS["red"])]:
        sub = freq_stats[freq_stats["N_sources"] == n]
        ax.plot(sub["Frequency"], sub["Avg_Error_cm"], marker="o", markersize=3.5, linewidth=1.2, label=label, color=color)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean single-frequency error (cm)")
    ax.legend(loc="best")
    panel_label(ax, "c")

    fig.tight_layout(w_pad=1.2)
    save(fig, "fig3_error_distribution_and_frequency")


def fig_training_and_ablation():
    _, _, _, hist, _, pair = load_core()
    query = pd.read_csv(QUERY / "summary.csv").iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.15, 1.0]})

    ax = axes[0]
    ax.plot(hist["epoch"], hist["train_err_cm"], color=COLORS["gray"], linewidth=1.1, label="Training")
    ax.plot(hist["epoch"], hist["val_err_cm"], color=COLORS["green"], linewidth=1.3, label="Validation")
    best_idx = int(hist["val_err_cm"].idxmin())
    ax.scatter(hist.loc[best_idx, "epoch"], hist.loc[best_idx, "val_err_cm"], s=26, color=COLORS["red"], zorder=3)
    ax.text(
        hist.loc[best_idx, "epoch"] + 6,
        hist.loc[best_idx, "val_err_cm"] + 0.05,
        f"best {hist.loc[best_idx, 'val_err_cm']:.2f} cm",
        fontsize=6.4,
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean error (cm)")
    ax.legend(loc="upper right")
    panel_label(ax, "a")

    ax = axes[1]
    rows = [
        ("No pair\nconstraint", 4.02),
        ("Pair loss\n0.01", 4.92),
        ("Pair loss\n0.02", 6.61),
        ("Source\nquery", query["fusion_mean_error_cm"]),
    ]
    labels, vals = zip(*rows)
    ax.bar(np.arange(len(vals)), vals, color=[COLORS["gray"], COLORS["orange"], COLORS["red"], COLORS["green"]], width=0.62)
    ax.set_ylabel("Mean fused error (cm)")
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, max(vals) * 1.28)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.12, f"{v:.2f}", ha="center", fontsize=6.3)
    panel_label(ax, "b")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig4_training_and_ablation")


def fig_spatial_error():
    fused = pd.read_csv(QUERY / "frequency_fused_predictions.csv")
    fig = plt.figure(figsize=(7.9, 3.25), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.28)
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    ax2 = fig.add_subplot(gs[0, 1])

    err = fused["Avg_Fusion_Error_cm"].to_numpy()
    norm = mpl.colors.Normalize(vmin=0, vmax=max(8, np.nanmax(err)))
    cmap = mpl.colormaps["viridis"]
    for _, row in fused.iterrows():
        color = cmap(norm(row["Avg_Fusion_Error_cm"]))
        ax.scatter(row["True_X1"], row["True_Y1"], row["True_Z1"], marker="o", s=18, color=color)
        ax.scatter(row["Fused_X1"], row["Fused_Y1"], row["Fused_Z1"], marker="^", s=18, color=color, alpha=0.75)
        ax.plot([row["True_X1"], row["Fused_X1"]], [row["True_Y1"], row["Fused_Y1"]], [row["True_Z1"], row["Fused_Z1"]], color=color, alpha=0.45, linewidth=0.8)
        if int(row["N_sources"]) == 2:
            ax.scatter(row["True_X2"], row["True_Y2"], row["True_Z2"], marker="o", s=18, color=color)
            ax.scatter(row["Fused_X2"], row["Fused_Y2"], row["Fused_Z2"], marker="^", s=18, color=color, alpha=0.75)
            ax.plot([row["True_X2"], row["Fused_X2"]], [row["True_Y2"], row["Fused_Y2"]], [row["True_Z2"], row["Fused_Z2"]], color=color, alpha=0.45, linewidth=0.8)
    ax.set_xlabel("X (cm)")
    ax.set_ylabel("Y (cm)")
    ax.set_zlabel("Z (cm)")
    ax.view_init(elev=18, azim=-60)
    ax.set_title("True and fused predicted sources", pad=8, fontsize=7.5)
    panel_label(ax, "a")

    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax, shrink=0.58, pad=0.12, fraction=0.045)
    cbar.set_label("Error (cm)", labelpad=4)

    is_single = fused["N_sources"] == 1
    ax2.scatter(fused.loc[is_single, "Freq_Stability1_cm"], fused.loc[is_single, "Fusion_Error1_cm"], s=28, color=COLORS["blue"], alpha=0.78, linewidths=0, label="Single source")
    ax2.scatter(fused.loc[~is_single, "Freq_Stability1_cm"], fused.loc[~is_single, "Fusion_Error1_cm"], s=28, color=COLORS["red"], alpha=0.70, linewidths=0, label="Dual source")
    if "Freq_Stability2_cm" in fused.columns:
        d2 = fused[fused["N_sources"] == 2]
        ax2.scatter(d2["Freq_Stability2_cm"], d2["Fusion_Error2_cm"], s=28, color=COLORS["red"], alpha=0.42, linewidths=0)
    ax2.set_xlabel("Across-frequency stability (cm)")
    ax2.set_ylabel("Fused localization error (cm)")
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["blue"], markeredgecolor="none", markersize=5.5, label="Single source"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["red"], markeredgecolor="none", markersize=5.5, label="Dual source"),
    ]
    ax2.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.98), borderaxespad=0)
    panel_label(ax2, "b")

    save(fig, "fig5_spatial_error")


def extract_unique_sources():
    rows = []
    single_csv = DATA / "Clean_4cm_crackle_single_with_scan2.csv"
    dual_csv = DATA / "Clean_4cm_crackle_dual_with_scan2.csv"
    if single_csv.exists():
        s = pd.read_csv(single_csv, usecols=["Source_X", "Source_Y", "Source_Z"]).drop_duplicates()
        for _, r in s.iterrows():
            rows.append({"X": r.Source_X, "Y": r.Source_Y, "Z": r.Source_Z, "Source type": "Single-source design"})
    if dual_csv.exists():
        usecols = ["Source_X", "Source_Y", "Source_Z", "Source_X2", "Source_Y2", "Source_Z2"]
        d = pd.read_csv(dual_csv, usecols=usecols).drop_duplicates()
        for _, r in d.iterrows():
            rows.append({"X": r.Source_X, "Y": r.Source_Y, "Z": r.Source_Z, "Source type": "Dual-source design"})
            rows.append({"X": r.Source_X2, "Y": r.Source_Y2, "Z": r.Source_Z2, "Source type": "Dual-source design"})
    return pd.DataFrame(rows).drop_duplicates()


def fig_dataset_distribution():
    df = extract_unique_sources()
    if df.empty:
        return
    fig = plt.figure(figsize=(7.2, 2.8))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    colors = {"Single-source design": COLORS["blue"], "Dual-source design": COLORS["red"]}
    for k, sub in df.groupby("Source type"):
        ax.scatter(sub["X"], sub["Y"], sub["Z"], s=20, color=colors.get(k, COLORS["gray"]), label=f"{k} (n={len(sub)})", alpha=0.8)
    ax.set_xlabel("X (cm)")
    ax.set_ylabel("Y (cm)")
    ax.set_zlabel("Z (cm)")
    ax.view_init(elev=18, azim=-60)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.03))
    panel_label(ax, "a")

    ax2 = fig.add_subplot(1, 2, 2)
    bins = np.linspace(df["Z"].min() - 0.1, df["Z"].max() + 0.1, 9)
    for k, sub in df.groupby("Source type"):
        ax2.hist(sub["Z"], bins=bins, alpha=0.55, label=k, color=colors.get(k, COLORS["gray"]), edgecolor="white")
    ax2.set_xlabel("Z coordinate (cm)")
    ax2.set_ylabel("Number of source locations")
    ax2.legend(loc="upper right")
    panel_label(ax2, "b")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig6_dataset_source_distribution")


def write_manifest():
    rows = [
        {
            "figure": "fig1_workflow_schematic",
            "role": "方法总览图：从 COMSOL 仿真、双平面传感器、频域/时域输入到 source-query 输出。",
            "status": "已生成；后续可用真实 COMSOL 几何截图替换左侧示意。",
        },
        {
            "figure": "fig2_model_comparison",
            "role": "核心性能对比：baseline、heatmap、source-query 的总体/单双声源误差。",
            "status": "已生成，可作为结果主图。",
        },
        {
            "figure": "fig3_error_distribution_and_frequency",
            "role": "证明多频融合降低误差，并展示不同频率下单双声源误差趋势。",
            "status": "已生成。",
        },
        {
            "figure": "fig4_training_and_ablation",
            "role": "训练收敛与结构消融：pair loss 无效，source-query 改善。",
            "status": "已生成。",
        },
        {
            "figure": "fig5_spatial_error",
            "role": "空间层面的预测-真实点偏差与频率稳定性关系。",
            "status": "已生成。",
        },
        {
            "figure": "fig6_dataset_source_distribution",
            "role": "展示当前训练/测试声源点在肺域坐标中的覆盖情况。",
            "status": "已生成；如果能导出肺部表面网格，可进一步叠加透明肺轮廓。",
        },
    ]
    pd.DataFrame(rows).to_csv(OUT / "figure_manifest_chinese.csv", index=False, encoding="utf-8-sig")
    (OUT / "README_chinese.md").write_text(
        "# 论文图件说明\n\n"
        "已生成 SVG、PDF 和 PNG 三种格式。SVG/PDF 适合后续在 Illustrator、Inkscape 或 PPT 中继续编辑，PNG 适合快速汇报。\n\n"
        "还建议补充的原始素材：\n"
        "1. COMSOL 躯干-肺部几何截图，最好包含肺域、躯干域、外边界条件。\n"
        "2. 双平面 48 传感器位置示意图或 COMSOL 探针坐标图。\n"
        "3. crackle 声源方程和频率扫描设置截图，用于方法补充图。\n"
        "4. 一张代表性仿真声压场切片图，展示声源到胸壁传感器的传播。\n",
        encoding="utf-8",
    )


def main():
    ensure_out()
    fig_workflow_schematic()
    fig_method_performance()
    fig_raw_vs_fused_and_frequency()
    fig_training_and_ablation()
    fig_spatial_error()
    fig_dataset_distribution()
    write_manifest()
    print(f"Figures saved to: {OUT}")


if __name__ == "__main__":
    main()
