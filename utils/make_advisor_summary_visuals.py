from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path("outputs_v2/presentation_summary")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def read_counts():
    summary_4cm = pd.read_csv("4cm/summary_4cm_crackle.csv")
    summary_scan2 = pd.read_csv("4cm/scan2/processed/summary_scan2.csv")
    return {
        "base_single": int(summary_4cm.loc[summary_4cm.dataset == "train_single", "unique_cases"].iloc[0]),
        "base_dual": int(summary_4cm.loc[summary_4cm.dataset == "train_dual", "unique_cases"].iloc[0]),
        "combined_single": int(
            summary_scan2.loc[summary_scan2.dataset == "combined_single", "unique_cases"].iloc[0]
        ),
        "combined_dual": int(summary_scan2.loc[summary_scan2.dataset == "combined_dual", "unique_cases"].iloc[0]),
        "scan2_single": int(summary_scan2.loc[summary_scan2.dataset == "scan2_single", "unique_cases"].iloc[0]),
        "scan2_dual": int(summary_scan2.loc[summary_scan2.dataset == "scan2_dual", "unique_cases"].iloc[0]),
    }


def save_metrics_csv():
    metrics = pd.DataFrame(
        [
            {
                "model": "Freq only",
                "test_raw_mean": 5.4868,
                "test_fusion_mean": 4.2023,
                "test_fusion_median": 3.6693,
                "external_raw_mean": 5.7463,
                "external_raw_median": 5.5170,
                "external_raw_max": 15.9731,
                "external_fusion_mean": 4.0754,
                "external_fusion_median": 4.1189,
            },
            {
                "model": "Freq + time residual",
                "test_raw_mean": 5.3391,
                "test_fusion_mean": 4.0217,
                "test_fusion_median": 3.1870,
                "test_fusion_p90": 7.3936,
                "test_fusion_max": 8.1417,
                "external_raw_mean": 5.6053,
                "external_raw_median": 4.6490,
                "external_raw_max": 15.7801,
                "external_fusion_mean": 3.7469,
                "external_fusion_median": 3.0787,
                "external_fusion_p90": 5.3340,
                "external_fusion_max": 7.8976,
            },
        ]
    )
    metrics.to_csv(OUT / "advisor_metrics.csv", index=False)


def dataset_coverage(counts):
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=180)
    cats = ["Single-source", "Dual-source"]
    base = [counts["base_single"], counts["base_dual"]]
    added = [counts["scan2_single"], counts["scan2_dual"]]
    combined = [counts["combined_single"], counts["combined_dual"]]
    x_pos = range(len(cats))
    ax.bar([i - 0.18 for i in x_pos], base, width=0.36, label="Initial 4 cm valid points", color="#6b8afd")
    ax.bar([i + 0.18 for i in x_pos], combined, width=0.36, label="After scan2 supplement", color="#20a486")
    for i, (base_count, added_count, combined_count) in enumerate(zip(base, added, combined)):
        ax.text(i - 0.18, base_count + 1.5, str(base_count), ha="center", va="bottom", fontsize=10)
        ax.text(
            i + 0.18,
            combined_count + 1.5,
            f"{combined_count}\n(+{added_count})",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_xticks(list(x_pos), cats)
    ax.set_ylabel("Unique source cases")
    ax.set_title("Lung-domain Data Coverage Increased")
    ax.set_ylim(0, max(combined) * 1.22)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "01_dataset_coverage.png", bbox_inches="tight")
    plt.close(fig)


def error_comparison():
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=180)
    labels = ["Test raw", "Test fused", "External raw", "External fused"]
    freq_vals = [5.4868, 4.2023, 5.7463, 4.0754]
    time_vals = [5.3391, 4.0217, 5.6053, 3.7469]
    x_pos = list(range(len(labels)))
    ax.bar([i - 0.18 for i in x_pos], freq_vals, width=0.36, label="Freq only", color="#ffb84d")
    ax.bar([i + 0.18 for i in x_pos], time_vals, width=0.36, label="Freq + time residual", color="#4a90e2")
    for i, value in enumerate(freq_vals):
        ax.text(i - 0.18, value + 0.08, f"{value:.2f}", ha="center", fontsize=9)
    for i, value in enumerate(time_vals):
        ax.text(i + 0.18, value + 0.08, f"{value:.2f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x_pos, labels)
    ax.set_ylabel("Mean localization error (cm)")
    ax.set_title("Localization Error: Frequency vs Time-Residual Fusion")
    ax.set_ylim(0, 6.6)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "02_error_comparison.png", bbox_inches="tight")
    plt.close(fig)


def best_result_card():
    fig, ax = plt.subplots(figsize=(8.4, 4.7), dpi=180)
    values = [3.0787, 3.7469, 5.3340, 7.8976]
    labels = ["Median", "Mean", "P90", "Max"]
    colors = ["#2fbf71", "#4a90e2", "#f5a623", "#d0021b"]
    ax.bar(labels, values, color=colors, width=0.56)
    for i, value in enumerate(values):
        ax.text(i, value + 0.18, f"{value:.2f} cm", ha="center", fontsize=12, fontweight="bold")
    ax.set_ylabel("Error (cm)")
    ax.set_title("Current Best: External Single-source Multi-frequency Fusion")
    ax.set_ylim(0, 9.2)
    ax.grid(axis="y", alpha=0.22)
    fig.text(
        0.5,
        -0.02,
        "Model: frequency-domain input + guarded time-domain residual branch + post-hoc multi-frequency fusion",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(OUT / "03_best_result_card.png", bbox_inches="tight")
    plt.close(fig)


def workflow():
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=180)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    boxes = [
        (0.03, 0.58, 0.16, 0.24, "COMSOL\nporous lung\ncrackle source"),
        (0.24, 0.58, 0.16, 0.24, "48 sensors\ncomplex pressure\n9 frequencies"),
        (0.45, 0.58, 0.16, 0.24, "Freq branch\nfront/back CNN\nattention"),
        (0.45, 0.18, 0.16, 0.24, "Time branch\nsynthetic waveform\nresidual only"),
        (0.66, 0.58, 0.16, 0.24, "3D decoder\nsoft-argmax\ncoordinates"),
        (0.83, 0.58, 0.14, 0.24, "Multi-frequency\nfusion\nfinal point"),
    ]
    for x0, y0, width, height, text in boxes:
        patch = FancyBboxPatch(
            (x0, y0),
            width,
            height,
            boxstyle="round,pad=0.018,rounding_size=0.018",
            linewidth=1.2,
            edgecolor="#263238",
            facecolor="#f6f8fb",
        )
        ax.add_patch(patch)
        ax.text(x0 + width / 2, y0 + height / 2, text, ha="center", va="center", fontsize=10)
    arrows = [
        ((0.19, 0.70), (0.24, 0.70)),
        ((0.40, 0.70), (0.45, 0.70)),
        ((0.61, 0.70), (0.66, 0.70)),
        ((0.82, 0.70), (0.83, 0.70)),
        ((0.53, 0.42), (0.53, 0.58)),
    ]
    for start, end in arrows:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=14, linewidth=1.4, color="#263238"))
    ax.text(
        0.53,
        0.12,
        "Time-domain information is constrained as a small residual,\n"
        "so it stabilizes frequency predictions without replacing the acoustic frequency features.",
        ha="center",
        fontsize=9,
        color="#455a64",
    )
    ax.set_title("Current Model Workflow", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "04_model_workflow.png", bbox_inches="tight")
    plt.close(fig)


def progress_trend():
    fig, ax = plt.subplots(figsize=(9.4, 4.8), dpi=180)
    stages = ["4 cm crackle\nraw", "scan2 freq\nfused", "scan2 freq+time\nfused"]
    external = [6.40, 4.0754, 3.7469]
    test = [6.32, 4.2023, 4.0217]
    ax.plot(stages, external, marker="o", linewidth=2.4, markersize=8, label="External single-source mean", color="#4a90e2")
    ax.plot(stages, test, marker="o", linewidth=2.4, markersize=8, label="Internal test mean", color="#20a486")
    for i, value in enumerate(external):
        ax.text(i, value + 0.12, f"{value:.2f}", ha="center", fontsize=9)
    for i, value in enumerate(test):
        ax.text(i, value - 0.35, f"{value:.2f}", ha="center", fontsize=9)
    ax.set_ylabel("Mean localization error (cm)")
    ax.set_title("Progress Across Recent Iterations")
    ax.set_ylim(3.2, 7.0)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "05_progress_trend.png", bbox_inches="tight")
    plt.close(fig)


def write_summary(counts):
    text = f"""# Acoustic Inverse Model V2: Current Progress Summary

## 1. Current Goal

在有限 COMSOL 计算成本下，构建一个可用于肺部 crackle / 爆裂音声源定位的 baseline：从纯净频域声源定位，逐步过渡到更接近真实肺部环境的多孔介质、crackle 频段、时域波形与多频融合定位。

## 2. Data Coverage

![Data coverage](01_dataset_coverage.png)

| 数据集 | 单声源唯一点 | 双声源唯一组合 | 频率 | 零值/无效样本 |
|---|---:|---:|---|---:|
| 初始 4 cm 肺域数据 | {counts["base_single"]} | {counts["base_dual"]} | 200-3000 Hz, 9 freqs | 0 |
| scan2 补充后 | {counts["combined_single"]} | {counts["combined_dual"]} | 200-3000 Hz, 9 freqs | 0 |

scan2 的核心作用不是单纯增加数量，而是补充边界与覆盖薄弱区域，使模型不再只依赖内部稀疏点外推。

## 3. Model Evolution

![Workflow](04_model_workflow.png)

| 阶段 | 输入/环境 | 模型变化 | 作用 |
|---|---|---|---|
| V2 纯净声源 baseline | 原始压力声学、频域复数响应 | 双平面 CNN + cross-panel attention + 3D soft-argmax | 证明结构可定位声源 |
| crackle 频段数据 | 200-3000 Hz，重点低中频 | 保持 V2 频域模型 | 更贴近爆裂音频段 |
| 4 cm 肺域有效点 | dom==4 筛选 | 用肺域内部点训练 | 减少肺外错误点污染 |
| scan2 补充 | 边界单点 + 补充双点 | 扩大有效覆盖 | 缓解边界外推误差 |
| 时域残差分支 | 由频域响应合成 crackle-like waveform | 时间分支只作为小残差 | 增强跨频一致性，不替代频域主干 |
| 多频融合 | 同一声源多频预测聚合 | 稳定频率异常点 | 输出最终定位点 |

## 4. Quantitative Results

![Error comparison](02_error_comparison.png)

| 模型 | 测试集 raw mean | 测试集 fused mean | 外部单点 raw mean | 外部单点 fused mean |
|---|---:|---:|---:|---:|
| 频域模型 | 5.49 cm | 4.20 cm | 5.75 cm | 4.08 cm |
| 频域 + 时域残差 | 5.34 cm | **4.02 cm** | 5.61 cm | **3.75 cm** |

![Best result](03_best_result_card.png)

当前最佳结果来自：**频域主干 + 受限时域残差 + 多频融合**。

| 指标 | 外部单点多频融合结果 |
|---|---:|
| Mean error | **3.75 cm** |
| Median error | **3.08 cm** |
| P90 error | **5.33 cm** |
| Max error | **7.90 cm** |

![Progress trend](05_progress_trend.png)

## 5. Main Takeaways

1. V2 架构在纯净声源定位上已经成立，是可用 baseline。
2. 真实化仿真后误差升高是合理现象，主要来自肺域不规则边界、低频传播歧义、多孔介质衰减与训练覆盖不足。
3. scan2 数据补充带来了最主要提升：有效覆盖从单声源 {counts["base_single"]} 点扩展到 {counts["combined_single"]} 点，双声源从 {counts["base_dual"]} 组扩展到 {counts["combined_dual"]} 组。
4. 时域分支单独看提升有限，但作为残差约束后，可以让多频预测更一致；融合后外部单点 mean error 从 4.08 cm 降到 3.75 cm。
5. 当前模型已经可以作为“crackle-like 声源定位 baseline”，下一步应围绕真实病理声源建模和肺边界覆盖继续推进。
"""
    (OUT / "advisor_summary.md").write_text(text, encoding="utf-8")


def write_html_report():
    html = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>Acoustic Inverse Model V2 Summary</title>
  <style>
    body { font-family: "Microsoft YaHei", Arial, sans-serif; margin: 36px; color: #182026; background: #fbfcfe; }
    h1 { margin-bottom: 4px; }
    h2 { margin-top: 34px; border-left: 5px solid #4a90e2; padding-left: 10px; }
    .subtitle { color: #52616b; margin-top: 0; }
    .grid { display: grid; grid-template-columns: repeat(4, minmax(130px, 1fr)); gap: 14px; margin: 22px 0; }
    .card { background: white; border: 1px solid #e4e9f0; border-radius: 8px; padding: 16px; box-shadow: 0 1px 4px rgba(0,0,0,0.04); }
    .num { font-size: 28px; font-weight: 700; color: #1f6fd6; }
    .label { color: #52616b; font-size: 13px; margin-top: 4px; }
    img { width: 100%; max-width: 1040px; display: block; margin: 16px 0 28px; border: 1px solid #e4e9f0; background: white; }
    table { border-collapse: collapse; width: 100%; background: white; margin: 14px 0 24px; }
    th, td { border: 1px solid #d9e1ec; padding: 9px 11px; text-align: left; }
    th { background: #eef4fb; }
    .note { background: #eef8f3; border-left: 5px solid #20a486; padding: 12px 14px; }
  </style>
</head>
<body>
  <h1>Acoustic Inverse Model V2 当前成果总结</h1>
  <p class="subtitle">用于导师汇报：肺部 crackle-like 声源定位 baseline、scan2 数据补充、时域残差与多频融合。</p>

  <div class="grid">
    <div class="card"><div class="num">97</div><div class="label">补充后单声源唯一点</div></div>
    <div class="card"><div class="num">52</div><div class="label">补充后双声源唯一组合</div></div>
    <div class="card"><div class="num">3.75 cm</div><div class="label">外部单点融合 mean error</div></div>
    <div class="card"><div class="num">3.08 cm</div><div class="label">外部单点融合 median error</div></div>
  </div>

  <h2>1. 数据覆盖</h2>
  <img src="01_dataset_coverage.png" alt="Data coverage">

  <h2>2. 模型流程</h2>
  <img src="04_model_workflow.png" alt="Model workflow">

  <h2>3. 定量结果</h2>
  <img src="02_error_comparison.png" alt="Error comparison">
  <img src="03_best_result_card.png" alt="Best result">
  <img src="05_progress_trend.png" alt="Progress trend">

  <h2>4. 核心结论</h2>
  <table>
    <tr><th>模型</th><th>测试集 fused mean</th><th>外部单点 fused mean</th><th>外部单点 fused median</th></tr>
    <tr><td>频域模型</td><td>4.20 cm</td><td>4.08 cm</td><td>4.12 cm</td></tr>
    <tr><td>频域 + 时域残差</td><td><b>4.02 cm</b></td><td><b>3.75 cm</b></td><td><b>3.08 cm</b></td></tr>
  </table>
  <p class="note">当前最佳版本是：频域主干 + 受限时域残差 + 多频融合。时域分支不是替代频域信息，而是提升不同频率预测的一致性，因此在多频融合后优势更明显。</p>
</body>
</html>
"""
    (OUT / "advisor_report.html").write_text(html, encoding="utf-8")


def main():
    counts = read_counts()
    save_metrics_csv()
    dataset_coverage(counts)
    error_comparison()
    best_result_card()
    workflow()
    progress_trend()
    write_summary(counts)
    write_html_report()
    print(OUT.resolve())
    for path in sorted(OUT.iterdir()):
        print(path.name)


if __name__ == "__main__":
    main()
