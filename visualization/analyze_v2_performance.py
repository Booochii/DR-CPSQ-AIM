"""
V2 模型综合性能分析 — 发表级诊断图表
生成: 误差分布、逐轴箱线图、频率响应曲线、场景对比热力图
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import os

# ── 全局样式 ──────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'figure.dpi': 200,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

# 调色板
C_BG     = '#0F1117'
C_PANEL  = '#1A1D2E'
C_ACCENT = '#4DC9F6'
C_GREEN  = '#4ADE80'
C_PINK   = '#F472B6'
C_ORANGE = '#FB923C'
C_PURPLE = '#A78BFA'
C_RED    = '#FF4D6A'
C_TEXT   = '#E2E8F0'
C_GRID   = '#2D3348'

OUTDIR = 'outputs_v2/analysis'


def load_data():
    df = pd.read_csv('outputs_v2/all_predictions.csv')
    # 逐轴误差
    df['Err_X1'] = np.abs(df['Pred_X1'] - df['True_X1'])
    df['Err_Y1'] = np.abs(df['Pred_Y1'] - df['True_Y1'])
    df['Err_Z1'] = np.abs(df['Pred_Z1'] - df['True_Z1'])
    df['Err_X2'] = np.abs(df['Pred_X2'] - df['True_X2'])
    df['Err_Y2'] = np.abs(df['Pred_Y2'] - df['True_Y2'])
    df['Err_Z2'] = np.abs(df['Pred_Z2'] - df['True_Z2'])
    # 场景类型
    df['Type'] = df['Scenario'].apply(
        lambda s: 'Single' if s == 'Single' else
                  'Same-Side' if 'Same-Side' in s else 'Cross')
    return df


def dark_ax(ax, title=''):
    ax.set_facecolor(C_PANEL)
    ax.tick_params(colors=C_TEXT, labelsize=8)
    ax.xaxis.label.set_color(C_TEXT)
    ax.yaxis.label.set_color(C_TEXT)
    ax.title.set_color(C_TEXT)
    for spine in ax.spines.values():
        spine.set_color(C_GRID)
    ax.grid(True, alpha=0.15, color=C_GRID)
    if title:
        ax.set_title(title, fontweight='bold', pad=8)


# ═══════════════════════════════════════════════════════════
# 图 1: 综合仪表板 (4-panel)
# ═══════════════════════════════════════════════════════════
def plot_dashboard(df):
    fig = plt.figure(figsize=(16, 10), facecolor=C_BG)
    fig.suptitle('V2 DualPlanar Inverse Model — Performance Dashboard',
                 color=C_ACCENT, fontsize=16, fontweight='bold', y=0.98)
    gs = gridspec.GridSpec(2, 2, hspace=0.32, wspace=0.28,
                           left=0.06, right=0.96, top=0.92, bottom=0.06)

    # ── Panel A: 总距离误差直方图 ──
    ax1 = fig.add_subplot(gs[0, 0])
    dark_ax(ax1, 'A. Localization Error Distribution (All Sources)')
    all_rmse = np.concatenate([df['RMSE_1'].values, df['RMSE_2'].values])
    # 过滤掉 single 场景中的重复 source2
    single_mask = df['Type'] == 'Single'
    dual_rmse = np.concatenate([
        df['RMSE_1'].values,
        df.loc[~single_mask, 'RMSE_2'].values
    ])
    ax1.hist(dual_rmse, bins=40, color=C_ACCENT, alpha=0.85, edgecolor='none')
    median_v = np.median(dual_rmse)
    mean_v = np.mean(dual_rmse)
    ax1.axvline(median_v, color=C_GREEN, ls='--', lw=1.5, label=f'Median={median_v:.3f}cm')
    ax1.axvline(mean_v, color=C_PINK, ls='--', lw=1.5, label=f'Mean={mean_v:.3f}cm')
    ax1.set_xlabel('RMSE (cm)')
    ax1.set_ylabel('Count')
    ax1.legend(fontsize=8, facecolor=C_PANEL, edgecolor=C_GRID, labelcolor=C_TEXT)

    # ── Panel B: 逐轴箱线图 ──
    ax2 = fig.add_subplot(gs[0, 1])
    dark_ax(ax2, 'B. Per-Axis Error Distribution')
    axis_data = [
        np.concatenate([df['Err_X1'].values, df.loc[~single_mask, 'Err_X2'].values]),
        np.concatenate([df['Err_Y1'].values, df.loc[~single_mask, 'Err_Y2'].values]),
        np.concatenate([df['Err_Z1'].values, df.loc[~single_mask, 'Err_Z2'].values]),
    ]
    bp = ax2.boxplot(axis_data, labels=['X', 'Y', 'Z'], patch_artist=True,
                     widths=0.5, showfliers=True,
                     flierprops=dict(marker='o', markersize=3, alpha=0.4,
                                     markerfacecolor=C_RED, markeredgecolor='none'))
    colors_box = [C_ACCENT, C_GREEN, C_PINK]
    for patch, color in zip(bp['boxes'], colors_box):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    for element in ['whiskers', 'caps']:
        for line in bp[element]:
            line.set_color(C_TEXT)
            line.set_alpha(0.5)
    for line in bp['medians']:
        line.set_color('#FFFFFF')
        line.set_linewidth(2)
    ax2.set_ylabel('Absolute Error (cm)')
    # 标注中位数
    for i, d in enumerate(axis_data):
        med = np.median(d)
        ax2.text(i + 1, med + 0.002, f'{med:.3f}', ha='center', va='bottom',
                 fontsize=7, color='white', fontweight='bold')

    # ── Panel C: 场景类型对比 ──
    ax3 = fig.add_subplot(gs[1, 0])
    dark_ax(ax3, 'C. RMSE by Scenario Type')
    type_colors = {'Single': C_ACCENT, 'Same-Side': C_GREEN, 'Cross': C_PURPLE}
    positions = []
    tick_labels = []
    pos = 0
    for t in ['Single', 'Same-Side', 'Cross']:
        mask = df['Type'] == t
        rmse_vals = df.loc[mask, 'RMSE_1'].values
        if t != 'Single':
            rmse_vals = np.concatenate([rmse_vals, df.loc[mask, 'RMSE_2'].values])
        bp2 = ax3.boxplot([rmse_vals], positions=[pos], patch_artist=True,
                          widths=0.6, showfliers=True,
                          flierprops=dict(marker='o', markersize=3, alpha=0.4,
                                          markerfacecolor=C_RED, markeredgecolor='none'))
        bp2['boxes'][0].set_facecolor(type_colors[t])
        bp2['boxes'][0].set_alpha(0.6)
        for line in bp2['medians']:
            line.set_color('#FFFFFF')
            line.set_linewidth(2)
        for element in ['whiskers', 'caps']:
            for line in bp2[element]:
                line.set_color(C_TEXT)
                line.set_alpha(0.5)
        med = np.median(rmse_vals)
        ax3.text(pos, med + 0.005, f'{med:.3f}', ha='center', va='bottom',
                 fontsize=8, color='white', fontweight='bold')
        n = len(rmse_vals)
        tick_labels.append(f'{t}\n(n={n})')
        positions.append(pos)
        pos += 1
    ax3.set_xticks(positions)
    ax3.set_xticklabels(tick_labels, fontsize=9, color=C_TEXT)
    ax3.set_ylabel('RMSE (cm)')

    # ── Panel D: 频率 vs 平均误差 ──
    ax4 = fig.add_subplot(gs[1, 1])
    dark_ax(ax4, 'D. Mean RMSE vs Frequency')
    for t, c in type_colors.items():
        mask = df['Type'] == t
        sub = df[mask].copy()
        if t == 'Single':
            sub['mean_rmse'] = sub['RMSE_1']
        else:
            sub['mean_rmse'] = (sub['RMSE_1'] + sub['RMSE_2']) / 2
        freq_mean = sub.groupby('Frequency')['mean_rmse'].mean()
        ax4.plot(freq_mean.index, freq_mean.values, 'o-', color=c,
                 label=t, markersize=4, linewidth=1.5, alpha=0.85)
    ax4.set_xlabel('Frequency (Hz)')
    ax4.set_ylabel('Mean RMSE (cm)')
    ax4.legend(fontsize=8, facecolor=C_PANEL, edgecolor=C_GRID, labelcolor=C_TEXT)

    out = os.path.join(OUTDIR, 'performance_dashboard.png')
    fig.savefig(out, facecolor=C_BG)
    plt.close(fig)
    print(f'  [OK] {out}')


# ═══════════════════════════════════════════════════════════
# 图 2: 场景×频率 热力图
# ═══════════════════════════════════════════════════════════
def plot_scenario_heatmap(df):
    fig, ax = plt.subplots(figsize=(14, 8), facecolor=C_BG)
    dark_ax(ax, 'Per-Scenario Per-Frequency RMSE Heatmap (Source 1)')

    # 生成唯一场景标签
    def make_label(row):
        if row['Type'] == 'Single':
            return f"Single ({int(row['True_X1'])},{int(row['True_Y1'])},{int(row['True_Z1'])})"
        return row['Scenario'][:35]
    df['Label'] = df.apply(make_label, axis=1)

    pivot = df.pivot_table(values='RMSE_1', index='Label',
                           columns='Frequency', aggfunc='mean')
    pivot = pivot.sort_index()

    im = ax.imshow(pivot.values, aspect='auto', cmap='magma_r',
                   vmin=0, vmax=min(0.2, pivot.values.max()))
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f'{int(f/1000)}k' for f in pivot.columns],
                       fontsize=7, color=C_TEXT)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=6, color=C_TEXT)
    ax.set_xlabel('Frequency')

    # 标注数值
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            color = 'white' if v > 0.08 else '#333333'
            ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                    fontsize=5, color=color, fontweight='bold')

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label('RMSE (cm)', color=C_TEXT)
    cbar.ax.tick_params(colors=C_TEXT)

    out = os.path.join(OUTDIR, 'scenario_frequency_heatmap.png')
    fig.savefig(out, facecolor=C_BG)
    plt.close(fig)
    print(f'  [OK] {out}')


# ═══════════════════════════════════════════════════════════
# 图 3: 真值 vs 预测散点图 (逐轴)
# ═══════════════════════════════════════════════════════════
def plot_true_vs_pred(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor=C_BG)
    fig.suptitle('True vs Predicted Coordinates (All Predictions)',
                 color=C_ACCENT, fontsize=14, fontweight='bold', y=1.02)

    axis_info = [
        ('X', 'True_X1', 'Pred_X1', C_ACCENT),
        ('Y', 'True_Y1', 'Pred_Y1', C_GREEN),
        ('Z', 'True_Z1', 'Pred_Z1', C_PINK),
    ]
    for ax, (label, tcol, pcol, color) in zip(axes, axis_info):
        dark_ax(ax, f'{label}-axis')
        true_vals = df[tcol].values
        pred_vals = df[pcol].values
        ax.scatter(true_vals, pred_vals, c=color, s=8, alpha=0.5, edgecolors='none')
        lims = [min(true_vals.min(), pred_vals.min()) - 1,
                max(true_vals.max(), pred_vals.max()) + 1]
        ax.plot(lims, lims, '--', color=C_TEXT, alpha=0.4, lw=1)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel(f'True {label} (cm)')
        ax.set_ylabel(f'Predicted {label} (cm)')
        # R² score
        ss_res = np.sum((pred_vals - true_vals) ** 2)
        ss_tot = np.sum((true_vals - true_vals.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        ax.text(0.05, 0.92, f'R² = {r2:.6f}', transform=ax.transAxes,
                fontsize=9, color=color, fontweight='bold')

    fig.tight_layout()
    out = os.path.join(OUTDIR, 'true_vs_predicted.png')
    fig.savefig(out, facecolor=C_BG)
    plt.close(fig)
    print(f'  [OK] {out}')


# ═══════════════════════════════════════════════════════════
# 图 4: CDF 累积误差分布
# ═══════════════════════════════════════════════════════════
def plot_cdf(df):
    fig, ax = plt.subplots(figsize=(8, 5), facecolor=C_BG)
    dark_ax(ax, 'Cumulative Distribution of Localization Error')

    single_mask = df['Type'] == 'Single'
    all_rmse = np.concatenate([
        df['RMSE_1'].values,
        df.loc[~single_mask, 'RMSE_2'].values
    ])
    sorted_rmse = np.sort(all_rmse)
    cdf = np.arange(1, len(sorted_rmse) + 1) / len(sorted_rmse) * 100

    ax.plot(sorted_rmse, cdf, color=C_ACCENT, linewidth=2)
    ax.fill_between(sorted_rmse, cdf, alpha=0.15, color=C_ACCENT)

    # 标注关键百分位
    for pct in [50, 90, 95, 99]:
        val = np.percentile(all_rmse, pct)
        ax.axhline(pct, color=C_GRID, ls=':', alpha=0.5)
        ax.axvline(val, color=C_GREEN, ls=':', alpha=0.4)
        ax.text(val + 0.005, pct - 3, f'P{pct}={val:.3f}cm',
                fontsize=7, color=C_GREEN)

    ax.set_xlabel('RMSE (cm)')
    ax.set_ylabel('Cumulative Percentage (%)')
    ax.set_xlim(0, max(0.3, np.percentile(all_rmse, 99.5)))
    ax.set_ylim(0, 102)

    out = os.path.join(OUTDIR, 'error_cdf.png')
    fig.savefig(out, facecolor=C_BG)
    plt.close(fig)
    print(f'  [OK] {out}')


# ═══════════════════════════════════════════════════════════
# 汇总统计表
# ═══════════════════════════════════════════════════════════
def print_summary(df):
    single_mask = df['Type'] == 'Single'
    all_rmse = np.concatenate([
        df['RMSE_1'].values,
        df.loc[~single_mask, 'RMSE_2'].values
    ])
    print('\n' + '=' * 60)
    print('  V2 DualPlanar Model — Performance Summary')
    print('=' * 60)
    print(f'  Total predictions:  {len(all_rmse)}')
    print(f'  Mean RMSE:          {np.mean(all_rmse):.4f} cm')
    print(f'  Median RMSE:        {np.median(all_rmse):.4f} cm')
    print(f'  Std RMSE:           {np.std(all_rmse):.4f} cm')
    print(f'  P90:                {np.percentile(all_rmse, 90):.4f} cm')
    print(f'  P95:                {np.percentile(all_rmse, 95):.4f} cm')
    print(f'  P99:                {np.percentile(all_rmse, 99):.4f} cm')
    print(f'  Max:                {np.max(all_rmse):.4f} cm')
    print(f'  < 0.05cm:           {(all_rmse < 0.05).sum()}/{len(all_rmse)}'
          f' ({(all_rmse < 0.05).mean()*100:.1f}%)')
    print(f'  < 0.10cm:           {(all_rmse < 0.10).sum()}/{len(all_rmse)}'
          f' ({(all_rmse < 0.10).mean()*100:.1f}%)')
    print(f'  < 0.15cm:           {(all_rmse < 0.15).sum()}/{len(all_rmse)}'
          f' ({(all_rmse < 0.15).mean()*100:.1f}%)')
    print('=' * 60)

    # 逐轴统计
    for axis, e1, e2 in [('X', 'Err_X1', 'Err_X2'),
                          ('Y', 'Err_Y1', 'Err_Y2'),
                          ('Z', 'Err_Z1', 'Err_Z2')]:
        vals = np.concatenate([df[e1].values, df.loc[~single_mask, e2].values])
        print(f'  {axis}-axis: mean={np.mean(vals):.4f}  '
              f'median={np.median(vals):.4f}  '
              f'std={np.std(vals):.4f}  '
              f'max={np.max(vals):.4f} cm')
    print('=' * 60 + '\n')

    # 保存文本报告
    report_path = os.path.join(OUTDIR, 'summary_statistics.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('V2 DualPlanar Acoustic Inverse Model — Statistics\n')
        f.write(f'Total predictions: {len(all_rmse)}\n')
        f.write(f'Mean RMSE:   {np.mean(all_rmse):.4f} cm\n')
        f.write(f'Median RMSE: {np.median(all_rmse):.4f} cm\n')
        f.write(f'Std RMSE:    {np.std(all_rmse):.4f} cm\n')
        f.write(f'P90: {np.percentile(all_rmse, 90):.4f} cm\n')
        f.write(f'P95: {np.percentile(all_rmse, 95):.4f} cm\n')
        f.write(f'Max: {np.max(all_rmse):.4f} cm\n')
    print(f'  [OK] {report_path}')


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    print('Loading V2 predictions...')
    df = load_data()

    print('Generating analysis plots...')
    plot_dashboard(df)
    plot_scenario_heatmap(df)
    plot_true_vs_pred(df)
    plot_cdf(df)
    print_summary(df)
    print('\nDone! All outputs saved to outputs_v2/analysis/')


if __name__ == '__main__':
    main()
