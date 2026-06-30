"""
V1 vs V2 Model Comparison -- Publication-Quality Figure
Side-by-side comparison of Transformer (V1) vs DualPlanar Inverse (V2)
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 10,
    'figure.dpi': 200,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

C_BG     = '#0F1117'
C_PANEL  = '#1A1D2E'
C_V1     = '#FB923C'   # orange for V1
C_V2     = '#4DC9F6'   # cyan for V2
C_GREEN  = '#4ADE80'
C_PINK   = '#F472B6'
C_TEXT   = '#E2E8F0'
C_GRID   = '#2D3348'
OUTDIR   = 'outputs_v2/analysis'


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


def load_both():
    v1 = pd.read_csv('outputs/confidence_ellipsoids/all_predictions.csv')
    v2 = pd.read_csv('outputs_v2/all_predictions.csv')

    for df in [v1, v2]:
        df['Err_X1'] = np.abs(df['Pred_X1'] - df['True_X1'])
        df['Err_Y1'] = np.abs(df['Pred_Y1'] - df['True_Y1'])
        df['Err_Z1'] = np.abs(df['Pred_Z1'] - df['True_Z1'])
        df['Type'] = df['Scenario'].apply(
            lambda s: 'Single' if s == 'Single' else
                      'Same-Side' if 'Same-Side' in s else 'Cross')
    return v1, v2


def get_all_rmse(df):
    single_mask = df['Type'] == 'Single'
    return np.concatenate([
        df['RMSE_1'].values,
        df.loc[~single_mask, 'RMSE_2'].values
    ])


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    v1, v2 = load_both()
    r1 = get_all_rmse(v1)
    r2 = get_all_rmse(v2)

    fig = plt.figure(figsize=(16, 12), facecolor=C_BG)
    fig.suptitle('V1 Transformer  vs  V2 DualPlanar Inverse  --  Performance Comparison',
                 color='#FFFFFF', fontsize=16, fontweight='bold', y=0.98)

    gs = gridspec.GridSpec(2, 2, hspace=0.30, wspace=0.28,
                           left=0.06, right=0.96, top=0.92, bottom=0.06)

    # ── A: Overlaid histograms ──
    ax1 = fig.add_subplot(gs[0, 0])
    dark_ax(ax1, 'A. RMSE Distribution Comparison')
    bins = np.linspace(0, max(r1.max(), r2.max()), 50)
    ax1.hist(r1, bins=bins, color=C_V1, alpha=0.6, label=f'V1 (mean={np.mean(r1):.3f}cm)', edgecolor='none')
    ax1.hist(r2, bins=bins, color=C_V2, alpha=0.7, label=f'V2 (mean={np.mean(r2):.3f}cm)', edgecolor='none')
    ax1.axvline(np.median(r1), color=C_V1, ls='--', lw=1.5, alpha=0.8)
    ax1.axvline(np.median(r2), color=C_V2, ls='--', lw=1.5, alpha=0.8)
    ax1.set_xlabel('RMSE (cm)')
    ax1.set_ylabel('Count')
    ax1.set_xlim(0, 3.0)
    ax1.legend(fontsize=9, facecolor=C_PANEL, edgecolor=C_GRID, labelcolor=C_TEXT)

    # ── B: Per-axis comparison ──
    ax2 = fig.add_subplot(gs[0, 1])
    dark_ax(ax2, 'B. Per-Axis Mean Error')
    axes_labels = ['X', 'Y', 'Z', 'Total']
    v1_means = [v1['Err_X1'].mean(), v1['Err_Y1'].mean(), v1['Err_Z1'].mean(), np.mean(r1)]
    v2_means = [v2['Err_X1'].mean(), v2['Err_Y1'].mean(), v2['Err_Z1'].mean(), np.mean(r2)]

    x = np.arange(len(axes_labels))
    w = 0.35
    bars1 = ax2.bar(x - w/2, v1_means, w, color=C_V1, alpha=0.8, label='V1')
    bars2 = ax2.bar(x + w/2, v2_means, w, color=C_V2, alpha=0.8, label='V2')

    for bar in bars1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 0.01, f'{h:.3f}',
                 ha='center', va='bottom', fontsize=7, color=C_V1, fontweight='bold')
    for bar in bars2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 0.01, f'{h:.3f}',
                 ha='center', va='bottom', fontsize=7, color=C_V2, fontweight='bold')

    ax2.set_xticks(x)
    ax2.set_xticklabels(axes_labels, color=C_TEXT)
    ax2.set_ylabel('Mean Absolute Error (cm)')
    ax2.legend(fontsize=9, facecolor=C_PANEL, edgecolor=C_GRID, labelcolor=C_TEXT)

    # ── C: CDF comparison ──
    ax3 = fig.add_subplot(gs[1, 0])
    dark_ax(ax3, 'C. Cumulative Error Distribution')
    for data, color, label in [(r1, C_V1, 'V1'), (r2, C_V2, 'V2')]:
        sorted_d = np.sort(data)
        cdf = np.arange(1, len(sorted_d)+1) / len(sorted_d) * 100
        ax3.plot(sorted_d, cdf, color=color, linewidth=2, label=label)
        ax3.fill_between(sorted_d, cdf, alpha=0.1, color=color)

    ax3.axhline(95, color=C_GRID, ls=':', alpha=0.5)
    v1_p95 = np.percentile(r1, 95)
    v2_p95 = np.percentile(r2, 95)
    ax3.text(v1_p95 + 0.05, 92, f'V1 P95={v1_p95:.2f}cm', fontsize=7, color=C_V1)
    ax3.text(v2_p95 + 0.05, 88, f'V2 P95={v2_p95:.2f}cm', fontsize=7, color=C_V2)

    ax3.set_xlabel('RMSE (cm)')
    ax3.set_ylabel('Cumulative %')
    ax3.set_xlim(0, 3.0)
    ax3.set_ylim(0, 102)
    ax3.legend(fontsize=9, facecolor=C_PANEL, edgecolor=C_GRID, labelcolor=C_TEXT)

    # ── D: Improvement factor by scenario type ──
    ax4 = fig.add_subplot(gs[1, 1])
    dark_ax(ax4, 'D. Improvement Factor by Scenario Type')

    types = ['Single', 'Same-Side', 'Cross', 'Overall']
    improvements = []
    v1_vals_list = []
    v2_vals_list = []

    for t in ['Single', 'Same-Side', 'Cross']:
        m1 = v1['Type'] == t
        m2 = v2['Type'] == t
        v1_m = v1.loc[m1, 'RMSE_1'].mean()
        v2_m = v2.loc[m2, 'RMSE_1'].mean()
        improvements.append(v1_m / v2_m if v2_m > 0 else 0)
        v1_vals_list.append(v1_m)
        v2_vals_list.append(v2_m)

    improvements.append(np.mean(r1) / np.mean(r2))
    v1_vals_list.append(np.mean(r1))
    v2_vals_list.append(np.mean(r2))

    bars = ax4.bar(types, improvements, color=[C_V2, C_GREEN, C_PINK, '#FFFFFF'],
                   alpha=0.7, edgecolor='none')
    for bar, imp, v1v, v2v in zip(bars, improvements, v1_vals_list, v2_vals_list):
        h = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2, h + 0.3,
                 f'{imp:.1f}x\n({v1v:.2f}->{v2v:.2f}cm)',
                 ha='center', va='bottom', fontsize=8, color=C_TEXT, fontweight='bold')

    ax4.set_ylabel('Improvement Factor (V1/V2)')
    ax4.axhline(1, color=C_GRID, ls='--', alpha=0.3)
    ax4.tick_params(axis='x', colors=C_TEXT)

    out = os.path.join(OUTDIR, 'v1_vs_v2_comparison.png')
    fig.savefig(out, facecolor=C_BG)
    plt.close(fig)
    print(f'  [OK] {out}')

    # Print summary
    print(f'\n  V1 Mean: {np.mean(r1):.4f}cm  |  V2 Mean: {np.mean(r2):.4f}cm')
    print(f'  Improvement: {np.mean(r1)/np.mean(r2):.1f}x')


if __name__ == '__main__':
    main()
