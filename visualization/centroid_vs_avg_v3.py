"""
Task 3: Centroid Error vs Average Error — grouped bar chart
Categories:
  1. 单声源左侧   (Single Left)
  2. 单声源右侧   (Single Right)
  3. 双声源同左侧  (Same-Side Left)
  4. 双声源同右侧  (Same-Side Right)
  5. 双声源异侧   (Cross)

For each category, we compute:
  - Average of individual prediction errors (RMSE) across all scenarios in the group
  - Centroid error: distance from the centroid of predictions to the true location
Both metrics are averaged across all scenarios in each category.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# ---- 配色 ----
C_BG    = '#0F1117'
C_PANEL = '#1A1D2E'
C_TEXT  = '#E2E8F0'
C_GRID  = '#2D3348'

# 每个分类的颜色
CAT_COLORS = {
    'Single Left':     '#4DC9F6',
    'Single Right':    '#38BDF8',
    'Same-Side Left':  '#A78BFA',
    'Same-Side Right': '#F472B6',
    'Cross':           '#FB923C',
}

OUTDIR = 'outputs_v2/analysis'
os.makedirs(OUTDIR, exist_ok=True)


def classify_scenario(row):
    """Classify each row into one of 5 categories"""
    sc = str(row['Scenario'])
    x1 = row['True_X1']
    if sc == 'Single':
        return 'Single Right' if x1 > 0 else 'Single Left'
    elif 'Same-Side R' in sc:
        return 'Same-Side Right'
    elif 'Same-Side L' in sc:
        return 'Same-Side Left'
    elif 'Cross' in sc:
        return 'Cross'
    return 'Other'


def main():
    df = pd.read_csv('outputs_v2/all_predictions.csv')

    # Add unique scenario name
    def make_unique(row):
        sc = str(row['Scenario'])
        if sc == 'Single':
            return f"Single ({int(row['True_X1'])},{int(row['True_Y1'])},{int(row['True_Z1'])})"
        return sc
    df['Unique_Scenario'] = df.apply(make_unique, axis=1)
    df['Category'] = df.apply(classify_scenario, axis=1)

    # --- 按类别统计 ---
    # 定义类别顺序
    cat_order = ['Single Left', 'Single Right', 'Same-Side Left', 'Same-Side Right', 'Cross']

    # 存储每个类别下所有 scenario 的误差值 (用于展示每个 scenario 的细分)
    cat_data = {cat: {'scenarios': [], 'centroid_err': [], 'avg_err': []} for cat in cat_order}

    for name, group in sorted(df.groupby('Unique_Scenario')):
        cat = group['Category'].iloc[0]
        if cat not in cat_data:
            continue

        true1 = group[['True_X1','True_Y1','True_Z1']].iloc[0].values
        true2 = group[['True_X2','True_Y2','True_Z2']].iloc[0].values
        preds1 = group[['Pred_X1','Pred_Y1','Pred_Z1']].values
        preds2 = group[['Pred_X2','Pred_Y2','Pred_Z2']].values
        is_dual = not np.allclose(true1, true2)

        # Source 1
        centroid1 = preds1.mean(axis=0)
        c_err1 = np.linalg.norm(centroid1 - true1)
        a_err1 = group['RMSE_1'].mean()
        cat_data[cat]['scenarios'].append(f"{name} S1" if is_dual else name)
        cat_data[cat]['centroid_err'].append(c_err1)
        cat_data[cat]['avg_err'].append(a_err1)

        # Source 2 (only for dual)
        if is_dual:
            centroid2 = preds2.mean(axis=0)
            c_err2 = np.linalg.norm(centroid2 - true2)
            a_err2 = group['RMSE_2'].mean()
            cat_data[cat]['scenarios'].append(f"{name} S2")
            cat_data[cat]['centroid_err'].append(c_err2)
            cat_data[cat]['avg_err'].append(a_err2)

    # ====================================================================
    # 图 1: 分类汇总柱状图 (每个类别一个柱子，取该类别内所有 scenario 的均值)
    # ====================================================================
    cat_labels = []
    cat_avg_err_mean = []
    cat_centroid_err_mean = []
    cat_avg_err_std = []
    cat_centroid_err_std = []
    cat_n = []

    for cat in cat_order:
        d = cat_data[cat]
        if not d['avg_err']:
            continue
        cat_labels.append(cat)
        cat_avg_err_mean.append(np.mean(d['avg_err']))
        cat_centroid_err_mean.append(np.mean(d['centroid_err']))
        cat_avg_err_std.append(np.std(d['avg_err']))
        cat_centroid_err_std.append(np.std(d['centroid_err']))
        cat_n.append(len(d['avg_err']))

    x = np.arange(len(cat_labels))
    w = 0.35

    fig, ax = plt.subplots(figsize=(14, 7), facecolor=C_BG)
    ax.set_facecolor(C_PANEL)

    bars1 = ax.bar(x - w/2, cat_avg_err_mean, w,
                   yerr=cat_avg_err_std, capsize=4,
                   color='#4DC9F6', alpha=0.88, label='Average Error',
                   edgecolor='#4DC9F6', linewidth=0.5,
                   error_kw=dict(ecolor='#4DC9F6', alpha=0.5))
    bars2 = ax.bar(x + w/2, cat_centroid_err_mean, w,
                   yerr=cat_centroid_err_std, capsize=4,
                   color='#F472B6', alpha=0.88, label='Centroid Error',
                   edgecolor='#F472B6', linewidth=0.5,
                   error_kw=dict(ecolor='#F472B6', alpha=0.5))

    # 数值标注
    for bar, vals in [(bars1, cat_avg_err_mean), (bars2, cat_centroid_err_mean)]:
        for b, v in zip(bar, vals):
            h = b.get_height()
            color = '#4DC9F6' if bar is bars1 else '#F472B6'
            ax.text(b.get_x() + b.get_width()/2, h + 0.01, f'{v:.3f}',
                    ha='center', va='bottom', fontsize=9, color=color, fontweight='bold')

    # N 标注 (在柱子底部)
    for i, n in enumerate(cat_n):
        ax.text(x[i], -0.015, f'n={n}',
                ha='center', va='top', fontsize=8, color=C_TEXT, alpha=0.7)

    ax.set_xticks(x)
    ax.set_xticklabels(cat_labels, fontsize=11, color=C_TEXT, fontweight='bold')
    ax.set_ylabel('Error Distance (cm)', color=C_TEXT, fontsize=12)
    ax.set_title('V2 Model: Average vs Centroid Error by Category',
                 color='#4DC9F6', fontsize=16, fontweight='bold', pad=15)
    ax.legend(fontsize=11, facecolor=C_PANEL, edgecolor=C_GRID, labelcolor=C_TEXT,
              loc='upper left')
    ax.tick_params(colors=C_TEXT, labelsize=10)
    for s in ax.spines.values():
        s.set_color(C_GRID)
    ax.grid(True, alpha=0.15, color=C_GRID, axis='y')
    ax.set_axisbelow(True)

    out1 = os.path.join(OUTDIR, 'centroid_vs_avg_by_category.png')
    fig.savefig(out1, dpi=300, bbox_inches='tight', facecolor=C_BG)
    plt.close()
    print(f'[OK] {out1}')

    # ====================================================================
    # 图 2: 详细柱状图 (每个 scenario 一个柱子，按类别分组并颜色区分)
    # ====================================================================
    all_labels = []
    all_avg = []
    all_centroid = []
    all_cat_colors = []
    group_boundaries = []  # 类别分界线位置

    offset = 0
    for cat in cat_order:
        d = cat_data[cat]
        if not d['scenarios']:
            continue
        group_boundaries.append((offset, offset + len(d['scenarios']) - 1, cat))
        all_labels.extend(d['scenarios'])
        all_avg.extend(d['avg_err'])
        all_centroid.extend(d['centroid_err'])
        all_cat_colors.extend([CAT_COLORS.get(cat, '#888888')] * len(d['scenarios']))
        offset += len(d['scenarios'])

    x2 = np.arange(len(all_labels))
    w2 = 0.38

    fig2, ax2 = plt.subplots(figsize=(24, 9), facecolor=C_BG)
    ax2.set_facecolor(C_PANEL)

    bars_a = ax2.bar(x2 - w2/2, all_avg, w2,
                     color='#4DC9F6', alpha=0.85, label='Average Error')
    bars_c = ax2.bar(x2 + w2/2, all_centroid, w2,
                     color='#F472B6', alpha=0.85, label='Centroid Error')

    # 数值标注
    for bar, color in [(bars_a, '#4DC9F6'), (bars_c, '#F472B6')]:
        for b in bar:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width()/2, h + 0.002, f'{h:.3f}',
                     ha='center', va='bottom', fontsize=5, color=color, rotation=90)

    # 类别分组背景色
    for start, end, cat in group_boundaries:
        color = CAT_COLORS.get(cat, '#888888')
        ax2.axvspan(start - 0.5, end + 0.5, alpha=0.06, color=color)
        mid = (start + end) / 2
        ax2.text(mid, ax2.get_ylim()[1] if ax2.get_ylim()[1] > 0 else 0.5,
                 cat, ha='center', va='bottom',
                 fontsize=10, fontweight='bold', color=color, alpha=0.9)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(all_labels, rotation=75, ha='right', fontsize=6, color=C_TEXT)
    ax2.set_ylabel('Error Distance (cm)', color=C_TEXT, fontsize=11)
    ax2.set_title('V2 Model: Detailed Average vs Centroid Error (Grouped by Category)',
                  color='#4DC9F6', fontsize=14, fontweight='bold', pad=12)
    ax2.legend(fontsize=9, facecolor=C_PANEL, edgecolor=C_GRID, labelcolor=C_TEXT)
    ax2.tick_params(colors=C_TEXT)
    for s in ax2.spines.values():
        s.set_color(C_GRID)
    ax2.grid(True, alpha=0.15, color=C_GRID, axis='y')
    ax2.set_axisbelow(True)

    # 重新设置 ylim 以让类别标签可见
    y_max = max(max(all_avg), max(all_centroid)) * 1.25
    ax2.set_ylim(0, y_max)
    # 重新绘制类别标签（在 ylim 更新后）
    for start, end, cat in group_boundaries:
        color = CAT_COLORS.get(cat, '#888888')
        mid = (start + end) / 2
        ax2.text(mid, y_max * 0.95, cat, ha='center', va='top',
                 fontsize=10, fontweight='bold', color=color, alpha=0.9)

    out2 = os.path.join(OUTDIR, 'centroid_vs_avg_detailed_by_category.png')
    fig2.savefig(out2, dpi=300, bbox_inches='tight', facecolor=C_BG)
    plt.close()
    print(f'[OK] {out2}')

    # ====================================================================
    # 打印统计摘要
    # ====================================================================
    print("\n===== Category Summary =====")
    print(f"{'Category':<22} {'N':>4}  {'AvgErr Mean':>11}  {'CentErr Mean':>12}  {'Improvement':>12}")
    print("-" * 70)
    for cat, avg_m, cen_m, n in zip(cat_labels, cat_avg_err_mean, cat_centroid_err_mean, cat_n):
        improv = (1 - cen_m / avg_m) * 100 if avg_m > 0 else 0
        print(f"{cat:<22} {n:>4}  {avg_m:>11.4f}  {cen_m:>12.4f}  {improv:>11.1f}%")


if __name__ == '__main__':
    main()
