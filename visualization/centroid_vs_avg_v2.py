"""
Task 1: Centroid Error vs Average Error bar chart for V2 outputs
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

C_BG = '#0F1117'; C_PANEL = '#1A1D2E'; C_TEXT = '#E2E8F0'; C_GRID = '#2D3348'
OUTDIR = 'outputs_v2/analysis'
os.makedirs(OUTDIR, exist_ok=True)

def main():
    df = pd.read_csv('outputs_v2/all_predictions.csv')

    def make_unique(row):
        sc = str(row['Scenario'])
        if sc == 'Single':
            return f"Single ({int(row['True_X1'])},{int(row['True_Y1'])},{int(row['True_Z1'])})"
        return sc
    df['Unique_Scenario'] = df.apply(make_unique, axis=1)

    labels, centroid_errors, avg_errors = [], [], []

    for name, group in sorted(df.groupby('Unique_Scenario')):
        true1 = group[['True_X1','True_Y1','True_Z1']].iloc[0].values
        true2 = group[['True_X2','True_Y2','True_Z2']].iloc[0].values
        preds1 = group[['Pred_X1','Pred_Y1','Pred_Z1']].values
        preds2 = group[['Pred_X2','Pred_Y2','Pred_Z2']].values
        is_dual = not np.allclose(true1, true2)

        # Source 1
        centroid1 = preds1.mean(axis=0)
        labels.append(f"{name} S1" if is_dual else name)
        centroid_errors.append(np.linalg.norm(centroid1 - true1))
        avg_errors.append(group['RMSE_1'].mean())

        # Source 2 (only for dual)
        if is_dual:
            centroid2 = preds2.mean(axis=0)
            labels.append(f"{name} S2")
            centroid_errors.append(np.linalg.norm(centroid2 - true2))
            avg_errors.append(group['RMSE_2'].mean())

    # Plot
    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(20, 8), facecolor=C_BG)
    ax.set_facecolor(C_PANEL)

    bars1 = ax.bar(x - w/2, avg_errors, w, color='#4DC9F6', alpha=0.85, label='Average Error')
    bars2 = ax.bar(x + w/2, centroid_errors, w, color='#F472B6', alpha=0.85, label='Centroid Error')

    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x()+bar.get_width()/2, h+0.002, f'{h:.3f}',
                ha='center', va='bottom', fontsize=5, color='#4DC9F6', rotation=90)
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x()+bar.get_width()/2, h+0.002, f'{h:.3f}',
                ha='center', va='bottom', fontsize=5, color='#F472B6', rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=75, ha='right', fontsize=6, color=C_TEXT)
    ax.set_ylabel('Error Distance (cm)', color=C_TEXT)
    ax.set_title('V2 Model: Average Prediction Error vs Centroid Error by Scenario',
                 color='#4DC9F6', fontsize=14, fontweight='bold', pad=12)
    ax.legend(fontsize=9, facecolor=C_PANEL, edgecolor=C_GRID, labelcolor=C_TEXT)
    ax.tick_params(colors=C_TEXT)
    for s in ax.spines.values(): s.set_color(C_GRID)
    ax.grid(True, alpha=0.15, color=C_GRID, axis='y')

    out = os.path.join(OUTDIR, 'centroid_vs_average_error.png')
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor=C_BG)
    plt.close()
    print(f'[OK] {out}')

if __name__ == '__main__':
    main()
