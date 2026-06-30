"""
Task 3: Regenerate ellipsoid plots with unified axis ranges per group
Groups:
  - Cross (9 scenarios) -> shared axes
  - Same-Side R (3) + Single R (3) -> shared axes
  - Same-Side L (3) + Single L (3) -> shared axes
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

ELLIPSOID_DIR = 'outputs_v2/ellipsoid_plots'
os.makedirs(ELLIPSOID_DIR, exist_ok=True)


def fit_ellipsoid(points):
    center = points.mean(axis=0)
    cov = np.cov((points - center).T)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, 1e-6)
    radii = 2.0 * np.sqrt(evals)
    return center, radii, evecs


def draw_ellipsoid(ax, center, radii, eigvecs, color, alpha=0.12):
    u = np.linspace(0, 2*np.pi, 40)
    v = np.linspace(0, np.pi, 20)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))
    for i in range(len(u)):
        for j in range(len(v)):
            pt = eigvecs @ (np.array([x[i,j], y[i,j], z[i,j]]) * radii) + center
            x[i,j], y[i,j], z[i,j] = pt
    ax.plot_surface(x, y, z, color=color, alpha=alpha, linewidth=0.3,
                    edgecolors='white', antialiased=True, shade=True)


def classify_group(name):
    """Classify scenario into axis-sharing group"""
    if 'Cross' in name:
        return 'Cross'
    elif 'Same-Side R' in name or ('Single' in name and '10,' in name):
        return 'Right'
    elif 'Same-Side L' in name or ('Single' in name and '-6,' in name):
        return 'Left'
    return 'Other'


def compute_group_ranges(df, groups_map):
    """Compute unified XYZ ranges per group"""
    ranges = {}
    for group_name, scenarios in groups_map.items():
        all_x, all_y, all_z = [], [], []
        for sc in scenarios:
            sub = df[df['Unique_Scenario'] == sc]
            if sub.empty:
                continue
            for col_x, col_y, col_z in [('Pred_X1','Pred_Y1','Pred_Z1'),
                                         ('Pred_X2','Pred_Y2','Pred_Z2'),
                                         ('True_X1','True_Y1','True_Z1'),
                                         ('True_X2','True_Y2','True_Z2')]:
                all_x.extend(sub[col_x].values)
                all_y.extend(sub[col_y].values)
                all_z.extend(sub[col_z].values)
        if not all_x:
            continue
        pad = 0.5
        ranges[group_name] = {
            'x': (min(all_x) - pad, max(all_x) + pad),
            'y': (min(all_y) - pad, max(all_y) + pad),
            'z': (min(all_z) - pad, max(all_z) + pad),
        }
    return ranges


def plot_one_ellipsoid(name, group, axis_range, output_dir):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    true1 = group[['True_X1','True_Y1','True_Z1']].iloc[0].values
    true2 = group[['True_X2','True_Y2','True_Z2']].iloc[0].values
    preds1 = group[['Pred_X1','Pred_Y1','Pred_Z1']].values
    preds2 = group[['Pred_X2','Pred_Y2','Pred_Z2']].values
    is_dual = not np.allclose(true1, true2)

    ax.scatter(*true1, c='red', marker='*', s=250, label='True Source 1', zorder=10)
    ax.scatter(preds1[:,0], preds1[:,1], preds1[:,2], c='blue', s=20, label='Pred S1')
    mean1 = preds1.mean(0)
    ax.scatter(*mean1, c='red', marker='X', s=100, label='Centroid S1')
    ax.plot([true1[0],mean1[0]], [true1[1],mean1[1]], [true1[2],mean1[2]], 'k--', lw=1.5)
    if len(preds1) >= 4:
        c, r, ev = fit_ellipsoid(preds1)
        draw_ellipsoid(ax, c, r, ev, color='blue', alpha=0.10)

    if is_dual:
        ax.scatter(*true2, c='magenta', marker='*', s=250, label='True Source 2', zorder=10)
        ax.scatter(preds2[:,0], preds2[:,1], preds2[:,2], c='green', s=20, label='Pred S2')
        mean2 = preds2.mean(0)
        ax.scatter(*mean2, c='red', marker='X', s=100, label='Centroid S2')
        ax.plot([true2[0],mean2[0]], [true2[1],mean2[1]], [true2[2],mean2[2]], 'k--', lw=1.5)
        if len(preds2) >= 4:
            c2, r2, ev2 = fit_ellipsoid(preds2)
            draw_ellipsoid(ax, c2, r2, ev2, color='green', alpha=0.10)
        suffix = "(Dual Source)"
    else:
        suffix = "(Single Source)"

    # Apply unified axis ranges
    ax.set_xlim(axis_range['x'])
    ax.set_ylim(axis_range['y'])
    ax.set_zlim(axis_range['z'])
    # No box_aspect — let matplotlib auto-scale to avoid squashing

    ax.set_title(f"V2: {name} {suffix}\n95% Confidence Ellipsoid", fontsize=11, fontweight='bold')
    ax.set_xlabel('X (cm)'); ax.set_ylabel('Y (cm)'); ax.set_zlabel('Z (cm)')
    handles, labels_list = ax.get_legend_handles_labels()
    by_label = dict(zip(labels_list, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='best', fontsize=8)
    ax.view_init(elev=25, azim=-55)

    safe = str(name).replace(':','').replace(' ','_').replace('+','_')
    safe = safe.replace('(','').replace(')','')
    plt.savefig(os.path.join(output_dir, f'{safe}.png'), dpi=200, bbox_inches='tight')
    plt.close()
    return safe


def main():
    df = pd.read_csv('outputs_v2/all_predictions.csv')

    def make_unique(row):
        sc = str(row['Scenario'])
        if sc == 'Single':
            return f"Single ({int(row['True_X1'])},{int(row['True_Y1'])},{int(row['True_Z1'])})"
        return sc
    df['Unique_Scenario'] = df.apply(make_unique, axis=1)

    # Build group mapping
    all_scenarios = sorted(df['Unique_Scenario'].unique())
    groups_map = {'Cross': [], 'Right': [], 'Left': []}
    for sc in all_scenarios:
        g = classify_group(sc)
        if g in groups_map:
            groups_map[g].append(sc)

    print("Groups:")
    for g, scs in groups_map.items():
        print(f"  {g}: {len(scs)} scenarios")
        for s in scs:
            print(f"    - {s}")

    # Compute unified ranges
    ranges = compute_group_ranges(df, groups_map)
    for g, r in ranges.items():
        print(f"\n  {g} range: X={r['x']}, Y={r['y']}, Z={r['z']}")

    # Generate all ellipsoid plots
    count = 0
    for sc in all_scenarios:
        group_data = df[df['Unique_Scenario'] == sc]
        g = classify_group(sc)
        if g not in ranges:
            continue
        safe = plot_one_ellipsoid(sc, group_data, ranges[g], ELLIPSOID_DIR)
        count += 1
        print(f"  [OK] {safe}.png")

    print(f"\nDone! {count} ellipsoid plots saved to {ELLIPSOID_DIR}/")


if __name__ == '__main__':
    main()
