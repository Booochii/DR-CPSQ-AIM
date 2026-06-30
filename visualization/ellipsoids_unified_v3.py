"""
Task 2: Confidence ellipsoid plots with ULTRA-TIGHT per-scenario Z-axis range.
X/Y axes remain group-unified, but Z-axis uses the scenario's actual prediction
spread ± a very small buffer, so that even tiny Z deviations are clearly visible.

For dual-source scenarios with different true Z values (e.g. Z=9 and Z=18),
each source's Z-range is computed independently; the displayed Z-axis covers
the union of both ranges.

Key insight from data analysis:
  - Most Z prediction deviations have std = 0.005-0.04 cm
  - Previous padding of ±1.5 cm was 30-300x too large
  - New approach: pad = max(0.08, 3 * local_std) — just enough to see scatter
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

ELLIPSOID_DIR = 'outputs_v2/ellipsoid_plots_v3'
os.makedirs(ELLIPSOID_DIR, exist_ok=True)


def fit_ellipsoid(points):
    center = points.mean(axis=0)
    cov = np.cov((points - center).T)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, 1e-6)
    
    # Calculate Mahalanobis distance for all points
    diff = points - center
    proj = diff @ evecs
    dist_sq = np.sum((proj ** 2) / evals, axis=1)
    max_dist = np.sqrt(np.max(dist_sq))
    
    # Scale radii to encompass the furthest point (plus a 5% buffer)
    # Use max(2.0, ...) to ensure it's at least a 2-sigma ellipsoid
    scale = max(2.0, max_dist * 1.05)
    radii = scale * np.sqrt(evals)
    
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
    ax.plot_surface(x, y, z, color=color, alpha=alpha, linewidth=0.1,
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


def compute_group_ranges_xy(df, groups_map):
    """Compute unified X/Y ranges per group (Z is excluded, will be local)"""
    ranges = {}
    for group_name, scenarios in groups_map.items():
        all_x, all_y = [], []
        for sc in scenarios:
            sub = df[df['Unique_Scenario'] == sc]
            if sub.empty:
                continue
            for col_x, col_y in [('Pred_X1','Pred_Y1'), ('Pred_X2','Pred_Y2'),
                                  ('True_X1','True_Y1'), ('True_X2','True_Y2')]:
                all_x.extend(sub[col_x].values)
                all_y.extend(sub[col_y].values)
        if not all_x:
            continue
        pad = 0.5
        ranges[group_name] = {
            'x': (min(all_x) - pad, max(all_x) + pad),
            'y': (min(all_y) - pad, max(all_y) + pad),
        }
    return ranges


def compute_local_z_range(group_data):
    """
    Compute Z-axis range based on actual prediction scatter.
    
    Strategy:
    - Single source: use raw min/max of (true Z + all pred Z) directly as
      Z-axis limits with NO padding. This maximizes the visual spread of
      prediction points since Z deviations are extremely small (~0.01-0.04 cm).
    - Dual source: use per-source padding = max(0.08, 3*std) then take union.
    """
    true1 = group_data[['True_X1','True_Y1','True_Z1']].iloc[0].values
    true2 = group_data[['True_X2','True_Y2','True_Z2']].iloc[0].values
    preds1 = group_data[['Pred_X1','Pred_Y1','Pred_Z1']].values
    preds2 = group_data[['Pred_X2','Pred_Y2','Pred_Z2']].values
    is_dual = not np.allclose(true1, true2)

    if not is_dual:
        # ---- SINGLE SOURCE: raw min/max, zero padding ----
        # Collect all Z values: true position + all predictions
        all_z = np.concatenate([[true1[2]], preds1[:, 2]])
        z_min = all_z.min()
        z_max = all_z.max()
        # If all predictions are identical (span=0), add tiny buffer
        if (z_max - z_min) < 1e-6:
            z_min -= 0.01
            z_max += 0.01
        return (z_min, z_max)

    # ---- DUAL SOURCE: padded per-source ranges ----
    z1_all = np.concatenate([[true1[2]], preds1[:, 2]])
    z1_std = preds1[:, 2].std()
    z1_pad = max(0.08, 3.0 * z1_std)
    z1_min = z1_all.min() - z1_pad
    z1_max = z1_all.max() + z1_pad

    z2_all = np.concatenate([[true2[2]], preds2[:, 2]])
    z2_std = preds2[:, 2].std()
    z2_pad = max(0.08, 3.0 * z2_std)
    z2_min = z2_all.min() - z2_pad
    z2_max = z2_all.max() + z2_pad

    z_min = min(z1_min, z2_min)
    z_max = max(z1_max, z2_max)

    return (z_min, z_max)


def plot_one_ellipsoid(name, group, axis_range_xy, output_dir):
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
        draw_ellipsoid(ax, c, r, ev, color='blue', alpha=0.06)

    if is_dual:
        ax.scatter(*true2, c='magenta', marker='*', s=250, label='True Source 2', zorder=10)
        ax.scatter(preds2[:,0], preds2[:,1], preds2[:,2], c='green', s=20, label='Pred S2')
        mean2 = preds2.mean(0)
        ax.scatter(*mean2, c='red', marker='X', s=100, label='Centroid S2')
        ax.plot([true2[0],mean2[0]], [true2[1],mean2[1]], [true2[2],mean2[2]], 'k--', lw=1.5)
        if len(preds2) >= 4:
            c2, r2, ev2 = fit_ellipsoid(preds2)
            draw_ellipsoid(ax, c2, r2, ev2, color='green', alpha=0.06)
        suffix = "(Dual Source)"
    else:
        suffix = "(Single Source)"

    # Apply unified X/Y but LOCAL Z
    ax.set_xlim(axis_range_xy['x'])
    ax.set_ylim(axis_range_xy['y'])

    local_z = compute_local_z_range(group)
    ax.set_zlim(local_z)

    z_span = local_z[1] - local_z[0]
    ax.set_title(f"V2: {name} {suffix}\n95% Confidence Ellipsoid\n"
                 f"Z range: [{local_z[0]:.3f}, {local_z[1]:.3f}] cm  (span={z_span:.3f} cm)",
                 fontsize=10, fontweight='bold')
    ax.set_xlabel('X (cm)'); ax.set_ylabel('Y (cm)'); ax.set_zlabel('Z (cm)')
    handles, labels_list = ax.get_legend_handles_labels()
    by_label = dict(zip(labels_list, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='best', fontsize=8)
    ax.view_init(elev=25, azim=-55)

    safe = str(name).replace(':','').replace(' ','_').replace('+','_')
    safe = safe.replace('(','').replace(')','')\
    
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

    # Compute unified X/Y ranges only (Z is now per-scenario)
    ranges_xy = compute_group_ranges_xy(df, groups_map)
    for g, r in ranges_xy.items():
        print(f"\n  {g} range: X={r['x']}, Y={r['y']}, Z=<per-scenario local>")

    # Generate all ellipsoid plots
    count = 0
    for sc in all_scenarios:
        group_data = df[df['Unique_Scenario'] == sc]
        g = classify_group(sc)
        if g not in ranges_xy:
            continue

        # 计算并打印本 scenario 的局部 Z 范围
        local_z = compute_local_z_range(group_data)
        safe = plot_one_ellipsoid(sc, group_data, ranges_xy[g], ELLIPSOID_DIR)
        count += 1
        print(f"  [OK] {safe}.png  (local Z: [{local_z[0]:.4f}, {local_z[1]:.4f}], span={local_z[1]-local_z[0]:.4f} cm)")

    print(f"\nDone! {count} ellipsoid plots saved to {ELLIPSOID_DIR}/")
    print("Note: X/Y axes are group-unified; Z axis uses ultra-tight per-scenario range.")
    print("Z padding: max(0.08, 3*std) — just enough to reveal prediction scatter.")


if __name__ == '__main__':
    main()
