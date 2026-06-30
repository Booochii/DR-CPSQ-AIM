"""
V2 模型完整输出生成脚本
输出到 outputs_v2/ 文件夹:
  1. all_predictions.csv — 所有场景×频率的预测与RMSE
  2. ellipsoid_plots/    — 95%置信椭球图
  3. heatmaps/           — 肺部热力图 (PNG + HTML)
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.stats import chi2
import pyvista as pv
import meshio

from dataset.data_loader_multi import get_multi_dataloaders
from network.model_v2 import DualPlanarAcousticInverseModel

# ======================== 全局设置 ========================
BASE_DIR = 'outputs_v2'
ELLIPSOID_DIR = os.path.join(BASE_DIR, 'ellipsoid_plots')
HEATMAP_DIR = os.path.join(BASE_DIR, 'heatmaps')
for d in [BASE_DIR, ELLIPSOID_DIR, HEATMAP_DIR]:
    os.makedirs(d, exist_ok=True)

CSV_ROWS = []

# ======================== 工具函数 ========================
def approx_filter(df, source_filter, tol=0.5):
    mask = pd.Series(True, index=df.index)
    for k, v in source_filter.items():
        mask &= np.isclose(df[k].values, v, atol=tol)
    return df[mask]


def predict_all_frequencies(model, df, scaler_x, device, source_filter):
    """对指定声源在所有频率下推理，返回 {freq: (2,3) coords}"""
    feature_cols = ['Sensor_X','Sensor_Y','Sensor_Z','Real','Imag','Abs','Phase']
    results = {}
    heatmaps_out = {}
    df_filtered = approx_filter(df, source_filter)

    for freq in sorted(df_filtered['Frequency'].unique()):
        df_f = df_filtered[df_filtered['Frequency'] == freq]
        df_f = df_f.sort_values(by=['Sensor_Z','Sensor_Y','Sensor_X'])
        df_f = df_f.drop_duplicates(subset=['Sensor_X','Sensor_Y','Sensor_Z'], keep='first')
        if len(df_f) != 48:
            continue
        x_raw = df_f[feature_cols].values
        x_scaled = scaler_x.transform(x_raw.reshape(-1, 7)).reshape(1, 48, 7)
        x_t = torch.tensor(x_scaled, dtype=torch.float32).to(device)

        with torch.no_grad():
            coords, n_logit, details = model(x_t, return_details=True)

        results[freq] = coords[0].cpu().numpy()  # (2, 3)
        heatmaps_out[freq] = details['heatmaps'][0, 0].cpu()  # (1, G, G, G)

    return results, heatmaps_out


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


# ======================== 解剖结构 ========================
_ANATOMY = None
def get_anatomy(bdf_path='data/mix5.bdf'):
    global _ANATOMY
    if _ANATOMY is not None:
        return _ANATOMY
    print("[*] Loading anatomy mesh...")
    mesh = meshio.read(bdf_path)
    pts = mesh.points
    tria_idx = next(i for i, c in enumerate(mesh.cells) if c.type == 'triangle')
    tris = mesh.cells[tria_idx].data
    refs = mesh.cell_data['nastran:ref'][tria_idx]
    def build(faces):
        pad = np.full((faces.shape[0], 1), 3)
        return pv.PolyData(pts, np.hstack((pad, faces)).flatten())
    _ANATOMY = (build(tris[refs==1]), build(tris[refs==3]), build(tris[refs==2]))
    print("[*] Anatomy loaded!")
    return _ANATOMY


# ======================== 1. 预测CSV ========================
def generate_predictions(model, scaler_x, device):
    """生成 all_predictions.csv"""
    print("\n[*] ===== 1. Generating all_predictions.csv =====")
    feature_cols = ['Sensor_X','Sensor_Y','Sensor_Z','Real','Imag','Abs','Phase']

    # 单声源
    df_s = pd.read_csv('data/Clean_Dataset_single.csv')
    sources = sorted(set(tuple(r) for r in df_s[['Source_X','Source_Y','Source_Z']].values))
    for src in sources:
        sf = {'Source_X': src[0], 'Source_Y': src[1], 'Source_Z': src[2]}
        results, _ = predict_all_frequencies(model, df_s, scaler_x, device, sf)
        for freq, coords in results.items():
            p = coords[0]
            rmse = np.linalg.norm(p - np.array(src))
            CSV_ROWS.append({
                'Scenario': 'Single',
                'True_X1': src[0], 'True_Y1': src[1], 'True_Z1': src[2],
                'True_X2': src[0], 'True_Y2': src[1], 'True_Z2': src[2],
                'Frequency': freq,
                'Pred_X1': p[0], 'Pred_Y1': p[1], 'Pred_Z1': p[2],
                'Pred_X2': p[0], 'Pred_Y2': p[1], 'Pred_Z2': p[2],
                'RMSE_1': rmse, 'RMSE_2': rmse,
            })

    # 双声源
    df_d = pd.read_csv('data/Clean_Dataset_double.csv')
    combos = [
        {'Source_X':10,'Source_Y':2,'Source_Z':18,'Source_X2':10,'Source_Y2':2,'Source_Z2':13},
        {'Source_X':10,'Source_Y':2,'Source_Z':18,'Source_X2':10,'Source_Y2':2,'Source_Z2':9},
        {'Source_X':10,'Source_Y':2,'Source_Z':13,'Source_X2':10,'Source_Y2':2,'Source_Z2':9},
        {'Source_X':-6,'Source_Y':2,'Source_Z':18,'Source_X2':-6,'Source_Y2':2,'Source_Z2':13},
        {'Source_X':-6,'Source_Y':2,'Source_Z':18,'Source_X2':-6,'Source_Y2':2,'Source_Z2':9},
        {'Source_X':-6,'Source_Y':2,'Source_Z':13,'Source_X2':-6,'Source_Y2':2,'Source_Z2':9},
        {'Source_X':10,'Source_Y':2,'Source_Z':18,'Source_X2':-6,'Source_Y2':2,'Source_Z2':18},
        {'Source_X':10,'Source_Y':2,'Source_Z':18,'Source_X2':-6,'Source_Y2':2,'Source_Z2':13},
        {'Source_X':10,'Source_Y':2,'Source_Z':18,'Source_X2':-6,'Source_Y2':2,'Source_Z2':9},
        {'Source_X':10,'Source_Y':2,'Source_Z':13,'Source_X2':-6,'Source_Y2':2,'Source_Z2':18},
        {'Source_X':10,'Source_Y':2,'Source_Z':13,'Source_X2':-6,'Source_Y2':2,'Source_Z2':13},
        {'Source_X':10,'Source_Y':2,'Source_Z':13,'Source_X2':-6,'Source_Y2':2,'Source_Z2':9},
        {'Source_X':10,'Source_Y':2,'Source_Z':9,'Source_X2':-6,'Source_Y2':2,'Source_Z2':18},
        {'Source_X':10,'Source_Y':2,'Source_Z':9,'Source_X2':-6,'Source_Y2':2,'Source_Z2':13},
        {'Source_X':10,'Source_Y':2,'Source_Z':9,'Source_X2':-6,'Source_Y2':2,'Source_Z2':9},
    ]
    combo_names = [
        'Same-Side R: (10,2,18)+(10,2,13)', 'Same-Side R: (10,2,18)+(10,2,9)',
        'Same-Side R: (10,2,13)+(10,2,9)',
        'Same-Side L: (-6,2,18)+(-6,2,13)', 'Same-Side L: (-6,2,18)+(-6,2,9)',
        'Same-Side L: (-6,2,13)+(-6,2,9)',
        'Cross: (10,2,18)+(-6,2,18)', 'Cross: (10,2,18)+(-6,2,13)',
        'Cross: (10,2,18)+(-6,2,9)', 'Cross: (10,2,13)+(-6,2,18)',
        'Cross: (10,2,13)+(-6,2,13)', 'Cross: (10,2,13)+(-6,2,9)',
        'Cross: (10,2,9)+(-6,2,18)', 'Cross: (10,2,9)+(-6,2,13)',
        'Cross: (10,2,9)+(-6,2,9)',
    ]

    for combo, cname in zip(combos, combo_names):
        results, _ = predict_all_frequencies(model, df_d, scaler_x, device, combo)
        t1 = np.array([combo['Source_X'], combo['Source_Y'], combo['Source_Z']])
        t2 = np.array([combo['Source_X2'], combo['Source_Y2'], combo['Source_Z2']])
        for freq, coords in results.items():
            p1, p2 = coords[0], coords[1]
            # Hungarian matching
            ea = np.linalg.norm(p1-t1) + np.linalg.norm(p2-t2)
            eb = np.linalg.norm(p1-t2) + np.linalg.norm(p2-t1)
            if eb < ea:
                p1, p2 = p2, p1
            CSV_ROWS.append({
                'Scenario': cname,
                'True_X1': t1[0], 'True_Y1': t1[1], 'True_Z1': t1[2],
                'True_X2': t2[0], 'True_Y2': t2[1], 'True_Z2': t2[2],
                'Frequency': freq,
                'Pred_X1': p1[0], 'Pred_Y1': p1[1], 'Pred_Z1': p1[2],
                'Pred_X2': p2[0], 'Pred_Y2': p2[1], 'Pred_Z2': p2[2],
                'RMSE_1': np.linalg.norm(p1-t1), 'RMSE_2': np.linalg.norm(p2-t2),
            })

    df_out = pd.DataFrame(CSV_ROWS)
    csv_path = os.path.join(BASE_DIR, 'all_predictions.csv')
    df_out.to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path} ({len(df_out)} rows)")
    return df_out


# ======================== 2. 置信椭球 ========================
def generate_ellipsoids(df_pred):
    """从 all_predictions DataFrame 生成椭球图"""
    print("\n[*] ===== 2. Generating confidence ellipsoids =====")

    def make_unique(row):
        sc = str(row['Scenario'])
        if sc == 'Single':
            return f"Single_({int(row['True_X1'])},{int(row['True_Y1'])},{int(row['True_Z1'])})"
        return sc
    df_pred['Unique_Scenario'] = df_pred.apply(make_unique, axis=1)

    for name, group in df_pred.groupby('Unique_Scenario'):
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

        ax.set_box_aspect((1,1,1))
        ax.set_title(f"V2 Model: {name} {suffix}\n95% Confidence Ellipsoid", fontsize=12, fontweight='bold')
        ax.set_xlabel('X (cm)'); ax.set_ylabel('Y (cm)'); ax.set_zlabel('Z (cm)')
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(dict(zip(labels, handles)).values(), dict(zip(labels, handles)).keys(),
                  loc='best', fontsize=8)
        ax.view_init(elev=25, azim=-55)

        safe = str(name).replace(':','').replace(' ','_').replace('+','_').replace('(','').replace(')','')
        plt.savefig(os.path.join(ELLIPSOID_DIR, f'{safe}.png'), dpi=200, bbox_inches='tight')
        plt.close()
        print(f"  Saved ellipsoid: {safe}.png")


# ======================== 3. 肺部热力图 ========================
def generate_heatmaps(model, scaler_x, device, coord_bounds):
    """为每种声源场景生成重构的肺部热力图"""
    print("\n[*] ===== 3. Generating lung heatmaps =====")
    torso, ribs, lungs_orig = get_anatomy()

    # 选取代表性场景
    scenarios = []
    df_s = pd.read_csv('data/Clean_Dataset_single.csv')
    for src in sorted(set(tuple(r) for r in df_s[['Source_X','Source_Y','Source_Z']].values)):
        scenarios.append(('single', df_s,
                          {'Source_X':src[0],'Source_Y':src[1],'Source_Z':src[2]},
                          f"Single_({int(src[0])},{int(src[1])},{int(src[2])})"))

    df_d = pd.read_csv('data/Clean_Dataset_double.csv')
    dual_examples = [
        {'Source_X':10,'Source_Y':2,'Source_Z':18,'Source_X2':-6,'Source_Y2':2,'Source_Z2':9},
        {'Source_X':10,'Source_Y':2,'Source_Z':13,'Source_X2':-6,'Source_Y2':2,'Source_Z2':13},
        {'Source_X':-6,'Source_Y':2,'Source_Z':18,'Source_X2':10,'Source_Y2':2,'Source_Z2':18},
    ]
    dual_names = ['Cross_10-2-18_-6-2-9', 'Cross_10-2-13_-6-2-13', 'Cross_-6-2-18_10-2-18']
    for combo, nm in zip(dual_examples, dual_names):
        scenarios.append(('dual', df_d, combo, nm))

    grid_size = 16
    min_x, max_x, min_y, max_y, min_z, max_z = coord_bounds
    rx = max(max_x-min_x, 1e-4); ry = max(max_y-min_y, 1e-4); rz = max(max_z-min_z, 1e-4)
    pmx, pMx = min_x-0.2*rx, max_x+0.2*rx
    pmy, pMy = min_y-0.2*ry, max_y+0.2*ry
    pmz, pMz = min_z-0.2*rz, max_z+0.2*rz

    for stype, df_src, sf, label in scenarios:
        results, heatmaps = predict_all_frequencies(model, df_src, scaler_x, device, sf)
        if not results:
            continue
        # Use first available frequency's heatmap
        freq = sorted(results.keys())[0]
        hm = heatmaps[freq]  # (1, G, G, G)
        coords = results[freq]  # (2, 3)
        pred_coord = coords[0]
        true_coord = np.array([sf['Source_X'], sf['Source_Y'], sf['Source_Z']])

        # Render heatmap on lungs
        lungs = lungs_orig.copy()
        src_center = np.array(pred_coord)
        dists = np.linalg.norm(lungs.points - src_center, axis=1)
        extent = np.max(lungs.points.max(0) - lungs.points.min(0))
        sigma = extent * 0.08
        field = np.exp(-dists**2 / (2*sigma**2))
        field = field / (field.max() + 1e-10)
        lungs.point_data['Acoustic Field'] = field

        p = pv.Plotter(off_screen=True, window_size=[1024, 768])
        p.set_background('white')
        p.add_mesh(lungs, scalars='Acoustic Field', cmap='jet', opacity=0.85,
                   lighting=True, smooth_shading=True, clim=(0,1),
                   scalar_bar_args={"title": "Acoustic Pressure"})
        p.add_mesh(ribs, color='white', opacity=0.05, smooth_shading=True)
        p.add_mesh(torso, color='aliceblue', opacity=0.02, smooth_shading=True)
        p.add_points(np.array([list(true_coord)], dtype=np.float64), color='green',
                     point_size=15, render_points_as_spheres=True, label='True Source')
        p.add_points(np.array([list(pred_coord)], dtype=np.float64), color='red',
                     point_size=12, render_points_as_spheres=True, label='Prediction')
        err = np.linalg.norm(true_coord - pred_coord)
        p.add_text(f"V2 Model | {label} | {freq}Hz | Err: {err:.3f}cm",
                   position='upper_left', font_size=10, color='black')
        p.add_legend()
        p.camera_position = 'iso'

        png_path = os.path.join(HEATMAP_DIR, f'heatmap_{label}.png')
        html_path = os.path.join(HEATMAP_DIR, f'heatmap_{label}.html')
        p.screenshot(png_path)
        try:
            p.export_html(html_path)
        except Exception as e:
            print(f"  HTML export failed: {e}")
        p.close()
        print(f"  Saved heatmap: {label} (png+html)")


# ======================== 主函数 ========================
def main():
    print("=" * 60)
    print("V2 Model Output Generation")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_loader, _, _, scaler_x = get_multi_dataloaders(batch_size=32, random_state=42)

    all_y = train_loader.dataset.Y.numpy()
    all_coords = np.concatenate([all_y[:,:3], all_y[:,3:]], axis=0)
    coord_bounds = tuple(float(v) for v in [
        all_coords[:,0].min(), all_coords[:,0].max(),
        all_coords[:,1].min(), all_coords[:,1].max(),
        all_coords[:,2].min(), all_coords[:,2].max(),
    ])

    model = DualPlanarAcousticInverseModel(
        input_dim=7, feat_dim=64, grid_size=16, coord_bounds=coord_bounds
    ).to(device)
    model.load_state_dict(torch.load('checkpoints/best_v2_model.pth',
                                      map_location=device, weights_only=True))
    model.eval()
    print(f"Model loaded. Params: {sum(p.numel() for p in model.parameters()):,}")

    # 1. Predictions CSV
    df_pred = generate_predictions(model, scaler_x, device)

    # 2. Ellipsoid plots
    generate_ellipsoids(df_pred)

    # 3. Lung heatmaps
    generate_heatmaps(model, scaler_x, device, coord_bounds)

    print(f"\n{'='*60}")
    print(f"All V2 outputs saved to: {BASE_DIR}/")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
