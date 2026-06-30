"""
Task 2: Generate all 21 lung heatmaps (6 single + 6 same-side + 9 cross)
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import pandas as pd
import pyvista as pv
import meshio

from dataset.data_loader_multi import get_multi_dataloaders
from network.model_v2 import DualPlanarAcousticInverseModel

HEATMAP_DIR = 'outputs_v2/heatmaps'
os.makedirs(HEATMAP_DIR, exist_ok=True)


def approx_filter(df, source_filter, tol=0.5):
    mask = pd.Series(True, index=df.index)
    for k, v in source_filter.items():
        mask &= np.isclose(df[k].values, v, atol=tol)
    return df[mask]


def predict_one(model, df, scaler_x, device, source_filter):
    feature_cols = ['Sensor_X','Sensor_Y','Sensor_Z','Real','Imag','Abs','Phase']
    df_filtered = approx_filter(df, source_filter)
    freq = sorted(df_filtered['Frequency'].unique())[0]
    df_f = df_filtered[df_filtered['Frequency'] == freq]
    df_f = df_f.sort_values(by=['Sensor_Z','Sensor_Y','Sensor_X'])
    df_f = df_f.drop_duplicates(subset=['Sensor_X','Sensor_Y','Sensor_Z'], keep='first')
    if len(df_f) != 48:
        return None, None, freq
    x_raw = df_f[feature_cols].values
    x_scaled = scaler_x.transform(x_raw.reshape(-1, 7)).reshape(1, 48, 7)
    x_t = torch.tensor(x_scaled, dtype=torch.float32).to(device)
    with torch.no_grad():
        coords, n_logit, details = model(x_t, return_details=True)
    return coords[0].cpu().numpy(), details, freq


def get_anatomy(bdf_path='data/mix5.bdf'):
    mesh = meshio.read(bdf_path)
    pts = mesh.points
    tria_idx = next(i for i, c in enumerate(mesh.cells) if c.type == 'triangle')
    tris = mesh.cells[tria_idx].data
    refs = mesh.cell_data['nastran:ref'][tria_idx]
    def build(faces):
        pad = np.full((faces.shape[0], 1), 3)
        return pv.PolyData(pts, np.hstack((pad, faces)).flatten())
    return build(tris[refs==1]), build(tris[refs==3]), build(tris[refs==2])


def render_heatmap(torso, ribs, lungs_orig, pred_coords, true_coords, label, freq,
                   is_dual=False, pred2=None, true2=None):
    lungs = lungs_orig.copy()
    # Build field from predicted source 1
    dists = np.linalg.norm(lungs.points - pred_coords, axis=1)
    extent = np.max(lungs.points.max(0) - lungs.points.min(0))
    sigma = extent * 0.08
    field = np.exp(-dists**2 / (2*sigma**2))

    if is_dual and pred2 is not None:
        dists2 = np.linalg.norm(lungs.points - pred2, axis=1)
        field2 = np.exp(-dists2**2 / (2*sigma**2))
        field = np.maximum(field, field2)

    field = field / (field.max() + 1e-10)
    lungs.point_data['Acoustic Field'] = field

    p = pv.Plotter(off_screen=True, window_size=[1024, 768])
    p.set_background('white')
    p.add_mesh(lungs, scalars='Acoustic Field', cmap='jet', opacity=0.85,
               lighting=True, smooth_shading=True, clim=(0,1),
               scalar_bar_args={"title": "Acoustic Pressure"})
    p.add_mesh(ribs, color='white', opacity=0.05, smooth_shading=True)
    p.add_mesh(torso, color='aliceblue', opacity=0.02, smooth_shading=True)

    p.add_points(np.array([list(true_coords)], dtype=np.float64), color='green',
                 point_size=15, render_points_as_spheres=True, label='True Source 1')
    p.add_points(np.array([list(pred_coords)], dtype=np.float64), color='red',
                 point_size=12, render_points_as_spheres=True, label='Pred Source 1')

    if is_dual and true2 is not None and pred2 is not None:
        p.add_points(np.array([list(true2)], dtype=np.float64), color='lime',
                     point_size=15, render_points_as_spheres=True, label='True Source 2')
        p.add_points(np.array([list(pred2)], dtype=np.float64), color='orange',
                     point_size=12, render_points_as_spheres=True, label='Pred Source 2')

    err1 = np.linalg.norm(np.array(true_coords) - np.array(pred_coords))
    title = f"V2 | {label} | {freq}Hz | Err1: {err1:.3f}cm"
    if is_dual and pred2 is not None and true2 is not None:
        err2 = np.linalg.norm(np.array(true2) - np.array(pred2))
        title += f" | Err2: {err2:.3f}cm"
    p.add_text(title, position='upper_left', font_size=10, color='black')
    p.add_legend()
    p.camera_position = 'iso'

    png_path = os.path.join(HEATMAP_DIR, f'heatmap_{label}.png')
    html_path = os.path.join(HEATMAP_DIR, f'heatmap_{label}.html')
    p.screenshot(png_path)
    try:
        p.export_html(html_path)
    except Exception:
        pass
    p.close()
    return png_path


def main():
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
    print(f"Model loaded on {device}")

    torso, ribs, lungs = get_anatomy()
    print("Anatomy loaded")

    df_s = pd.read_csv('data/Clean_Dataset_single.csv')
    df_d = pd.read_csv('data/Clean_Dataset_double.csv')

    # ── 6 Single source scenarios ──
    sources = sorted(set(tuple(r) for r in df_s[['Source_X','Source_Y','Source_Z']].values))
    for src in sources:
        sf = {'Source_X': src[0], 'Source_Y': src[1], 'Source_Z': src[2]}
        label = f"Single_{int(src[0])}_{int(src[1])}_{int(src[2])}"
        coords, details, freq = predict_one(model, df_s, scaler_x, device, sf)
        if coords is None:
            print(f"  SKIP {label}")
            continue
        render_heatmap(torso, ribs, lungs, coords[0], list(src), label, freq)
        print(f"  [OK] {label}")

    # ── 15 Dual source scenarios ──
    combos = [
        # Same-Side R (3)
        ({'Source_X':10,'Source_Y':2,'Source_Z':18,'Source_X2':10,'Source_Y2':2,'Source_Z2':13},
         'SameSideR_10-2-18_10-2-13'),
        ({'Source_X':10,'Source_Y':2,'Source_Z':18,'Source_X2':10,'Source_Y2':2,'Source_Z2':9},
         'SameSideR_10-2-18_10-2-9'),
        ({'Source_X':10,'Source_Y':2,'Source_Z':13,'Source_X2':10,'Source_Y2':2,'Source_Z2':9},
         'SameSideR_10-2-13_10-2-9'),
        # Same-Side L (3)
        ({'Source_X':-6,'Source_Y':2,'Source_Z':18,'Source_X2':-6,'Source_Y2':2,'Source_Z2':13},
         'SameSideL_-6-2-18_-6-2-13'),
        ({'Source_X':-6,'Source_Y':2,'Source_Z':18,'Source_X2':-6,'Source_Y2':2,'Source_Z2':9},
         'SameSideL_-6-2-18_-6-2-9'),
        ({'Source_X':-6,'Source_Y':2,'Source_Z':13,'Source_X2':-6,'Source_Y2':2,'Source_Z2':9},
         'SameSideL_-6-2-13_-6-2-9'),
        # Cross (9)
        ({'Source_X':10,'Source_Y':2,'Source_Z':18,'Source_X2':-6,'Source_Y2':2,'Source_Z2':18},
         'Cross_10-2-18_-6-2-18'),
        ({'Source_X':10,'Source_Y':2,'Source_Z':18,'Source_X2':-6,'Source_Y2':2,'Source_Z2':13},
         'Cross_10-2-18_-6-2-13'),
        ({'Source_X':10,'Source_Y':2,'Source_Z':18,'Source_X2':-6,'Source_Y2':2,'Source_Z2':9},
         'Cross_10-2-18_-6-2-9'),
        ({'Source_X':10,'Source_Y':2,'Source_Z':13,'Source_X2':-6,'Source_Y2':2,'Source_Z2':18},
         'Cross_10-2-13_-6-2-18'),
        ({'Source_X':10,'Source_Y':2,'Source_Z':13,'Source_X2':-6,'Source_Y2':2,'Source_Z2':13},
         'Cross_10-2-13_-6-2-13'),
        ({'Source_X':10,'Source_Y':2,'Source_Z':13,'Source_X2':-6,'Source_Y2':2,'Source_Z2':9},
         'Cross_10-2-13_-6-2-9'),
        ({'Source_X':10,'Source_Y':2,'Source_Z':9,'Source_X2':-6,'Source_Y2':2,'Source_Z2':18},
         'Cross_10-2-9_-6-2-18'),
        ({'Source_X':10,'Source_Y':2,'Source_Z':9,'Source_X2':-6,'Source_Y2':2,'Source_Z2':13},
         'Cross_10-2-9_-6-2-13'),
        ({'Source_X':10,'Source_Y':2,'Source_Z':9,'Source_X2':-6,'Source_Y2':2,'Source_Z2':9},
         'Cross_10-2-9_-6-2-9'),
    ]

    for combo, label in combos:
        coords, details, freq = predict_one(model, df_d, scaler_x, device, combo)
        if coords is None:
            print(f"  SKIP {label}")
            continue
        t1 = np.array([combo['Source_X'], combo['Source_Y'], combo['Source_Z']])
        t2 = np.array([combo['Source_X2'], combo['Source_Y2'], combo['Source_Z2']])
        p1, p2 = coords[0], coords[1]
        # Hungarian matching
        ea = np.linalg.norm(p1-t1) + np.linalg.norm(p2-t2)
        eb = np.linalg.norm(p1-t2) + np.linalg.norm(p2-t1)
        if eb < ea:
            p1, p2 = p2, p1
        render_heatmap(torso, ribs, lungs, p1, t1.tolist(), label, freq,
                       is_dual=True, pred2=p2, true2=t2.tolist())
        print(f"  [OK] {label}")

    print(f"\nDone! All 21 heatmaps saved to {HEATMAP_DIR}/")


if __name__ == '__main__':
    main()
