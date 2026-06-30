"""
多声源可视化脚本
1. 单声源置信椭球 (6 个声源点 × 15 频率)
2. 双声源置信椭球 (第1和第9组合 × 15 频率)
3. 肺部热力图 + HTML (4 种场景)
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pyvista as pv
import meshio
import os
import glob
from scipy.spatial import ConvexHull
from scipy.stats import chi2

from dataset.data_loader_multi import get_multi_dataloaders
from network.model_multi import MultiSourceLocalizationModel

OUTPUT_DIR = 'outputs/multi_source_results'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===== 解剖网格加载 =====
_ANATOMY = None
def get_anatomy(bdf_path='data/mix5.bdf'):
    global _ANATOMY
    if _ANATOMY is not None:
        return _ANATOMY
    print("[*] 加载 BDF 解剖网格...")
    mesh = meshio.read(bdf_path)
    pts = mesh.points
    tria_idx = next(i for i, c in enumerate(mesh.cells) if c.type == 'triangle')
    tris = mesh.cells[tria_idx].data
    refs = mesh.cell_data['nastran:ref'][tria_idx]

    def build_surface(vertices, faces):
        padding = np.full((faces.shape[0], 1), 3)
        return pv.PolyData(vertices, np.hstack((padding, faces)).flatten())

    _ANATOMY = {
        'torso': build_surface(pts, tris[refs == 1]),
        'ribs': build_surface(pts, tris[refs == 3]),
        'lungs': build_surface(pts, tris[refs == 2]),
    }
    print(f"[*] 网格加载完成! 肺部三角: {(refs==2).sum()}")
    return _ANATOMY


def _approx_filter(df, source_filter, tol=0.5):
    """使用近似匹配过滤数据行，避免浮点精度问题。"""
    mask = pd.Series(True, index=df.index)
    for k, v in source_filter.items():
        mask &= np.isclose(df[k].values, v, atol=tol)
    return df[mask]


def predict_all_frequencies(model, df, feature_cols, scaler_x, device, source_filter):
    """
    对指定声源组合的所有频率运行推理。
    source_filter: dict 用于筛选行, 如 {'Source_X': 10, 'Source_Y': 2, 'Source_Z': 18}
    返回: {freq: {'pred_coords': (2,3), 'n_src_logit': float}}
    """
    results = {}
    df_filtered = _approx_filter(df, source_filter)

    for freq in sorted(df_filtered['Frequency'].unique()):
        df_f = df_filtered[df_filtered['Frequency'] == freq]
        df_f = df_f.sort_values(by=['Sensor_Z', 'Sensor_Y', 'Sensor_X'])
        # 去重: COMSOL 参数扫描可能产生同一传感器的多行数据
        df_f = df_f.drop_duplicates(subset=['Sensor_X', 'Sensor_Y', 'Sensor_Z'], keep='first')
        if len(df_f) != 48:
            continue

        x_raw = df_f[feature_cols].values
        x_scaled = scaler_x.transform(x_raw.reshape(-1, 7)).reshape(1, 48, 7)
        x_t = torch.tensor(x_scaled, dtype=torch.float32).to(device)

        with torch.no_grad():
            coords, n_logit = model(x_t)

        results[freq] = {
            'pred_coords': coords[0].cpu().numpy(),  # (2, 3)
            'n_src_logit': n_logit[0, 0].item(),
        }

    return results


def fit_confidence_ellipsoid(points, confidence=0.95):
    """
    拟合 3D 置信椭球 (基于协方差矩阵)。
    返回: center(3,), radii(3,), rotation(3,3)
    """
    center = points.mean(axis=0)
    centered = points - center
    cov = np.cov(centered.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    # 95% 置信区间 (基于卡方分布, df=3)
    multiplier = np.sqrt(chi2.ppf(confidence, df=3))
    radii = multiplier * np.sqrt(np.maximum(eigenvalues, 1e-6))
    return center, radii, eigenvectors


def create_ellipsoid_mesh(center, radii, rotation, resolution=30):
    """创建 PyVista 椭球网格。"""
    sphere = pv.Sphere(radius=1.0, center=(0, 0, 0),
                       theta_resolution=resolution, phi_resolution=resolution)
    pts = sphere.points.copy()
    pts = pts * radii  # 缩放
    pts = pts @ rotation.T  # 旋转
    pts += center  # 平移
    sphere.points = pts
    return sphere


# ===== 1. 单声源置信椭球 =====
def plot_single_source_ellipsoids(model, scaler_x, device):
    """为 6 个单声源点位各画一个置信椭球。"""
    print("\n[*] ===== 生成单声源置信椭球 =====")
    feature_cols = ['Sensor_X', 'Sensor_Y', 'Sensor_Z', 'Real', 'Imag', 'Abs', 'Phase']
    df = pd.read_csv('data/Clean_Dataset_single.csv')
    anatomy = get_anatomy()

    sources = df[['Source_X', 'Source_Y', 'Source_Z']].drop_duplicates().values
    sources = sorted([tuple(s) for s in sources])

    p = pv.Plotter(off_screen=True, window_size=[1400, 900])
    p.set_background('white')
    p.add_mesh(anatomy['lungs'], color='lightblue', opacity=0.15, smooth_shading=True)
    p.add_mesh(anatomy['torso'], color='aliceblue', opacity=0.02, smooth_shading=True)

    colors = ['red', 'orange', 'gold', 'lime', 'cyan', 'magenta']

    for idx, src in enumerate(sources):
        sf = {'Source_X': src[0], 'Source_Y': src[1], 'Source_Z': src[2]}
        results = predict_all_frequencies(model, df, feature_cols, scaler_x, device, sf)

        if not results:
            continue

        # 收集所有频率下的预测坐标 (取第一个声源头)
        pred_points = np.array([r['pred_coords'][0] for r in results.values()])

        # 画散点
        cloud = pv.PolyData(pred_points)
        p.add_mesh(cloud, color=colors[idx], point_size=8,
                   render_points_as_spheres=True,
                   label=f'P{idx+1}({int(src[0])},{int(src[1])},{int(src[2])})')

        # 画真值
        p.add_points(np.array([list(src)], dtype=np.float64), color=colors[idx], point_size=14,
                     render_points_as_spheres=True, opacity=0.5)

        # 拟合椭球
        if len(pred_points) >= 4:
            center, radii, rotation = fit_confidence_ellipsoid(pred_points)
            ellipsoid = create_ellipsoid_mesh(center, radii, rotation)
            p.add_mesh(ellipsoid, color=colors[idx], opacity=0.25, smooth_shading=True)

    p.add_legend(face=None)
    p.camera_position = 'iso'
    save_path = os.path.join(OUTPUT_DIR, 'single_source_confidence_ellipsoids.png')
    p.screenshot(save_path)
    try:
        p.export_html(save_path.replace('.png', '.html'))
    except Exception as e:
        print(f"  HTML导出失败: {e}")
    p.close()
    print(f"  已保存: {save_path}")


# ===== 2. 双声源置信椭球 =====
def plot_dual_source_ellipsoids(model, scaler_x, device):
    """为第1和第9组合各画置信椭球。"""
    print("\n[*] ===== 生成双声源置信椭球 =====")
    feature_cols = ['Sensor_X', 'Sensor_Y', 'Sensor_Z', 'Real', 'Imag', 'Abs', 'Phase']
    df = pd.read_csv('data/Clean_Dataset_double.csv')
    anatomy = get_anatomy()

    # 第1组: (10,2,18)+(10,2,11) 同侧右肺
    # 第9组: (10,2,18)+(6,2,7)  异侧
    combos = [
        {'Source_X': 10, 'Source_Y': 2, 'Source_Z': 18, 'Source_X2': 10, 'Source_Y2': 2, 'Source_Z2': 11},
        {'Source_X': 10, 'Source_Y': 2, 'Source_Z': 18, 'Source_X2': 6, 'Source_Y2': 2, 'Source_Z2': 7},
    ]
    combo_names = ['Same-side (Right)', 'Cross-side']

    for ci, (combo, cname) in enumerate(zip(combos, combo_names)):
        p = pv.Plotter(off_screen=True, window_size=[1400, 900])
        p.set_background('white')
        p.add_mesh(anatomy['lungs'], color='lightblue', opacity=0.15, smooth_shading=True)
        p.add_mesh(anatomy['torso'], color='aliceblue', opacity=0.02, smooth_shading=True)

        sf = {}
        for k, v in combo.items():
            sf[k] = v

        results = predict_all_frequencies(model, df, feature_cols, scaler_x, device, sf)

        if not results:
            print(f"  警告: 组合 {cname} 未找到数据")
            p.close()
            continue

        # 两个声源的预测点
        preds_s1 = np.array([r['pred_coords'][0] for r in results.values()])
        preds_s2 = np.array([r['pred_coords'][1] for r in results.values()])

        # 真值
        true1 = np.array([combo['Source_X'], combo['Source_Y'], combo['Source_Z']])
        true2 = np.array([combo['Source_X2'], combo['Source_Y2'], combo['Source_Z2']])

        # Source 1 散点 + 椭球
        p.add_mesh(pv.PolyData(preds_s1), color='red', point_size=8,
                   render_points_as_spheres=True, label='Predicted Source 1')
        p.add_points(true1.astype(np.float64).reshape(1, 3), color='darkred', point_size=14,
                     render_points_as_spheres=True, label=f'True S1({int(true1[0])},{int(true1[1])},{int(true1[2])})')
        if len(preds_s1) >= 4:
            c, r, rot = fit_confidence_ellipsoid(preds_s1)
            p.add_mesh(create_ellipsoid_mesh(c, r, rot), color='red', opacity=0.25)

        # Source 2 散点 + 椭球
        p.add_mesh(pv.PolyData(preds_s2), color='blue', point_size=8,
                   render_points_as_spheres=True, label='Predicted Source 2')
        p.add_points(true2.astype(np.float64).reshape(1, 3), color='darkblue', point_size=14,
                     render_points_as_spheres=True, label=f'True S2({int(true2[0])},{int(true2[1])},{int(true2[2])})')
        if len(preds_s2) >= 4:
            c, r, rot = fit_confidence_ellipsoid(preds_s2)
            p.add_mesh(create_ellipsoid_mesh(c, r, rot), color='blue', opacity=0.25)

        p.add_legend(face=None)
        p.camera_position = 'iso'
        fname = f'dual_source_ellipsoid_{ci+1}_{cname.replace(" ","_").replace("(","").replace(")","")}.png'
        save_path = os.path.join(OUTPUT_DIR, fname)
        p.screenshot(save_path)
        try:
            p.export_html(save_path.replace('.png', '.html'))
        except Exception as e:
            print(f"  HTML导出失败: {e}")
        p.close()
        print(f"  已保存: {save_path}")


# ===== 3. 肺部热力图 =====
def plot_lung_heatmap(model, scaler_x, device, df, source_filter, title, save_name, is_dual=False):
    """生成肺部热力图 (高斯衰减场)。"""
    anatomy = get_anatomy()
    feature_cols = ['Sensor_X', 'Sensor_Y', 'Sensor_Z', 'Real', 'Imag', 'Abs', 'Phase']

    # 取 4000Hz (中间频率)
    df_src = _approx_filter(df, source_filter)
    df_f = df_src[df_src['Frequency'] == 4000].sort_values(by=['Sensor_Z', 'Sensor_Y', 'Sensor_X'])
    df_f = df_f.drop_duplicates(subset=['Sensor_X', 'Sensor_Y', 'Sensor_Z'], keep='first')

    if len(df_f) != 48:
        print(f"  警告: {title} 在 4000Hz 下没有 48 行数据 (实际{len(df_f)}行)")
        # 尝试其他频率
        for freq in [3000, 5000, 2000, 6000, 1000]:
            df_f = df_src[df_src['Frequency'] == freq].sort_values(by=['Sensor_Z', 'Sensor_Y', 'Sensor_X'])
            df_f = df_f.drop_duplicates(subset=['Sensor_X', 'Sensor_Y', 'Sensor_Z'], keep='first')
            if len(df_f) == 48:
                print(f"  使用替代频率 {freq}Hz")
                break
        if len(df_f) != 48:
            print(f"  跳过 {title}: 无有效数据")
            return

    x_raw = df_f[feature_cols].values
    x_scaled = scaler_x.transform(x_raw.reshape(-1, 7)).reshape(1, 48, 7)
    x_t = torch.tensor(x_scaled, dtype=torch.float32).to(device)

    with torch.no_grad():
        coords, n_logit = model(x_t)

    pred1 = coords[0, 0].cpu().numpy()
    pred2 = coords[0, 1].cpu().numpy()

    lungs_mesh = anatomy['lungs'].copy()
    lung_extent = np.max(lungs_mesh.points.max(axis=0) - lungs_mesh.points.min(axis=0))
    sigma = lung_extent * 0.08

    # Source 1 场
    d1 = np.linalg.norm(lungs_mesh.points - pred1, axis=1)
    field1 = np.exp(-d1**2 / (2 * sigma**2))

    if is_dual:
        # 双声源: 叠加两个高斯场
        d2 = np.linalg.norm(lungs_mesh.points - pred2, axis=1)
        field2 = np.exp(-d2**2 / (2 * sigma**2))
        pressure = np.maximum(field1, field2)  # 取最大值叠加
    else:
        pressure = field1

    p_max = pressure.max()
    if p_max > 1e-8:
        pressure /= p_max

    lungs_mesh.point_data['Acoustic Field'] = pressure

    p = pv.Plotter(off_screen=True, window_size=[1200, 900])
    p.set_background('white')
    p.add_mesh(lungs_mesh, scalars='Acoustic Field', cmap='jet',
               opacity=0.85, lighting=True, smooth_shading=True,
               clim=(0.0, 1.0),
               scalar_bar_args={"title": "Acoustic Pressure"})
    p.add_mesh(anatomy['ribs'], color='white', opacity=0.05, smooth_shading=True)
    p.add_mesh(anatomy['torso'], color='aliceblue', opacity=0.02, smooth_shading=True)

    # 标记真值(不再显示预测点)
    true1 = np.array([source_filter['Source_X'], source_filter['Source_Y'], source_filter['Source_Z']], dtype=np.float64)
    p.add_points(true1.reshape(1, 3), color='green', point_size=15,
                 render_points_as_spheres=True, label='True Source 1')

    if is_dual:
        true2 = np.array([source_filter['Source_X2'], source_filter['Source_Y2'], source_filter['Source_Z2']], dtype=np.float64)
        p.add_points(true2.reshape(1, 3), color='lime', point_size=15,
                     render_points_as_spheres=True, label='True Source 2')

    p.add_legend()
    p.add_text(title, position='upper_left', font_size=12, color='black')
    p.camera_position = 'iso'

    save_path = os.path.join(OUTPUT_DIR, save_name)
    p.screenshot(save_path)
    try:
        p.export_html(save_path.replace('.png', '.html'))
    except Exception as e:
        print(f"  HTML导出失败: {e}")
    p.close()
    print(f"  已保存: {save_path}")


def plot_all_heatmaps(model, scaler_x, device):
    """生成所有情况的肺部热力图。"""
    print("\n[*] ===== 生成全套肺部热力图 =====")
    df_single = pd.read_csv('data/Clean_Dataset_single.csv')
    df_double = pd.read_csv('data/Clean_Dataset_double.csv')

    # 单声源情况
    single_coords = df_single[['Source_X', 'Source_Y', 'Source_Z']].drop_duplicates().values
    single_coords = sorted([tuple(s) for s in single_coords])
    for i, src in enumerate(single_coords):
        sf = {'Source_X': src[0], 'Source_Y': src[1], 'Source_Z': src[2]}
        name = f"Single_({int(src[0])},{int(src[1])},{int(src[2])})"
        print(f"  [单声源 {i+1}/{len(single_coords)}] {name}...")
        plot_lung_heatmap(model, scaler_x, device, df_single, sf, name, f'heatmap_{name}.png', is_dual=False)

    # 双声源情况
    double_coords = df_double[['Source_X', 'Source_Y', 'Source_Z', 'Source_X2', 'Source_Y2', 'Source_Z2']].drop_duplicates().values
    double_coords = sorted([tuple(s) for s in double_coords])
    for i, src in enumerate(double_coords):
        sf = {
            'Source_X': src[0], 'Source_Y': src[1], 'Source_Z': src[2],
            'Source_X2': src[3], 'Source_Y2': src[4], 'Source_Z2': src[5]
        }
        name = f"Dual_({int(src[0])},{int(src[1])},{int(src[2])})+({int(src[3])},{int(src[4])},{int(src[5])})"
        print(f"  [双声源 {i+1}/{len(double_coords)}] {name}...")
        plot_lung_heatmap(model, scaler_x, device, df_double, sf, name, f'heatmap_{name}.png', is_dual=True)


def main():
    print("[*] ============ 多声源可视化 ============")

    # 加载数据和模型
    train_loader, _, _, scaler_x = get_multi_dataloaders(batch_size=32, random_state=42)

    all_y = train_loader.dataset.Y.numpy()
    all_coords = np.concatenate([all_y[:, :3], all_y[:, 3:]], axis=0)
    coord_bounds = (
        float(all_coords[:, 0].min()), float(all_coords[:, 0].max()),
        float(all_coords[:, 1].min()), float(all_coords[:, 1].max()),
        float(all_coords[:, 2].min()), float(all_coords[:, 2].max()),
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MultiSourceLocalizationModel(
        input_dim=7, d_model=64, nhead=8, num_layers=4, grid_size=16, coord_bounds=coord_bounds
    ).to(device)
    model.load_state_dict(torch.load('checkpoints/best_multi_source_model.pth', map_location=device))
    model.eval()

    # 生成全套可视化
    plot_single_source_ellipsoids(model, scaler_x, device)
    plot_dual_source_ellipsoids(model, scaler_x, device)
    plot_all_heatmaps(model, scaler_x, device)

    print(f"\n[*] ============ 全部输出已保存到: {OUTPUT_DIR}/ ============")


if __name__ == '__main__':
    main()
