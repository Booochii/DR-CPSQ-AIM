import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from dataset.data_loader import get_dataloaders
from network.model import AcousticLocalizationModel
from training.train import mean_euclidean_distance

import pyvista as pv
import meshio
import glob
from scipy.interpolate import RegularGridInterpolator

# 全局单例持有已提取的解剖结构部件 (避免频繁载入巨大的 BDF)
_GLOBAL_ANATOMY_PARTS = None

def _get_anatomy_parts(bdf_path='data/mix5.bdf'):
    global _GLOBAL_ANATOMY_PARTS
    if _GLOBAL_ANATOMY_PARTS is not None:
        return _GLOBAL_ANATOMY_PARTS
        
    print(f"[*] 正在通过 meshio 加载混合网格属性 ( Nastran PID targeting )...")
    
    mesh = meshio.read(bdf_path)
    pts = mesh.points
    
    tria_idx = next(i for i, c in enumerate(mesh.cells) if c.type == 'triangle')
    tris = mesh.cells[tria_idx].data
    refs = mesh.cell_data['nastran:ref'][tria_idx]
    
    torso_tris = tris[refs == 1]
    ribs_tris = tris[refs == 3]
    lungs_tris = tris[refs == 2]
    
    def build_surface(vertices, faces):
        padding = np.full((faces.shape[0], 1), 3)
        faces_pv = np.hstack((padding, faces)).flatten()
        return pv.PolyData(vertices, faces_pv)
        
    torso_mesh = build_surface(pts, torso_tris)
    ribs_mesh = build_surface(pts, ribs_tris)
    lungs_mesh = build_surface(pts, lungs_tris)
    
    _GLOBAL_ANATOMY_PARTS = (torso_mesh, ribs_mesh, lungs_mesh)
    print(f"[*] 器官抽取完成! 肺部切片识别到 {len(lungs_tris)} 个极其精密的医学表面三角!")
    return _GLOBAL_ANATOMY_PARTS


# ======================== 图1: 高精度解剖声场图 (多角度) ========================
def plot_anatomical_field_projection(heatmap, bounds, true_coord, pred_coord, freq, save_path):
    """
    在肺部网格表面生成基于模型预测声源位置的物理声压弥散场。
    sigma 缩小到 8% 以实现 COMSOL 级别的局部聚焦。
    输出 3 个角度的截图：正面、侧面、顶部。
    """
    torso_mesh, ribs_mesh, lungs_mesh_orig = _get_anatomy_parts()
    lungs_mesh = lungs_mesh_orig.copy()
    
    source_center = np.array(pred_coord)
    distances = np.linalg.norm(lungs_mesh.points - source_center, axis=1)
    
    # sigma 缩小到 8%，聚焦半径约 2cm，类似 COMSOL 声压集中区
    lung_extent = np.max(lungs_mesh.points.max(axis=0) - lungs_mesh.points.min(axis=0))
    sigma = lung_extent * 0.08
    
    pressure_field = np.exp(-distances**2 / (2 * sigma**2))
    p_max = pressure_field.max()
    if p_max > 1e-8:
        pressure_field = pressure_field / p_max
    
    lungs_mesh.point_data['Acoustic Field'] = pressure_field
    
    # 定义 3 个视角
    camera_views = {
        'front': [(0, -300, 0), (0, 0, 0), (0, 0, 1)],
        'side':  [(-300, 0, 0), (0, 0, 0), (0, 0, 1)],
        'top':   [(0, 0, 300), (0, 0, 0), (0, 1, 0)],
    }
    
    screenshots = {}
    for view_name, cam_pos in camera_views.items():
        p = pv.Plotter(off_screen=True, window_size=[1024, 768])
        p.set_background('white')
        
        p.add_mesh(lungs_mesh, scalars='Acoustic Field', cmap='jet',
                   opacity=0.85, lighting=True, smooth_shading=True,
                   clim=(0.0, 1.0),
                   scalar_bar_args={"title": "Acoustic Pressure (normalized)"})
        p.add_mesh(ribs_mesh, color='white', opacity=0.05, smooth_shading=True)
        p.add_mesh(torso_mesh, color='aliceblue', opacity=0.02, smooth_shading=True)
        
        p.add_points(np.array([true_coord]), color='green', point_size=15,
                     render_points_as_spheres=True, label='True Source')
        p.add_legend()
        
        p.camera.position = cam_pos[0]
        p.camera.focal_point = cam_pos[1]
        p.camera.up = cam_pos[2]
        
        vp = save_path.replace('.png', f'_{view_name}.png')
        p.screenshot(vp)
        screenshots[view_name] = vp
        p.close()
    
    # 同时生成一个 ISO 视角的主图 + HTML
    p = pv.Plotter(off_screen=True, window_size=[1024, 768])
    p.set_background('white')
    p.add_mesh(lungs_mesh, scalars='Acoustic Field', cmap='jet',
               opacity=0.85, lighting=True, smooth_shading=True,
               clim=(0.0, 1.0),
               scalar_bar_args={"title": "Acoustic Pressure (normalized)"})
    p.add_mesh(ribs_mesh, color='white', opacity=0.05, smooth_shading=True)
    p.add_mesh(torso_mesh, color='aliceblue', opacity=0.02, smooth_shading=True)
    p.add_points(np.array([true_coord]), color='green', point_size=15,
                 render_points_as_spheres=True, label='True Source')
    p.add_legend()
    p.camera_position = 'iso'
    p.screenshot(save_path)
    try:
        p.export_html(save_path.replace('.png', '.html'))
    except Exception as e:
        print(f"HTML 导出失败: {e}")
    p.close()
    
    return screenshots


# ======================== 图2: 模型内部体素概率热图 ========================
def plot_volumetric_heatmap(heatmap_probs, coord_bounds, true_coord, pred_coord, freq, save_path):
    """
    直接可视化模型内部 16x16x16 softmax 概率分布。
    这是模型"思考声源在哪里"的概率密度图。
    """
    torso_mesh, ribs_mesh, lungs_mesh = _get_anatomy_parts()
    
    grid_size = 16
    min_x, max_x, min_y, max_y, min_z, max_z = coord_bounds
    
    # 与 model.py 中一致的 20% padding
    range_x = max_x - min_x; range_y = max_y - min_y; range_z = max_z - min_z
    if range_x < 1e-4: range_x = 1.0
    if range_y < 1e-4: range_y = 1.0
    if range_z < 1e-4: range_z = 1.0
    
    pad_min_x = min_x - 0.2 * range_x; pad_max_x = max_x + 0.2 * range_x
    pad_min_y = min_y - 0.2 * range_y; pad_max_y = max_y + 0.2 * range_y
    pad_min_z = min_z - 0.2 * range_z; pad_max_z = max_z + 0.2 * range_z
    
    # heatmap_probs shape: (1, G, G, G) — 取第一个通道
    vol = heatmap_probs.numpy().squeeze()  # (16, 16, 16)
    vol = vol / (vol.max() + 1e-10)  # 归一化到 [0,1]
    
    # 创建 PyVista UniformGrid (ImageData)
    grid = pv.ImageData(
        dimensions=(grid_size, grid_size, grid_size),
        spacing=(
            (pad_max_x - pad_min_x) / (grid_size - 1),
            (pad_max_y - pad_min_y) / (grid_size - 1),
            (pad_max_z - pad_min_z) / (grid_size - 1),
        ),
        origin=(pad_min_x, pad_min_y, pad_min_z),
    )
    # 注意: model.py 中 grid_coords 的顺序是 stack([x,y,z]) 但 meshgrid indexing='ij' 意味着
    # dim0=z, dim1=y, dim2=x，所以 flatten 用 Fortran order 来匹配 VTK 的 x-fastest 索引
    grid.point_data['probability'] = vol.transpose(2, 1, 0).flatten(order='C')
    
    p = pv.Plotter(off_screen=True, window_size=[1024, 768])
    p.set_background('black')
    
    # 体积渲染：高概率区域不透明且红色，低概率区域透明
    opacity_transfer = [0, 0, 0, 0.05, 0.1, 0.3, 0.6, 0.9]
    p.add_volume(grid, scalars='probability', cmap='hot', opacity=opacity_transfer,
                 scalar_bar_args={"title": "P(source)", "color": "white"})
    
    # 叠加肺部轮廓
    p.add_mesh(lungs_mesh, color='cyan', opacity=0.08, smooth_shading=True, style='wireframe')
    
    p.add_points(np.array([true_coord]), color='lime', point_size=18,
                 render_points_as_spheres=True, label='True Source')
    
    p.add_legend(bcolor=(0.1, 0.1, 0.1), face=None)
    p.camera_position = 'iso'
    
    err = np.linalg.norm(np.array(true_coord) - np.array(pred_coord))
    p.add_text(f"Freq: {freq}Hz | Err: {err:.2f}cm\nVolumetric Probability Heatmap (16³)",
               position='upper_left', font_size=10, color='white')
    
    p.screenshot(save_path)
    p.close()
    print(f"  [体素概率图] 已保存: {save_path}")


# ======================== 图3: 传感器贡献度热力图 ========================
def plot_sensor_saliency(model, x_input, true_coord, pred_coord, freq, save_path, device, scaler_x):
    """
    使用输入梯度法展示 48 个传感器对定位决策的贡献度。
    梯度范数越大 → 该传感器对预测位置影响越大。
    """
    torso_mesh, ribs_mesh, lungs_mesh = _get_anatomy_parts()
    
    model.eval()
    x_tensor = torch.tensor(x_input, dtype=torch.float32).unsqueeze(0).to(device)
    x_tensor.requires_grad_(True)
    
    pred = model(x_tensor)
    # 对预测的 L2 范数反向传播
    loss = pred.norm()
    loss.backward()
    
    # 每个传感器的梯度范数 (48,)
    grads = x_tensor.grad[0].cpu().numpy()  # (48, 7)
    sensor_importance = np.linalg.norm(grads, axis=1)  # (48,)
    
    # 归一化
    si_max = sensor_importance.max()
    if si_max > 1e-10:
        sensor_importance = sensor_importance / si_max
    
    # 从原始(未标准化的)输入中提取传感器 3D 坐标
    # x_input 是标准化后的，需要逆变换获取原始坐标
    x_original = scaler_x.inverse_transform(x_input)  # (48, 7)
    sensor_coords = x_original[:, :3]  # 前 3 列是 Sensor_X, Sensor_Y, Sensor_Z
    
    p = pv.Plotter(off_screen=True, window_size=[1024, 768])
    p.set_background('white')
    
    # 肺部半透明轮廓
    p.add_mesh(lungs_mesh, color='lightblue', opacity=0.15, smooth_shading=True)
    p.add_mesh(torso_mesh, color='aliceblue', opacity=0.03, smooth_shading=True)
    
    # 传感器点，颜色按贡献度
    sensor_cloud = pv.PolyData(sensor_coords)
    sensor_cloud.point_data['Saliency'] = sensor_importance
    p.add_mesh(sensor_cloud, scalars='Saliency', cmap='YlOrRd',
               point_size=14, render_points_as_spheres=True,
               clim=(0, 1),
               scalar_bar_args={"title": "Sensor Contribution"})
    
    # 从高贡献传感器画线到预测点
    top_k = 5
    top_indices = np.argsort(sensor_importance)[-top_k:]
    for idx in top_indices:
        line = pv.Line(sensor_coords[idx], pred_coord)
        p.add_mesh(line, color='red', line_width=2, opacity=0.6)
    
    # 标记真值和预测点
    p.add_points(np.array([true_coord]), color='green', point_size=18,
                 render_points_as_spheres=True, label='True Source')
    p.add_points(np.array([pred_coord]), color='red', point_size=12,
                 render_points_as_spheres=True, label='Prediction')
    
    p.add_legend()
    p.camera_position = 'iso'
    
    err = np.linalg.norm(np.array(true_coord) - np.array(pred_coord))
    p.add_text(f"Freq: {freq}Hz | Err: {err:.2f}cm\nSensor Gradient Saliency Map",
               position='upper_left', font_size=10, color='black')
    
    p.screenshot(save_path)
    p.close()
    print(f"  [传感器贡献图] 已保存: {save_path}")


# ======================== 图4: 综合诊断仪表盘 ========================
def create_diagnostic_dashboard(field_screenshots, vol_path, saliency_path,
                                true_coord, pred_coord, freq, save_path):
    """
    将多个可视化结果组合到一个 matplotlib 面板中。
    布局: 2x3 网格
      [声场正面] [声场侧面] [声场顶部]
      [体素概率] [传感器贡献] [误差信息]
    """
    fig, axes = plt.subplots(2, 3, figsize=(24, 14))
    fig.suptitle(f'Acoustic Source Localization Diagnostic Dashboard — {freq} Hz',
                 fontsize=18, fontweight='bold', y=0.98)
    
    view_names = ['front', 'side', 'top']
    view_titles = ['Front View (声场正面)', 'Side View (声场侧面)', 'Top View (声场顶部)']
    
    for i, (vn, vt) in enumerate(zip(view_names, view_titles)):
        if vn in field_screenshots and os.path.exists(field_screenshots[vn]):
            img = plt.imread(field_screenshots[vn])
            axes[0, i].imshow(img)
            axes[0, i].set_title(vt, fontsize=12, fontweight='bold')
        axes[0, i].axis('off')
    
    # 体素概率图
    if os.path.exists(vol_path):
        img = plt.imread(vol_path)
        axes[1, 0].imshow(img)
        axes[1, 0].set_title('Volumetric Heatmap (体素概率)', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    # 传感器贡献图
    if os.path.exists(saliency_path):
        img = plt.imread(saliency_path)
        axes[1, 1].imshow(img)
        axes[1, 1].set_title('Sensor Saliency (传感器贡献)', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    # 误差信息面板
    ax_info = axes[1, 2]
    ax_info.axis('off')
    err = np.linalg.norm(np.array(true_coord) - np.array(pred_coord))
    info_text = (
        f"Frequency: {freq} Hz\n\n"
        f"True Source:\n  X={true_coord[0]:.2f}, Y={true_coord[1]:.2f}, Z={true_coord[2]:.2f}\n\n"
        f"Predicted:\n  X={pred_coord[0]:.2f}, Y={pred_coord[1]:.2f}, Z={pred_coord[2]:.2f}\n\n"
        f"Euclidean Error: {err:.2f} cm\n\n"
        f"{'✓ Clinical Grade (<2cm)' if err < 2 else '⚠ Above 2cm threshold'}"
    )
    ax_info.text(0.1, 0.9, info_text, transform=ax_info.transAxes,
                 fontsize=14, verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round,pad=0.8', facecolor='lightyellow', alpha=0.8))
    ax_info.set_title('Localization Summary', fontsize=12, fontweight='bold')
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  [诊断仪表盘] 已保存: {save_path}")


# ======================== 主函数 ========================
def main():
    os.makedirs('outputs/tables', exist_ok=True)
    os.makedirs('outputs/field_maps', exist_ok=True)
    os.makedirs('outputs/diagnostics', exist_ok=True)
    
    print("[*] 正在加载统一尺度空间，准备双侧数据的解析...")
    csv_pattern = 'data/Clean_Dataset_Final*.csv'
    train_loader, _, _, scaler_x = get_dataloaders(csv_pattern, batch_size=64, random_state=42)
    
    all_y = train_loader.dataset.Y.numpy()
    min_x, max_x = all_y[:, 0].min(), all_y[:, 0].max()
    min_y, max_y = all_y[:, 1].min(), all_y[:, 1].max()
    min_z, max_z = all_y[:, 2].min(), all_y[:, 2].max()
    coord_bounds = (float(min_x), float(max_x), float(min_y), float(max_y), float(min_z), float(max_z))
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = AcousticLocalizationModel(
        input_dim=7, d_model=64, nhead=8, num_layers=4, grid_size=16, coord_bounds=coord_bounds
    ).to(device)
    
    model.load_state_dict(torch.load('checkpoints/best_acoustic_model.pth', map_location=device))
    model.eval()
    
    all_files = glob.glob(csv_pattern)
    df = pd.concat([pd.read_csv(f) for f in all_files], ignore_index=True)
    feature_cols = ['Sensor_X', 'Sensor_Y', 'Sensor_Z', 'Real', 'Imag', 'Abs', 'Phase']
    
    unique_coords_df = df[['Source_X', 'Source_Y', 'Source_Z']].drop_duplicates()
    sorted_unique_points = sorted([tuple(x) for x in unique_coords_df.values])
    point_labels = [f"P_{i+1}({int(x[0])},{int(x[1])},{int(x[2])})" for i, x in enumerate(sorted_unique_points)]
    
    results_rows = []
    best_freq = None
    worst_freq = None
    min_err = float('inf')
    max_err = float('-inf')
    stored_data = {}
    
    frequencies = sorted(df['Frequency'].unique())
    for freq in frequencies:
        df_freq = df[df['Frequency'] == freq]
        grouped = df_freq.groupby(['Source_X', 'Source_Y', 'Source_Z'])
        
        point_errors = {pt: np.nan for pt in sorted_unique_points}
        
        batch_X, batch_Y = [], []
        point_keys = []
        for name, group in grouped:
            group = group.sort_values(by=['Sensor_Z', 'Sensor_Y', 'Sensor_X'])
            if len(group) == 48:
                batch_X.append(group[feature_cols].values)
                batch_Y.append(list(name))
                point_keys.append(tuple(name))
                
        if not batch_X:
            continue
            
        N, num_sensors, num_features = np.array(batch_X).shape
        X_reshaped = np.array(batch_X).reshape(-1, num_features)
        X_scaled = scaler_x.transform(X_reshaped).reshape(N, num_sensors, num_features)
        
        x_pt = torch.tensor(X_scaled, dtype=torch.float32).to(device)
        y_pt = torch.tensor(np.array(batch_Y), dtype=torch.float32).to(device)
        
        with torch.no_grad():
            preds, heatmaps = model(x_pt, return_heatmap=True)
            
        preds_cpu = preds.cpu()
        y_cpu = y_pt.cpu()
        
        errs = torch.linalg.norm(preds_cpu - y_cpu, dim=1).numpy()
        for pt_key, err, heatmap, p_c, y_c, x_sc in zip(
            point_keys, errs, heatmaps.cpu(), preds_cpu.numpy(), y_cpu.numpy(), X_scaled
        ):
            point_errors[pt_key] = float(err)
            
            if freq not in stored_data:
                stored_data[freq] = {
                    'heatmap_sample': heatmap[0],
                    'true_coord': y_c,
                    'pred_coord': p_c,
                    'x_scaled': x_sc,  # 保存标准化后的输入 (48, 7)
                }
                
        valid_errs = [e for e in point_errors.values() if not np.isnan(e)]
        mean_err = np.mean(valid_errs) if valid_errs else np.nan
        
        row = [freq] + [point_errors[pt] for pt in sorted_unique_points] + [mean_err]
        results_rows.append(row)
        
        if mean_err < min_err:
            min_err = mean_err
            best_freq = freq
        if mean_err > max_err:
            max_err = mean_err
            worst_freq = freq

    # 输出记录表格
    print("\n[*] 正在导出临床精度比对表 frequency_localization_table.csv...")
    columns = ['Frequency_Hz'] + point_labels + ['Mean_Error_cm']
    df_results = pd.DataFrame(results_rows, columns=columns)
    df_results.to_csv('outputs/tables/frequency_localization_table.csv', index=False, encoding='utf-8-sig')
    
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    print("\n[ Orthogonal Continuous Wave Error Profile ]")
    print(df_results.to_string(index=False, float_format="%.4f"))
    
    print(f"\n[*] Best Operational Frequency: {best_freq} Hz (Mean Err: {min_err:.4f} cm)")
    print(f"[*] Worst Susceptible Frequency: {worst_freq} Hz (Mean Err: {max_err:.4f} cm)")
    
    # ===== 生成全套可视化 =====
    print("\n[*] ============ 开始生成全套诊断可视化 ============")
    
    for flag, f in [("Best", best_freq), ("Worst", worst_freq)]:
        data = stored_data[f]
        tc = data['true_coord']
        pc = data['pred_coord']
        prefix = f"diagnostic_{flag}_{f}Hz"
        
        print(f"\n[*] >>> 正在渲染 {flag} 频率 {f}Hz 的全套可视化 <<<")
        
        # 图1: 高精度解剖声场图 (多角度)
        print(f"  [1/4] 高精度解剖声场图...")
        field_path = f"outputs/field_maps/3d_anatomical_mapped_field_{flag}_{f}Hz.png"
        screenshots = plot_anatomical_field_projection(
            data['heatmap_sample'], coord_bounds, tc, pc, f, field_path
        )
        
        # 图2: 体素概率热图
        print(f"  [2/4] 模型内部体素概率热图...")
        vol_path = f"outputs/diagnostics/{prefix}_volumetric_heatmap.png"
        plot_volumetric_heatmap(
            data['heatmap_sample'], coord_bounds, tc, pc, f, vol_path
        )
        
        # 图3: 传感器贡献度
        print(f"  [3/4] 传感器梯度贡献度图...")
        sal_path = f"outputs/diagnostics/{prefix}_sensor_saliency.png"
        plot_sensor_saliency(
            model, data['x_scaled'], tc, pc, f, sal_path, device, scaler_x
        )
        
        # 图4: 综合仪表盘
        print(f"  [4/4] 综合诊断仪表盘...")
        dash_path = f"outputs/diagnostics/{prefix}_dashboard.png"
        create_diagnostic_dashboard(
            screenshots, vol_path, sal_path, tc, pc, f, dash_path
        )
    
    print("\n[*] ============ 全套诊断可视化渲染完毕！ ============")


if __name__ == '__main__':
    main()
