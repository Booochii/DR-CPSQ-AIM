"""
3D 置信椭球可视化 (Matplotlib 风格)
- 单声源: 6 个点位的 15 频率预测散点 + 置信椭球，全部放在一个图里
- 双声源: 9 种组合各一个图，每图两组散点 + 两个椭球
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
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import os

from dataset.data_loader_multi import get_multi_dataloaders
from network.model_multi import MultiSourceLocalizationModel

OUTPUT_DIR = 'outputs/confidence_ellipsoids'
os.makedirs(OUTPUT_DIR, exist_ok=True)

CSV_OUTPUT_DATA = []


def _approx_filter(df, source_filter, tol=0.5):
    mask = pd.Series(True, index=df.index)
    for k, v in source_filter.items():
        mask &= np.isclose(df[k].values, v, atol=tol)
    return df[mask]


def predict_all_frequencies(model, df, feature_cols, scaler_x, device, source_filter):
    """对指定声源的所有频率运行推理，返回预测坐标列表。"""
    results = {}
    df_filtered = _approx_filter(df, source_filter)

    for freq in sorted(df_filtered['Frequency'].unique()):
        df_f = df_filtered[df_filtered['Frequency'] == freq]
        df_f = df_f.sort_values(by=['Sensor_Z', 'Sensor_Y', 'Sensor_X'])
        df_f = df_f.drop_duplicates(subset=['Sensor_X', 'Sensor_Y', 'Sensor_Z'], keep='first')
        if len(df_f) != 48:
            continue

        x_raw = df_f[feature_cols].values
        x_scaled = scaler_x.transform(x_raw.reshape(-1, 7)).reshape(1, 48, 7)
        x_t = torch.tensor(x_scaled, dtype=torch.float32).to(device)

        with torch.no_grad():
            coords, n_logit = model(x_t)

        results[freq] = coords[0].cpu().numpy()  # (2, 3)

    return results


def fit_ellipsoid(points):
    """
    从散点拟合 3D 置信椭球参数。
    返回: center(3,), radii(3,), eigvecs(3,3)
    """
    center = points.mean(axis=0)
    centered = points - center
    cov = np.cov(centered.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    # 不再强行吹胖，真实反映预测点的分布大小，仅用极小值防止数学报错
    eigenvalues = np.maximum(eigenvalues, 1e-6)
    
    radii = 2.0 * np.sqrt(eigenvalues)  # 2-sigma
    return center, radii, eigenvectors


def draw_ellipsoid(ax, center, radii, eigvecs, color, alpha=0.12, label=None):
    """在 matplotlib 3D axes 上绘制半透明椭球。"""
    u = np.linspace(0, 2 * np.pi, 40)
    v = np.linspace(0, np.pi, 20)
    # 单位球面
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))

    # 缩放 + 旋转 + 平移
    for i in range(len(u)):
        for j in range(len(v)):
            pt = np.array([x[i, j], y[i, j], z[i, j]]) * radii
            pt = eigvecs @ pt + center
            x[i, j], y[i, j], z[i, j] = pt

    # 绘制带网格线的三维曲面 (像鸢尾花参考图那样)
    ax.plot_surface(x, y, z, color=color, alpha=alpha, linewidth=0.3,
                    edgecolors='white', antialiased=True, shade=True)


def plot_single_source_ellipsoids(model, scaler_x, device):
    """6 个单声源的置信椭球 —— 全部放在一个图里。"""
    print("\n[*] ===== 生成单声源 3D 置信椭球 =====")
    feature_cols = ['Sensor_X', 'Sensor_Y', 'Sensor_Z', 'Real', 'Imag', 'Abs', 'Phase']
    df = pd.read_csv('data/Clean_Dataset_single.csv')

    sources = df[['Source_X', 'Source_Y', 'Source_Z']].drop_duplicates().values
    sources = sorted([tuple(s) for s in sources])

    colors = ['#2ecc71', '#3498db', '#e67e22', '#e74c3c', '#9b59b6', '#1abc9c']
    markers = ['o', 's', '^', 'D', 'v', 'P']

    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    for idx, src in enumerate(sources):
        sf = {'Source_X': src[0], 'Source_Y': src[1], 'Source_Z': src[2]}
        results = predict_all_frequencies(model, df, feature_cols, scaler_x, device, sf)

        if not results:
            continue

        preds = []
        for freq, coords in results.items():
            p = coords[0]  # Shape (3,)
            preds.append(p)
            CSV_OUTPUT_DATA.append({
                'Scenario': 'Single',
                'True_X1': src[0], 'True_Y1': src[1], 'True_Z1': src[2],
                'True_X2': src[0], 'True_Y2': src[1], 'True_Z2': src[2],
                'Frequency': freq,
                'Pred_X1': p[0], 'Pred_Y1': p[1], 'Pred_Z1': p[2],
                'Pred_X2': p[0], 'Pred_Y2': p[1], 'Pred_Z2': p[2],
            })
            
        preds = np.array(preds)  # (N, 3)
        true_pt = np.array(src)

        # 散点
        ax.scatter(preds[:, 0], preds[:, 1], preds[:, 2],
                   c=colors[idx], marker=markers[idx], s=50, alpha=0.85, edgecolors='white',
                   linewidths=0.5, label=f'P{idx+1}({int(src[0])},{int(src[1])},{int(src[2])})', zorder=5)

        # 真值 (大绿圈)
        ax.scatter(*true_pt, c=colors[idx], marker='*', s=200, edgecolors='black',
                   linewidths=1.0, zorder=10)

        # 置信椭球
        if len(preds) >= 4:
            center, radii, eigvecs = fit_ellipsoid(preds)
            draw_ellipsoid(ax, center, radii, eigvecs, color=colors[idx], alpha=0.10)

        # 连线: 真值 → 椭球中心
        center = preds.mean(axis=0)
        ax.plot([true_pt[0], center[0]], [true_pt[1], center[1]], [true_pt[2], center[2]],
                '--', color=colors[idx], linewidth=1.0, alpha=0.5)

    ax.set_xlabel('X Axis (cm)', fontsize=11, labelpad=8)
    ax.set_ylabel('Y Axis (cm)', fontsize=11, labelpad=8)
    ax.set_zlabel('Z Axis (cm)', fontsize=11, labelpad=8)
    ax.set_title('Single-Source Confidence Ellipsoids (15 Frequencies)',
                 fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='upper left', fontsize=9, framealpha=0.9)
    ax.view_init(elev=25, azim=-55)
    plt.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, 'single_source_all_ellipsoids.png')
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {save_path}")


def plot_dual_source_ellipsoid(model, scaler_x, device, df, combo, combo_name, save_name):
    """单个双声源组合的置信椭球图。"""
    feature_cols = ['Sensor_X', 'Sensor_Y', 'Sensor_Z', 'Real', 'Imag', 'Abs', 'Phase']

    results = predict_all_frequencies(model, df, feature_cols, scaler_x, device, combo)

    if not results:
        print(f"  警告: {combo_name} 无数据，跳过")
        return

    true1 = np.array([combo['Source_X'], combo['Source_Y'], combo['Source_Z']])
    true2 = np.array([combo['Source_X2'], combo['Source_Y2'], combo['Source_Z2']])

    preds_s1 = []
    preds_s2 = []
    
    for freq, coords in results.items():
        p1, p2 = coords[0], coords[1]
        
        # 匹配预测点和真实点 (解决反转问题)
        d11_22 = np.linalg.norm(p1 - true1) + np.linalg.norm(p2 - true2)
        d12_21 = np.linalg.norm(p1 - true2) + np.linalg.norm(p2 - true1)
        
        if d12_21 < d11_22:
            p1, p2 = p2, p1
            
        preds_s1.append(p1)
        preds_s2.append(p2)
        
        CSV_OUTPUT_DATA.append({
            'Scenario': combo_name,
            'True_X1': true1[0], 'True_Y1': true1[1], 'True_Z1': true1[2],
            'True_X2': true2[0], 'True_Y2': true2[1], 'True_Z2': true2[2],
            'Frequency': freq,
            'Pred_X1': p1[0], 'Pred_Y1': p1[1], 'Pred_Z1': p1[2],
            'Pred_X2': p2[0], 'Pred_Y2': p2[1], 'Pred_Z2': p2[2],
        })

    preds_s1 = np.array(preds_s1)
    preds_s2 = np.array(preds_s2)

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    # Source 1: 红色系
    ax.scatter(preds_s1[:, 0], preds_s1[:, 1], preds_s1[:, 2],
               c='#e74c3c', marker='o', s=50, alpha=0.85, edgecolors='white',
               linewidths=0.5, label='Predicted Source 1', zorder=5)
    ax.scatter(*true1, c='#e74c3c', marker='*', s=250, edgecolors='black',
               linewidths=1.0, zorder=10, label=f'True S1({int(true1[0])},{int(true1[1])},{int(true1[2])})')
    if len(preds_s1) >= 4:
        c1, r1, ev1 = fit_ellipsoid(preds_s1)
        draw_ellipsoid(ax, c1, r1, ev1, color='#e74c3c', alpha=0.10)

    # Source 2: 蓝色系
    ax.scatter(preds_s2[:, 0], preds_s2[:, 1], preds_s2[:, 2],
               c='#3498db', marker='s', s=50, alpha=0.85, edgecolors='white',
               linewidths=0.5, label='Predicted Source 2', zorder=5)
    ax.scatter(*true2, c='#3498db', marker='*', s=250, edgecolors='black',
               linewidths=1.0, zorder=10, label=f'True S2({int(true2[0])},{int(true2[1])},{int(true2[2])})')
    if len(preds_s2) >= 4:
        c2, r2, ev2 = fit_ellipsoid(preds_s2)
        draw_ellipsoid(ax, c2, r2, ev2, color='#3498db', alpha=0.10)

    # 连线
    ax.plot([true1[0], preds_s1.mean(0)[0]], [true1[1], preds_s1.mean(0)[1]],
            [true1[2], preds_s1.mean(0)[2]], '--', color='#e74c3c', linewidth=1.0, alpha=0.5)
    ax.plot([true2[0], preds_s2.mean(0)[0]], [true2[1], preds_s2.mean(0)[1]],
            [true2[2], preds_s2.mean(0)[2]], '--', color='#3498db', linewidth=1.0, alpha=0.5)

    # 计算误差
    err1 = np.mean([np.linalg.norm(p - true1) for p in preds_s1])
    err2 = np.mean([np.linalg.norm(p - true2) for p in preds_s2])

    ax.set_xlabel('X Axis (cm)', fontsize=11, labelpad=8)
    ax.set_ylabel('Y Axis (cm)', fontsize=11, labelpad=8)
    ax.set_zlabel('Z Axis (cm)', fontsize=11, labelpad=8)
    ax.set_title(f'Dual-Source: {combo_name}\nMean Err: S1={err1:.2f}cm, S2={err2:.2f}cm',
                 fontsize=13, fontweight='bold', pad=15)
    ax.legend(loc='upper left', fontsize=9, framealpha=0.9)
    ax.view_init(elev=25, azim=-55)
    plt.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, save_name)
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {save_path}")


def plot_all_dual_source_ellipsoids(model, scaler_x, device):
    """15 种双声源组合，每种一个图。"""
    print("\n[*] ===== 生成双声源 3D 置信椭球 (15 个图) =====")
    df = pd.read_csv('data/Clean_Dataset_double.csv')

    # 所有 15 种组合 (6 同侧 + 9 异侧)
    combos = [
        # 同侧 — 右肺 (X=10)
        ({'Source_X':10,'Source_Y':2,'Source_Z':18,'Source_X2':10,'Source_Y2':2,'Source_Z2':13},
         'Same-Side R: (10,2,18)+(10,2,13)', 'dual_01_sameR_18_13.png'),
        ({'Source_X':10,'Source_Y':2,'Source_Z':18,'Source_X2':10,'Source_Y2':2,'Source_Z2':9},
         'Same-Side R: (10,2,18)+(10,2,9)', 'dual_02_sameR_18_9.png'),
        ({'Source_X':10,'Source_Y':2,'Source_Z':13,'Source_X2':10,'Source_Y2':2,'Source_Z2':9},
         'Same-Side R: (10,2,13)+(10,2,9)', 'dual_03_sameR_13_9.png'),
        # 同侧 — 左肺 (X=-6)
        ({'Source_X':-6,'Source_Y':2,'Source_Z':18,'Source_X2':-6,'Source_Y2':2,'Source_Z2':13},
         'Same-Side L: (-6,2,18)+(-6,2,13)', 'dual_04_sameL_18_13.png'),
        ({'Source_X':-6,'Source_Y':2,'Source_Z':18,'Source_X2':-6,'Source_Y2':2,'Source_Z2':9},
         'Same-Side L: (-6,2,18)+(-6,2,9)', 'dual_05_sameL_18_9.png'),
        ({'Source_X':-6,'Source_Y':2,'Source_Z':13,'Source_X2':-6,'Source_Y2':2,'Source_Z2':9},
         'Same-Side L: (-6,2,13)+(-6,2,9)', 'dual_06_sameL_13_9.png'),
        # 异侧
        ({'Source_X':10,'Source_Y':2,'Source_Z':18,'Source_X2':-6,'Source_Y2':2,'Source_Z2':18},
         'Cross: (10,2,18)+(-6,2,18)', 'dual_07_cross_18_18.png'),
        ({'Source_X':10,'Source_Y':2,'Source_Z':18,'Source_X2':-6,'Source_Y2':2,'Source_Z2':13},
         'Cross: (10,2,18)+(-6,2,13)', 'dual_08_cross_18_13.png'),
        ({'Source_X':10,'Source_Y':2,'Source_Z':18,'Source_X2':-6,'Source_Y2':2,'Source_Z2':9},
         'Cross: (10,2,18)+(-6,2,9)', 'dual_09_cross_18_9.png'),
        ({'Source_X':10,'Source_Y':2,'Source_Z':13,'Source_X2':-6,'Source_Y2':2,'Source_Z2':18},
         'Cross: (10,2,13)+(-6,2,18)', 'dual_10_cross_13_18.png'),
        ({'Source_X':10,'Source_Y':2,'Source_Z':13,'Source_X2':-6,'Source_Y2':2,'Source_Z2':13},
         'Cross: (10,2,13)+(-6,2,13)', 'dual_11_cross_13_13.png'),
        ({'Source_X':10,'Source_Y':2,'Source_Z':13,'Source_X2':-6,'Source_Y2':2,'Source_Z2':9},
         'Cross: (10,2,13)+(-6,2,9)', 'dual_12_cross_13_9.png'),
        ({'Source_X':10,'Source_Y':2,'Source_Z':9,'Source_X2':-6,'Source_Y2':2,'Source_Z2':18},
         'Cross: (10,2,9)+(-6,2,18)', 'dual_13_cross_9_18.png'),
        ({'Source_X':10,'Source_Y':2,'Source_Z':9,'Source_X2':-6,'Source_Y2':2,'Source_Z2':13},
         'Cross: (10,2,9)+(-6,2,13)', 'dual_14_cross_9_13.png'),
        ({'Source_X':10,'Source_Y':2,'Source_Z':9,'Source_X2':-6,'Source_Y2':2,'Source_Z2':9},
         'Cross: (10,2,9)+(-6,2,9)', 'dual_15_cross_9_9.png'),
    ]

    for i, (combo, name, fname) in enumerate(combos):
        print(f"  [{i+1}/{len(combos)}] {name}")
        plot_dual_source_ellipsoid(model, scaler_x, device, df, combo, name, fname)


def main():
    print("[*] ============ 3D 置信椭球生成 ============")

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

    plot_single_source_ellipsoids(model, scaler_x, device)
    plot_all_dual_source_ellipsoids(model, scaler_x, device)

    # 保存所有的预测点到 CSV
    df_out = pd.DataFrame(CSV_OUTPUT_DATA)
    csv_path = os.path.join(OUTPUT_DIR, 'all_predictions.csv')
    try:
        df_out.to_csv(csv_path, index=False)
        print(f"\n[*] ============ 所有预测点已保存至: {csv_path} ============")
    except PermissionError:
        print(f"\n[!] ============ 无法保存 CSV: 文件 {csv_path} 正被占用 ============")

    print(f"\n[*] ============ 全部输出已保存到: {OUTPUT_DIR}/ ============")


if __name__ == '__main__':
    main()
