import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.stats import chi2
import os

# 1. 读取数据
file_path = 'outputs/confidence_ellipsoids/all_predictions.csv'
df = pd.read_csv(file_path)

output_dir = 'ellipsoid_plots'
os.makedirs(output_dir, exist_ok=True)

chi2_val = chi2.ppf(0.95, df=3)

def get_scenario_group(row):
    sc = str(row['Scenario'])
    x = row['True_X1']
    if 'Single' in sc:
        return 'Single_Right' if x > 0 else 'Single_Left'
    if 'Same-Side' in sc:
        return 'Same-Side_Right' if x > 0 else 'Same-Side_Left'
    if 'Cross' in sc: 
        return 'Cross'
    return 'Other'

df['Group_Type'] = df.apply(get_scenario_group, axis=1)

def make_unique_scenario(row):
    if row['Scenario'] == 'Single':
        return f"Single_({int(row['True_X1'])},{int(row['True_Y1'])},{int(row['True_Z1'])})"
    return row['Scenario']

df['Unique_Scenario'] = df.apply(make_unique_scenario, axis=1)

# 计算各组统一的绝对坐标轴范围 [min, max]
group_limits = {}
for g_type, g_df in df.groupby('Group_Type'):
    all_x = []
    all_y = []
    all_z = []
    for name, group in g_df.groupby('Unique_Scenario'):
        true1 = group[['True_X1', 'True_Y1', 'True_Z1']].iloc[0].values
        true2 = group[['True_X2', 'True_Y2', 'True_Z2']].iloc[0].values
        preds1 = group[['Pred_X1', 'Pred_Y1', 'Pred_Z1']].values
        preds2 = group[['Pred_X2', 'Pred_Y2', 'Pred_Z2']].values
        
        is_dual_source = not np.allclose(true1, true2)
        all_x.extend([true1[0]])
        all_x.extend(preds1[:, 0])
        all_y.extend([true1[1]])
        all_y.extend(preds1[:, 1])
        all_z.extend([true1[2]])
        all_z.extend(preds1[:, 2])
        if is_dual_source:
            all_x.extend([true2[0]])
            all_x.extend(preds2[:, 0])
            all_y.extend([true2[1]])
            all_y.extend(preds2[:, 1])
            all_z.extend([true2[2]])
            all_z.extend(preds2[:, 2])
            
    arr_x = np.array(all_x)
    arr_y = np.array(all_y)
    arr_z = np.array(all_z)
    
    x_span = max(arr_x.max() - arr_x.min(), 1e-3)
    y_span = max(arr_y.max() - arr_y.min(), 1e-3)
    z_span = max(arr_z.max() - arr_z.min(), 1e-3)
    
    group_limits[g_type] = {
        'xlim': (arr_x.min() - x_span * 0.15, arr_x.max() + x_span * 0.15),
        'ylim': (arr_y.min() - y_span * 0.15, arr_y.max() + y_span * 0.15),
        'zlim': (arr_z.min() - z_span * 0.15, arr_z.max() + z_span * 0.15)
    }



def plot_confidence_ellipsoid(ax, points, color, label_prefix):
    if len(points) < 2:
        mean = np.mean(points, axis=0)
        ax.scatter(*mean, c='red', marker='X', s=100, label=f'{label_prefix} Centroid')
        return mean
        
    mean = np.mean(points, axis=0)
    cov = np.cov(points, rowvar=False)
    
    cov += np.eye(3) * 1e-6
    evals, evecs = np.linalg.eigh(cov)
    
    # 真实计算出的半径
    radii = np.sqrt(np.maximum(evals, 0) * chi2_val)
    
    u = np.linspace(0.0, 2.0 * np.pi, 60)
    v = np.linspace(0.0, np.pi, 60)
    x = radii[0] * np.outer(np.cos(u), np.sin(v))
    y = radii[1] * np.outer(np.sin(u), np.sin(v))
    z = radii[2] * np.outer(np.ones_like(u), np.cos(v))
    
    for i in range(len(x)):
        for j in range(len(x)):
            [x[i,j], y[i,j], z[i,j]] = np.dot(evecs, [x[i,j], y[i,j], z[i,j]]) + mean
            
    ax.plot_surface(x, y, z, color=color, alpha=0.3, edgecolor=color, linewidth=0.2)
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=color, s=20, label=f'{label_prefix} Pred')
    
    # 在图中添加质心，并标注为红色 X
    ax.scatter(*mean, c='red', marker='X', s=100, label=f'{label_prefix} Centroid')
    
    return mean



grouped = df.groupby('Unique_Scenario')
for name, group in grouped:
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    true1 = group[['True_X1', 'True_Y1', 'True_Z1']].iloc[0].values
    true2 = group[['True_X2', 'True_Y2', 'True_Z2']].iloc[0].values
    
    preds1 = group[['Pred_X1', 'Pred_Y1', 'Pred_Z1']].values
    preds2 = group[['Pred_X2', 'Pred_Y2', 'Pred_Z2']].values
    
    is_dual_source = not np.allclose(true1, true2)
    
    # 计算当前 scenario 的局部边界，用于动态缩小坐标轴范围
    g_type = group['Group_Type'].iloc[0]
    current_limits = group_limits[g_type]
    
    # --- 绘图 ---
    ax.scatter(*true1, c='red', marker='*', s=250, label='True Source 1')
    mean1 = plot_confidence_ellipsoid(ax, preds1, color='blue', label_prefix='Source 1')
    ax.plot([true1[0], mean1[0]], [true1[1], mean1[1]], [true1[2], mean1[2]], 'k--', linewidth=1.5)
    
    if is_dual_source:
        ax.scatter(*true2, c='magenta', marker='*', s=250, label='True Source 2')
        mean2 = plot_confidence_ellipsoid(ax, preds2, color='green', label_prefix='Source 2')
        ax.plot([true2[0], mean2[0]], [true2[1], mean2[1]], [true2[2], mean2[2]], 'k--', linewidth=1.5)
        title_suffix = "(Dual Source)"
    else:
        title_suffix = "(Single Source)"

    if current_limits:
        ax.set_xlim(current_limits['xlim'])
        ax.set_ylim(current_limits['ylim'])
        ax.set_zlim(current_limits['zlim'])
    
    ax.set_box_aspect((1, 1, 1))

    ax.set_title(f"Scenario: {name} {title_suffix}\n95% Confidence Ellipsoid")
    ax.set_xlabel('X Axis')
    ax.set_ylabel('Y Axis')
    ax.set_zlabel('Z Axis')
    
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='best', bbox_to_anchor=(1.1, 1))
    
    safe_name = str(name).replace(':', '').replace(' ', '_').replace('+', '_plus_').replace('(', '').replace(')', '')
    save_path = os.path.join(output_dir, f'Scenario_{safe_name}.png')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

print("图表重新生成完毕！加入了基于全局坐标系的动态最小可见阈值。")