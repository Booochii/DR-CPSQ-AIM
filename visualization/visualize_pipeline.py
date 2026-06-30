"""
可视化模型定位的完整推理管线 (Pipeline Visualization)
从原始传感器输入 → Transformer特征提取 → 体素种子 → 3D卷积解码 → Softmax概率 → 质心定位 → 声场渲染

每一步都生成一个直观的子图，最终合成一张完整的管线流程图。
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
import os

from dataset.data_loader import get_dataloaders
from network.model import AcousticLocalizationModel

# ---- 配置 ----
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.dpi'] = 150

OUTPUT_DIR = 'outputs/diagnostics'
os.makedirs(OUTPUT_DIR, exist_ok=True)


def hook_intermediates(model, x_input, device):
    """
    在模型 forward 的每个关键阶段注册钩子，截取中间张量。
    返回字典: {stage_name: tensor}
    """
    intermediates = {}
    
    # 手动逐步执行 forward，捕获每个中间结果
    model.eval()
    with torch.no_grad():
        x = x_input.unsqueeze(0).to(device)
        batch_size = 1
        
        # Stage 1: Raw Input
        intermediates['raw_input'] = x[0].cpu().numpy()  # (48, 7)
        
        # Stage 2: Embedding
        emb = model.embedding(x)
        intermediates['embedding'] = emb[0].cpu().numpy()  # (48, 64)
        
        # Stage 3: Transformer Encoding
        encoded = model.transformer_encoder(emb)
        intermediates['transformer_out'] = encoded[0].cpu().numpy()  # (48, 64)
        
        # Stage 4: Pooling
        pooled = encoded.mean(dim=1)
        intermediates['pooled'] = pooled[0].cpu().numpy()  # (64,)
        
        # Stage 5: Volume Seed
        vol_seed = model.to_volume(pooled)
        vol_seed_3d = vol_seed.view(batch_size, 32, model.grid_size // 4, model.grid_size // 4, model.grid_size // 4)
        intermediates['vol_seed'] = vol_seed_3d[0].cpu().numpy()  # (32, 4, 4, 4)
        
        # Stage 6: 3D Decoder Output (before softmax)
        heatmap_logits = model.decoder_3d(vol_seed_3d)
        intermediates['decoder_logits'] = heatmap_logits[0, 0].cpu().numpy()  # (16, 16, 16)
        
        # Stage 7: Softmax Probability
        heatmap_flat = heatmap_logits.view(batch_size, -1)
        import torch.nn.functional as F
        heatmap_probs = F.softmax(heatmap_flat, dim=-1)
        heatmap_probs = heatmap_probs.view(batch_size, 1, model.grid_size, model.grid_size, model.grid_size)
        intermediates['softmax_probs'] = heatmap_probs[0, 0].cpu().numpy()  # (16, 16, 16)
        
        # Stage 8: Soft-Argmax Centroid
        expected_coords_norm = (heatmap_probs * model.grid_coords.unsqueeze(0)).sum(dim=(2, 3, 4))
        intermediates['centroid_norm'] = expected_coords_norm[0].cpu().numpy()  # (3,)
        
        # Stage 9: Physical Coordinate Mapping
        if model.coord_bounds is not None:
            min_x, max_x, min_y, max_y, min_z, max_z = model.coord_bounds
            mins = torch.tensor([min_x, min_y, min_z], dtype=torch.float32)
            maxs = torch.tensor([max_x, max_y, max_z], dtype=torch.float32)
            range_val = maxs - mins
            range_val = torch.where(range_val < 1e-4, torch.ones_like(range_val), range_val)
            padded_mins = mins - 0.2 * range_val
            padded_maxs = maxs + 0.2 * range_val
            out = padded_mins + expected_coords_norm.cpu() * (padded_maxs - padded_mins)
            intermediates['final_coord'] = out[0].numpy()
    
    return intermediates


def create_pipeline_figure(intermediates, true_coord, freq, save_path):
    """
    创建完整的管线可视化大图。
    8 个步骤从左到右、从上到下排列。
    """
    fig = plt.figure(figsize=(28, 20))
    fig.patch.set_facecolor('#1a1a2e')
    
    # 使用 GridSpec 进行精确布局: 3行4列
    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.35, wspace=0.3,
                           left=0.04, right=0.96, top=0.92, bottom=0.04)
    
    # 颜色方案
    title_color = '#e94560'
    text_color = '#eee'
    accent_color = '#0f3460'
    box_bg = '#16213e'
    
    fig.suptitle(f'Acoustic Source Localization — Full Inference Pipeline ({freq} Hz)',
                 fontsize=22, fontweight='bold', color=title_color, y=0.97)
    
    # ======== Step 1: Raw Sensor Input (48×7) ========
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(box_bg)
    raw = intermediates['raw_input']  # (48, 7)
    im1 = ax1.imshow(raw, aspect='auto', cmap='viridis', interpolation='nearest')
    ax1.set_title('① Raw Input\n(48 sensors × 7 features)', color=text_color, fontsize=11, fontweight='bold')
    ax1.set_xlabel('Features (X,Y,Z,Re,Im,Abs,Phase)', color=text_color, fontsize=8)
    ax1.set_ylabel('Sensor Index', color=text_color, fontsize=8)
    ax1.tick_params(colors=text_color, labelsize=7)
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    
    # ======== Step 2: Transformer Embedding (48×64) ========
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(box_bg)
    emb = intermediates['embedding']  # (48, 64)
    im2 = ax2.imshow(emb, aspect='auto', cmap='inferno', interpolation='nearest')
    ax2.set_title('② Linear Embedding\n(48 × 64 d_model)', color=text_color, fontsize=11, fontweight='bold')
    ax2.set_xlabel('Feature Dim (d_model=64)', color=text_color, fontsize=8)
    ax2.set_ylabel('Sensor Index', color=text_color, fontsize=8)
    ax2.tick_params(colors=text_color, labelsize=7)
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    
    # ======== Step 3: Transformer Output (48×64) ========
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(box_bg)
    tf_out = intermediates['transformer_out']  # (48, 64)
    # 注意力差异 = transformer输出 - 嵌入输入
    attn_diff = tf_out - emb
    im3 = ax3.imshow(attn_diff, aspect='auto', cmap='RdBu_r', interpolation='nearest',
                     vmin=-np.abs(attn_diff).max(), vmax=np.abs(attn_diff).max())
    ax3.set_title('③ Transformer Attention Δ\n(Self-Attention Refinement)', color=text_color, fontsize=11, fontweight='bold')
    ax3.set_xlabel('Feature Dim', color=text_color, fontsize=8)
    ax3.set_ylabel('Sensor Index', color=text_color, fontsize=8)
    ax3.tick_params(colors=text_color, labelsize=7)
    plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)
    
    # ======== Step 4: Pooled Vector (64,) ========
    ax4 = fig.add_subplot(gs[0, 3])
    ax4.set_facecolor(box_bg)
    pooled = intermediates['pooled']  # (64,)
    ax4.barh(range(len(pooled)), pooled, color=plt.cm.cool(np.linspace(0, 1, len(pooled))), height=0.8)
    ax4.set_title('④ Global Average Pooling\n(48 sensors → 1 vector, dim=64)', color=text_color, fontsize=11, fontweight='bold')
    ax4.set_xlabel('Activation Value', color=text_color, fontsize=8)
    ax4.set_ylabel('Feature Index', color=text_color, fontsize=8)
    ax4.tick_params(colors=text_color, labelsize=7)
    ax4.invert_yaxis()
    
    # ======== Step 5: Volume Seed (32ch × 4×4×4) ========
    ax5 = fig.add_subplot(gs[1, 0])
    ax5.set_facecolor(box_bg)
    vol_seed = intermediates['vol_seed']  # (32, 4, 4, 4)
    # 展示前8个通道的中间切片
    seed_montage = np.zeros((2*4, 4*4))
    for ch in range(8):
        r, c = ch // 4, ch % 4
        seed_montage[r*4:(r+1)*4, c*4:(c+1)*4] = vol_seed[ch, :, :, 2]  # z=2 切片
    im5 = ax5.imshow(seed_montage, cmap='magma', interpolation='nearest')
    ax5.set_title('⑤ Volume Seed\n(32ch × 4³, showing 8ch z-slice)', color=text_color, fontsize=11, fontweight='bold')
    ax5.tick_params(colors=text_color, labelsize=7)
    # 画通道分割线
    for i in range(1, 4):
        ax5.axvline(x=i*4-0.5, color='white', linewidth=0.5, alpha=0.3)
    ax5.axhline(y=4-0.5, color='white', linewidth=0.5, alpha=0.3)
    plt.colorbar(im5, ax=ax5, fraction=0.046, pad=0.04)
    
    # ======== Step 6: 3D Decoder Logits (16³) — 三切面视图 ========
    ax6 = fig.add_subplot(gs[1, 1])
    ax6.set_facecolor(box_bg)
    logits = intermediates['decoder_logits']  # (16, 16, 16)
    # 三正交切面: axial, coronal, sagittal 拼接
    mid = logits.shape[0] // 2
    tri_view = np.zeros((16, 16*3 + 4))
    tri_view[:, :16] = logits[mid, :, :]       # axial (z-slice)
    tri_view[:, 18:34] = logits[:, mid, :]      # coronal (y-slice)
    tri_view[:, 36:52] = logits[:, :, mid]      # sagittal (x-slice)
    im6 = ax6.imshow(tri_view, cmap='hot', interpolation='nearest', aspect='auto')
    ax6.set_title('⑥ 3D ConvTranspose Decoder\n(Logits 16³ — Axial|Coronal|Sagittal)', color=text_color, fontsize=11, fontweight='bold')
    ax6.tick_params(colors=text_color, labelsize=7)
    plt.colorbar(im6, ax=ax6, fraction=0.046, pad=0.04)
    
    # ======== Step 7: Softmax Probability (16³) — 三切面视图 ========
    ax7 = fig.add_subplot(gs[1, 2])
    ax7.set_facecolor(box_bg)
    probs = intermediates['softmax_probs']  # (16, 16, 16)
    tri_prob = np.zeros((16, 16*3 + 4))
    tri_prob[:, :16] = probs[mid, :, :]
    tri_prob[:, 18:34] = probs[:, mid, :]
    tri_prob[:, 36:52] = probs[:, :, mid]
    im7 = ax7.imshow(tri_prob, cmap='hot', interpolation='nearest', aspect='auto')
    ax7.set_title('⑦ Softmax Probability\n(P(source) — Axial|Coronal|Sagittal)', color=text_color, fontsize=11, fontweight='bold')
    ax7.tick_params(colors=text_color, labelsize=7)
    plt.colorbar(im7, ax=ax7, fraction=0.046, pad=0.04)
    
    # ======== Step 8: 3D Maximum Intensity Projection (MIP) ========
    ax8 = fig.add_subplot(gs[1, 3])
    ax8.set_facecolor(box_bg)
    # MIP: 沿三个轴分别做最大投影
    mip_z = probs.max(axis=0)  # 从上往下看 (16, 16)
    mip_y = probs.max(axis=1)  # 正面看 (16, 16)
    mip_x = probs.max(axis=2)  # 侧面看 (16, 16)
    mip_montage = np.zeros((16, 16*3 + 4))
    mip_montage[:, :16] = mip_z
    mip_montage[:, 18:34] = mip_y
    mip_montage[:, 36:52] = mip_x
    im8 = ax8.imshow(mip_montage, cmap='inferno', interpolation='bilinear', aspect='auto')
    ax8.set_title('⑧ Max Intensity Projection\n(MIP — Top|Front|Side)', color=text_color, fontsize=11, fontweight='bold')
    ax8.tick_params(colors=text_color, labelsize=7)
    plt.colorbar(im8, ax=ax8, fraction=0.046, pad=0.04)
    
    # ======== Step 9: Soft-Argmax → Physical Coordinate (底部大图) ========
    ax9 = fig.add_subplot(gs[2, 0:2])
    ax9.set_facecolor(box_bg)
    
    centroid_norm = intermediates['centroid_norm']  # (3,) normalized [0,1]
    final_coord = intermediates['final_coord']  # (3,) physical cm
    
    # 画坐标映射示意
    labels = ['X', 'Y', 'Z']
    bar_positions = np.arange(3)
    bars_norm = ax9.barh(bar_positions - 0.15, centroid_norm, height=0.25,
                         color='#e94560', alpha=0.8, label='Normalized [0,1]')
    
    # 在右侧 twin axis 画物理坐标
    ax9_twin = ax9.twiny()
    bars_phys = ax9_twin.barh(bar_positions + 0.15, final_coord, height=0.25,
                              color='#00d2ff', alpha=0.8, label='Physical (cm)')
    
    ax9.set_yticks(bar_positions)
    ax9.set_yticklabels(labels, color=text_color, fontsize=12, fontweight='bold')
    ax9.set_xlabel('Normalized Coordinate [0, 1]', color='#e94560', fontsize=10)
    ax9_twin.set_xlabel('Physical Coordinate (cm)', color='#00d2ff', fontsize=10)
    ax9.tick_params(colors=text_color)
    ax9_twin.tick_params(colors='#00d2ff')
    ax9.set_title('⑨ Spatial Soft-Argmax → Physical Coordinate Mapping',
                  color=text_color, fontsize=11, fontweight='bold')
    
    # 添加真值对比
    for i, (tc, fc) in enumerate(zip(true_coord, final_coord)):
        ax9_twin.plot(tc, i + 0.15, 'g*', markersize=15, zorder=10)
    ax9_twin.plot([], [], 'g*', markersize=12, label=f'Ground Truth ({true_coord[0]:.1f}, {true_coord[1]:.1f}, {true_coord[2]:.1f})')
    
    lines1, labels1 = ax9.get_legend_handles_labels()
    lines2, labels2 = ax9_twin.get_legend_handles_labels()
    ax9.legend(lines1 + lines2, labels1 + labels2, loc='lower right',
               fontsize=9, facecolor=box_bg, edgecolor=text_color, labelcolor=text_color)
    
    # ======== Step 10: Final Result Summary (底部右侧) ========
    ax10 = fig.add_subplot(gs[2, 2:4])
    ax10.set_facecolor(box_bg)
    ax10.axis('off')
    
    err = np.linalg.norm(final_coord - np.array(true_coord))
    
    summary = (
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"  LOCALIZATION RESULT SUMMARY\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        f"  Frequency:     {freq} Hz\n\n"
        f"  True Source:   ({true_coord[0]:.2f}, {true_coord[1]:.2f}, {true_coord[2]:.2f}) cm\n"
        f"  Predicted:     ({final_coord[0]:.2f}, {final_coord[1]:.2f}, {final_coord[2]:.2f}) cm\n\n"
        f"  Euclidean Error:  {err:.2f} cm\n\n"
        f"  Status:  {'CLINICAL GRADE' if err < 2 else 'ABOVE THRESHOLD'}\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        f"  Pipeline:  48 sensors\n"
        f"    -> Linear Embed (7->64)\n"
        f"    -> 4-layer Transformer (8 heads)\n"
        f"    -> Global Avg Pool (48->1)\n"
        f"    -> FC -> reshape (64 -> 32x4x4x4)\n"
        f"    -> ConvTranspose3D (4->8->16)\n"
        f"    -> Softmax (16^3 = 4096 voxels)\n"
        f"    -> Soft-Argmax centroid\n"
        f"    -> Coord mapping to physical space"
    )
    
    ax10.text(0.05, 0.95, summary, transform=ax10.transAxes,
              fontsize=12, verticalalignment='top', fontfamily='monospace',
              color=text_color, bbox=dict(boxstyle='round,pad=0.5',
              facecolor='#0f3460', alpha=0.9, edgecolor='#e94560'))
    ax10.set_title('⑩ Final Result', color=text_color, fontsize=11, fontweight='bold')
    
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print(f"[*] Pipeline 可视化已保存: {save_path}")


def main():
    print("[*] ============ 生成模型推理管线可视化 ============")
    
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
    
    # 用 4000Hz 最佳频率的一个样本来演示
    import pandas as pd
    import glob
    all_files = glob.glob(csv_pattern)
    df = pd.concat([pd.read_csv(f) for f in all_files], ignore_index=True)
    feature_cols = ['Sensor_X', 'Sensor_Y', 'Sensor_Z', 'Real', 'Imag', 'Abs', 'Phase']
    
    # 取 4000Hz 的第一个声源
    df_freq = df[df['Frequency'] == 4000]
    grouped = df_freq.groupby(['Source_X', 'Source_Y', 'Source_Z'])
    
    for name, group in grouped:
        group = group.sort_values(by=['Sensor_Z', 'Sensor_Y', 'Sensor_X'])
        if len(group) == 48:
            x_raw = group[feature_cols].values  # (48, 7)
            true_coord = list(name)
            
            # 标准化
            x_scaled = scaler_x.transform(x_raw.reshape(-1, 7)).reshape(48, 7)
            x_tensor = torch.tensor(x_scaled, dtype=torch.float32)
            
            # 截取中间结果
            intermediates = hook_intermediates(model, x_tensor, device)
            
            # 生成管线大图
            save_path = os.path.join(OUTPUT_DIR, f'pipeline_visualization_{int(name[0])}_{int(name[1])}_{int(name[2])}_4000Hz.png')
            create_pipeline_figure(intermediates, true_coord, 4000, save_path)
            break  # 只画第一个点位
    
    print("[*] ============ Pipeline 可视化完成 ============")


if __name__ == '__main__':
    main()
