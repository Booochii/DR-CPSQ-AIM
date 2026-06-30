"""
V2 模型架构图 — 仿照 transformer.jpg 白板风格
使用 matplotlib 手绘风格，中文标注
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import os

# 尝试使用中文字体
for font in ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']:
    try:
        matplotlib.rcParams['font.sans-serif'] = [font]
        break
    except:
        pass
matplotlib.rcParams['axes.unicode_minus'] = False


def draw_block(ax, x, y, w, h, text, dim_text, facecolor, edgecolor='#333333', fontsize=10):
    """画一个圆角方块"""
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                         facecolor=facecolor, edgecolor=edgecolor, linewidth=1.5, alpha=0.85)
    ax.add_patch(box)
    ax.text(x + w/2, y + h*0.6, text, ha='center', va='center',
            fontsize=fontsize, fontweight='bold', color='#1a1a1a')
    if dim_text:
        ax.text(x + w/2, y + h*0.25, dim_text, ha='center', va='center',
                fontsize=8, color='#555555', style='italic')


def draw_arrow(ax, x1, y1, x2, y2, text='', color='#333333'):
    """画箭头连线"""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=1.8))
    if text:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx + 0.02, my, text, fontsize=7, color='#666666', ha='left', va='center')


def draw_brace(ax, x, y1, y2, text, direction='left'):
    """画花括号"""
    mid_y = (y1 + y2) / 2
    offset = -0.06 if direction == 'left' else 0.06
    ax.annotate('', xy=(x + offset, y1), xytext=(x + offset, y2),
                arrowprops=dict(arrowstyle='-', color='#888888', lw=1))
    ax.text(x + offset*2.5, mid_y, text, fontsize=9, ha='center', va='center',
            rotation=90, color='#555555', fontweight='bold')


def main():
    fig, ax = plt.subplots(1, 1, figsize=(16, 22))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    fig.patch.set_facecolor('#FAFAF5')

    # 标题
    ax.text(0.5, 0.97, 'V2: 双平面声学逆场重构模型', ha='center', va='top',
            fontsize=20, fontweight='bold', color='#1a1a1a')
    ax.text(0.5, 0.95, 'DualPlanar Acoustic Inverse Field Reconstruction Model',
            ha='center', va='top', fontsize=11, color='#666666', style='italic')

    # ======== 输入层 ========
    y_start = 0.88
    draw_block(ax, 0.30, y_start, 0.40, 0.04, '输入: 48个传感器 × 7特征',
               '(B, 48, 7) — [X, Y, Z, Real, Imag, Abs, Phase]', '#FFE4E1', '#CD5C5C')

    # 箭头: 输入 → 分离
    draw_arrow(ax, 0.50, y_start, 0.50, y_start - 0.03)

    # ======== 面板分离 ========
    y_split = y_start - 0.07
    draw_block(ax, 0.30, y_split, 0.40, 0.04, '按 Y 坐标分离前/后面板',
               'Y > 0 → 前胸 | Y < 0 → 后背', '#FFF8DC', '#DAA520')

    # 分叉箭头
    draw_arrow(ax, 0.40, y_split, 0.22, y_split - 0.04)
    draw_arrow(ax, 0.60, y_split, 0.78, y_split - 0.04)

    # ======== 前胸/后背面板 ========
    y_panels = y_split - 0.08
    draw_block(ax, 0.05, y_panels, 0.35, 0.04, '前胸面板 (Anterior)',
               '(B, 4, 6, 4) — 6行×4列', '#E6F3FF', '#4169E1')
    draw_block(ax, 0.60, y_panels, 0.35, 0.04, '后背面板 (Posterior)',
               '(B, 4, 6, 4) — 6行×4列', '#E6FFE6', '#2E8B57')

    # 注释: 只保留声学特征
    ax.text(0.50, y_panels + 0.02, '仅保留声学特征\n[Real, Imag, Abs, Phase]',
            ha='center', va='center', fontsize=8, color='#888888',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFFFF0', edgecolor='#CCCCCC', alpha=0.8))

    # 箭头到 CNN
    draw_arrow(ax, 0.225, y_panels, 0.225, y_panels - 0.04)
    draw_arrow(ax, 0.775, y_panels, 0.775, y_panels - 0.04)

    # ======== 2D CNN 编码器 (共享权重) ========
    y_cnn = y_panels - 0.13
    # 左侧 CNN 详细结构
    cnn_layers = [
        ('Conv2d(4→32, 3×3) + BN + GELU', '#FFDAB9'),
        ('Conv2d(32→48, 3×3) + BN + GELU', '#FFD0A0'),
        ('Conv2d(48→64, 3×3) + BN + GELU', '#FFC090'),
    ]
    for i, (layer_text, color) in enumerate(cnn_layers):
        y_l = y_cnn + 0.09 - i * 0.035
        draw_block(ax, 0.05, y_l, 0.35, 0.03, layer_text, '', color, '#CD853F', fontsize=8)
        draw_block(ax, 0.60, y_l, 0.35, 0.03, layer_text, '', color, '#CD853F', fontsize=8)

    # 共享权重标注
    ax.annotate('', xy=(0.56, y_cnn + 0.05), xytext=(0.44, y_cnn + 0.05),
                arrowprops=dict(arrowstyle='<->', color='#FF6347', lw=2, linestyle='dashed'))
    ax.text(0.50, y_cnn + 0.065, '共享权重', ha='center', va='center',
            fontsize=9, color='#FF6347', fontweight='bold')

    # CNN 大框 + 标签
    cnn_box_l = FancyBboxPatch((0.03, y_cnn - 0.01), 0.39, 0.13, boxstyle="round,pad=0.01",
                                facecolor='none', edgecolor='#CD853F', linewidth=2, linestyle='--')
    ax.add_patch(cnn_box_l)
    ax.text(0.225, y_cnn - 0.02, '2D CNN 编码器', ha='center', fontsize=9, fontweight='bold', color='#CD853F')

    cnn_box_r = FancyBboxPatch((0.58, y_cnn - 0.01), 0.39, 0.13, boxstyle="round,pad=0.01",
                                facecolor='none', edgecolor='#CD853F', linewidth=2, linestyle='--')
    ax.add_patch(cnn_box_r)
    ax.text(0.775, y_cnn - 0.02, '2D CNN 编码器', ha='center', fontsize=9, fontweight='bold', color='#CD853F')

    # CNN 输出
    y_cnn_out = y_cnn - 0.04
    draw_block(ax, 0.05, y_cnn_out, 0.35, 0.025, '前胸特征图', '(B, 64, 6, 4)', '#D6E4FF', '#4169E1')
    draw_block(ax, 0.60, y_cnn_out, 0.35, 0.025, '后背特征图', '(B, 64, 6, 4)', '#D6FFD6', '#2E8B57')

    # 箭头到融合
    draw_arrow(ax, 0.225, y_cnn_out, 0.40, y_cnn_out - 0.04)
    draw_arrow(ax, 0.775, y_cnn_out, 0.60, y_cnn_out - 0.04)

    # ======== 跨面板注意力融合 ========
    y_fusion = y_cnn_out - 0.09
    fusion_box = FancyBboxPatch((0.20, y_fusion), 0.60, 0.05, boxstyle="round,pad=0.02",
                                 facecolor='#E8F5E9', edgecolor='#388E3C', linewidth=2)
    ax.add_patch(fusion_box)
    ax.text(0.50, y_fusion + 0.035, '跨面板交叉注意力 (Cross-Panel Attention)',
            ha='center', va='center', fontsize=11, fontweight='bold', color='#1B5E20')
    ax.text(0.50, y_fusion + 0.012, '前胸 Query → 后背 Key/Value | 后背 Query → 前胸 Key/Value',
            ha='center', va='center', fontsize=8, color='#555555')

    # 注意力内部: Q K V 标注
    ax.text(0.28, y_fusion + 0.025, 'Q', fontsize=10, fontweight='bold', color='#E74C3C',
            bbox=dict(boxstyle='round', facecolor='#FFEBEE', edgecolor='#E74C3C', pad=0.2))
    ax.text(0.68, y_fusion + 0.025, 'K  V', fontsize=10, fontweight='bold', color='#1565C0',
            bbox=dict(boxstyle='round', facecolor='#E3F2FD', edgecolor='#1565C0', pad=0.2))

    # 2层×4头标注
    ax.text(0.82, y_fusion + 0.035, '×2层\n4头', ha='center', va='center',
            fontsize=8, color='#388E3C', fontweight='bold')

    # 融合输出
    y_fused = y_fusion - 0.035
    draw_block(ax, 0.30, y_fused, 0.40, 0.03, '融合特征向量',
               '(B, 128)', '#E8F5E9', '#388E3C')

    draw_arrow(ax, 0.50, y_fused, 0.50, y_fused - 0.03)

    # ======== 声源数预测分支 ========
    draw_arrow(ax, 0.70, y_fused + 0.015, 0.85, y_fused + 0.015)
    draw_block(ax, 0.85, y_fused, 0.12, 0.03, '声源数预测', 'MLP→σ', '#FFF0F0', '#E74C3C', fontsize=8)

    # ======== 3D 声场重构解码器 ========
    y_recon = y_fused - 0.07
    recon_box = FancyBboxPatch((0.15, y_recon - 0.01), 0.70, 0.075, boxstyle="round,pad=0.02",
                                facecolor='#FCE4EC', edgecolor='#C2185B', linewidth=2)
    ax.add_patch(recon_box)
    ax.text(0.50, y_recon + 0.055, '3D 声场重构解码器 (逆传递函数)',
            ha='center', va='center', fontsize=11, fontweight='bold', color='#880E4F')

    # 内部步骤
    steps = [
        ('MLP(128→256→2048)', 0.20, 0.22),
        ('Reshape → (32, 4³)', 0.42, 0.12),
        ('ConvT3d 4³→8³→16³', 0.58, 0.18),
        ('Conv3d→2ch', 0.80, 0.10),
    ]
    for text, cx, w in steps:
        draw_block(ax, cx, y_recon + 0.005, w, 0.025, text, '', '#FFD6E0', '#C2185B', fontsize=7)

    # 物理类比注释
    ax.text(0.50, y_recon - 0.02, '类比: COMSOL正向(肺→体表)的逆过程 = 学习 B⁻¹ 逆传递矩阵',
            ha='center', fontsize=8, color='#888888', style='italic')

    # 输出体素
    y_vol = y_recon - 0.06
    draw_block(ax, 0.25, y_vol, 0.50, 0.035, '重构的3D肺部声场',
               '(B, 2, 16, 16, 16) — 双声源体素场', '#F3E5F5', '#7B1FA2')

    draw_arrow(ax, 0.50, y_vol, 0.50, y_vol - 0.03)

    # ======== Softmax + Soft-Argmax ========
    y_softmax = y_vol - 0.065
    draw_block(ax, 0.25, y_softmax, 0.22, 0.035, 'Softmax',
               '16³=4096 体素概率化', '#C8E6C9', '#2E7D32')
    draw_arrow(ax, 0.47, y_softmax + 0.017, 0.53, y_softmax + 0.017)
    draw_block(ax, 0.53, y_softmax, 0.22, 0.035, 'Soft-Argmax',
               '概率加权质心', '#C8E6C9', '#2E7D32')

    draw_arrow(ax, 0.64, y_softmax, 0.64, y_softmax - 0.03)

    # ======== 输出 ========
    y_out = y_softmax - 0.065
    draw_block(ax, 0.25, y_out, 0.50, 0.035, '输出: 双声源三维物理坐标',
               '(B, 2, 3) → [X₁,Y₁,Z₁], [X₂,Y₂,Z₂]', '#FFCDD2', '#C62828')

    # ======== 整体分区标注 ========
    # 左侧花括号
    ax.text(0.01, 0.72, '空\n间\n特\n征\n提\n取', fontsize=10, fontweight='bold',
            color='#4169E1', va='center', ha='center')
    ax.text(0.01, 0.48, '跨\n面\n板\n融\n合', fontsize=10, fontweight='bold',
            color='#388E3C', va='center', ha='center')
    ax.text(0.01, 0.33, '逆\n场\n重\n构', fontsize=10, fontweight='bold',
            color='#C2185B', va='center', ha='center')
    ax.text(0.01, 0.18, '定\n位', fontsize=10, fontweight='bold',
            color='#C62828', va='center', ha='center')

    # 保存
    out_path = os.path.join('outputs_v2', 'model_architecture_v2.png')
    os.makedirs('outputs_v2', exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print(f"[*] Model architecture saved: {out_path}")


if __name__ == '__main__':
    main()
