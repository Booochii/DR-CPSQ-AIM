"""
V2 整体处理过程图
从体表数据 → 模型处理 → 肺部声场重构 → 定位点
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import os

for font in ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']:
    try:
        matplotlib.rcParams['font.sans-serif'] = [font]
        break
    except:
        pass
matplotlib.rcParams['axes.unicode_minus'] = False


def draw_box(ax, x, y, w, h, text, sub='', fc='#E3F2FD', ec='#1565C0', fs=11):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015",
                         facecolor=fc, edgecolor=ec, linewidth=2, alpha=0.9)
    ax.add_patch(box)
    if sub:
        ax.text(x+w/2, y+h*0.62, text, ha='center', va='center', fontsize=fs, fontweight='bold')
        ax.text(x+w/2, y+h*0.28, sub, ha='center', va='center', fontsize=fs-3, color='#555')
    else:
        ax.text(x+w/2, y+h/2, text, ha='center', va='center', fontsize=fs, fontweight='bold')


def arrow_down(ax, x, y1, y2, text=''):
    ax.annotate('', xy=(x, y2), xytext=(x, y1),
                arrowprops=dict(arrowstyle='->', color='#333', lw=2))
    if text:
        ax.text(x+0.02, (y1+y2)/2, text, fontsize=8, color='#666', va='center')


def arrow_right(ax, x1, x2, y, text=''):
    ax.annotate('', xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle='->', color='#333', lw=2))
    if text:
        ax.text((x1+x2)/2, y+0.015, text, fontsize=8, color='#666', ha='center')


def main():
    fig, ax = plt.subplots(figsize=(20, 12))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    fig.patch.set_facecolor('#FAFAF8')

    # ===== 标题 =====
    ax.text(0.5, 0.97, '体表声压数据 → 深度学习逆推 → 肺部声场重构 → 声源定位',
            ha='center', fontsize=18, fontweight='bold', color='#1a1a1a')
    ax.text(0.5, 0.94, 'End-to-End Pipeline: Surface Acoustic Data → Inverse Reconstruction → Source Localization',
            ha='center', fontsize=10, color='#888', style='italic')

    # ===== PHASE 1: 数据采集与预处理 =====
    phase1_y = 0.83
    # 阶段标签
    ax.text(0.02, phase1_y+0.02, 'Phase 1', fontsize=12, fontweight='bold', color='#1565C0',
            bbox=dict(boxstyle='round', fc='#E3F2FD', ec='#1565C0', pad=0.3))

    draw_box(ax, 0.10, phase1_y, 0.17, 0.06,
             'COMSOL 仿真数据', '肺内声源 → 体表声压',
             '#FFF3E0', '#E65100')

    arrow_right(ax, 0.27, 0.30, phase1_y+0.03)

    draw_box(ax, 0.30, phase1_y, 0.17, 0.06,
             '48通道传感器', '前胸24 + 后背24',
             '#FFF3E0', '#E65100')

    arrow_right(ax, 0.47, 0.50, phase1_y+0.03)

    draw_box(ax, 0.50, phase1_y, 0.17, 0.06,
             '特征提取', 'Real, Imag, Abs, Phase',
             '#FFF3E0', '#E65100')

    arrow_right(ax, 0.67, 0.70, phase1_y+0.03)

    draw_box(ax, 0.70, phase1_y, 0.17, 0.06,
             'StandardScaler', '归一化 (防数据泄露)',
             '#FFF3E0', '#E65100')

    # 输出标注
    ax.text(0.90, phase1_y+0.03, '→ (B, 48, 7)', fontsize=9, color='#E65100',
            fontweight='bold', va='center')

    # ===== 大箭头到Phase 2 =====
    arrow_down(ax, 0.50, phase1_y, phase1_y-0.06)

    # ===== PHASE 2: 模型核心 =====
    phase2_y = 0.35
    phase2_h = 0.42

    # 大框
    model_box = FancyBboxPatch((0.05, phase2_y), 0.90, phase2_h,
                                boxstyle="round,pad=0.02",
                                facecolor='#F5F5F5', edgecolor='#333', linewidth=2.5)
    ax.add_patch(model_box)
    ax.text(0.50, phase2_y+phase2_h-0.02, '深度学习模型: DualPlanarAcousticInverseModel',
            ha='center', fontsize=14, fontweight='bold', color='#333')
    ax.text(0.50, phase2_y+phase2_h-0.05, '仿照 Volumetric ECGI 逆问题框架 — 从体表逆推肺内',
            ha='center', fontsize=9, color='#888', style='italic')

    # Step A: 面板分离
    sa_y = phase2_y + phase2_h - 0.14
    draw_box(ax, 0.35, sa_y, 0.30, 0.05,
             '① 面板分离', '按 Sensor_Y 符号分为前胸/后背',
             '#E8EAF6', '#283593', 10)

    # 分叉
    arrow_down(ax, 0.42, sa_y, sa_y-0.02)
    arrow_down(ax, 0.58, sa_y, sa_y-0.02)

    # 两个面板
    sb_y = sa_y - 0.07
    draw_box(ax, 0.10, sb_y, 0.28, 0.05,
             '前胸 6×4 声压图', '(B, 4, 6, 4)',
             '#E3F2FD', '#1565C0', 10)
    draw_box(ax, 0.62, sb_y, 0.28, 0.05,
             '后背 6×4 声压图', '(B, 4, 6, 4)',
             '#E8F5E9', '#2E7D32', 10)

    # 标注: 坐标→位置
    ax.text(0.50, sb_y+0.025, '空间信息由\n网格位置编码',
            ha='center', va='center', fontsize=8, color='#888',
            bbox=dict(boxstyle='round', fc='#FFFFF0', ec='#CCC', alpha=0.8))

    # Step B: 2D CNN
    arrow_down(ax, 0.24, sb_y, sb_y-0.02)
    arrow_down(ax, 0.76, sb_y, sb_y-0.02)

    sc_y = sb_y - 0.07
    draw_box(ax, 0.10, sc_y, 0.28, 0.05,
             '② 2D CNN 编码', 'Conv2d×3 → (B, 64, 6, 4)',
             '#FFF8E1', '#F57F17', 10)
    draw_box(ax, 0.62, sc_y, 0.28, 0.05,
             '② 2D CNN 编码', 'Conv2d×3 → (B, 64, 6, 4)',
             '#FFF8E1', '#F57F17', 10)

    # 共享权重
    ax.annotate('', xy=(0.58, sc_y+0.025), xytext=(0.42, sc_y+0.025),
                arrowprops=dict(arrowstyle='<->', color='#E74C3C', lw=2, ls='dashed'))
    ax.text(0.50, sc_y+0.04, '共享权重', ha='center', fontsize=9,
            color='#E74C3C', fontweight='bold')

    # Step C: Cross-Attention
    arrow_down(ax, 0.24, sc_y, sc_y-0.03)
    arrow_down(ax, 0.76, sc_y, sc_y-0.03)

    sd_y = sc_y - 0.08
    draw_box(ax, 0.20, sd_y, 0.60, 0.05,
             '③ 跨面板交叉注意力融合 (Cross-Panel Attention)',
             '前胸Q查后背KV + 后背Q查前胸KV → 全局池化 → (B, 128)',
             '#E8F5E9', '#1B5E20', 10)

    # Step D: 3D Reconstruction
    arrow_down(ax, 0.50, sd_y, sd_y-0.02)

    se_y = sd_y - 0.07
    draw_box(ax, 0.20, se_y, 0.60, 0.05,
             '④ 3D 声场重构 (逆传递函数)',
             'MLP → Reshape(32,4³) → ConvTranspose3d ×2 → (B, 2, 16³)',
             '#FCE4EC', '#880E4F', 10)

    # 注解: 物理意义
    ax.text(0.83, se_y+0.025, '= 重构的\n肺部声场',
            ha='center', fontsize=8, fontweight='bold', color='#880E4F',
            bbox=dict(boxstyle='round', fc='#FCE4EC', ec='#880E4F', pad=0.3))

    # ===== 大箭头到Phase 3 =====
    arrow_down(ax, 0.50, phase2_y, phase2_y-0.04)

    # ===== PHASE 3: 输出 =====
    phase3_y = 0.10
    ax.text(0.02, phase3_y+0.16, 'Phase 3', fontsize=12, fontweight='bold', color='#C62828',
            bbox=dict(boxstyle='round', fc='#FFEBEE', ec='#C62828', pad=0.3))

    # Softmax + Soft-Argmax
    draw_box(ax, 0.10, phase3_y+0.10, 0.18, 0.06,
             '⑤ Softmax', '16³体素概率化',
             '#C8E6C9', '#2E7D32', 10)

    arrow_right(ax, 0.28, 0.32, phase3_y+0.13)

    draw_box(ax, 0.32, phase3_y+0.10, 0.18, 0.06,
             '⑥ Soft-Argmax', '概率加权质心',
             '#C8E6C9', '#2E7D32', 10)

    arrow_right(ax, 0.50, 0.54, phase3_y+0.13)

    draw_box(ax, 0.54, phase3_y+0.10, 0.20, 0.06,
             '三维物理坐标', '(X, Y, Z) cm',
             '#FFCDD2', '#C62828', 11)

    arrow_right(ax, 0.74, 0.78, phase3_y+0.13)

    draw_box(ax, 0.78, phase3_y+0.10, 0.18, 0.06,
             '肺部热力图', '3D可视化重构',
             '#E1BEE7', '#6A1B9A', 10)

    # 最终结果标注
    ax.text(0.50, phase3_y+0.02, '测试集平均定位误差: 0.08 cm (V1: 1.74 cm → V2: 0.08 cm, 提升21.7×)',
            ha='center', fontsize=12, fontweight='bold', color='#C62828',
            bbox=dict(boxstyle='round,pad=0.5', fc='#FFF9C4', ec='#F57F17', lw=2))

    # 保存
    out_path = os.path.join('outputs_v2', 'pipeline_overview_v2.png')
    os.makedirs('outputs_v2', exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print(f"[*] Pipeline overview saved: {out_path}")


if __name__ == '__main__':
    main()
