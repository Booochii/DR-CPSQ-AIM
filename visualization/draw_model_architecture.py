"""
详细模型架构图 — 用于学术展示
生成一张高质量、专业的 MultiSourceLocalizationModel 架构图，
展示从输入到输出的完整数据流和维度变化。
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as pe
from matplotlib.font_manager import FontProperties
import numpy as np
import os

# ---- 字体配置: 显式加载支持中文的字体 ----
# 尝试多种字体路径
_FONT_CANDIDATES = [
    'C:/Windows/Fonts/msyh.ttc',     # Microsoft YaHei
    'C:/Windows/Fonts/simhei.ttf',   # SimHei
    'C:/Windows/Fonts/simsun.ttc',   # SimSun
]
_CN_FONT = None
for fp in _FONT_CANDIDATES:
    if os.path.exists(fp):
        _CN_FONT = FontProperties(fname=fp)
        break
if _CN_FONT is None:
    _CN_FONT = FontProperties(family='sans-serif')

def _cn(**kwargs):
    """返回带中文字体的 fontproperties 参数"""
    return {**kwargs, 'fontproperties': _CN_FONT}

# Monospace 英文字体 (用于代码/维度标注)
_MONO_FONT = FontProperties(family='monospace')
def _mono(**kwargs):
    return {**kwargs, 'fontproperties': _MONO_FONT}

# ---- 全局配色 ----
BG_COLOR = '#0F1923'
PANEL_BG = '#1A2332'
TEXT_WHITE = '#E8ECF1'
TEXT_MUTED = '#8899AA'
ACCENT_RED = '#FF4D6A'
ACCENT_BLUE = '#4DC9F6'
ACCENT_GREEN = '#4ADE80'
ACCENT_PURPLE = '#A78BFA'
ACCENT_ORANGE = '#FB923C'
ACCENT_YELLOW = '#FBBF24'
ACCENT_PINK = '#F472B6'
ACCENT_TEAL = '#2DD4BF'

# 模块配色表
BLOCK_COLORS = {
    'input':        ('#1E3A5F', '#4DC9F6', ACCENT_BLUE),
    'embed':        ('#1E3A4F', '#38BDF8', '#38BDF8'),
    'transformer':  ('#2D1B4E', '#A78BFA', ACCENT_PURPLE),
    'pool':         ('#1B3D2F', '#4ADE80', ACCENT_GREEN),
    'nsrc':         ('#3D2B1B', '#FB923C', ACCENT_ORANGE),
    'mlp':          ('#3D1B2B', '#F472B6', ACCENT_PINK),
    'conv3d':       ('#1B2D3D', '#2DD4BF', ACCENT_TEAL),
    'softmax':      ('#3D3B1B', '#FBBF24', ACCENT_YELLOW),
    'argmax':       ('#3D1B1B', '#FF4D6A', ACCENT_RED),
    'output':       ('#1B3D1B', '#4ADE80', ACCENT_GREEN),
}


def draw_block(ax, x, y, w, h, label, sublabel, shape_text, color_key,
               rounded=True, fontsize=11, sublabel_size=8.5):
    """绘制一个带渐变效果的架构模块"""
    bg, border, text_col = BLOCK_COLORS[color_key]

    style = "round,pad=0.015" if rounded else "square,pad=0"
    rect = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle=style,
        facecolor=bg, edgecolor=border, linewidth=2.0, alpha=0.92
    )
    ax.add_patch(rect)

    # 主标签 (中文)
    ax.text(x + w / 2, y + h * 0.62, label,
            ha='center', va='center', fontsize=fontsize, fontweight='bold',
            color=text_col, **_cn(),
            path_effects=[pe.withStroke(linewidth=0.5, foreground=BG_COLOR)])

    # 子标签 (英文代码为主)
    if sublabel:
        ax.text(x + w / 2, y + h * 0.38, sublabel,
                ha='center', va='center', fontsize=sublabel_size,
                color=TEXT_MUTED, style='italic', **_cn())

    # 维度标注 (纯英文)
    if shape_text:
        ax.text(x + w / 2, y + h * 0.15, shape_text,
                ha='center', va='center', fontsize=8,
                color=border, **_mono(),
                bbox=dict(facecolor=BG_COLOR, edgecolor=border,
                          alpha=0.7, pad=1.5, boxstyle='round,pad=0.15'))


def draw_arrow(ax, start, end, color=TEXT_MUTED, style='->', lw=1.8,
               connectionstyle='arc3,rad=0'):
    ax.annotate('', xy=end, xytext=start,
                arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                                connectionstyle=connectionstyle))


def draw_arrow_with_label(ax, start, end, label, color=TEXT_MUTED, lw=1.8,
                          connectionstyle='arc3,rad=0', label_offset=(0, 0)):
    draw_arrow(ax, start, end, color, lw=lw, connectionstyle=connectionstyle)
    mid_x = (start[0] + end[0]) / 2 + label_offset[0]
    mid_y = (start[1] + end[1]) / 2 + label_offset[1]
    ax.text(mid_x, mid_y, label, ha='center', va='center',
            fontsize=7.5, color=color, **_cn(),
            bbox=dict(facecolor=BG_COLOR, alpha=0.85, pad=1,
                      edgecolor='none'))


def main():
    fig, ax = plt.subplots(1, 1, figsize=(22, 28), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 18)
    ax.set_aspect('equal')
    ax.axis('off')

    # ===== 标题 =====
    ax.text(5, 17.5, 'MultiSourceLocalizationModel',
            ha='center', va='center', fontsize=24, fontweight='bold',
            color=ACCENT_RED, **_mono(),
            path_effects=[pe.withStroke(linewidth=1, foreground='#330011')])
    ax.text(5, 17.1, 'Transformer Encoder + 3D Voxel Decoder + Dual-Head Soft-Argmax',
            ha='center', va='center', fontsize=12, color=TEXT_MUTED, **_mono())

    # ===== 主干模块 (自上而下) =====
    bw = 4.0
    bh = 0.85
    cx = 5.0
    x0 = cx - bw / 2

    # --- 1. Input ---
    y_input = 16.0
    draw_block(ax, x0, y_input, bw, bh,
               '① Raw Input',
               '48 sensors x 7 features',
               '(B, 48, 7)',
               'input')

    # 输入特征展开说明
    feat_labels = [
        ('Sensor X,Y,Z', 'Spatial coordinates', ACCENT_BLUE),
        ('Real, Imag', 'Complex spectrum (phase info)', ACCENT_PURPLE),
        ('Abs', 'Amplitude (pressure)', ACCENT_GREEN),
        ('Phase', 'Phase angle (time delay)', ACCENT_ORANGE),
    ]
    for i, (fl, fd, fc) in enumerate(feat_labels):
        fx = 0.3
        fy = y_input + 0.7 - i * 0.22
        ax.text(fx, fy, f'  {fl}', fontsize=8, color=fc, **_mono())
        ax.text(fx + 1.8, fy, fd, fontsize=7.5, color=TEXT_MUTED, **_mono())

    # --- 2. Linear Embedding ---
    y_embed = 14.8
    draw_arrow_with_label(ax, (cx, y_input), (cx, y_embed + bh),
                          '7 -> 64 dim projection', ACCENT_BLUE)
    draw_block(ax, x0, y_embed, bw, bh,
               '② Linear Embedding',
               'nn.Linear(7, 64)',
               '(B, 48, 64)',
               'embed')

    # --- 3. Transformer Encoder ---
    y_tf = 13.3
    draw_arrow_with_label(ax, (cx, y_embed), (cx, y_tf + bh),
                          'Sensor sequence input', ACCENT_PURPLE)

    tf_h = 1.3
    draw_block(ax, x0 - 0.3, y_tf - 0.2, bw + 0.6, tf_h + 0.2,
               '③ Transformer Encoder',
               '',
               '(B, 48, 64)',
               'transformer', fontsize=13)

    # Transformer 内部细节 (纯英文用 mono)
    tf_details = [
        '4 x TransformerEncoderLayer',
        '8-head Multi-Head Self-Attention',
        'FFN: d_model x 4 = 256, GELU',
        'Dropout = 0.1',
    ]
    for i, detail in enumerate(tf_details):
        ax.text(cx + 2.8, y_tf + tf_h - 0.15 - i * 0.23, detail,
                fontsize=7.5, color=ACCENT_PURPLE, **_mono(), alpha=0.85)

    # Attention 公式框
    attn_x, attn_y = 7.2, y_tf + 0.15
    attn_rect = patches.FancyBboxPatch(
        (attn_x, attn_y), 2.5, 0.65, boxstyle="round,pad=0.02",
        facecolor='#1E1040', edgecolor=ACCENT_PURPLE, lw=1.2, alpha=0.8
    )
    ax.add_patch(attn_rect)
    ax.text(attn_x + 1.25, attn_y + 0.45, 'Self-Attention Core',
            ha='center', fontsize=8, fontweight='bold', color=ACCENT_PURPLE, **_mono())
    ax.text(attn_x + 1.25, attn_y + 0.2,
            'Attn(Q,K,V) = softmax(QK^T/sqrt(d))V',
            ha='center', fontsize=8, color=TEXT_MUTED, **_mono())
    draw_arrow(ax, (x0 + bw + 0.3, y_tf + tf_h / 2), (attn_x, attn_y + 0.33),
               color=ACCENT_PURPLE, lw=1.2, style='->', connectionstyle='arc3,rad=-0.1')

    # --- 4. Global Average Pooling ---
    y_pool = 11.7
    draw_arrow_with_label(ax, (cx, y_tf - 0.2), (cx, y_pool + bh),
                          '48 sensors -> 1 global vector', ACCENT_GREEN)
    draw_block(ax, x0, y_pool, bw, bh,
               '④ Global Average Pooling',
               'encoded.mean(dim=1)',
               '(B, 64)',
               'pool')

    # ===== 分支 =====
    y_branch = y_pool - 0.15

    # --- 分支: 声源数预测头 (右侧) ---
    nsrc_x = 7.0
    nsrc_y = 11.0
    nsrc_w = 2.6
    draw_arrow(ax, (cx + bw / 2, y_pool + bh * 0.4),
               (nsrc_x, nsrc_y + 0.7),
               color=ACCENT_ORANGE, lw=1.5,
               connectionstyle='arc3,rad=-0.3')
    ax.text(7.3, 11.85, 'Branch: Source Count', fontsize=8, color=ACCENT_ORANGE, **_mono())

    draw_block(ax, nsrc_x, nsrc_y, nsrc_w, 0.75,
               'Num Sources Head',
               'Linear(64->32)->ReLU->Linear(32->1)',
               'P(dual) in [0,1]',
               'nsrc', fontsize=10)

    # --- 5. MLP to Volume ---
    y_mlp = 10.2
    draw_arrow_with_label(ax, (cx, y_branch), (cx, y_mlp + bh),
                          '64 -> 128 -> 2048', ACCENT_PINK)
    draw_block(ax, x0, y_mlp, bw, bh,
               '⑤ MLP Volume Seed',
               'Linear(64->128)->ReLU->Linear(128->2048)->Reshape',
               '(B, 64) -> (B, 32, 4, 4, 4)',
               'mlp')

    # Reshape 说明框
    rs_x, rs_y = 0.2, y_mlp + 0.05
    rs_rect = patches.FancyBboxPatch(
        (rs_x, rs_y), 2.6, 0.55, boxstyle="round,pad=0.02",
        facecolor='#2D1020', edgecolor=ACCENT_PINK, lw=1, alpha=0.8
    )
    ax.add_patch(rs_rect)
    ax.text(rs_x + 1.3, rs_y + 0.38, 'KEY DIMENSION LEAP', ha='center',
            fontsize=8, fontweight='bold', color=ACCENT_PINK, **_mono())
    ax.text(rs_x + 1.3, rs_y + 0.15,
            '1D vector -> 3D voxel space',
            ha='center', fontsize=7.5, color=TEXT_MUTED, **_mono())
    draw_arrow(ax, (rs_x + 2.6, rs_y + 0.28), (x0, y_mlp + bh * 0.4),
               color=ACCENT_PINK, lw=1, connectionstyle='arc3,rad=0.1')

    # --- 6. 3D ConvTranspose Decoder ---
    y_conv = 8.7
    draw_arrow_with_label(ax, (cx, y_mlp), (cx, y_conv + bh + 0.2),
                          '3D spatial upsampling', ACCENT_TEAL)

    conv_h = 1.5
    bg_conv, border_conv, _ = BLOCK_COLORS['conv3d']
    conv_rect = patches.FancyBboxPatch(
        (x0 - 0.3, y_conv - 0.1), bw + 0.6, conv_h + 0.1,
        boxstyle="round,pad=0.015",
        facecolor=bg_conv, edgecolor=border_conv, linewidth=2, alpha=0.92
    )
    ax.add_patch(conv_rect)
    ax.text(cx, y_conv + conv_h - 0.15,
            '⑥ 3D ConvTranspose Decoder',
            ha='center', fontsize=12, fontweight='bold', color=ACCENT_TEAL, **_cn())

    conv_layers = [
        ('ConvTranspose3d(32->16, k=2, s=2)', '(B, 16, 8, 8, 8)', 0.85),
        ('BatchNorm3d(16) + ReLU', '', 0.60),
        ('ConvTranspose3d(16->2, k=2, s=2)', '(B, 2, 16, 16, 16)', 0.35),
    ]
    for text, shape, rel_y in conv_layers:
        y_pos = y_conv + conv_h * rel_y
        ax.text(cx - 0.5, y_pos, text, ha='center', fontsize=9,
                color=ACCENT_TEAL, **_mono())
        if shape:
            ax.text(cx + 2.5, y_pos, shape, ha='center', fontsize=8,
                    color=TEXT_MUTED, **_mono(),
                    bbox=dict(facecolor=BG_COLOR, edgecolor=ACCENT_TEAL,
                              alpha=0.5, pad=1, boxstyle='round,pad=0.1'))

    # 双通道说明
    ch_x, ch_y = 7.3, y_conv + 0.15
    ch_rect = patches.FancyBboxPatch(
        (ch_x, ch_y), 2.4, 0.7, boxstyle="round,pad=0.02",
        facecolor='#0F2020', edgecolor=ACCENT_TEAL, lw=1, alpha=0.8
    )
    ax.add_patch(ch_rect)
    ax.text(ch_x + 1.2, ch_y + 0.52, '2-Channel Output', ha='center',
            fontsize=8, fontweight='bold', color=ACCENT_TEAL, **_mono())
    ax.text(ch_x + 1.2, ch_y + 0.3, 'CH0 -> Source 1', ha='center',
            fontsize=7.5, color=ACCENT_RED, **_mono())
    ax.text(ch_x + 1.2, ch_y + 0.12, 'CH1 -> Source 2', ha='center',
            fontsize=7.5, color=ACCENT_BLUE, **_mono())
    draw_arrow(ax, (x0 + bw + 0.3, y_conv + conv_h * 0.35), (ch_x, ch_y + 0.35),
               color=ACCENT_TEAL, lw=1, connectionstyle='arc3,rad=0.1')

    # ===== 双通道并行处理 =====
    y_split = y_conv - 0.3

    ch1_x = 1.5
    ch1_w = 3.2
    ch2_x = 5.5
    ch2_w = 3.2

    # 分叉箭头
    draw_arrow(ax, (cx - 0.8, y_conv - 0.1), (ch1_x + ch1_w / 2, y_split - 0.05),
               color=ACCENT_RED, lw=1.5, connectionstyle='arc3,rad=0.15')
    draw_arrow(ax, (cx + 0.8, y_conv - 0.1), (ch2_x + ch2_w / 2, y_split - 0.05),
               color=ACCENT_BLUE, lw=1.5, connectionstyle='arc3,rad=-0.15')

    ax.text(ch1_x + ch1_w / 2, y_split + 0.05, 'Channel 0',
            ha='center', fontsize=8, color=ACCENT_RED, fontweight='bold', **_mono())
    ax.text(ch2_x + ch2_w / 2, y_split + 0.05, 'Channel 1',
            ha='center', fontsize=8, color=ACCENT_BLUE, fontweight='bold', **_mono())

    # --- 7. Softmax ---
    y_sm = 6.6
    draw_block(ax, ch1_x, y_sm, ch1_w, 0.75,
               '⑦ Softmax',
               'P(source1|voxel)',
               '(B, 16, 16, 16) -> prob',
               'softmax', fontsize=10)
    draw_block(ax, ch2_x, y_sm, ch2_w, 0.75,
               '⑦ Softmax',
               'P(source2|voxel)',
               '(B, 16, 16, 16) -> prob',
               'softmax', fontsize=10)

    draw_arrow(ax, (ch1_x + ch1_w / 2, y_split - 0.1), (ch1_x + ch1_w / 2, y_sm + 0.75),
               ACCENT_RED, lw=1.5)
    draw_arrow(ax, (ch2_x + ch2_w / 2, y_split - 0.1), (ch2_x + ch2_w / 2, y_sm + 0.75),
               ACCENT_BLUE, lw=1.5)

    # --- 8. Soft-Argmax ---
    y_sa = 5.4
    draw_block(ax, ch1_x, y_sa, ch1_w, 0.75,
               '⑧ Soft-Argmax',
               'coord1 = Sum(P * grid_pos)',
               '-> (X1, Y1, Z1) norm',
               'argmax', fontsize=10)
    draw_block(ax, ch2_x, y_sa, ch2_w, 0.75,
               '⑧ Soft-Argmax',
               'coord2 = Sum(P * grid_pos)',
               '-> (X2, Y2, Z2) norm',
               'argmax', fontsize=10)

    draw_arrow(ax, (ch1_x + ch1_w / 2, y_sm), (ch1_x + ch1_w / 2, y_sa + 0.75),
               ACCENT_RED, lw=1.5)
    draw_arrow(ax, (ch2_x + ch2_w / 2, y_sm), (ch2_x + ch2_w / 2, y_sa + 0.75),
               ACCENT_BLUE, lw=1.5)

    # --- 9. Coordinate Mapping ---
    y_map = 4.0
    draw_block(ax, x0 - 0.5, y_map, bw + 1.0, 0.85,
               '⑨ Coordinate Mapping',
               'norm_coord * (padded_max - padded_min) + padded_min',
               '[0,1]^3 -> Physical coords (cm)',
               'output', fontsize=11)

    draw_arrow(ax, (ch1_x + ch1_w / 2, y_sa), (cx - 0.5, y_map + 0.85),
               ACCENT_RED, lw=1.5, connectionstyle='arc3,rad=0.15')
    draw_arrow(ax, (ch2_x + ch2_w / 2, y_sa), (cx + 0.5, y_map + 0.85),
               ACCENT_BLUE, lw=1.5, connectionstyle='arc3,rad=-0.15')

    # --- 10. Final Output ---
    y_out = 2.8
    out_w = 5.5
    out_x = cx - out_w / 2
    draw_block(ax, out_x, y_out, out_w, 0.85,
               '⑩ Final Output',
               '',
               '',
               'output', fontsize=13)
    draw_arrow(ax, (cx, y_map), (cx, y_out + 0.85),
               ACCENT_GREEN, lw=2)

    ax.text(cx, y_out + 0.35,
            'coords: (B, 2, 3) -- Two source 3D coords (cm)',
            ha='center', fontsize=9, color=ACCENT_GREEN, **_mono())
    ax.text(cx, y_out + 0.12,
            'n_src_logit: (B, 1) -- Dual-source probability',
            ha='center', fontsize=9, color=ACCENT_ORANGE, **_mono())

    # ===== 左侧面板: 超参数 =====
    hp_x, hp_y = 0.15, 2.5
    hp_rect = patches.FancyBboxPatch(
        (hp_x, hp_y), 2.5, 2.2, boxstyle="round,pad=0.03",
        facecolor='#111820', edgecolor=TEXT_MUTED, lw=1.2, alpha=0.85
    )
    ax.add_patch(hp_rect)
    ax.text(hp_x + 1.25, hp_y + 2.0, 'Hyperparameters', ha='center',
            fontsize=10, fontweight='bold', color=TEXT_WHITE, **_mono())

    params = [
        ('input_dim', '7'),
        ('d_model', '64'),
        ('nhead', '8'),
        ('num_layers', '4'),
        ('num_sensors', '48'),
        ('grid_size', '16'),
        ('FFN dim', '256'),
        ('dropout', '0.1'),
        ('activation', 'GELU'),
    ]
    for i, (k, v) in enumerate(params):
        ax.text(hp_x + 0.15, hp_y + 1.7 - i * 0.19, f'{k}:',
                fontsize=7.5, color=TEXT_MUTED, **_mono())
        ax.text(hp_x + 1.5, hp_y + 1.7 - i * 0.19, v,
                fontsize=7.5, color=ACCENT_BLUE, fontweight='bold', **_mono())

    # ===== 右侧面板: 设计理念 =====
    stat_x, stat_y = 7.6, 2.5
    stat_rect = patches.FancyBboxPatch(
        (stat_x, stat_y), 2.2, 2.2, boxstyle="round,pad=0.03",
        facecolor='#111820', edgecolor=TEXT_MUTED, lw=1.2, alpha=0.85
    )
    ax.add_patch(stat_rect)
    ax.text(stat_x + 1.1, stat_y + 2.0, 'Key Design Ideas', ha='center',
            fontsize=10, fontweight='bold', color=TEXT_WHITE, **_mono())

    ideas = [
        ('Transformer captures cross-', TEXT_MUTED),
        ('sensor TDOA + ILD patterns', TEXT_MUTED),
        ('', TEXT_MUTED),
        ('3D ConvTranspose achieves', TEXT_MUTED),
        ('1D -> 3D dimension leap', TEXT_MUTED),
        ('', TEXT_MUTED),
        ('Soft-Argmax enables sub-', TEXT_MUTED),
        ('voxel precision localization', TEXT_MUTED),
        ('', TEXT_MUTED),
        ('Dual-channel parallel decode', TEXT_MUTED),
        ('supports 1~2 simultaneous', TEXT_MUTED),
        ('source localization', TEXT_MUTED),
    ]
    for i, (line, col) in enumerate(ideas):
        ax.text(stat_x + 0.1, stat_y + 1.72 - i * 0.14, line,
                fontsize=6.5, color=col, **_mono())

    # ===== 保存 =====
    out_dir = 'outputs'
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'model_architecture_detailed.png')
    fig.savefig(out_path, dpi=250, bbox_inches='tight',
                facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    print(f"[OK] Model architecture diagram saved: {out_path}")


if __name__ == '__main__':
    main()
