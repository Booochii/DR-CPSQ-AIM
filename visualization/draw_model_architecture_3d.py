"""
V2 DualPlanar Acoustic Inverse Model — 3D Architecture Diagram
Publication-quality diagram with 3D cuboid blocks and clear arrows.
Style inspired by PlotNeuralNet / academic CNN architecture diagrams.

Each processing stage is represented as a 3D cuboid block with proper
depth/height/width proportions reflecting tensor dimensions. Blocks are
arranged left-to-right with connecting arrows.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import numpy as np
import os

# ---- Font Setup ----
from matplotlib.font_manager import FontProperties
_FONT_CANDIDATES = [
    'C:/Windows/Fonts/msyh.ttc',
    'C:/Windows/Fonts/simhei.ttf',
]
_CN_FONT = None
for fp in _FONT_CANDIDATES:
    if os.path.exists(fp):
        _CN_FONT = FontProperties(fname=fp)
        break
if _CN_FONT is None:
    _CN_FONT = FontProperties(family='sans-serif')

# ---- Color Palette (Academic, muted tones) ----
BG_COLOR   = '#FFFFFF'
ARROW_COL  = '#444444'

COLORS = {
    'input':       '#5B9BD5',   # soft blue
    'panel':       '#70AD47',   # green
    'cnn':         '#4472C4',   # blue
    'attention':   '#9B59B6',   # purple
    'fusion':      '#ED7D31',   # orange
    'mlp':         '#FFC000',   # gold
    'conv3d':      '#00B0F0',   # cyan
    'softmax':     '#FF6B6B',   # salmon
    'argmax':      '#E74C3C',   # red
    'output':      '#2ECC71',   # green
    'nsrc':        '#F39C12',   # amber
}


def draw_cuboid(ax, x, y, w, h, d, color, alpha=0.85, label=None, sublabel=None,
                dim_text=None, label_pos='top', edge_color=None):
    """
    Draw a 3D-looking cuboid at position (x, y) with width w, height h, depth d.
    Uses isometric-like projection with shading for the top and right faces.
    
    The cuboid is drawn as three visible faces:
    - Front face (full color)
    - Top face (lighter)
    - Right face (slightly darker)
    """
    if edge_color is None:
        edge_color = _darken(color, 0.3)
    
    # Convert hex to RGB
    rgb = _hex_to_rgb(color)
    top_rgb = _lighten_rgb(rgb, 0.3)
    right_rgb = _darken_rgb(rgb, 0.15)
    
    # Isometric offset for depth
    dx = d * 0.5
    dy = d * 0.35
    
    # Front face
    front = plt.Polygon(
        [(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
        facecolor=color, edgecolor=edge_color, linewidth=1.2, alpha=alpha, zorder=3
    )
    ax.add_patch(front)
    
    # Top face
    top = plt.Polygon(
        [(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)],
        facecolor=_rgb_to_hex(top_rgb), edgecolor=edge_color, linewidth=1.2, alpha=alpha, zorder=4
    )
    ax.add_patch(top)
    
    # Right face
    right = plt.Polygon(
        [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
        facecolor=_rgb_to_hex(right_rgb), edgecolor=edge_color, linewidth=1.2, alpha=alpha, zorder=3
    )
    ax.add_patch(right)
    
    # Labels
    cx = x + w / 2
    if label:
        if label_pos == 'top':
            ax.text(cx + dx/2, y + h + dy + 0.2, label,
                    ha='center', va='bottom', fontsize=11, fontweight='bold',
                    color='#222222', fontproperties=_CN_FONT, zorder=10)
        elif label_pos == 'center':
            ax.text(cx, y + h / 2, label,
                    ha='center', va='center', fontsize=10, fontweight='bold',
                    color='white' if _is_dark(color) else '#222222',
                    fontproperties=_CN_FONT, zorder=10)
        elif label_pos == 'bottom':
            ax.text(cx, y - 0.25, label,
                    ha='center', va='top', fontsize=11, fontweight='bold',
                    color='#222222', fontproperties=_CN_FONT, zorder=10)
    
    if sublabel:
        if label_pos == 'top':
            ax.text(cx + dx/2, y + h + dy + 0.05, sublabel,
                    ha='center', va='top', fontsize=8,
                    color='#555555', family='monospace', zorder=10,
                    style='italic')
        elif label_pos == 'bottom':
            ax.text(cx, y - 0.48, sublabel,
                    ha='center', va='top', fontsize=8,
                    color='#555555', family='monospace', zorder=10)
    
    if dim_text:
        ax.text(cx, y - 0.15, dim_text,
                ha='center', va='top', fontsize=7.5,
                color='#777777', family='monospace', zorder=10)
    
    # Return right-center and top-center for arrow connections
    return {
        'right': (x + w + dx, y + h/2 + dy/2),
        'left': (x, y + h/2),
        'top': (cx + dx/2, y + h + dy),
        'bottom': (cx, y),
        'center': (cx + dx/4, y + h/2 + dy/4),
        'right_mid': (x + w + dx/2, y + h/2 + dy/4),
    }


def draw_arrow(ax, start, end, color=ARROW_COL, lw=1.5, style='->', 
               connectionstyle='arc3,rad=0', shrinkA=3, shrinkB=3):
    """Draw a clean arrow between two points."""
    arrow = FancyArrowPatch(
        start, end,
        arrowstyle=style, color=color,
        lw=lw, mutation_scale=14,
        connectionstyle=connectionstyle,
        shrinkA=shrinkA, shrinkB=shrinkB,
        zorder=5
    )
    ax.add_patch(arrow)


def _hex_to_rgb(hex_color):
    h = hex_color.lstrip('#')
    return tuple(int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))

def _rgb_to_hex(rgb):
    return '#{:02x}{:02x}{:02x}'.format(int(rgb[0]*255), int(rgb[1]*255), int(rgb[2]*255))

def _lighten_rgb(rgb, amount):
    return tuple(min(1.0, c + amount) for c in rgb)

def _darken_rgb(rgb, amount):
    return tuple(max(0.0, c - amount) for c in rgb)

def _darken(hex_color, amount):
    return _rgb_to_hex(_darken_rgb(_hex_to_rgb(hex_color), amount))

def _is_dark(hex_color):
    r, g, b = _hex_to_rgb(hex_color)
    return (r * 0.299 + g * 0.587 + b * 0.114) < 0.5


def main():
    fig, ax = plt.subplots(1, 1, figsize=(30, 14), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.set_xlim(-1, 32)
    ax.set_ylim(-4.5, 7.5)
    ax.set_aspect('equal')
    ax.axis('off')
    
    # ============================================================
    # Layout: Left-to-right pipeline
    # ============================================================
    
    # ---- 1. Input Tensor (48 x 7) ----
    p1 = draw_cuboid(ax, 0, 0, 1.0, 3.0, 0.5, COLORS['input'],
                     label='Input', sublabel='(B, 48, 7)',
                     label_pos='top')
    
    # ---- Arrow: split ----
    # Split into Front Panel and Back Panel
    ax.annotate('', xy=(2.3, 2.2), xytext=(p1['right'][0]+0.1, p1['right'][1]+0.3),
                arrowprops=dict(arrowstyle='->', color=ARROW_COL, lw=1.5), zorder=5)
    ax.annotate('', xy=(2.3, 0.8), xytext=(p1['right'][0]+0.1, p1['right'][1]-0.3),
                arrowprops=dict(arrowstyle='->', color=ARROW_COL, lw=1.5), zorder=5)
    ax.text(1.9, 1.5, 'Split\nPanels', ha='center', va='center', fontsize=8,
            color='#666666', fontproperties=_CN_FONT, zorder=10)
    
    # ---- 2. Front/Back Panel (B, 4, 6, 4) ----
    p2a = draw_cuboid(ax, 2.3, 1.6, 0.9, 1.8, 0.6, COLORS['panel'],
                      label='Front Panel', sublabel='(B, 4, 6, 4)',
                      label_pos='top')
    p2b = draw_cuboid(ax, 2.3, -0.8, 0.9, 1.8, 0.6, COLORS['panel'],
                      label='Back Panel', sublabel='(B, 4, 6, 4)',
                      label_pos='bottom')
    
    # ---- Arrow to CNN ----
    draw_arrow(ax, (p2a['right'][0]+0.1, p2a['right'][1]),
               (4.8, 2.5), color=ARROW_COL)
    draw_arrow(ax, (p2b['right'][0]+0.1, p2b['right'][1]),
               (4.8, 0.2), color=ARROW_COL)
    
    # Shared weights annotation
    ax.annotate('Shared\nWeights', xy=(4.2, 1.35), fontsize=8, color='#999999',
                ha='center', va='center', style='italic',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#f0f0f0', 
                         edgecolor='#cccccc', alpha=0.8), zorder=10)
    
    # ---- 3. 2D CNN Encoder (PlanarEncoder) ----
    # Make CNN blocks taller to show spatial feature extraction
    p3a = draw_cuboid(ax, 4.8, 1.2, 1.5, 2.8, 1.0, COLORS['cnn'],
                      label='2D CNN Encoder', sublabel='Conv2d: 4→32→48→64',
                      label_pos='top')
    ax.text(5.55, 1.0, '(B, 64, 6, 4)', ha='center', va='top',
            fontsize=7.5, color='#777777', family='monospace', zorder=10)
    
    p3b = draw_cuboid(ax, 4.8, -1.8, 1.5, 2.8, 1.0, COLORS['cnn'],
                      label='2D CNN Encoder', sublabel='Conv2d: 4→32→48→64',
                      label_pos='bottom')
    ax.text(5.55, -2.0, '(B, 64, 6, 4)', ha='center', va='top',
            fontsize=7.5, color='#777777', family='monospace', zorder=10)
    
    # ---- Arrow to Cross-Attention ----
    draw_arrow(ax, (p3a['right'][0]+0.1, p3a['right'][1]),
               (8.0, 2.0), color=COLORS['attention'], lw=1.8)
    draw_arrow(ax, (p3b['right'][0]+0.1, p3b['right'][1]),
               (8.0, 0.8), color=COLORS['attention'], lw=1.8)
    
    # Cross arrows (showing cross-attention)
    draw_arrow(ax, (p3a['right'][0]+0.1, p3a['right'][1]-0.2),
               (8.0, 0.9), color=COLORS['attention'], lw=1.0, style='->')
    draw_arrow(ax, (p3b['right'][0]+0.1, p3b['right'][1]+0.2),
               (8.0, 1.9), color=COLORS['attention'], lw=1.0, style='->')
    
    # ---- 4. Cross-Panel Attention Fusion ----
    p4 = draw_cuboid(ax, 8.0, 0.0, 2.0, 3.2, 1.2, COLORS['attention'],
                     label='Cross-Panel Attention', sublabel='TransformerDecoder, 4H×2L',
                     label_pos='top')
    ax.text(9.0, -0.2, '(B, 128)', ha='center', va='top',
            fontsize=7.5, color='#777777', family='monospace', zorder=10)
    
    # ---- Arrow: fork to MLP and NumSrc ----
    ax.annotate('', xy=(12.0, 1.6), xytext=(p4['right'][0]+0.1, p4['right'][1]),
                arrowprops=dict(arrowstyle='->', color=ARROW_COL, lw=1.5), zorder=5)
    
    # NumSrc branch (goes down)
    ax.annotate('', xy=(11.5, -1.8), xytext=(p4['right'][0]+0.1, p4['right'][1]-0.5),
                arrowprops=dict(arrowstyle='->', color=COLORS['nsrc'], lw=1.5,
                               connectionstyle='arc3,rad=0.2'), zorder=5)
    
    # ---- NumSrc Head (Branch) ----
    p_nsrc = draw_cuboid(ax, 11.5, -2.8, 1.2, 1.2, 0.4, COLORS['nsrc'],
                         label='NumSrc Head', sublabel='P(dual)',
                         label_pos='bottom')
    ax.text(12.1, -1.6, 'n_src', ha='center', va='top',
            fontsize=8, color=COLORS['nsrc'], fontweight='bold', zorder=10)
    
    # ---- 5. MLP Volume Seed ----
    p5 = draw_cuboid(ax, 12.0, 0.5, 1.6, 2.5, 0.8, COLORS['mlp'],
                     label='MLP Volume Seed', sublabel='Lin: 128→256→2048',
                     label_pos='top')
    ax.text(12.8, 0.3, 'Reshape → (B, 32, 4, 4, 4)', ha='center', va='top',
            fontsize=7, color='#777777', family='monospace', zorder=10)
    
    # ---- Arrow ----
    draw_arrow(ax, (p5['right'][0]+0.1, p5['right'][1]),
               (15.5, p5['right'][1]), color=ARROW_COL)
    
    # ---- 6. 3D ConvTranspose Decoder ----
    # Make this wider/deeper to emphasize 3D volume
    p6 = draw_cuboid(ax, 15.5, -0.2, 2.5, 3.8, 1.8, COLORS['conv3d'],
                     label='3D ConvTranspose Decoder', 
                     sublabel='ConvT3d: 32→16→8→2',
                     label_pos='top')
    ax.text(16.75, -0.4, '(B, 2, 16, 16, 16)', ha='center', va='top',
            fontsize=7.5, color='#777777', family='monospace', zorder=10)
    
    # ---- Arrow: split into 2 channels ----
    ch_split_x = p6['right'][0] + 0.15
    ax.annotate('', xy=(20.5, 3.0), xytext=(ch_split_x, p6['right'][1]+0.3),
                arrowprops=dict(arrowstyle='->', color='#E74C3C', lw=1.5), zorder=5)
    ax.annotate('', xy=(20.5, 0.3), xytext=(ch_split_x, p6['right'][1]-0.3),
                arrowprops=dict(arrowstyle='->', color='#3498DB', lw=1.5), zorder=5)
    ax.text(19.8, 1.7, 'CH0\nCH1', ha='center', va='center', fontsize=9,
            color='#666666', fontproperties=_CN_FONT, zorder=10)
    
    # ---- 7/8. Dual-channel Softmax + Soft-Argmax (Source 1) ----
    p7a = draw_cuboid(ax, 20.5, 2.2, 1.2, 2.0, 0.6, COLORS['softmax'],
                      label='Softmax', sublabel='3D prob volume',
                      label_pos='top')
    
    draw_arrow(ax, (p7a['right'][0]+0.1, p7a['right'][1]),
               (23.0, p7a['right'][1]), color='#E74C3C')
    
    p8a = draw_cuboid(ax, 23.0, 2.2, 1.2, 2.0, 0.6, COLORS['argmax'],
                      label='Soft-Argmax', sublabel='→ (X₁, Y₁, Z₁)',
                      label_pos='top')
    
    # ---- 7/8. Dual-channel Softmax + Soft-Argmax (Source 2) ----
    p7b = draw_cuboid(ax, 20.5, -1.0, 1.2, 2.0, 0.6, COLORS['softmax'],
                      label='Softmax', sublabel='3D prob volume',
                      label_pos='bottom')
    
    draw_arrow(ax, (p7b['right'][0]+0.1, p7b['right'][1]),
               (23.0, p7b['right'][1]), color='#3498DB')
    
    p8b = draw_cuboid(ax, 23.0, -1.0, 1.2, 2.0, 0.6, COLORS['argmax'],
                      label='Soft-Argmax', sublabel='→ (X₂, Y₂, Z₂)',
                      label_pos='bottom')
    
    # ---- Labels for Source 1 & 2 ----
    ax.text(22.0, 5.0, 'Source 1 Channel', ha='center', va='bottom', fontsize=10,
            color='#E74C3C', fontweight='bold', zorder=10,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#FDE8E8',
                     edgecolor='#E74C3C', alpha=0.9))
    ax.text(22.0, -2.8, 'Source 2 Channel', ha='center', va='top', fontsize=10,
            color='#3498DB', fontweight='bold', zorder=10,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#E8F0FD',
                     edgecolor='#3498DB', alpha=0.9))
    
    # ---- Arrow: merge to Coord Mapping ----
    draw_arrow(ax, (p8a['right'][0]+0.1, p8a['right'][1]),
               (25.8, 2.3), color='#E74C3C')
    draw_arrow(ax, (p8b['right'][0]+0.1, p8b['right'][1]),
               (25.8, 1.1), color='#3498DB')
    
    # ---- 9. Coordinate Mapping ----
    p9 = draw_cuboid(ax, 25.8, 0.3, 1.5, 2.8, 0.7, COLORS['output'],
                     label='Coord Mapping',
                     sublabel='[0,1]³ → Physical (cm)',
                     label_pos='top')
    
    # ---- Arrow to Output ----
    draw_arrow(ax, (p9['right'][0]+0.1, p9['right'][1]),
               (29.0, p9['right'][1]), color=ARROW_COL, lw=2.0)
    
    # ---- 10. Final Output ----
    p10 = draw_cuboid(ax, 29.0, 0.5, 1.2, 2.4, 0.5, COLORS['output'],
                      label='Output',
                      sublabel='coords: (B, 2, 3)\nn_src: (B, 1)',
                      label_pos='top')
    
    # ============================================================
    # Title
    # ============================================================
    ax.text(15.5, 7.2, 'DualPlanar Acoustic Inverse Model (V2)',
            ha='center', va='center', fontsize=20, fontweight='bold',
            color='#222222', fontproperties=_CN_FONT, zorder=10)
    ax.text(15.5, 6.6, 'Panel Encoder → Cross-Panel Attention → 3D Volume Reconstruction → Dual Soft-Argmax',
            ha='center', va='center', fontsize=11,
            color='#888888', family='monospace', zorder=10)
    
    # ============================================================
    # Save
    # ============================================================
    out_dir = 'outputs'
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'model_architecture_3d.png')
    fig.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.3,
                facecolor=BG_COLOR, edgecolor='none')
    plt.close()
    print(f"[OK] 3D architecture diagram saved: {out_path}")


if __name__ == '__main__':
    main()
