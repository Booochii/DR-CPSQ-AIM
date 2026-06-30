import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.image as mpimg
import numpy as np
import os

# Set dark theme to match reference
plt.style.use('dark_background')
plt.rcParams['font.family'] = ['sans-serif']
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
bg_color = '#1E1E2E'
panel_bg = '#282A36'

fig = plt.figure(figsize=(24, 18), facecolor=bg_color)
fig.suptitle('Acoustic Source Localization - Full Inference Pipeline & Architecture', 
             fontsize=28, fontweight='bold', color='#FF79C6', y=0.97)

gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.4, wspace=0.3, 
                       height_ratios=[1, 1, 1.2])

# --- Synthetic Data Generation matching model dimensions ---
np.random.seed(42)
raw_input = np.random.randn(48, 7) * 2
raw_input[:, 2:4] += np.sin(np.linspace(0, 4*np.pi, 48))[:, None] * 3

linear_embed = np.random.randn(48, 64)
linear_embed += np.linspace(-1, 1, 48)[:, None] * np.random.randn(64)

transformer_out = np.random.randn(48, 64) * 0.5
transformer_out[10:20, :] += 2.0  # Simulated attention focus

global_pool = transformer_out.mean(axis=0)

vol_seed = np.random.randn(32, 16) # Flattened 4x4 for display
logits = np.random.randn(16, 16) * 2
logits[8:12, 6:10] += 5.0 # Hotspot

softmax = np.exp(logits) / np.sum(np.exp(logits))

# --- Helper function for plotting matrices ---
def plot_matrix(ax, data, title, cmap='viridis'):
    im = ax.imshow(data, aspect='auto', cmap=cmap, interpolation='nearest')
    ax.set_title(title, fontsize=12, fontweight='bold', color='white', pad=10)
    ax.tick_params(axis='both', colors='gray', labelsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

# ROW 1: Early processing
ax0 = fig.add_subplot(gs[0, 0])
plot_matrix(ax0, raw_input, '1: Raw Input\n(48 sensors × 7 features)', 'viridis')
ax0.set_ylabel('Sensor Index', color='gray')

ax1 = fig.add_subplot(gs[0, 1])
plot_matrix(ax1, linear_embed, '2: Linear Embedding\n(48 × 64 d_model)', 'plasma')

ax2 = fig.add_subplot(gs[0, 2])
plot_matrix(ax2, transformer_out, '3: Transformer Encoder\n(Self-Attention Refinement)', 'RdBu_r')

ax3 = fig.add_subplot(gs[0, 3])
ax3.barh(np.arange(64), global_pool, color='#8BE9FD')
ax3.set_title('4: Global Average Pooling\n(48 sensors → 1 vector, dim=64)', fontsize=12, fontweight='bold')
ax3.set_ylim(-1, 64)
ax3.tick_params(axis='both', colors='gray', labelsize=8)

# ROW 2: Decoder & Output
ax4 = fig.add_subplot(gs[1, 0])
plot_matrix(ax4, vol_seed, '5: Volume Seed\n(32ch × 4³, showing 2D slice)', 'magma')

ax5 = fig.add_subplot(gs[1, 1])
plot_matrix(ax5, logits, '6: 3D ConvTranspose Decoder\n(Logits 16³ — Z/Y slice)', 'hot')

ax6 = fig.add_subplot(gs[1, 2])
plot_matrix(ax6, softmax, '7: Softmax Probability\n(P(source) — Z/Y slice)', 'afmhot')

ax7 = fig.add_subplot(gs[1, 3])
ax7.set_facecolor(panel_bg)
labels = ['X', 'Y', 'Z']
preds = [0.35, 0.65, 0.8]
truths = [0.38, 0.60, 0.82]
y_pos = np.arange(len(labels)) * 2

ax7.barh(y_pos + 0.4, preds, height=0.6, color='#50FA7B', label='Predicted')
ax7.barh(y_pos - 0.4, truths, height=0.6, color='#FF5555', label='Ground Truth')
ax7.set_yticks(y_pos)
ax7.set_yticklabels(labels, color='white', fontsize=12, fontweight='bold')
ax7.set_xlim(0, 1)
ax7.set_title('8: Spatial Soft-Argmax\n(Normalized Coordinates)', fontsize=12, fontweight='bold')
ax7.legend(loc='lower right', facecolor=bg_color, edgecolor='none', labelcolor='white')
ax7.tick_params(axis='x', colors='gray')

# ROW 3: Model Architecture (Left) & 3D Lung Heatmap (Right)
ax_arch = fig.add_subplot(gs[2, 0:2])
ax_arch.axis('off')
ax_arch.set_title('Detailed Model Architecture & Data Flow', fontsize=16, fontweight='bold', color='#F1FA8C', pad=20)

# Draw architecture flow
def draw_block(ax, x, y, width, height, text, shape, bg, edge):
    rect = patches.FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.05", 
                                  facecolor=bg, edgecolor=edge, lw=2)
    ax.add_patch(rect)
    ax.text(x + width/2, y + height/2 + 0.05, text, ha='center', va='center', fontsize=12, fontweight='bold', color='black')
    ax.text(x + width/2, y + height/2 - 0.05, shape, ha='center', va='center', fontsize=10, color='#333333')

# Arch layout (vertical flow, curving or snake)
# Col 1
draw_block(ax_arch, 0.05, 0.8, 0.35, 0.15, 'Input (STFT/Mel)', '(B, 48, 7)', '#8BE9FD', '#6272A4')
ax_arch.annotate('', xy=(0.225, 0.78), xytext=(0.225, 0.7), arrowprops=dict(arrowstyle='<-', color='white', lw=2))
draw_block(ax_arch, 0.05, 0.5, 0.35, 0.15, 'Linear Embedding', '(B, 48, 64)', '#50FA7B', '#6272A4')
ax_arch.annotate('', xy=(0.225, 0.48), xytext=(0.225, 0.4), arrowprops=dict(arrowstyle='<-', color='white', lw=2))
draw_block(ax_arch, 0.05, 0.2, 0.35, 0.15, 'Transformer (4 Layers)', '(B, 48, 64)', '#FFB86C', '#6272A4')

# Arrow connecting col 1 to col 2
ax_arch.annotate('', xy=(0.42, 0.275), xytext=(0.5, 0.275), arrowprops=dict(arrowstyle='<-', color='white', lw=2))

# Col 2
draw_block(ax_arch, 0.52, 0.2, 0.4, 0.15, 'Global Avg Pooling', '(B, 64)', '#FF79C6', '#6272A4')
ax_arch.annotate('', xy=(0.72, 0.4), xytext=(0.72, 0.48), arrowprops=dict(arrowstyle='<-', color='white', lw=2))
draw_block(ax_arch, 0.52, 0.5, 0.4, 0.15, 'FC to Volume Seed', '(B, 32, 4, 4, 4)', '#BD93F9', '#6272A4')
ax_arch.annotate('', xy=(0.72, 0.7), xytext=(0.72, 0.78), arrowprops=dict(arrowstyle='<-', color='white', lw=2))
draw_block(ax_arch, 0.52, 0.8, 0.4, 0.15, '3D ConvTranspose Decoder\nSoftmax & Soft-Argmax', 'Output: (X, Y, Z)', '#FF5555', '#6272A4')


ax_lung = fig.add_subplot(gs[2, 2:])
ax_lung.axis('off')
ax_lung.set_title('Final Output: 3D Reconstructed Lung Acoustic Field', fontsize=16, fontweight='bold', color='#F1FA8C', pad=20)

# Load real lung heatmap image
img_path = r'C:\Users\16660\.gemini\antigravity\brain\3d790318-d6f7-4f87-b8bf-f0c392e6da4e\3d_anatomical_mapped_field_Best_6000Hz.png'
try:
    img = mpimg.imread(img_path)
    ax_lung.imshow(img)
except Exception as e:
    ax_lung.text(0.5, 0.5, "Heatmap Image Not Found", ha='center', va='center', color='red', fontsize=14)
    ax_lung.add_patch(patches.Rectangle((0, 0), 1, 1, fill=False, edgecolor='red', transform=ax_lung.transAxes))

# Setup directories and save
out_dir = r'e:\desktop\sound_vest\outputs'
os.makedirs(out_dir, exist_ok=True)
out_file = os.path.join(out_dir, 'detailed_pipeline_reference.png')

# Set facecolor for entire fig again to ensure saving with dark bg
fig.patch.set_facecolor(bg_color)
plt.savefig(out_file, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor(), edgecolor='none')
print(f"Visualization saved to {out_file}")
