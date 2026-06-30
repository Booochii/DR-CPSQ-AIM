import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.image as mpimg
import numpy as np
import os
import scipy.signal

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']  # Support Chinese
plt.rcParams['axes.unicode_minus'] = False

# 1. Setup figure
fig = plt.figure(figsize=(22, 8), facecolor='white')
fig.suptitle('基于穿戴式声学阵列的声源定位系统全流程 (Acoustic Localization Pipeline)', fontsize=24, fontweight='bold', y=0.98)

# 2. Simulated Input Spectrogram
ax1 = plt.axes([0.05, 0.2, 0.25, 0.6])
t = np.linspace(0, 1, 1000)
# Generate a synthetic complex acoustic signal
np.random.seed(42)
sig = np.sin(2 * np.pi * 50 * t) + 0.5 * np.sin(2 * np.pi * 120 * t) + np.random.randn(1000) * 0.5
f, t_spec, Sxx = scipy.signal.spectrogram(sig, fs=1000, nperseg=256)
ax1.pcolormesh(t_spec, f, 10 * np.log10(Sxx), shading='gouraud', cmap='magma')
ax1.set_title('1. 传感器输入: 频域声学特征 (Spectrogram)', fontsize=16, fontweight='bold', pad=15)
ax1.set_xlabel('时间 (Time)', fontsize=12, color='white')
ax1.set_ylabel('频率 (Frequency)', fontsize=12, color='white')
ax1.set_xticks([])
ax1.set_yticks([])

# Add a small mock sensor vest array map on the spectrogram
ax1_sub = fig.add_axes([0.06, 0.65, 0.08, 0.12])
ax1_sub.set_title('48-ch 阵列', fontsize=12, color='white')
ax1_sub.imshow(np.random.rand(6, 4), cmap='Blues')
ax1_sub.axis('off')

# 3. Deep Learning Architecture Box
ax2 = plt.axes([0.35, 0.2, 0.32, 0.6])
ax2.axis('off')
ax2.set_title('2. 深度学习空间定位网络 (DL Architecture)', fontsize=16, fontweight='bold', pad=15)

# Network layers blocks
blocks = [
    {'name': '48通道\n特征输入', 'color': '#E3F2FD', 'edge': '#1565C0'},
    {'name': '空间特征\n(CNN / ViT)', 'color': '#FFF8E1', 'edge': '#F57F17'},
    {'name': '自注意力\n(Attention)', 'color': '#E8F5E9', 'edge': '#2E7D32'},
    {'name': '软回归\n(Soft-Argmax)', 'color': '#F3E5F5', 'edge': '#6A1B9A'},
    {'name': '预测坐标\n(X, Y, Z)', 'color': '#FFEBEE', 'edge': '#C62828'}
]
num_blocks = len(blocks)
x_spacing = 0.8 / (num_blocks - 1)
for i, block in enumerate(blocks):
    x_center = 0.1 + i * x_spacing
    # Draw block
    rect = patches.FancyBboxPatch((x_center - 0.08, 0.2), 0.16, 0.6, 
                                  boxstyle="round,pad=0.02", 
                                  facecolor=block['color'], edgecolor=block['edge'], lw=2, alpha=0.9)
    ax2.add_patch(rect)
    ax2.text(x_center, 0.5, block['name'], ha='center', va='center', fontsize=12, fontweight='bold')
    
    # Draw arrow to next block
    if i < num_blocks - 1:
        ax2.annotate('', xy=(x_center + x_spacing - 0.085, 0.5), xytext=(x_center + 0.085, 0.5),
                     arrowprops=dict(arrowstyle='->', lw=3, color='#555555'))

# 4. Final Output Render
ax3 = plt.axes([0.72, 0.15, 0.25, 0.7])
ax3.axis('off')
ax3.set_title('3. 结果输出: 三维声场重构 (3D Localization)', fontsize=16, fontweight='bold', pad=15)

# Load existing artifact
img_path = r'C:\Users\16660\.gemini\antigravity\brain\3d790318-d6f7-4f87-b8bf-f0c392e6da4e\3d_anatomical_mapped_field_Best_6000Hz.png'
try:
    img = mpimg.imread(img_path)
    ax3.imshow(img)
except Exception as e:
    # If missing, create a mock plot
    ax3.text(0.5, 0.5, "Image Resource Missing", ha='center', va='center')
    ax3.add_patch(patches.Rectangle((0.1, 0.1), 0.8, 0.8, fill=False))

# Draw major arrows connecting the 3 subplots
fig.patches.extend([
    patches.FancyArrowPatch((0.31, 0.5), (0.34, 0.5), transform=fig.transFigure, lw=3, color='#333333', arrowstyle='simple,head_width=15,head_length=15'),
    patches.FancyArrowPatch((0.68, 0.5), (0.71, 0.5), transform=fig.transFigure, lw=3, color='#333333', arrowstyle='simple,head_width=15,head_length=15')
])

# Save
out_dir = r'e:\desktop\sound_vest\outputs'
os.makedirs(out_dir, exist_ok=True)
out_file = os.path.join(out_dir, 'pipeline_visualization.png')
plt.savefig(out_file, dpi=300, bbox_inches='tight')
print(f"Visualization saved to {out_file}")
