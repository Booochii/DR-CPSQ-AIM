"""
V2 模型：双平面声学逆场重构模型
DualPlanarAcousticInverseModel

核心思路：仿照 Volumetric ECGI 的逆问题框架，
从体表传感器阵列的 2D 声压分布逆推出肺部 3D 声场，
再从重构声场中提取声源坐标。

关键改进：
1. 将 48 传感器按前胸/后背分为两个 6×4 的 2D 阵列
2. 用 2D CNN 提取每个面板的空间特征（捕获声压梯度）
3. 跨面板注意力融合（利用前后声压比推断深度）
4. 3D 转置卷积重构肺部声场（学习逆传递函数）
5. Soft-Argmax 从重构声场提取精确坐标
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class PlanarEncoder(nn.Module):
    """
    2D CNN 编码器：将一个面板的 (B, C_in, 6, 4) 声压图
    编码为 (B, feat_dim, 6, 4) 的空间特征图。

    使用 3×3 卷积捕获相邻传感器间的声压梯度——
    这是声源定位的核心物理线索（TDOA 和 ILD 的空间表达）。
    """

    def __init__(self, in_channels=4, feat_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            # Layer 1: 捕获局部声压差
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),

            # Layer 2: 更大感受野，跨越多个传感器
            nn.Conv2d(32, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.GELU(),

            # Layer 3: 高维特征抽象
            nn.Conv2d(48, feat_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(feat_dim),
            nn.GELU(),
        )

    def forward(self, x):
        """
        x: (B, C_in, 6, 4) — 一个面板的声压分布
        return: (B, feat_dim, 6, 4) — 空间特征图
        """
        return self.net(x)


class CrossPanelFusion(nn.Module):
    """
    跨面板注意力融合模块。

    物理动机：声源的 Y 坐标（前后深度）信息编码在前后面板
    声压的比值中。通过 cross-attention，前胸面板能"查询"
    后背面板在对应空间位置的声压，从而推断声源深度。
    """

    def __init__(self, feat_dim=64, nhead=4, num_layers=2):
        super().__init__()
        self.feat_dim = feat_dim

        # 位置编码：为 6×4=24 个空间位置添加可学习位置编码
        self.pos_embed = nn.Parameter(torch.randn(1, 24, feat_dim) * 0.02)

        # Cross-attention layers
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=feat_dim, nhead=nhead,
            dim_feedforward=feat_dim * 2,
            batch_first=True, dropout=0.1, activation='gelu'
        )
        self.cross_attn = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        # 融合投影
        self.fusion_proj = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.GELU(),
        )

    def forward(self, front_feat, back_feat):
        """
        front_feat: (B, feat_dim, 6, 4)
        back_feat:  (B, feat_dim, 6, 4)
        return: (B, feat_dim * 2) — 融合后的全局特征向量
        """
        B = front_feat.shape[0]

        # Flatten 空间维度: (B, 24, feat_dim)
        front_seq = front_feat.flatten(2).permute(0, 2, 1) + self.pos_embed  # (B, 24, C)
        back_seq = back_feat.flatten(2).permute(0, 2, 1) + self.pos_embed    # (B, 24, C)

        # Cross-attention: front queries back context
        front_enhanced = self.cross_attn(front_seq, back_seq)  # (B, 24, C)

        # Cross-attention: back queries front context
        back_enhanced = self.cross_attn(back_seq, front_seq)   # (B, 24, C)

        # Global pooling
        front_global = front_enhanced.mean(dim=1)  # (B, C)
        back_global = back_enhanced.mean(dim=1)    # (B, C)

        # Concatenate and project
        fused = torch.cat([front_global, back_global], dim=-1)  # (B, 2C)

        return fused


class VolumeReconstructor(nn.Module):
    """
    3D 声场重构解码器。

    从融合特征向量重构出 3D 肺部声场，
    本质上是学习 COMSOL 正向传播的逆过程。

    物理类比：
    - COMSOL: f(x,y,z) → 传播 → g(surface)
    - 此模块: g_features → 逆传递 → f̂(x,y,z)
    """

    def __init__(self, input_dim=128, grid_size=16, num_sources=2):
        super().__init__()
        self.grid_size = grid_size
        gs4 = grid_size // 4  # = 4

        # MLP: 融合向量 → 3D体素种子
        self.to_volume_seed = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.Linear(256, 32 * gs4 * gs4 * gs4),  # = 32 * 64 = 2048
            nn.GELU(),
        )

        # 3D 转置卷积: 逐步上采样恢复空间分辨率
        self.decoder = nn.Sequential(
            # 4³ → 8³
            nn.ConvTranspose3d(32, 16, kernel_size=2, stride=2),
            nn.BatchNorm3d(16),
            nn.GELU(),

            # 8³ → 16³
            nn.ConvTranspose3d(16, 8, kernel_size=2, stride=2),
            nn.BatchNorm3d(8),
            nn.GELU(),

            # 精细化: 保持16³
            nn.Conv3d(8, num_sources, kernel_size=3, padding=1),
        )

    def forward(self, fused_features):
        """
        fused_features: (B, input_dim)
        return: (B, num_sources, grid_size, grid_size, grid_size) — logits
        """
        B = fused_features.shape[0]
        gs4 = self.grid_size // 4

        vol_seed = self.to_volume_seed(fused_features)
        vol_seed = vol_seed.view(B, 32, gs4, gs4, gs4)
        volume = self.decoder(vol_seed)

        return volume


class DualPlanarAcousticInverseModel(nn.Module):
    """
    V2 模型: 双平面声学逆场重构模型

    核心架构:
    Input(48×7) → 前/后面板分离(6×4) → 2D CNN编码器
    → 跨面板注意力融合 → 3D声场重构 → Soft-Argmax → 坐标输出

    仿照参考论文:
    体表电位(g) → 逆传递矩阵(B⁻¹) → 心肌源(f) → 激活时间(LAT)
    体表声压(g) → 学习的逆传递      → 肺部声场(f) → 声源坐标
    """

    def __init__(self, input_dim=7, feat_dim=64, grid_size=16,
                 num_sensors=48, coord_bounds=None,
                 acoustic_features=None):
        """
        Args:
            input_dim: 每个传感器的原始特征数 (7: X,Y,Z,Real,Imag,Abs,Phase)
            feat_dim: CNN和注意力的特征维度
            grid_size: 3D体素网格分辨率 (默认16)
            num_sensors: 传感器总数 (48)
            coord_bounds: 物理坐标范围 (min_x, max_x, min_y, max_y, min_z, max_z)
            acoustic_features: 用于CNN输入的特征索引 (默认 [3,4,5,6] = Real,Imag,Abs,Phase)
        """
        super().__init__()
        self.grid_size = grid_size
        self.coord_bounds = coord_bounds
        self.num_sensors = num_sensors

        # 声学特征索引 (默认只用声学特征，不用坐标)
        if acoustic_features is None:
            # Real, Imag, Abs, Phase = 索引 3,4,5,6
            self.acoustic_features = [3, 4, 5, 6]
        else:
            self.acoustic_features = acoustic_features
        acoustic_dim = len(self.acoustic_features)

        # ---- 模块 ----

        # 2D 面板编码器 (前后共享权重)
        self.panel_encoder = PlanarEncoder(in_channels=acoustic_dim, feat_dim=feat_dim)

        # 跨面板融合
        self.cross_fusion = CrossPanelFusion(feat_dim=feat_dim, nhead=4, num_layers=2)

        # 3D 声场重构
        self.volume_reconstructor = VolumeReconstructor(
            input_dim=feat_dim * 2,  # 前+后面板各 feat_dim
            grid_size=grid_size,
            num_sources=2,
        )

        # 声源数预测头
        self.num_sources_head = nn.Sequential(
            nn.Linear(feat_dim * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

        # 物理坐标网格 (用于 Soft-Argmax)
        z, y, x = torch.meshgrid(
            torch.arange(grid_size, dtype=torch.float32),
            torch.arange(grid_size, dtype=torch.float32),
            torch.arange(grid_size, dtype=torch.float32),
            indexing='ij'
        )
        z = z / (grid_size - 1)
        y = y / (grid_size - 1)
        x = x / (grid_size - 1)
        self.register_buffer('grid_coords', torch.stack([x, y, z], dim=0))  # (3, G, G, G)

    def _split_panels(self, x):
        """
        将 (B, 48, 7) 的传感器数据按 Y 坐标分为前胸/后背面板，
        并重组为 2D 网格。

        前胸面板 (Y > 0): 24 sensors → (B, C, 6, 4)
        后背面板 (Y < 0): 24 sensors → (B, C, 6, 4)
        """
        B = x.shape[0]

        # Y 坐标是索引 1 (Sensor_Y)
        sensor_y = x[:, :, 1]  # (B, 48)

        # 使用第一个样本的 Y 坐标确定前/后面板
        # (传感器布局是固定的，每个 batch 的分割应该相同)
        y_signs = sensor_y[0]
        front_mask = y_signs > 0  # (48,)
        back_mask = y_signs < 0   # (48,)

        # 提取声学特征: 只保留 [Real, Imag, Abs, Phase]
        acoustic_idx = self.acoustic_features
        front_data = x[:, front_mask][:, :, acoustic_idx]  # (B, 24, 4)
        back_data = x[:, back_mask][:, :, acoustic_idx]    # (B, 24, 4)

        # 重组为 2D 网格: (B, 4, 6, 4)
        # 传感器已经按 (Z, Y, X) 排序，前24个自然形成 6行×4列
        C = len(acoustic_idx)
        front_panel = front_data.permute(0, 2, 1).reshape(B, C, 6, 4)  # (B, C, 6, 4)
        back_panel = back_data.permute(0, 2, 1).reshape(B, C, 6, 4)    # (B, C, 6, 4)

        return front_panel, back_panel

    def _voxel_to_coord(self, heatmap_logits):
        """
        将单通道 (B, G, G, G) logits 转为物理坐标 (B, 3)。
        使用 Softmax 概率化 + Soft-Argmax 质心回归。
        """
        B = heatmap_logits.shape[0]
        G = self.grid_size
        flat = heatmap_logits.view(B, -1)
        probs = F.softmax(flat, dim=-1).view(B, 1, G, G, G)

        # Soft-argmax: 概率加权质心
        coords_norm = (probs * self.grid_coords.unsqueeze(0)).sum(dim=(2, 3, 4))  # (B, 3)

        # 映射到物理坐标
        if self.coord_bounds is not None:
            min_x, max_x, min_y, max_y, min_z, max_z = self.coord_bounds
            device = coords_norm.device
            mins = torch.tensor([min_x, min_y, min_z], device=device, dtype=torch.float32)
            maxs = torch.tensor([max_x, max_y, max_z], device=device, dtype=torch.float32)
            range_val = maxs - mins
            range_val = torch.where(range_val < 1e-4, torch.ones_like(range_val), range_val)
            padded_mins = mins - 0.2 * range_val
            padded_maxs = maxs + 0.2 * range_val
            coords_phys = padded_mins + coords_norm * (padded_maxs - padded_mins)
        else:
            coords_phys = coords_norm

        return coords_phys, probs

    def forward(self, x, return_details=False):
        """
        完整的逆推流程:
        体表声压(48×7) → 面板分离 → 2D CNN → 跨面板融合
        → 3D声场重构 → Soft-Argmax → 物理坐标

        Args:
            x: (B, 48, 7) — 输入传感器数据
            return_details: 是否返回中间结果(用于可视化)

        Returns:
            coords: (B, 2, 3) — 两个声源的三维物理坐标
            n_src_logit: (B, 1) — 双声源概率 logit
            (optional) heatmaps: (B, 2, 1, G, G, G) — 概率体素场
        """
        B = x.size(0)

        # Step 1: 面板分离
        front_panel, back_panel = self._split_panels(x)  # (B, 4, 6, 4) each

        # Step 2: 2D CNN 编码 (共享权重)
        front_feat = self.panel_encoder(front_panel)  # (B, 64, 6, 4)
        back_feat = self.panel_encoder(back_panel)     # (B, 64, 6, 4)

        # Step 3: 跨面板注意力融合
        fused = self.cross_fusion(front_feat, back_feat)  # (B, 128)

        # Step 4: 声源数预测
        n_src_logit = self.num_sources_head(fused)  # (B, 1)

        # Step 5: 3D 声场重构
        volume_logits = self.volume_reconstructor(fused)  # (B, 2, 16, 16, 16)

        # Step 6: 双通道 Soft-Argmax → 坐标
        coord1, probs1 = self._voxel_to_coord(volume_logits[:, 0])  # (B, 3)
        coord2, probs2 = self._voxel_to_coord(volume_logits[:, 1])  # (B, 3)

        coords = torch.stack([coord1, coord2], dim=1)  # (B, 2, 3)

        if return_details:
            heatmaps = torch.stack([probs1, probs2], dim=1)  # (B, 2, 1, G, G, G)
            details = {
                'front_panel': front_panel,
                'back_panel': back_panel,
                'front_feat': front_feat,
                'back_feat': back_feat,
                'fused': fused,
                'volume_logits': volume_logits,
                'heatmaps': heatmaps,
            }
            return coords, n_src_logit, details
        return coords, n_src_logit
