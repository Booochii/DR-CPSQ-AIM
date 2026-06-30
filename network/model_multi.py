"""
多声源声学定位模型
双通道体素解码器 + 声源数量分类头

架构:
  Input(48×7) → Embedding(48×64) → Transformer(48×64) → GlobalPool(64)
      ├→ 声源数预测头 → sigmoid → P(dual)
      └→ FC → reshape(32×4³) → ConvTranspose3D → 2通道体素(2×16³)
              ├→ Channel 0: Softmax → Soft-Argmax → coord1
              └→ Channel 1: Softmax → Soft-Argmax → coord2
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiSourceLocalizationModel(nn.Module):
    def __init__(self, input_dim=7, d_model=64, nhead=8, num_layers=4,
                 num_sensors=48, grid_size=16, coord_bounds=None):
        super().__init__()
        self.grid_size = grid_size
        self.coord_bounds = coord_bounds

        # Transformer 编码器
        self.embedding = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model * 4, batch_first=True,
            dropout=0.1, activation='gelu'
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 声源数量预测头 (二分类: 1源 vs 2源)
        self.num_sources_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Linear(32, 1)  # logit for P(dual_source)
        )

        # 体素种子层
        gs4 = grid_size // 4
        self.to_volume = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Linear(d_model * 2, 32 * gs4 * gs4 * gs4)
        )

        # 3D 解码器 — 输出 2 通道 (双声源)
        self.decoder_3d = nn.Sequential(
            nn.ConvTranspose3d(32, 16, kernel_size=2, stride=2),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.ConvTranspose3d(16, 2, kernel_size=2, stride=2)  # 2 channels
        )

        # 物理网格坐标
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

    def _voxel_to_coord(self, heatmap_logits):
        """将单通道 (B, G, G, G) logits 转为物理坐标 (B, 3)。"""
        B = heatmap_logits.shape[0]
        G = self.grid_size
        flat = heatmap_logits.view(B, -1)
        probs = F.softmax(flat, dim=-1).view(B, 1, G, G, G)

        # Soft-argmax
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
        x: (B, 48, 7)
        返回:
          coords: (B, 2, 3) — 两个声源的坐标
          n_src_logit: (B, 1) — 双声源概率 logit
          (optional) heatmaps: (B, 2, 1, G, G, G) — 两通道概率体素
        """
        B = x.size(0)

        # Transformer 编码
        emb = self.embedding(x)
        encoded = self.transformer_encoder(emb)
        pooled = encoded.mean(dim=1)  # (B, d_model)

        # 声源数预测
        n_src_logit = self.num_sources_head(pooled)  # (B, 1)

        # 体素解码
        vol_seed = self.to_volume(pooled)
        gs4 = self.grid_size // 4
        vol_seed = vol_seed.view(B, 32, gs4, gs4, gs4)
        heatmap_logits = self.decoder_3d(vol_seed)  # (B, 2, G, G, G)

        # 双通道各自 soft-argmax
        coord1, probs1 = self._voxel_to_coord(heatmap_logits[:, 0])  # (B, 3)
        coord2, probs2 = self._voxel_to_coord(heatmap_logits[:, 1])  # (B, 3)

        coords = torch.stack([coord1, coord2], dim=1)  # (B, 2, 3)

        if return_details:
            heatmaps = torch.stack([probs1, probs2], dim=1)  # (B, 2, 1, G, G, G)
            return coords, n_src_logit, heatmaps
        return coords, n_src_logit
