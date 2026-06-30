import torch
import torch.nn as nn
import torch.nn.functional as F

class AcousticLocalizationModel(nn.Module):
    def __init__(self, input_dim=7, d_model=64, nhead=8, num_layers=4, num_sensors=48, grid_size=16, coord_bounds=None):
        """
        基于 Volumetric Spatial Soft-Argmax 的声学定位模型
        参数:
            input_dim: 每个传感器的特征数 (7)
            d_model: Transformer 映射特征维度
            nhead: 注意力头的数量
            num_layers: Transformer 层数
            num_sensors: 传感器数量
            grid_size: 重构三维全域的体素分辨率 (预设为 16x16x16 的内部网格)
            coord_bounds: 包含(min_x, max_x, min_y, max_y, min_z, max_z)的元组，用于网格尺度等比映射
        """
        super(AcousticLocalizationModel, self).__init__()
        self.grid_size = grid_size
        self.coord_bounds = coord_bounds
        
        self.embedding = nn.Linear(input_dim, d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=d_model * 4, 
            batch_first=True,
            dropout=0.1,
            activation='gelu'
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 1. 种子重塑层 (将 Transformer 抽象出的传感器隐信号拓展为 3D 萌芽)
        self.to_volume = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Linear(d_model * 2, 32 * (grid_size // 4)**3)
        )
        
        # 2. 实体反演层 (3D 卷积解码器，相当于学习“体表声压逆格林函数”映射分布)
        self.decoder_3d = nn.Sequential(
            nn.ConvTranspose3d(32, 16, kernel_size=2, stride=2), 
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.ConvTranspose3d(16, 1, kernel_size=2, stride=2)  # 输出单通道的激动源能量谱分布 (f(x))
        )
        
        # 3. 物理网格架构登记 (为了寻找激动质心进行归一化锚定)
        z, y, x = torch.meshgrid(
            torch.arange(grid_size, dtype=torch.float32),
            torch.arange(grid_size, dtype=torch.float32),
            torch.arange(grid_size, dtype=torch.float32),
            indexing='ij'
        )
        # 将索引张量归一化至 [0, 1] 全域空间
        z = z / (grid_size - 1)
        y = y / (grid_size - 1)
        x = x / (grid_size - 1)
        
        # 将三维网格组装注册至 Buffer 中，堆叠使得 dim=0 为分别表征 X, Y, Z
        self.register_buffer('grid_coords', torch.stack([x, y, z], dim=0))

    def forward(self, x, return_heatmap=False):
        """
        x shape: [Batch_Size, 48, 7]
        """
        batch_size = x.size(0)
        
        # A. 提取阵列特征
        emb = self.embedding(x)
        encoded = self.transformer_encoder(emb)
        pooled = encoded.mean(dim=1) 
        
        # B. 体素种子激发
        vol_seed = self.to_volume(pooled)
        vol_seed = vol_seed.view(batch_size, 32, self.grid_size // 4, self.grid_size // 4, self.grid_size // 4)
        
        # C. 构建体内全域激动能量图 (Heatmap)
        heatmap_logits = self.decoder_3d(vol_seed) # shape: (B, 1, G, G, G)
        heatmap_logits = heatmap_logits.view(batch_size, -1) 
        
        # D. 将全域能量分布作为概率转化 (Softmax)
        heatmap_probs = F.softmax(heatmap_logits, dim=-1)
        heatmap_probs = heatmap_probs.view(batch_size, 1, self.grid_size, self.grid_size, self.grid_size)
        
        # E. Spatial Soft-Argmax 计算最早激动的空间质心 (Centroid Estimation)
        expected_coords_norm = (heatmap_probs * self.grid_coords.unsqueeze(0)).sum(dim=(2, 3, 4)) # shape: (B, 3)
        
        # F. 将无量纲的数学质心投射还原至真实的带单位欧式坐标场
        if self.coord_bounds is not None:
            min_x, max_x, min_y, max_y, min_z, max_z = self.coord_bounds
            device = expected_coords_norm.device
            mins = torch.tensor([min_x, min_y, min_z], device=device, dtype=torch.float32)
            maxs = torch.tensor([max_x, max_y, max_z], device=device, dtype=torch.float32)
            
            # 留出 20% 的外部冗余体积边界，防止真实目标发生截断效应
            range_val = maxs - mins
            
            # 为避免训练集全为一个值(range为0)带来的退化
            range_val = torch.where(range_val < 1e-4, torch.ones_like(range_val) * 1.0, range_val)
            
            padded_mins = mins - 0.2 * range_val
            padded_maxs = maxs + 0.2 * range_val
            
            out = padded_mins + expected_coords_norm * (padded_maxs - padded_mins)
        else:
            out = expected_coords_norm
            
        if return_heatmap:
            return out, heatmap_probs
        return out
