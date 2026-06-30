"""
V2 模型训练脚本 — 双平面声学逆场重构模型
- 匈牙利匹配损失: 自动解决双声源预测的顺序歧义
- 联合损失: 坐标回归 + 声源数分类
- 继承 V1 的训练框架，替换模型为 DualPlanarAcousticInverseModel
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import logging

from dataset.data_loader_multi import get_multi_dataloaders
from network.model_v2 import DualPlanarAcousticInverseModel


def setup_logger(log_file="logs/training_v2.log"):
    logger = logging.getLogger("V2_Logger")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    if not logger.handlers:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        fh = logging.FileHandler(log_file, mode='w', encoding='utf-8')
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger


def hungarian_mse_loss(pred_coords, target_coords, n_sources):
    """
    匈牙利匹配 MSE 损失。
    pred_coords: (B, 2, 3) 预测的两个声源坐标
    target_coords: (B, 2, 3) 真实的两个声源坐标 (单声源时两组相同)
    n_sources: (B,) 每个样本的声源数量 (1 或 2)
    """
    B = pred_coords.shape[0]
    total_loss = 0.0

    for i in range(B):
        p = pred_coords[i]  # (2, 3)
        t_y = target_coords[i]  # (2, 3)
        n = int(n_sources[i].item())

        if n == 1:
            t1 = t_y[0]
            loss1 = ((p[0] - t1) ** 2).sum()
            loss2 = ((p[1] - t1) ** 2).sum()
            total_loss += (loss1 + loss2) / 2
        else:
            t1, t2 = t_y[0], t_y[1]
            loss_a = ((p[0] - t1) ** 2).sum() + ((p[1] - t2) ** 2).sum()
            loss_b = ((p[0] - t2) ** 2).sum() + ((p[1] - t1) ** 2).sum()
            total_loss += torch.min(loss_a, loss_b) / 2

    return total_loss / B


def compute_metrics(pred_coords, target_coords, n_sources):
    """计算平均定位误差 (cm)。"""
    B = pred_coords.shape[0]
    total_err = 0.0
    count = 0

    for i in range(B):
        p = pred_coords[i].detach()
        t = target_coords[i]
        n = int(n_sources[i].item())

        if n == 1:
            err = torch.linalg.norm(p[0] - t[0]).item()
            total_err += err
            count += 1
        else:
            t1, t2 = t[0], t[1]
            err_a = torch.linalg.norm(p[0] - t1).item() + torch.linalg.norm(p[1] - t2).item()
            err_b = torch.linalg.norm(p[0] - t2).item() + torch.linalg.norm(p[1] - t1).item()
            if err_a <= err_b:
                total_err += torch.linalg.norm(p[0] - t1).item()
                total_err += torch.linalg.norm(p[1] - t2).item()
            else:
                total_err += torch.linalg.norm(p[0] - t2).item()
                total_err += torch.linalg.norm(p[1] - t1).item()
            count += 2

    return total_err / max(count, 1)


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_err = 0.0
    total_n = 0

    for x, y, n_src in loader:
        x, y, n_src = x.to(device), y.to(device), n_src.to(device)
        B = x.size(0)
        target_coords = y.view(B, 2, 3)

        optimizer.zero_grad()
        pred_coords, n_src_logit = model(x)

        # 坐标损失
        coord_loss = hungarian_mse_loss(pred_coords, target_coords, n_src)

        # 声源数分类损失
        n_src_target = (n_src - 1).unsqueeze(1)  # 0=单, 1=双
        cls_loss = nn.functional.binary_cross_entropy_with_logits(n_src_logit, n_src_target)

        loss = coord_loss + 0.5 * cls_loss
        loss.backward()

        # 梯度裁剪，防止训练初期不稳定
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        optimizer.step()

        total_loss += loss.item() * B
        total_err += compute_metrics(pred_coords, target_coords, n_src) * B
        total_n += B

    return total_loss / total_n, total_err / total_n


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_err = 0.0
    total_n = 0

    with torch.no_grad():
        for x, y, n_src in loader:
            x, y, n_src = x.to(device), y.to(device), n_src.to(device)
            B = x.size(0)
            target_coords = y.view(B, 2, 3)

            pred_coords, n_src_logit = model(x)
            coord_loss = hungarian_mse_loss(pred_coords, target_coords, n_src)
            n_src_target = (n_src - 1).unsqueeze(1)
            cls_loss = nn.functional.binary_cross_entropy_with_logits(n_src_logit, n_src_target)
            loss = coord_loss + 0.5 * cls_loss

            total_loss += loss.item() * B
            total_err += compute_metrics(pred_coords, target_coords, n_src) * B
            total_n += B

    return total_loss / total_n, total_err / total_n


def main():
    logger = setup_logger()
    logger.info("=" * 60)
    logger.info("V2: Dual-Planar Acoustic Inverse Model Training")
    logger.info("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    single_csvs = ['data/Clean_Dataset_single.csv', 'data/Clean_single_test.csv']
    double_csvs = ['data/Clean_Dataset_double.csv', 'data/Clean_double_test.csv']
    
    train_loader, val_loader, test_loader, scaler_x = get_multi_dataloaders(
        single_csv=single_csvs,
        double_csv=double_csvs,
        batch_size=32,
        test_size=0.1,
        val_size=0.1,
        random_state=42
    )
    logger.info(f"Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)} | Test: {len(test_loader.dataset)}")

    # 坐标边界 (从训练集)
    all_y = train_loader.dataset.Y.numpy()
    all_coords = np.concatenate([all_y[:, :3], all_y[:, 3:]], axis=0)
    min_x, max_x = all_coords[:, 0].min(), all_coords[:, 0].max()
    min_y, max_y = all_coords[:, 1].min(), all_coords[:, 1].max()
    min_z, max_z = all_coords[:, 2].min(), all_coords[:, 2].max()
    coord_bounds = (float(min_x), float(max_x), float(min_y), float(max_y), float(min_z), float(max_z))
    logger.info(f"Coord bounds: X({min_x:.1f},{max_x:.1f}) Y({min_y:.1f},{max_y:.1f}) Z({min_z:.1f},{max_z:.1f})")

    model = DualPlanarAcousticInverseModel(
        input_dim=7, feat_dim=64, grid_size=16, coord_bounds=coord_bounds
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {param_count:,}")

    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2, eta_min=1e-6)

    best_val_err = float('inf')
    os.makedirs('checkpoints', exist_ok=True)
    best_path = 'checkpoints/best_v2_model.pth'

    num_epochs = 300
    logger.info(f"Training for {num_epochs} epochs...")
    logger.info(f"Architecture: DualPlanarAcousticInverseModel")
    logger.info(f"  Sensor layout: 24 front (6x4) + 24 back (6x4)")
    logger.info(f"  Encoder: Shared-weight 2D CNN (4→32→48→64)")
    logger.info(f"  Fusion: Cross-panel attention (2-layer, 4-head)")
    logger.info(f"  Decoder: 3D TransConv (32→16→8→2) on 16³ grid")
    logger.info(f"  Output: Dual Soft-Argmax → 2×3 coordinates")

    for epoch in range(1, num_epochs + 1):
        train_loss, train_err = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_err = evaluate(model, val_loader, device)
        scheduler.step(epoch)

        lr = optimizer.param_groups[0]['lr']
        logger.info(f"Epoch [{epoch:03d}/{num_epochs}] | "
                     f"Train Loss: {train_loss:.4f}, Err: {train_err:.2f}cm | "
                     f"Val Loss: {val_loss:.4f}, Err: {val_err:.2f}cm | "
                     f"LR: {lr:.2e}")

        if val_err < best_val_err:
            best_val_err = val_err
            torch.save(model.state_dict(), best_path)
            logger.info(f"  --> Best model saved! Val Err: {best_val_err:.2f}cm")

    # 测试
    logger.info("=" * 60)
    logger.info("Test Phase")
    model.load_state_dict(torch.load(best_path, weights_only=True))
    test_loss, test_err = evaluate(model, test_loader, device)
    logger.info(f"Test Loss: {test_loss:.4f}, Test Err: {test_err:.2f}cm")
    logger.info("Training complete!")


if __name__ == '__main__':
    main()
