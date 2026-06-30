"""
多声源训练脚本
- 匈牙利匹配损失: 自动解决双声源预测的顺序歧义
- 联合损失: 坐标回归 + 声源数分类
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import logging
import sys
import os
from itertools import permutations

from dataset.data_loader_multi import get_multi_dataloaders
from network.model_multi import MultiSourceLocalizationModel


def setup_logger(log_file="logs/training_multi.log"):
    logger = logging.getLogger("MultiSource_Logger")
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
        t_y = target_coords[i]  # (2, 3)  -> [coord1, coord2]
        n = int(n_sources[i].item())

        if n == 1:
            # 单声源: 两个预测头都应指向同一个目标
            t1 = t_y[0]  # 真实坐标
            loss1 = ((p[0] - t1) ** 2).sum()
            loss2 = ((p[1] - t1) ** 2).sum()
            total_loss += (loss1 + loss2) / 2
        else:
            # 双声源: 匈牙利匹配 — 选择损失最小的排列
            t1, t2 = t_y[0], t_y[1]
            # 排列 1: pred0→t1, pred1→t2
            loss_a = ((p[0] - t1) ** 2).sum() + ((p[1] - t2) ** 2).sum()
            # 排列 2: pred0→t2, pred1→t1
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
            # 用最优匹配计算误差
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
    logger.info("Multi-Source Acoustic Localization Training")
    logger.info("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    train_loader, val_loader, test_loader, scaler_x = get_multi_dataloaders(
        batch_size=32, random_state=42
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

    model = MultiSourceLocalizationModel(
        input_dim=7, d_model=64, nhead=8, num_layers=4, grid_size=16, coord_bounds=coord_bounds
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)

    best_val_err = float('inf')
    os.makedirs('models', exist_ok=True)
    best_path = 'checkpoints/best_multi_source_model.pth'

    num_epochs = 300
    logger.info(f"Training for {num_epochs} epochs...")

    for epoch in range(1, num_epochs + 1):
        train_loss, train_err = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_err = evaluate(model, val_loader, device)
        scheduler.step(val_loss)

        logger.info(f"Epoch [{epoch:03d}/{num_epochs}] | "
                     f"Train Loss: {train_loss:.4f}, Err: {train_err:.2f}cm | "
                     f"Val Loss: {val_loss:.4f}, Err: {val_err:.2f}cm")

        if val_err < best_val_err:
            best_val_err = val_err
            torch.save(model.state_dict(), best_path)
            logger.info(f"  --> Best model saved! Val Err: {best_val_err:.2f}cm")

    # 测试
    logger.info("=" * 60)
    logger.info("Test Phase")
    model.load_state_dict(torch.load(best_path))
    test_loss, test_err = evaluate(model, test_loader, device)
    logger.info(f"Test Loss: {test_loss:.4f}, Test Err: {test_err:.2f}cm")
    logger.info("Training complete!")


if __name__ == '__main__':
    main()
