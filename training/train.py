import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
import os
import logging
import sys
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from dataset.data_loader import get_dataloaders
from network.model import AcousticLocalizationModel
import meshio
import numpy as np

# 配置双轨日志分发器 (终端 + 本地文件)
def setup_logger(log_file="logs/training_log.txt"):
    logger = logging.getLogger("Volumetric_ECGI_Logger")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    
    # 防止重复挂载 handler
    if not logger.handlers:
        fh = logging.FileHandler(log_file, mode='w', encoding='utf-8')
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        
    return logger

class EarlyStopping:
    def __init__(self, patience=15, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

def mean_euclidean_distance(preds, targets):
    diff = preds - targets
    distances = torch.linalg.norm(diff, dim=1) 
    return distances.mean().item()

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss, running_dist = 0.0, 0.0
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        preds = model(x)
        loss = criterion(preds, y)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * x.size(0)
        running_dist += mean_euclidean_distance(preds, y) * x.size(0)
        
    num_samples = len(dataloader.dataset)
    return running_loss / num_samples, running_dist / num_samples

def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss, running_dist = 0.0, 0.0
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            preds = model(x)
            loss = criterion(preds, y)
            
            running_loss += loss.item() * x.size(0)
            running_dist += mean_euclidean_distance(preds, y) * x.size(0)
            
    num_samples = len(dataloader.dataset)
    return running_loss / num_samples, running_dist / num_samples

def visualize_3d(targets, preds, save_path="outputs/training/3d_localization_result.png"):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    ax.scatter(targets[:, 0], targets[:, 1], targets[:, 2], c='g', marker='o', s=50, label='Ground Truth', alpha=0.6)
    ax.scatter(preds[:, 0], preds[:, 1], preds[:, 2], c='r', marker='x', s=50, label='Prediction', alpha=0.8)
    
    for t, p in zip(targets, preds):
        ax.plot([t[0], p[0]], [t[1], p[1]], [t[2], p[2]], 'k--', alpha=0.3)
        
    ax.set_xlabel("X Axis (cm)")
    ax.set_ylabel("Y Axis (cm)")
    ax.set_zlabel("Z Axis (cm)")
    ax.set_title("3D Acoustic Source Localization Result")
    ax.legend()
    plt.savefig(save_path, dpi=300)
    plt.close()

def main():
    logger = setup_logger("logs/training_process.log")
    logger.info("============== Volumetric Acoustic Mapping Initialization ==============")
    
    csv_path_pattern = 'data/Clean_Dataset_Final*.csv'
    batch_size = 64
    num_epochs = 300
    learning_rate = 1e-3
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"[*] 当前使用训练设备: {device}")
    
    logger.info("[*] 正在解析数据集与数据加载器...")
    train_loader, val_loader, test_loader, _ = get_dataloaders(
        csv_path_pattern, batch_size=batch_size, random_state=42
    )
    logger.info(f"[*] 数据量分布: 训练集={len(train_loader.dataset)} | 验证集={len(val_loader.dataset)} | 测试集={len(test_loader.dataset)}")
    
    # 动态搜集真实目标的物理长宽边界 (保持精确的定位精度)
    # 注: 渲染阶段会用另一套映射逻辑将此精确概率场投射到解剖肺部网格上
    all_y = train_loader.dataset.Y.numpy()
    min_x, max_x = all_y[:, 0].min(), all_y[:, 0].max()
    min_y, max_y = all_y[:, 1].min(), all_y[:, 1].max()
    min_z, max_z = all_y[:, 2].min(), all_y[:, 2].max()
    coord_bounds = (float(min_x), float(max_x), float(min_y), float(max_y), float(min_z), float(max_z))
    logger.info(f"[*] 训练集物理包裹边界：X({min_x:.2f}, {max_x:.2f}) Y({min_y:.2f}, {max_y:.2f}) Z({min_z:.2f}, {max_z:.2f})")
    
    logger.info("[*] 正在初始化带有 Spatial Soft-Argmax 体素反演解码器的心肺级深层神经网络...")
    model = AcousticLocalizationModel(
        input_dim=7, 
        d_model=64, 
        nhead=8, 
        num_layers=4,
        grid_size=16, # 三维体素网格大小
        coord_bounds=coord_bounds
    ).to(device)
    
    criterion = nn.MSELoss() 
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=15
    )
    # 取消 EarlyStopping，采用强制暴力迭代策略保证深拓扑完全下降!
    
    best_val_dist = float('inf')
    best_model_path = 'checkpoints/best_acoustic_model.pth'
    
    logger.info("============== 开始闭环训练 ==============")
    for epoch in range(1, num_epochs + 1):
        train_loss, train_dist = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_dist = evaluate(model, val_loader, criterion, device)
        
        scheduler.step(val_loss)
        
        logger.info(f"Epoch [{epoch:03d}/{num_epochs}] | "
                    f"Train Loss: {train_loss:.4f}, Train Err: {train_dist:.4f} cm | "
                    f"Val Loss: {val_loss:.4f}, Val Err: {val_dist:.4f} cm")
        
        if val_dist < best_val_dist:
            best_val_dist = val_dist
            torch.save(model.state_dict(), best_model_path)
            logger.info(f"  --> [最优权重归档] 验证集误差突破新低: {best_val_dist:.4f} cm")
            
    logger.info("============== 进入独立测试推理阶段 (Test Phase) ==============")
    model.load_state_dict(torch.load(best_model_path)) 
    
    model.eval()
    all_preds, all_targets = [], []
    test_loss, test_dist = 0.0, 0.0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            preds = model(x)
            loss = criterion(preds, y)
            
            test_loss += loss.item() * x.size(0)
            test_dist += mean_euclidean_distance(preds, y) * x.size(0)
            
            all_preds.append(preds.cpu())
            all_targets.append(y.cpu())
            
    num_samples = len(test_loader.dataset)
    test_loss /= num_samples
    test_dist /= num_samples

    all_preds = torch.cat(all_preds, dim=0).numpy()
    all_targets = torch.cat(all_targets, dim=0).numpy()
    
    logger.info(f"-> 最终测试集 MSE 损失: {test_loss:.4f}")
    logger.info(f"-> 最终测试集 物理重组平均误差 (Volumetric Mean Euclidean Distance): {test_dist:.4f} cm")
    
    logger.info("[*] 生成 Volumetric 质心提取误差散点图像...")
    visualize_3d(all_targets, all_preds, save_path="outputs/training/3d_localization_result.png")
    logger.info("[*] 3D 可视化图像保存成功: outputs/training/3d_localization_result.png。全流程日志已锁存在 logs/training_process.log 中！")

if __name__ == '__main__':
    main()
