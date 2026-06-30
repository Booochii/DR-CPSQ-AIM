import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

class AcousticDataset(Dataset):
    def __init__(self, X, Y):
        """
        X shape: (N, 48, 7)
        Y shape: (N, 3)
        """
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


import glob

def get_dataloaders(csv_path_pattern='data/Clean_Dataset_Final*.csv', batch_size=32, test_size=0.1, val_size=0.1, random_state=42):
    """
    处理CSV文件，构建Dataset和DataLoader。划分为 8:1:1。
    包含输入规范化(StandardScaler)，防止特征尺度之间的差异影响梯度收敛。
    """
    # Load all matched CSVs
    all_files = glob.glob(csv_path_pattern)
    if not all_files:
        raise FileNotFoundError(f"No files matched {csv_path_pattern}")
    df = pd.concat([pd.read_csv(f) for f in all_files], ignore_index=True)
    
    # 按物理事件进行分组
    grouped = df.groupby(['Frequency', 'Source_X', 'Source_Y', 'Source_Z'])
    
    X_list = []
    Y_list = []
    
    # 需要提取的输入特征字段
    feature_cols = ['Sensor_X', 'Sensor_Y', 'Sensor_Z', 'Real', 'Imag', 'Abs', 'Phase']
    
    for name, group in grouped:
        # 确保传感器排列顺序稳定（例如按空间结构Z、Y、X坐标排序）
        group = group.sort_values(by=['Sensor_Z', 'Sensor_Y', 'Sensor_X']) 
        
        # 题目假定传感器固定为48通道，过滤掉不足48或多于48的异常数据
        if len(group) != 48:
            continue
            
        # 提取 48x7 特征矩阵
        x_features = group[feature_cols].values
        X_list.append(x_features)
        
        # name是(Frequency, Source_X, Source_Y, Source_Z)，取坐标为Target
        y_target = list(name[1:]) 
        Y_list.append(y_target)
        
    X_all = np.array(X_list) # Shape: (Num_Samples, 48, 7)
    Y_all = np.array(Y_list) # Shape: (Num_Samples, 3)
    
    # 恢复为您提议的贴合临床现实的“频率位置不限制”全局自由切分
    val_test_ratio = test_size + val_size
    X_train, X_temp, Y_train, Y_temp = train_test_split(
        X_all, Y_all, test_size=val_test_ratio, random_state=random_state
    )
    
    ratio_val_in_temp = val_size / val_test_ratio
    X_val, X_test, Y_val, Y_test = train_test_split(
        X_temp, Y_temp, test_size=(1-ratio_val_in_temp), random_state=random_state
    )
    
    # 第三步: 标准化归一化处理。由于各种特征（如坐标与复数声压量级差距大）
    scaler_X = StandardScaler()
    
    # StandardScaler 必须在 2D 数据上训练
    num_train, num_sensors, num_features = X_train.shape
    X_train_reshaped = X_train.reshape(-1, num_features)
    
    # 利用训练集 fitting，防止测试集的特征信息发生数据泄露 (Data Leakage)
    X_train_scaled = scaler_X.fit_transform(X_train_reshaped).reshape(num_train, num_sensors, num_features)
    X_val_scaled = scaler_X.transform(X_val.reshape(-1, num_features)).reshape(X_val.shape[0], num_sensors, num_features)
    X_test_scaled = scaler_X.transform(X_test.reshape(-1, num_features)).reshape(X_test.shape[0], num_sensors, num_features)
    
    # 封装到 DataLoader
    train_dataset = AcousticDataset(X_train_scaled, Y_train)
    val_dataset = AcousticDataset(X_val_scaled, Y_val)
    test_dataset = AcousticDataset(X_test_scaled, Y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader, scaler_X
