"""
多声源数据加载器
统一加载单声源和双声源数据，输出统一格式:
  X: (N, 48, 7) 传感器特征
  Y: (N, 6) 坐标 [x1,y1,z1, x2,y2,z2]  (单声源时后3维=前3维)
  N_sources: (N,) 声源数量 (1 或 2)
"""
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import glob


class MultiSourceDataset(Dataset):
    def __init__(self, X, Y, N_sources):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)
        self.N_sources = torch.tensor(N_sources, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx], self.N_sources[idx]


def load_and_merge_datasets(single_csv='data/Clean_Dataset_single.csv',
                            double_csv='data/Clean_Dataset_double.csv'):
    """加载并合并单/双声源数据为统一格式。"""
    feature_cols = ['Sensor_X', 'Sensor_Y', 'Sensor_Z', 'Real', 'Imag', 'Abs', 'Phase']
    
    if isinstance(single_csv, str):
        single_csv = [single_csv]
    if isinstance(double_csv, str):
        double_csv = [double_csv]
        
    X_list, Y_list, N_list = [], [], []
    
    # --- 单声源 ---
    for s_csv in single_csv:
        df_single = pd.read_csv(s_csv)
        grouped_s = df_single.groupby(['Frequency', 'Source_X', 'Source_Y', 'Source_Z'])
        for name, group in grouped_s:
            group = group.sort_values(by=['Sensor_Z', 'Sensor_Y', 'Sensor_X'])
            group = group.drop_duplicates(subset=['Sensor_X', 'Sensor_Y', 'Sensor_Z'], keep='first')
            if len(group) != 48:
                continue
            x_feat = group[feature_cols].values
            coord = list(name[1:])  # (sx, sy, sz)
            X_list.append(x_feat)
            Y_list.append(coord + coord)  # 单声源: [x,y,z, x,y,z]
            N_list.append(1)
    
    print(f"[*] 单声源样本: {len(X_list)}")
    
    # --- 双声源 ---
    n_before = len(X_list)
    for d_csv in double_csv:
        df_double = pd.read_csv(d_csv)
        grouped_d = df_double.groupby(['Frequency', 'Source_X', 'Source_Y', 'Source_Z',
                                        'Source_X2', 'Source_Y2', 'Source_Z2'])
        for name, group in grouped_d:
            group = group.sort_values(by=['Sensor_Z', 'Sensor_Y', 'Sensor_X'])
            # 去重: COMSOL 参数扫描可能产生同一传感器的多行数据
            group = group.drop_duplicates(subset=['Sensor_X', 'Sensor_Y', 'Sensor_Z'], keep='first')
            if len(group) != 48:
                continue
            x_feat = group[feature_cols].values
            coord1 = list(name[1:4])  # (x0, y0, z0)
            coord2 = list(name[4:7])  # (x1, y1, z1)
            X_list.append(x_feat)
            Y_list.append(coord1 + coord2)  # [x1,y1,z1, x2,y2,z2]
            N_list.append(2)
    
    print(f"[*] 双声源样本: {len(X_list) - n_before}")
    print(f"[*] 总样本数: {len(X_list)}")
    
    X_all = np.array(X_list)  # (N, 48, 7)
    Y_all = np.array(Y_list)  # (N, 6)
    N_all = np.array(N_list)  # (N,)
    
    return X_all, Y_all, N_all


def get_multi_dataloaders(single_csv='data/Clean_Dataset_single.csv',
                          double_csv='data/Clean_Dataset_double.csv',
                          batch_size=32, test_size=0.1, val_size=0.1, random_state=42):
    """构建训练/验证/测试 DataLoader。"""
    X_all, Y_all, N_all = load_and_merge_datasets(single_csv, double_csv)
    
    # 切分
    val_test_ratio = test_size + val_size
    X_train, X_temp, Y_train, Y_temp, N_train, N_temp = train_test_split(
        X_all, Y_all, N_all, test_size=val_test_ratio, random_state=random_state
    )
    ratio_val = val_size / val_test_ratio
    X_val, X_test, Y_val, Y_test, N_val, N_test = train_test_split(
        X_temp, Y_temp, N_temp, test_size=(1 - ratio_val), random_state=random_state
    )
    
    # 标准化
    scaler_X = StandardScaler()
    num_train, num_sensors, num_features = X_train.shape
    X_train_scaled = scaler_X.fit_transform(X_train.reshape(-1, num_features)).reshape(num_train, num_sensors, num_features)
    X_val_scaled = scaler_X.transform(X_val.reshape(-1, num_features)).reshape(X_val.shape[0], num_sensors, num_features)
    X_test_scaled = scaler_X.transform(X_test.reshape(-1, num_features)).reshape(X_test.shape[0], num_sensors, num_features)
    
    train_ds = MultiSourceDataset(X_train_scaled, Y_train, N_train)
    val_ds = MultiSourceDataset(X_val_scaled, Y_val, N_val)
    test_ds = MultiSourceDataset(X_test_scaled, Y_test, N_test)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader, scaler_X
