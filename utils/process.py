"""
COMSOL 声学数据清洗脚本
自动检测单声源 (x0,y0,z0) 和双声源 (x0,y0,z0,x1,y1,z1) 格式。
"""
import pandas as pd
import re
import sys
import os

def process_comsol_csv(file_path, output_path):
    """处理 COMSOL 导出的 CSV，支持单声源和双声源。"""
    
    # 1. 智能寻找表头行
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    header_idx = 0
    for i, l in enumerate(lines):
        if l.startswith('% x0') or 'x0' in l.lower():
            header_idx = i
            break
    
    # 2. 读取数据并清理列名
    df = pd.read_csv(file_path, skiprows=header_idx, encoding='utf-8')
    df.rename(columns={df.columns[0]: df.columns[0].replace('%', '').strip()}, inplace=True)
    
    # 3. 动态寻找标签列 — 自动检测是否有 x1,y1,z1
    meta_cols = {}
    is_dual_source = False
    for col in df.columns:
        col_lower = col.lower().strip()
        if 'freq' in col_lower:
            meta_cols['Frequency'] = col
        elif 'x0' in col_lower and 'Source_X' not in meta_cols:
            meta_cols['Source_X'] = col
        elif 'y0' in col_lower and 'Source_Y' not in meta_cols:
            meta_cols['Source_Y'] = col
        elif 'z0' in col_lower and 'Source_Z' not in meta_cols:
            meta_cols['Source_Z'] = col
        elif 'x1' in col_lower and 'Source_X2' not in meta_cols:
            meta_cols['Source_X2'] = col
            is_dual_source = True
        elif 'y1' in col_lower and 'Source_Y2' not in meta_cols:
            meta_cols['Source_Y2'] = col
        elif 'z1' in col_lower and 'Source_Z2' not in meta_cols:
            meta_cols['Source_Z2'] = col
    
    print(f"[*] 检测到 {'双声源' if is_dual_source else '单声源'} 数据格式")
    print(f"[*] 标签列: {list(meta_cols.keys())}")
    
    # 4. 精准提取 48 探针特征
    sensor_dict = {}
    for col in df.columns:
        if col in meta_cols.values():
            continue
        
        coord_match = re.search(r'\(([-\d\.eE\+]+,\s*[-\d\.eE\+]+,\s*[-\d\.eE\+]+)\)', col)
        if coord_match:
            coord_str = coord_match.group(1).replace(' ', '')
            feature_prefix = col[:coord_match.start()].strip().lower()
            
            feature_name = 'Unknown'
            if 'real' in feature_prefix or '实' in feature_prefix:
                feature_name = 'Real'
            elif 'imag' in feature_prefix or '虚' in feature_prefix:
                feature_name = 'Imag'
            elif 'abs' in feature_prefix or '幅' in feature_prefix:
                feature_name = 'Abs'
            elif 'arg' in feature_prefix or '相' in feature_prefix:
                feature_name = 'Phase'
            else:
                continue
            
            if coord_str not in sensor_dict:
                sensor_dict[coord_str] = {}
            sensor_dict[coord_str][feature_name] = df[col].values
    
    print(f"[*] 识别到 {len(sensor_dict)} 个传感器")
    
    # 5. 重组为长表
    reformatted_data = []
    for i in range(len(df)):
        freq = df[meta_cols['Frequency']].iloc[i]
        src_x = df[meta_cols['Source_X']].iloc[i]
        src_y = df[meta_cols['Source_Y']].iloc[i]
        src_z = df[meta_cols['Source_Z']].iloc[i]
        
        if is_dual_source:
            src_x2 = df[meta_cols['Source_X2']].iloc[i]
            src_y2 = df[meta_cols['Source_Y2']].iloc[i]
            src_z2 = df[meta_cols['Source_Z2']].iloc[i]
        
        for coords_str, features in sensor_dict.items():
            sx, sy, sz = map(float, coords_str.split(','))
            
            real_val = features.get('Real', [None]*len(df))[i]
            imag_val = features.get('Imag', [None]*len(df))[i]
            abs_val = features.get('Abs', [None]*len(df))[i]
            phase_val = features.get('Phase', [None]*len(df))[i]
            
            row = [freq, src_x, src_y, src_z]
            if is_dual_source:
                row += [src_x2, src_y2, src_z2]
            row += [sx, sy, sz, real_val, imag_val, abs_val, phase_val]
            reformatted_data.append(row)
    
    columns = ['Frequency', 'Source_X', 'Source_Y', 'Source_Z']
    if is_dual_source:
        columns += ['Source_X2', 'Source_Y2', 'Source_Z2']
    columns += ['Sensor_X', 'Sensor_Y', 'Sensor_Z', 'Real', 'Imag', 'Abs', 'Phase']
    
    new_df = pd.DataFrame(reformatted_data, columns=columns)
    
    print(f"[*] 整理完成！总数据量: {new_df.shape[0]} 行 × {new_df.shape[1]} 列")
    
    if is_dual_source:
        unique_pairs = new_df[['Source_X','Source_Y','Source_Z','Source_X2','Source_Y2','Source_Z2']].drop_duplicates()
        print(f"[*] 共 {len(unique_pairs)} 种声源组合")
    else:
        unique_srcs = new_df[['Source_X','Source_Y','Source_Z']].drop_duplicates()
        print(f"[*] 共 {len(unique_srcs)} 个声源点位")
    
    new_df.to_csv(output_path, index=False)
    print(f"[*] 已保存到: {output_path}")
    return new_df


if __name__ == '__main__':
    # 处理单声源
    print("=" * 60)
    print("处理单声源数据")
    print("=" * 60)
    process_comsol_csv('data/48_ssingle.csv', 'data/Clean_Dataset_single.csv')
    
    print()
    
    # 处理双声源
    print("=" * 60)
    print("处理双声源数据")
    print("=" * 60)
    process_comsol_csv('data/48_ddouble.csv', 'data/Clean_Dataset_double.csv')