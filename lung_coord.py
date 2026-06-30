import pandas as pd
import random

file_path = "E:\\desktop\\Lung_Nodes.csv"
print("正在读取纯净坐标数据...")

# 1. 暴力安全读取
data = []
with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
    for line in f:
        line = line.replace(',', ' ').replace(';', ' ')
        parts = line.split()
        if len(parts) >= 3:
            try:
                data.append([float(parts[0]), float(parts[1]), float(parts[2])])
            except ValueError:
                continue

df = pd.DataFrame(data, columns=['x', 'y', 'z'])
unique_points = df.drop_duplicates().values.tolist()

# ---------------------------------------------------------
# 🚨 核心修改：时间预算控制抽样 (Monte Carlo 策略)
# ---------------------------------------------------------
N_SINGLE = 500  # 单声源跑 500 个 (耗时约 100 小时)
N_DOUBLE = 100  # 双声源跑 100 个 (耗时约 20 小时)
# 总计耗时约 5 天！

print(f"\n正在从 {len(unique_points)} 个点中随机抽取 {N_SINGLE} 个单声源...")
sampled_singles = random.sample(unique_points, N_SINGLE)

parameters_list = []

# 【生成单声源】
for p in sampled_singles:
    parameters_list.append([p[0], p[1], p[2], 999, 999, 999])

# 【生成双声源】
print(f"正在随机抽取 {N_DOUBLE} 对双声源...")
# 为了保证双声源的两个点不重合，我们先抽 200 个点，再两两配对
double_pool = random.sample(unique_points, N_DOUBLE * 2)
for i in range(0, len(double_pool), 2):
    p0 = double_pool[i]
    p1 = double_pool[i+1]
    parameters_list.append([p0[0], p0[1], p0[2], p1[0], p1[1], p1[2]])

# ---------------------------------------------------------
# 导出为 COMSOL 专用格式
# ---------------------------------------------------------
output_df = pd.DataFrame(parameters_list, columns=['x0', 'y0', 'z0', 'x1', 'y1', 'z1'])
output_file = "COMSOL_Budget_Sweep.txt"
output_df.to_csv(output_file, sep=' ', index=False)

print(f"\n✅ 救命版扫描表生成完毕: {output_file}")
print(f"总工况数被严格限制在: {len(output_df)} 组。预计总耗时: {len(output_df) * 12 / 60:.1f} 小时。")