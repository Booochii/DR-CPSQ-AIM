import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def main():
    file_path = 'outputs/confidence_ellipsoids/all_predictions.csv'
    df = pd.read_csv(file_path)

    # 1. 计算每个预测点到目标点的均方根误差 (这里实际为欧几里得距离 / Euclidean Error)
    df['RMSE_1'] = np.sqrt((df['Pred_X1'] - df['True_X1'])**2 + 
                           (df['Pred_Y1'] - df['True_Y1'])**2 + 
                           (df['Pred_Z1'] - df['True_Z1'])**2)
    
    df['RMSE_2'] = np.sqrt((df['Pred_X2'] - df['True_X2'])**2 + 
                           (df['Pred_Y2'] - df['True_Y2'])**2 + 
                           (df['Pred_Z2'] - df['True_Z2'])**2)
                           
    # 写回文件
    df.to_csv(file_path, index=False)
    print("已成功将 RMSE_1 和 RMSE_2 写入到 all_predictions.csv")

    # 2. 计算质心并绘制图表对比
    def make_unique_scenario(row):
        if row['Scenario'] == 'Single':
            return f"Single_({int(row['True_X1'])},{int(row['True_Y1'])},{int(row['True_Z1'])})"
        return row['Scenario']

    df['Unique_Scenario'] = df.apply(make_unique_scenario, axis=1)
    grouped = df.groupby('Unique_Scenario')

    labels = []
    centroid_errors = []
    avg_errors = []

    for name, group in grouped:
        true1 = group[['True_X1', 'True_Y1', 'True_Z1']].iloc[0].values
        true2 = group[['True_X2', 'True_Y2', 'True_Z2']].iloc[0].values
        
        preds1 = group[['Pred_X1', 'Pred_Y1', 'Pred_Z1']].values
        preds2 = group[['Pred_X2', 'Pred_Y2', 'Pred_Z2']].values
        
        # 目标点 1
        centroid1 = preds1.mean(axis=0)
        centroid_err1 = np.linalg.norm(centroid1 - true1)
        avg_err1 = group['RMSE_1'].mean()
        
        labels.append(f"{name}_S1")
        centroid_errors.append(centroid_err1)
        avg_errors.append(avg_err1)
        
        # 判断是否为双声源
        is_dual = not np.allclose(true1, true2)
        if is_dual:
            centroid2 = preds2.mean(axis=0)
            centroid_err2 = np.linalg.norm(centroid2 - true2)
            avg_err2 = group['RMSE_2'].mean()
            
            labels.append(f"{name}_S2")
            centroid_errors.append(centroid_err2)
            avg_errors.append(avg_err2)

    # 画图
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 7))
    rects1 = ax.bar(x - width/2, centroid_errors, width, label='Centroid Error')
    rects2 = ax.bar(x + width/2, avg_errors, width, label='Average Error')

    ax.set_ylabel('Error Distance (cm)')
    ax.set_title('Comparison of Centroid Error vs Average Error by Target Point')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.legend()
    
    # 标注数值
    for rect in rects1:
        height = rect.get_height()
        ax.annotate(f'{height:.2f}', xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
    for rect in rects2:
        height = rect.get_height()
        ax.annotate(f'{height:.2f}', xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)

    fig.tight_layout()
    output_img = 'outputs/confidence_ellipsoids/centroid_vs_average_error.png'
    os.makedirs(os.path.dirname(output_img), exist_ok=True)
    plt.savefig(output_img, dpi=300)
    plt.close()
    print(f"已生成对比图表：{output_img}")

if __name__ == '__main__':
    main()
