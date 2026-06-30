import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from dataset.data_loader_multi import get_multi_dataloaders, load_and_merge_datasets, MultiSourceDataset
from network.model_v2 import DualPlanarAcousticInverseModel
from training.train_v2 import hungarian_mse_loss, compute_metrics

def evaluate_dataset(model, scaler_x, device, single_csv, double_csv, output_csv, dataset_name):
    print(f"[*] Evaluating {dataset_name}...")
    X_test, Y_test, N_test = load_and_merge_datasets(
        single_csv=single_csv,
        double_csv=double_csv
    )
    
    df_single = pd.read_csv(single_csv)
    df_double = pd.read_csv(double_csv)
    
    frequencies = []
    scenarios = []
    
    grouped_s = df_single.groupby(['Frequency', 'Source_X', 'Source_Y', 'Source_Z'])
    for name, group in grouped_s:
        if len(group.sort_values(by=['Sensor_Z', 'Sensor_Y', 'Sensor_X'])) == 48:
            frequencies.append(name[0])
            scenarios.append(f"Single ({name[1]},{name[2]},{name[3]})")
            
    grouped_d = df_double.groupby(['Frequency', 'Source_X', 'Source_Y', 'Source_Z',
                                    'Source_X2', 'Source_Y2', 'Source_Z2'])
    for name, group in grouped_d:
        group = group.sort_values(by=['Sensor_Z', 'Sensor_Y', 'Sensor_X'])
        group = group.drop_duplicates(subset=['Sensor_X', 'Sensor_Y', 'Sensor_Z'], keep='first')
        if len(group) == 48:
            frequencies.append(name[0])
            scenarios.append(f"Double ({name[1]},{name[2]},{name[3]})+({name[4]},{name[5]},{name[6]})")

    num_test, num_sensors, num_features = X_test.shape
    X_test_scaled = scaler_x.transform(X_test.reshape(-1, num_features)).reshape(num_test, num_sensors, num_features)
    
    test_ds = MultiSourceDataset(X_test_scaled, Y_test, N_test)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    total_loss = 0.0
    total_err = 0.0
    total_n = 0
    all_preds = []
    idx = 0
    
    with torch.no_grad():
        for x, y, n_src in test_loader:
            x, y, n_src = x.to(device), y.to(device), n_src.to(device)
            B = x.size(0)
            target_coords = y.view(B, 2, 3)

            pred_coords, n_src_logit = model(x)
            coord_loss = hungarian_mse_loss(pred_coords, target_coords, n_src)
            n_src_target = (n_src - 1).unsqueeze(1)
            cls_loss = torch.nn.functional.binary_cross_entropy_with_logits(n_src_logit, n_src_target)
            loss = coord_loss + 0.5 * cls_loss

            total_loss += loss.item() * B
            total_err += compute_metrics(pred_coords, target_coords, n_src) * B
            total_n += B
            
            p = pred_coords.cpu().numpy()
            t = target_coords.cpu().numpy()
            ns = n_src.cpu().numpy()
            
            for i in range(B):
                n_sources = int(ns[i])
                freq = frequencies[idx]
                scene = scenarios[idx]
                
                if n_sources == 1:
                    true1 = t[i, 0]
                    pred1 = p[i, 0]
                    err = np.linalg.norm(pred1 - true1)
                    all_preds.append({
                        'Scenario': scene,
                        'Frequency': freq,
                        'True_X1': true1[0], 'True_Y1': true1[1], 'True_Z1': true1[2],
                        'Pred_X1': pred1[0], 'Pred_Y1': pred1[1], 'Pred_Z1': pred1[2],
                        'True_X2': np.nan, 'True_Y2': np.nan, 'True_Z2': np.nan,
                        'Pred_X2': np.nan, 'Pred_Y2': np.nan, 'Pred_Z2': np.nan,
                        'Avg_Error_cm': err
                    })
                else:
                    true1, true2 = t[i, 0], t[i, 1]
                    pred1, pred2 = p[i, 0], p[i, 1]
                    err_a = np.linalg.norm(pred1 - true1) + np.linalg.norm(pred2 - true2)
                    err_b = np.linalg.norm(pred1 - true2) + np.linalg.norm(pred2 - true1)
                    if err_a <= err_b:
                        avg_err = err_a / 2.0
                    else:
                        pred1, pred2 = pred2, pred1
                        avg_err = err_b / 2.0
                        
                    all_preds.append({
                        'Scenario': scene,
                        'Frequency': freq,
                        'True_X1': true1[0], 'True_Y1': true1[1], 'True_Z1': true1[2],
                        'Pred_X1': pred1[0], 'Pred_Y1': pred1[1], 'Pred_Z1': pred1[2],
                        'True_X2': true2[0], 'True_Y2': true2[1], 'True_Z2': true2[2],
                        'Pred_X2': pred2[0], 'Pred_Y2': pred2[1], 'Pred_Z2': pred2[2],
                        'Avg_Error_cm': avg_err
                    })
                idx += 1

    final_loss = total_loss / total_n
    final_err = total_err / total_n
    print(f"\n{'='*60}")
    print(f"[*] {dataset_name.upper()} RESULTS")
    print(f"[*] Total Samples: {total_n}")
    print(f"[*] Average Loss:  {final_loss:.4f}")
    print(f"[*] Average Error: {final_err:.4f} cm")
    print(f"{'='*60}\n")

    df_res = pd.DataFrame(all_preds)
    # 按场景和频率排序，实现"先输出一个目标点的所有频率，再输出下一个点的所有频率"
    df_res = df_res.sort_values(by=['Scenario', 'Frequency']).reset_index(drop=True)
    
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df_res.to_csv(output_csv, index=False)
    print(f"[*] Detailed predictions saved to {output_csv}")
    
    # 打印前20行预览
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    print(f"\n[*] First 20 Predictions ({dataset_name}):")
    cols_to_print = ['Scenario', 'Frequency', 'Avg_Error_cm', 'Pred_Z1', 'Pred_Z2']
    print(df_res[cols_to_print].head(20))

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Using device: {device}")

    print("[*] Reconstructing original scaler and coord bounds from training data...")
    single_csvs = ['data/Clean_Dataset_single.csv', 'data/Clean_single_test.csv']
    double_csvs = ['data/Clean_Dataset_double.csv', 'data/Clean_double_test.csv']
    train_loader, _, _, scaler_x = get_multi_dataloaders(
        single_csv=single_csvs,
        double_csv=double_csvs,
        batch_size=32, random_state=42
    )
    all_y = train_loader.dataset.Y.numpy()
    all_coords = np.concatenate([all_y[:, :3], all_y[:, 3:]], axis=0)
    min_x, max_x = all_coords[:, 0].min(), all_coords[:, 0].max()
    min_y, max_y = all_coords[:, 1].min(), all_coords[:, 1].max()
    min_z, max_z = all_coords[:, 2].min(), all_coords[:, 2].max()
    coord_bounds = (float(min_x), float(max_x), float(min_y), float(max_y), float(min_z), float(max_z))
    print(f"[*] Coord bounds: X({min_x:.1f},{max_x:.1f}) Y({min_y:.1f},{max_y:.1f}) Z({min_z:.1f},{max_z:.1f})")

    model = DualPlanarAcousticInverseModel(
        input_dim=7, feat_dim=64, grid_size=16, coord_bounds=coord_bounds
    ).to(device)
    model_path = 'checkpoints/best_v2_model.pth'
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 测试集 (Test Data)
    evaluate_dataset(
        model, scaler_x, device,
        single_csv='data/Clean_single_test.csv',
        double_csv='data/Clean_double_test.csv',
        output_csv='outputs_v2/test_new/test_predictions.csv',
        dataset_name='Test Data'
    )
    
    # 训练集 (Training Data - Original dataset)
    evaluate_dataset(
        model, scaler_x, device,
        single_csv='data/Clean_Dataset_single.csv',
        double_csv='data/Clean_Dataset_double.csv',
        output_csv='outputs_v2/test_new/train_predictions.csv',
        dataset_name='Training Data'
    )

if __name__ == '__main__':
    main()
