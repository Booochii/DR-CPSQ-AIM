import os
import sys
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from dataset.data_loader_multi import MultiSourceDataset
from network.model_v2 import DualPlanarAcousticInverseModel
from training.train_v2 import compute_metrics, hungarian_mse_loss
from utils.process_separate_exports import process_all


SINGLE_RAW = "final_single.csv"
DOUBLE_RAW = "final_double.csv"
SINGLE_CLEAN = "data/Clean_final_single.csv"
DOUBLE_CLEAN = "data/Clean_final_double.csv"
OUTPUT_DIR = Path("outputs_v2/separate_run")
CHECKPOINT_DIR = Path("checkpoints/separate_run")


def _case_key(row, is_double):
    if is_double:
        return (
            "D",
            float(row["Source_X"]),
            float(row["Source_Y"]),
            float(row["Source_Z"]),
            float(row["Source_X2"]),
            float(row["Source_Y2"]),
            float(row["Source_Z2"]),
        )
    return ("S", float(row["Source_X"]), float(row["Source_Y"]), float(row["Source_Z"]))


def split_cases(single_csv, double_csv, test_size=0.15, val_size=0.15, random_state=42):
    single_df = pd.read_csv(single_csv)
    double_df = pd.read_csv(double_csv)
    single_cases = single_df[["Source_X", "Source_Y", "Source_Z"]].drop_duplicates()
    single_cases["case_key"] = single_cases.apply(lambda r: _case_key(r, False), axis=1)
    single_cases["n_sources"] = 1
    double_cases = double_df[
        ["Source_X", "Source_Y", "Source_Z", "Source_X2", "Source_Y2", "Source_Z2"]
    ].drop_duplicates()
    double_cases["case_key"] = double_cases.apply(lambda r: _case_key(r, True), axis=1)
    double_cases["n_sources"] = 2
    cases = pd.concat(
        [single_cases[["case_key", "n_sources"]], double_cases[["case_key", "n_sources"]]], ignore_index=True
    )
    train_cases, temp_cases = train_test_split(
        cases, test_size=test_size + val_size, random_state=random_state, stratify=cases["n_sources"]
    )
    val_ratio = val_size / (test_size + val_size)
    val_cases, test_cases = train_test_split(
        temp_cases, test_size=1 - val_ratio, random_state=random_state, stratify=temp_cases["n_sources"]
    )
    return set(train_cases.case_key), set(val_cases.case_key), set(test_cases.case_key)


def build_arrays(single_csv, double_csv, allowed_cases=None, return_meta=False):
    feature_cols = ["Sensor_X", "Sensor_Y", "Sensor_Z", "Real", "Imag", "Abs", "Phase"]
    X_list, Y_list, N_list, meta_rows = [], [], [], []
    single_df = pd.read_csv(single_csv)
    for name, group in single_df.groupby(["Frequency", "Source_X", "Source_Y", "Source_Z"], sort=False):
        case_key = ("S", float(name[1]), float(name[2]), float(name[3]))
        if allowed_cases is not None and case_key not in allowed_cases:
            continue
        group = group.sort_values(["Sensor_Z", "Sensor_Y", "Sensor_X"]).drop_duplicates(
            ["Sensor_X", "Sensor_Y", "Sensor_Z"], keep="first"
        )
        if len(group) != 48:
            continue
        coord = [float(name[1]), float(name[2]), float(name[3])]
        X_list.append(group[feature_cols].to_numpy(dtype=np.float32))
        Y_list.append(coord + coord)
        N_list.append(1)
        meta_rows.append({"Scenario": f"Single ({coord[0]:.6g},{coord[1]:.6g},{coord[2]:.6g})", "Frequency": float(name[0])})

    double_df = pd.read_csv(double_csv)
    group_cols = ["Frequency", "Source_X", "Source_Y", "Source_Z", "Source_X2", "Source_Y2", "Source_Z2"]
    for name, group in double_df.groupby(group_cols, sort=False):
        case_key = ("D", float(name[1]), float(name[2]), float(name[3]), float(name[4]), float(name[5]), float(name[6]))
        if allowed_cases is not None and case_key not in allowed_cases:
            continue
        group = group.sort_values(["Sensor_Z", "Sensor_Y", "Sensor_X"]).drop_duplicates(
            ["Sensor_X", "Sensor_Y", "Sensor_Z"], keep="first"
        )
        if len(group) != 48:
            continue
        coord1 = [float(name[1]), float(name[2]), float(name[3])]
        coord2 = [float(name[4]), float(name[5]), float(name[6])]
        X_list.append(group[feature_cols].to_numpy(dtype=np.float32))
        Y_list.append(coord1 + coord2)
        N_list.append(2)
        meta_rows.append(
            {
                "Scenario": (
                    f"Double ({coord1[0]:.6g},{coord1[1]:.6g},{coord1[2]:.6g})+"
                    f"({coord2[0]:.6g},{coord2[1]:.6g},{coord2[2]:.6g})"
                ),
                "Frequency": float(name[0]),
            }
        )
    X = np.asarray(X_list, dtype=np.float32)
    Y = np.asarray(Y_list, dtype=np.float32)
    N = np.asarray(N_list, dtype=np.float32)
    if return_meta:
        return X, Y, N, pd.DataFrame(meta_rows)
    return X, Y, N


def make_loaders(batch_size=128):
    train_cases, val_cases, test_cases = split_cases(SINGLE_CLEAN, DOUBLE_CLEAN)
    X_train, Y_train, N_train = build_arrays(SINGLE_CLEAN, DOUBLE_CLEAN, train_cases)
    X_val, Y_val, N_val = build_arrays(SINGLE_CLEAN, DOUBLE_CLEAN, val_cases)
    X_test, Y_test, N_test, test_meta = build_arrays(SINGLE_CLEAN, DOUBLE_CLEAN, test_cases, return_meta=True)
    scaler = StandardScaler()
    num_features = X_train.shape[-1]
    X_train = scaler.fit_transform(X_train.reshape(-1, num_features)).reshape(X_train.shape)
    X_val = scaler.transform(X_val.reshape(-1, num_features)).reshape(X_val.shape)
    X_test = scaler.transform(X_test.reshape(-1, num_features)).reshape(X_test.shape)
    return (
        DataLoader(MultiSourceDataset(X_train, Y_train, N_train), batch_size=batch_size, shuffle=True),
        DataLoader(MultiSourceDataset(X_val, Y_val, N_val), batch_size=batch_size, shuffle=False),
        DataLoader(MultiSourceDataset(X_test, Y_test, N_test), batch_size=batch_size, shuffle=False),
        scaler,
        test_meta,
        np.concatenate([Y_train, Y_val, Y_test], axis=0),
    )


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss, total_err, total_n = 0.0, 0.0, 0
    for x, y, n_src in loader:
        x, y, n_src = x.to(device), y.to(device), n_src.to(device)
        batch_size = x.size(0)
        target = y.view(batch_size, 2, 3)
        optimizer.zero_grad()
        pred, logit = model(x)
        coord_loss = hungarian_mse_loss(pred, target, n_src)
        cls_loss = nn.functional.binary_cross_entropy_with_logits(logit, (n_src - 1).unsqueeze(1))
        loss = coord_loss + 0.5 * cls_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += loss.item() * batch_size
        total_err += compute_metrics(pred, target, n_src) * batch_size
        total_n += batch_size
    return total_loss / total_n, total_err / total_n


def evaluate(model, loader, device):
    model.eval()
    total_loss, total_err, total_n = 0.0, 0.0, 0
    with torch.no_grad():
        for x, y, n_src in loader:
            x, y, n_src = x.to(device), y.to(device), n_src.to(device)
            batch_size = x.size(0)
            target = y.view(batch_size, 2, 3)
            pred, logit = model(x)
            coord_loss = hungarian_mse_loss(pred, target, n_src)
            cls_loss = nn.functional.binary_cross_entropy_with_logits(logit, (n_src - 1).unsqueeze(1))
            loss = coord_loss + 0.5 * cls_loss
            total_loss += loss.item() * batch_size
            total_err += compute_metrics(pred, target, n_src) * batch_size
            total_n += batch_size
    return total_loss / total_n, total_err / total_n


def save_predictions(model, loader, device, meta, output_csv):
    model.eval()
    rows, cursor = [], 0
    with torch.no_grad():
        for x, y, n_src in loader:
            x, y, n_src = x.to(device), y.to(device), n_src.to(device)
            batch_size = x.size(0)
            target = y.view(batch_size, 2, 3).cpu().numpy()
            pred = model(x)[0].cpu().numpy()
            ns = n_src.cpu().numpy().astype(int)
            for i in range(batch_size):
                row = meta.iloc[cursor].to_dict()
                cursor += 1
                true1, true2 = target[i, 0], target[i, 1]
                pred1, pred2 = pred[i, 0], pred[i, 1]
                if ns[i] == 1:
                    avg_err = float(np.linalg.norm(pred1 - true1))
                    pred2 = np.array([np.nan, np.nan, np.nan])
                    true2 = np.array([np.nan, np.nan, np.nan])
                else:
                    err_a = np.linalg.norm(pred1 - true1) + np.linalg.norm(pred2 - true2)
                    err_b = np.linalg.norm(pred1 - true2) + np.linalg.norm(pred2 - true1)
                    if err_b < err_a:
                        pred1, pred2 = pred2, pred1
                        avg_err = float(err_b / 2.0)
                    else:
                        avg_err = float(err_a / 2.0)
                rows.append(
                    {
                        **row,
                        "N_sources": ns[i],
                        "True_X1": true1[0],
                        "True_Y1": true1[1],
                        "True_Z1": true1[2],
                        "Pred_X1": pred1[0],
                        "Pred_Y1": pred1[1],
                        "Pred_Z1": pred1[2],
                        "True_X2": true2[0],
                        "True_Y2": true2[1],
                        "True_Z2": true2[2],
                        "Pred_X2": pred2[0],
                        "Pred_Y2": pred2[1],
                        "Pred_Z2": pred2[2],
                        "Avg_Error_cm": avg_err,
                    }
                )
    df = pd.DataFrame(rows).sort_values(["N_sources", "Scenario", "Frequency"]).reset_index(drop=True)
    df.to_csv(output_csv, index=False)
    return df


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    summary = process_all(SINGLE_RAW, DOUBLE_RAW, SINGLE_CLEAN, DOUBLE_CLEAN)
    print("Processed separate COMSOL exports:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    if summary["single_zero_cases"] or summary["double_zero_cases"]:
        raise RuntimeError("Found zero acoustic response cases; please inspect the data before training.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    batch_size = int(os.environ.get("V2_BATCH_SIZE", "256"))
    train_loader, val_loader, test_loader, scaler, test_meta, all_y = make_loaders(batch_size=batch_size)
    print(f"Split samples: train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, test={len(test_loader.dataset)}")

    all_coords = np.concatenate([all_y[:, :3], all_y[:, 3:]], axis=0)
    bounds = (
        float(all_coords[:, 0].min()),
        float(all_coords[:, 0].max()),
        float(all_coords[:, 1].min()),
        float(all_coords[:, 1].max()),
        float(all_coords[:, 2].min()),
        float(all_coords[:, 2].max()),
    )
    print(f"Coord bounds: X({bounds[0]:.3f},{bounds[1]:.3f}) Y({bounds[2]:.3f},{bounds[3]:.3f}) Z({bounds[4]:.3f},{bounds[5]:.3f})")
    model = DualPlanarAcousticInverseModel(input_dim=7, feat_dim=64, grid_size=16, coord_bounds=bounds).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2, eta_min=1e-6)

    best_path = CHECKPOINT_DIR / "best_v2_separate_model.pth"
    scaler_path = CHECKPOINT_DIR / "scaler_X_separate.pkl"
    joblib.dump(scaler, scaler_path)
    best_val = float("inf")
    history = []
    epochs = int(os.environ.get("V2_EPOCHS", "300"))
    for epoch in range(1, epochs + 1):
        train_loss, train_err = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_err = evaluate(model, val_loader, device)
        scheduler.step(epoch)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_err_cm": train_err, "val_loss": val_loss, "val_err_cm": val_err})
        if val_err < best_val:
            best_val = val_err
            torch.save(model.state_dict(), best_path)
        if epoch == 1 or epoch % 10 == 0 or val_err <= best_val:
            print(f"Epoch {epoch:03d}/{epochs} | train err {train_err:.3f} cm | val err {val_err:.3f} cm | val loss {val_loss:.4f}")

    pd.DataFrame(history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    test_loss, test_err = evaluate(model, test_loader, device)
    pred_df = save_predictions(model, test_loader, device, test_meta, OUTPUT_DIR / "test_predictions.csv")
    final = {
        "best_val_err_cm": best_val,
        "test_loss": test_loss,
        "test_err_cm": test_err,
        "test_mean_error_cm": float(pred_df["Avg_Error_cm"].mean()),
        "test_median_error_cm": float(pred_df["Avg_Error_cm"].median()),
        "test_p90_error_cm": float(pred_df["Avg_Error_cm"].quantile(0.90)),
        "test_p95_error_cm": float(pred_df["Avg_Error_cm"].quantile(0.95)),
        "test_max_error_cm": float(pred_df["Avg_Error_cm"].max()),
        "model_path": str(best_path),
        "scaler_path": str(scaler_path),
        "prediction_csv": str(OUTPUT_DIR / "test_predictions.csv"),
    }
    pd.Series(final).to_csv(OUTPUT_DIR / "summary.csv", header=False)
    print("Final summary:")
    for key, value in final.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
