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
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from dataset.data_loader_multi import MultiSourceDataset
from network.model_v2 import DualPlanarAcousticInverseModel
from training import train_v2_separate as base
from training.train_v2 import compute_metrics, hungarian_mse_loss


SINGLE_CLEAN = os.environ.get("CRACKLE_SINGLE_CSV", "4cm/Clean_4cm_crackle_single.csv")
DUAL_CLEAN = os.environ.get("CRACKLE_DUAL_CSV", "4cm/Clean_4cm_crackle_dual.csv")
EXTERNAL_SINGLE_TEST = os.environ.get("CRACKLE_TEST_SINGLE_CSV", "4cm/Clean_4cm_crackle_test_single.csv")
OUTPUT_DIR = Path(os.environ.get("CRACKLE_OUTPUT_DIR", "outputs_v2/crackle_4cm_run"))
CHECKPOINT_DIR = Path(os.environ.get("CRACKLE_CHECKPOINT_DIR", "checkpoints/crackle_4cm_run"))


def normalize_acoustic_per_sample(X):
    X = X.astype(np.float32, copy=True)
    amp = np.maximum(np.abs(X[:, :, 5]), 1e-12)
    scale = np.median(amp, axis=1, keepdims=True)
    scale = np.maximum(scale, 1e-12)
    X[:, :, 3] = X[:, :, 3] / scale
    X[:, :, 4] = X[:, :, 4] / scale
    X[:, :, 5] = np.log(amp / scale + 1e-6)
    X[:, :, 6] = np.arctan2(np.sin(X[:, :, 6]), np.cos(X[:, :, 6]))
    return X


class AugmentedDataset(MultiSourceDataset):
    def __init__(self, X, Y, N_sources, augment=False):
        super().__init__(X, Y, N_sources)
        self.augment = augment

    def __getitem__(self, idx):
        x, y, n_src = super().__getitem__(idx)
        if self.augment:
            x = x.clone()
            gain = torch.exp(torch.randn(x.shape[0], 1) * 0.08)
            x[:, 3:6] *= gain
            x[:, 3:6] += torch.randn_like(x[:, 3:6]) * 0.025
            x[:, 6] += torch.randn_like(x[:, 6]) * 0.015
            keep = (torch.rand(x.shape[0], 1) > 0.04).float()
            x[:, 3:7] *= keep
        return x, y, n_src


def build_single_arrays(single_csv, allowed_cases=None, return_meta=False):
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
        meta_rows.append(
            {"Scenario": f"Single ({coord[0]:.6g},{coord[1]:.6g},{coord[2]:.6g})", "Frequency": float(name[0])}
        )
    X = np.asarray(X_list, dtype=np.float32)
    Y = np.asarray(Y_list, dtype=np.float32)
    N = np.asarray(N_list, dtype=np.float32)
    if return_meta:
        return X, Y, N, pd.DataFrame(meta_rows)
    return X, Y, N


def make_loaders(batch_size=256):
    train_cases, val_cases, test_cases = base.split_cases(SINGLE_CLEAN, DUAL_CLEAN)
    X_train, Y_train, N_train = base.build_arrays(SINGLE_CLEAN, DUAL_CLEAN, train_cases)
    X_val, Y_val, N_val = base.build_arrays(SINGLE_CLEAN, DUAL_CLEAN, val_cases)
    X_test, Y_test, N_test, test_meta = base.build_arrays(SINGLE_CLEAN, DUAL_CLEAN, test_cases, return_meta=True)
    X_ext, Y_ext, N_ext, ext_meta = build_single_arrays(EXTERNAL_SINGLE_TEST, return_meta=True)

    X_train = normalize_acoustic_per_sample(X_train)
    X_val = normalize_acoustic_per_sample(X_val)
    X_test = normalize_acoustic_per_sample(X_test)
    X_ext = normalize_acoustic_per_sample(X_ext)

    scaler = StandardScaler()
    num_features = X_train.shape[-1]
    X_train = scaler.fit_transform(X_train.reshape(-1, num_features)).reshape(X_train.shape).astype(np.float32)
    X_val = scaler.transform(X_val.reshape(-1, num_features)).reshape(X_val.shape).astype(np.float32)
    X_test = scaler.transform(X_test.reshape(-1, num_features)).reshape(X_test.shape).astype(np.float32)
    X_ext = scaler.transform(X_ext.reshape(-1, num_features)).reshape(X_ext.shape).astype(np.float32)

    return (
        DataLoader(AugmentedDataset(X_train, Y_train, N_train, augment=True), batch_size=batch_size, shuffle=True),
        DataLoader(AugmentedDataset(X_val, Y_val, N_val, augment=False), batch_size=batch_size, shuffle=False),
        DataLoader(AugmentedDataset(X_test, Y_test, N_test, augment=False), batch_size=batch_size, shuffle=False),
        DataLoader(AugmentedDataset(X_ext, Y_ext, N_ext, augment=False), batch_size=batch_size, shuffle=False),
        scaler,
        test_meta,
        ext_meta,
        np.concatenate([Y_train, Y_val, Y_test], axis=0),
        Y_ext,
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


def save_frequency_fusion(pred_csv, output_csv):
    df = pd.read_csv(pred_csv)
    rows = []
    for (scenario, n_sources), group in df.groupby(["Scenario", "N_sources"], sort=False):
        row = {"Scenario": scenario, "N_sources": n_sources, "N_freqs": len(group)}
        errors = []
        for source_idx in [1, 2]:
            pred_cols = [f"Pred_X{source_idx}", f"Pred_Y{source_idx}", f"Pred_Z{source_idx}"]
            true_cols = [f"True_X{source_idx}", f"True_Y{source_idx}", f"True_Z{source_idx}"]
            pred = group[pred_cols].to_numpy(dtype=float)
            true = group[true_cols].iloc[0].to_numpy(dtype=float)
            if np.isnan(true).any():
                continue
            center = np.nanmedian(pred, axis=0)
            dist = np.linalg.norm(pred - center[None, :], axis=1)
            weights = 1.0 / (dist + 0.25)
            weights = weights / weights.sum()
            fused = (pred * weights[:, None]).sum(axis=0)
            err = float(np.linalg.norm(fused - true))
            row[f"Fused_X{source_idx}"] = fused[0]
            row[f"Fused_Y{source_idx}"] = fused[1]
            row[f"Fused_Z{source_idx}"] = fused[2]
            row[f"True_X{source_idx}"] = true[0]
            row[f"True_Y{source_idx}"] = true[1]
            row[f"True_Z{source_idx}"] = true[2]
            row[f"Fusion_Error{source_idx}_cm"] = err
            row[f"Freq_Stability{source_idx}_cm"] = float(np.nanmean(dist))
            errors.append(err)
        row["Avg_Fusion_Error_cm"] = float(np.nanmean(errors)) if errors else np.nan
        rows.append(row)
    fused = pd.DataFrame(rows)
    fused.to_csv(output_csv, index=False)
    return fused


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = int(os.environ.get("V2_BATCH_SIZE", "256"))
    epochs = int(os.environ.get("V2_EPOCHS", "300"))

    train_loader, val_loader, test_loader, ext_loader, scaler, test_meta, ext_meta, all_y, ext_y = make_loaders(batch_size)
    all_y_for_bounds = np.concatenate([all_y, ext_y], axis=0)
    all_coords = np.concatenate([all_y_for_bounds[:, :3], all_y_for_bounds[:, 3:]], axis=0)
    bounds = (
        float(all_coords[:, 0].min()),
        float(all_coords[:, 0].max()),
        float(all_coords[:, 1].min()),
        float(all_coords[:, 1].max()),
        float(all_coords[:, 2].min()),
        float(all_coords[:, 2].max()),
    )
    print(f"Device: {device}")
    print(f"Samples: train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, test={len(test_loader.dataset)}")
    print(f"External single test samples: {len(ext_loader.dataset)}")
    print(f"Coord bounds: X({bounds[0]:.3f},{bounds[1]:.3f}) Y({bounds[2]:.3f},{bounds[3]:.3f}) Z({bounds[4]:.3f},{bounds[5]:.3f})")

    model = DualPlanarAcousticInverseModel(input_dim=7, feat_dim=64, grid_size=16, coord_bounds=bounds).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2, eta_min=1e-6)
    best_path = CHECKPOINT_DIR / "best_v2_crackle_4cm_model.pth"
    scaler_path = CHECKPOINT_DIR / "scaler_X_crackle_4cm.pkl"
    joblib.dump({"scaler": scaler, "preprocess": "normalize_acoustic_per_sample_v1"}, scaler_path)

    best_val = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        train_loss, train_err = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_err = evaluate(model, val_loader, device)
        scheduler.step(epoch)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_err_cm": train_err,
                "val_loss": val_loss,
                "val_err_cm": val_err,
            }
        )
        if val_err < best_val:
            best_val = val_err
            torch.save(model.state_dict(), best_path)
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:03d}/{epochs} | train err {train_err:.3f} cm | val err {val_err:.3f} cm")

    pd.DataFrame(history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    test_loss, test_err = evaluate(model, test_loader, device)
    ext_loss, ext_err = evaluate(model, ext_loader, device)

    pred_df = base.save_predictions(model, test_loader, device, test_meta, OUTPUT_DIR / "test_predictions.csv")
    ext_df = base.save_predictions(model, ext_loader, device, ext_meta, OUTPUT_DIR / "external_single_test_predictions.csv")
    fused_df = save_frequency_fusion(OUTPUT_DIR / "test_predictions.csv", OUTPUT_DIR / "frequency_fused_predictions.csv")
    ext_fused_df = save_frequency_fusion(
        OUTPUT_DIR / "external_single_test_predictions.csv", OUTPUT_DIR / "external_single_frequency_fused_predictions.csv"
    )

    summary = {
        "best_val_err_cm": best_val,
        "test_loss": test_loss,
        "test_err_cm": test_err,
        "test_mean_error_cm": float(pred_df["Avg_Error_cm"].mean()),
        "test_median_error_cm": float(pred_df["Avg_Error_cm"].median()),
        "test_p90_error_cm": float(pred_df["Avg_Error_cm"].quantile(0.90)),
        "test_max_error_cm": float(pred_df["Avg_Error_cm"].max()),
        "fusion_mean_error_cm": float(fused_df["Avg_Fusion_Error_cm"].mean()),
        "fusion_median_error_cm": float(fused_df["Avg_Fusion_Error_cm"].median()),
        "external_single_loss": ext_loss,
        "external_single_err_cm": ext_err,
        "external_single_mean_error_cm": float(ext_df["Avg_Error_cm"].mean()),
        "external_single_median_error_cm": float(ext_df["Avg_Error_cm"].median()),
        "external_single_p90_error_cm": float(ext_df["Avg_Error_cm"].quantile(0.90)),
        "external_single_max_error_cm": float(ext_df["Avg_Error_cm"].max()),
        "external_single_fusion_mean_error_cm": float(ext_fused_df["Avg_Fusion_Error_cm"].mean()),
        "external_single_fusion_median_error_cm": float(ext_fused_df["Avg_Fusion_Error_cm"].median()),
        "model_path": str(best_path),
        "scaler_path": str(scaler_path),
        "prediction_csv": str(OUTPUT_DIR / "test_predictions.csv"),
        "external_prediction_csv": str(OUTPUT_DIR / "external_single_test_predictions.csv"),
    }
    pd.Series(summary).to_csv(OUTPUT_DIR / "summary.csv", header=False)
    print("Final summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
