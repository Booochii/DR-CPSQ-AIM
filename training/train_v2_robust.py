import os
import sys
from pathlib import Path
import glob

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from network.model_v2 import DualPlanarAcousticInverseModel
from training import train_v2_separate as base
from training.train_v2 import compute_metrics, hungarian_mse_loss
from utils.process_separate_exports import process_single, process_double, signal_quality


OUTPUT_DIR = Path("outputs_v2/robust_run")
CHECKPOINT_DIR = Path("checkpoints/robust_run")


def merge_all_raw_exports(kind):
    if kind == "single":
        files = sorted(glob.glob("final_single*.csv"))
        processor = process_single
        output = base.SINGLE_CLEAN
        tmp_prefix = "data/_tmp_robust_single_"
        quality_double = False
    else:
        files = sorted(glob.glob("final_double*.csv"))
        processor = process_double
        output = base.DOUBLE_CLEAN
        tmp_prefix = "data/_tmp_robust_double_"
        quality_double = True
    if not files:
        raise FileNotFoundError(f"No {kind} files found matching final_{kind}*.csv")
    print(f"{kind} raw files:")
    frames = []
    for i, file in enumerate(files):
        print(f"  {file}")
        frames.append(processor(file, f"{tmp_prefix}{i}.csv"))
    merged = pd.concat(frames, ignore_index=True).drop_duplicates()
    merged.to_csv(output, index=False)
    quality = signal_quality(output, is_double=quality_double)
    return {
        f"{kind}_long_rows": len(merged),
        f"{kind}_freq_cases": len(quality),
        f"{kind}_zero_cases": int((~quality["nonzero"]).sum()),
    }


def normalize_acoustic_per_sample(X):
    """Make each frequency sample less dependent on absolute acoustic energy.

    Input remains (N, 48, 7): Sensor_X/Y/Z, Real, Imag, Abs, Phase.
    Real/Imag are divided by per-sample median amplitude. The Abs channel is
    replaced with relative log-amplitude, log(Abs / median(Abs)). Phase is kept.
    """
    X = X.astype(np.float32, copy=True)
    amp = np.maximum(np.abs(X[:, :, 5]), 1e-12)
    scale = np.median(amp, axis=1, keepdims=True)
    scale = np.maximum(scale, 1e-12)
    X[:, :, 3] = X[:, :, 3] / scale
    X[:, :, 4] = X[:, :, 4] / scale
    X[:, :, 5] = np.log(amp / scale + 1e-6)
    X[:, :, 6] = np.arctan2(np.sin(X[:, :, 6]), np.cos(X[:, :, 6]))
    return X


class RobustMultiSourceDataset(Dataset):
    def __init__(self, X, Y, N_sources, augment=False):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)
        self.N_sources = torch.tensor(N_sources, dtype=torch.float32)
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].clone()
        if self.augment:
            # Per-sensor gain mismatch on acoustic channels only.
            gain = torch.exp(torch.randn(x.shape[0], 1) * 0.08)
            x[:, 3:6] *= gain

            # Small phase and feature noise.
            x[:, 3:6] += torch.randn_like(x[:, 3:6]) * 0.025
            x[:, 6] += torch.randn_like(x[:, 6]) * 0.015

            # Occasional weak/missing sensor channels, simulating contact noise.
            keep = (torch.rand(x.shape[0], 1) > 0.04).float()
            x[:, 3:7] *= keep
        return x, self.Y[idx], self.N_sources[idx]


def make_loaders(batch_size=256):
    train_cases, val_cases, test_cases = base.split_cases(base.SINGLE_CLEAN, base.DOUBLE_CLEAN)
    X_train, Y_train, N_train = base.build_arrays(base.SINGLE_CLEAN, base.DOUBLE_CLEAN, train_cases)
    X_val, Y_val, N_val = base.build_arrays(base.SINGLE_CLEAN, base.DOUBLE_CLEAN, val_cases)
    X_test, Y_test, N_test, test_meta = base.build_arrays(
        base.SINGLE_CLEAN, base.DOUBLE_CLEAN, test_cases, return_meta=True
    )

    X_train = normalize_acoustic_per_sample(X_train)
    X_val = normalize_acoustic_per_sample(X_val)
    X_test = normalize_acoustic_per_sample(X_test)

    scaler = StandardScaler()
    num_features = X_train.shape[-1]
    X_train = scaler.fit_transform(X_train.reshape(-1, num_features)).reshape(X_train.shape)
    X_val = scaler.transform(X_val.reshape(-1, num_features)).reshape(X_val.shape)
    X_test = scaler.transform(X_test.reshape(-1, num_features)).reshape(X_test.shape)

    return (
        DataLoader(RobustMultiSourceDataset(X_train, Y_train, N_train, augment=True), batch_size=batch_size, shuffle=True),
        DataLoader(RobustMultiSourceDataset(X_val, Y_val, N_val, augment=False), batch_size=batch_size, shuffle=False),
        DataLoader(RobustMultiSourceDataset(X_test, Y_test, N_test, augment=False), batch_size=batch_size, shuffle=False),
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


def save_frequency_fusion(pred_csv, output_csv):
    df = pd.read_csv(pred_csv)
    rows = []
    for (scenario, n_sources), g in df.groupby(["Scenario", "N_sources"], sort=False):
        row = {
            "Scenario": scenario,
            "N_sources": n_sources,
            "N_freqs": len(g),
        }
        for source_idx in [1, 2]:
            pred_cols = [f"Pred_X{source_idx}", f"Pred_Y{source_idx}", f"Pred_Z{source_idx}"]
            true_cols = [f"True_X{source_idx}", f"True_Y{source_idx}", f"True_Z{source_idx}"]
            pred = g[pred_cols].to_numpy(dtype=float)
            true = g[true_cols].iloc[0].to_numpy(dtype=float)
            if np.isnan(pred).all() or np.isnan(true).any():
                continue
            center = np.nanmedian(pred, axis=0)
            dist = np.linalg.norm(pred - center[None, :], axis=1)
            weights = 1.0 / (dist + 0.25)
            weights = weights / weights.sum()
            fused = (pred * weights[:, None]).sum(axis=0)
            row[f"Fused_X{source_idx}"] = fused[0]
            row[f"Fused_Y{source_idx}"] = fused[1]
            row[f"Fused_Z{source_idx}"] = fused[2]
            row[f"True_X{source_idx}"] = true[0]
            row[f"True_Y{source_idx}"] = true[1]
            row[f"True_Z{source_idx}"] = true[2]
            row[f"Fusion_Error{source_idx}_cm"] = float(np.linalg.norm(fused - true))
            row[f"Mean_Freq_Error{source_idx}_cm"] = float(
                np.nanmean(np.linalg.norm(pred - true[None, :], axis=1))
            )
            row[f"Fusion_Stability{source_idx}_cm"] = float(np.nanmean(dist))
        if n_sources == 1:
            row["Avg_Fusion_Error_cm"] = row.get("Fusion_Error1_cm", np.nan)
        else:
            errs = [row.get("Fusion_Error1_cm", np.nan), row.get("Fusion_Error2_cm", np.nan)]
            row["Avg_Fusion_Error_cm"] = float(np.nanmean(errs))
        rows.append(row)
    fused_df = pd.DataFrame(rows)
    fused_df.to_csv(output_csv, index=False)
    return fused_df


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    Path("data").mkdir(exist_ok=True)
    summary = {}
    summary.update(merge_all_raw_exports("single"))
    summary.update(merge_all_raw_exports("double"))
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
    print(
        f"Coord bounds: X({bounds[0]:.3f},{bounds[1]:.3f}) "
        f"Y({bounds[2]:.3f},{bounds[3]:.3f}) Z({bounds[4]:.3f},{bounds[5]:.3f})"
    )

    model = DualPlanarAcousticInverseModel(input_dim=7, feat_dim=64, grid_size=16, coord_bounds=bounds).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2, eta_min=1e-6)

    best_path = CHECKPOINT_DIR / "best_v2_robust_model.pth"
    scaler_path = CHECKPOINT_DIR / "scaler_X_robust.pkl"
    joblib.dump({"scaler": scaler, "preprocess": "normalize_acoustic_per_sample_v1"}, scaler_path)

    best_val = float("inf")
    history = []
    epochs = int(os.environ.get("V2_EPOCHS", "300"))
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
        if epoch == 1 or epoch % 10 == 0 or val_err <= best_val:
            print(
                f"Epoch {epoch:03d}/{epochs} | train err {train_err:.3f} cm | "
                f"val err {val_err:.3f} cm | val loss {val_loss:.4f}"
            )

    pd.DataFrame(history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    test_loss, test_err = evaluate(model, test_loader, device)
    pred_df = base.save_predictions(model, test_loader, device, test_meta, OUTPUT_DIR / "test_predictions.csv")
    fused_df = save_frequency_fusion(OUTPUT_DIR / "test_predictions.csv", OUTPUT_DIR / "frequency_fused_predictions.csv")

    final = {
        "best_val_err_cm": best_val,
        "test_loss": test_loss,
        "test_err_cm": test_err,
        "test_mean_error_cm": float(pred_df["Avg_Error_cm"].mean()),
        "test_median_error_cm": float(pred_df["Avg_Error_cm"].median()),
        "test_p90_error_cm": float(pred_df["Avg_Error_cm"].quantile(0.90)),
        "test_p95_error_cm": float(pred_df["Avg_Error_cm"].quantile(0.95)),
        "test_max_error_cm": float(pred_df["Avg_Error_cm"].max()),
        "fusion_mean_error_cm": float(fused_df["Avg_Fusion_Error_cm"].mean()),
        "fusion_median_error_cm": float(fused_df["Avg_Fusion_Error_cm"].median()),
        "fusion_p90_error_cm": float(fused_df["Avg_Fusion_Error_cm"].quantile(0.90)),
        "fusion_max_error_cm": float(fused_df["Avg_Fusion_Error_cm"].max()),
        "model_path": str(best_path),
        "scaler_path": str(scaler_path),
        "prediction_csv": str(OUTPUT_DIR / "test_predictions.csv"),
        "frequency_fusion_csv": str(OUTPUT_DIR / "frequency_fused_predictions.csv"),
    }
    pd.Series(final).to_csv(OUTPUT_DIR / "summary.csv", header=False)
    print("Final summary:")
    for key, value in final.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
