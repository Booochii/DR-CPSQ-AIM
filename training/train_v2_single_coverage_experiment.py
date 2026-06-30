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
from training.train_v2_crackle import build_single_arrays, normalize_acoustic_per_sample


SINGLE_CLEAN = os.environ.get("CRACKLE_SINGLE_CSV", "4cm/Clean_4cm_crackle_single.csv")
OUTPUT_DIR = Path(os.environ.get("COVERAGE_OUTPUT_DIR", "outputs_v2/single_coverage_experiment"))
CHECKPOINT_DIR = Path(os.environ.get("COVERAGE_CHECKPOINT_DIR", "checkpoints/single_coverage_experiment"))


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
            x[:, 3:6] += torch.randn_like(x[:, 3:6]) * 0.02
            x[:, 6] += torch.randn_like(x[:, 6]) * 0.012
        return x, y, n_src


def case_key(coord):
    return ("S", float(coord[0]), float(coord[1]), float(coord[2]))


def select_coverage_cases(single_csv, interior_count=8, boundary_count=8, val_count=6, seed=42):
    df = pd.read_csv(single_csv, usecols=["Source_X", "Source_Y", "Source_Z"])
    points = df.drop_duplicates().to_numpy(dtype=float)
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    rows = []
    for point in points:
        dist = np.linalg.norm(points - point[None, :], axis=1)
        neighbor_count = int(((dist > 1e-6) & (dist <= 4.25)).sum())
        margin = float(np.min(np.r_[point - mins, maxs - point]))
        rows.append(
            {
                "Source_X": point[0],
                "Source_Y": point[1],
                "Source_Z": point[2],
                "neighbor_count_4cm": neighbor_count,
                "bbox_margin_cm": margin,
            }
        )
    stats = pd.DataFrame(rows)
    stats["case_key"] = stats.apply(lambda r: case_key((r.Source_X, r.Source_Y, r.Source_Z)), axis=1)

    interior = stats.sort_values(
        ["neighbor_count_4cm", "bbox_margin_cm", "Source_Z"], ascending=[False, False, True]
    ).head(interior_count)
    remaining = stats[~stats["case_key"].isin(set(interior["case_key"]))]
    boundary = remaining.sort_values(
        ["neighbor_count_4cm", "bbox_margin_cm", "Source_Z"], ascending=[True, True, True]
    ).head(boundary_count)
    remaining = remaining[~remaining["case_key"].isin(set(boundary["case_key"]))]

    rng = np.random.default_rng(seed)
    val_indices = rng.choice(remaining.index.to_numpy(), size=min(val_count, len(remaining)), replace=False)
    val = remaining.loc[val_indices]
    train = remaining.drop(index=val_indices)

    stats["split"] = "train"
    stats.loc[stats["case_key"].isin(set(interior["case_key"])), "split"] = "interior_test"
    stats.loc[stats["case_key"].isin(set(boundary["case_key"])), "split"] = "boundary_test"
    stats.loc[stats["case_key"].isin(set(val["case_key"])), "split"] = "val"

    return (
        set(train["case_key"]),
        set(val["case_key"]),
        set(interior["case_key"]),
        set(boundary["case_key"]),
        stats.drop(columns=["case_key"]),
    )


def make_loader(X, Y, N, scaler=None, fit_scaler=False, batch_size=256, augment=False):
    X = normalize_acoustic_per_sample(X)
    num_features = X.shape[-1]
    if scaler is None:
        scaler = StandardScaler()
    if fit_scaler:
        X = scaler.fit_transform(X.reshape(-1, num_features)).reshape(X.shape).astype(np.float32)
    else:
        X = scaler.transform(X.reshape(-1, num_features)).reshape(X.shape).astype(np.float32)
    loader = DataLoader(AugmentedDataset(X, Y, N, augment=augment), batch_size=batch_size, shuffle=augment)
    return loader, scaler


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


def summarize_predictions(label, df):
    return {
        f"{label}_rows": len(df),
        f"{label}_mean_error_cm": float(df["Avg_Error_cm"].mean()),
        f"{label}_median_error_cm": float(df["Avg_Error_cm"].median()),
        f"{label}_p90_error_cm": float(df["Avg_Error_cm"].quantile(0.90)),
        f"{label}_max_error_cm": float(df["Avg_Error_cm"].max()),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = int(os.environ.get("V2_BATCH_SIZE", "256"))
    epochs = int(os.environ.get("V2_EPOCHS", "300"))
    interior_count = int(os.environ.get("COVERAGE_INTERIOR_COUNT", "8"))
    boundary_count = int(os.environ.get("COVERAGE_BOUNDARY_COUNT", "8"))
    val_count = int(os.environ.get("COVERAGE_VAL_COUNT", "6"))

    train_cases, val_cases, interior_cases, boundary_cases, split_df = select_coverage_cases(
        SINGLE_CLEAN, interior_count=interior_count, boundary_count=boundary_count, val_count=val_count
    )
    split_df.to_csv(OUTPUT_DIR / "coverage_case_splits.csv", index=False)

    X_train, Y_train, N_train = build_single_arrays(SINGLE_CLEAN, train_cases)
    X_val, Y_val, N_val = build_single_arrays(SINGLE_CLEAN, val_cases)
    X_in, Y_in, N_in, meta_in = build_single_arrays(SINGLE_CLEAN, interior_cases, return_meta=True)
    X_bd, Y_bd, N_bd, meta_bd = build_single_arrays(SINGLE_CLEAN, boundary_cases, return_meta=True)

    train_loader, scaler = make_loader(X_train, Y_train, N_train, batch_size=batch_size, fit_scaler=True, augment=True)
    val_loader, _ = make_loader(X_val, Y_val, N_val, scaler=scaler, batch_size=batch_size)
    interior_loader, _ = make_loader(X_in, Y_in, N_in, scaler=scaler, batch_size=batch_size)
    boundary_loader, _ = make_loader(X_bd, Y_bd, N_bd, scaler=scaler, batch_size=batch_size)

    all_y = np.concatenate([Y_train, Y_val, Y_in, Y_bd], axis=0)
    all_coords = np.concatenate([all_y[:, :3], all_y[:, 3:]], axis=0)
    bounds = (
        float(all_coords[:, 0].min()),
        float(all_coords[:, 0].max()),
        float(all_coords[:, 1].min()),
        float(all_coords[:, 1].max()),
        float(all_coords[:, 2].min()),
        float(all_coords[:, 2].max()),
    )

    print(f"Device: {device}")
    print(
        "Cases: "
        f"train={len(train_cases)}, val={len(val_cases)}, "
        f"interior_test={len(interior_cases)}, boundary_test={len(boundary_cases)}"
    )
    print(
        f"Samples: train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, "
        f"interior_test={len(interior_loader.dataset)}, boundary_test={len(boundary_loader.dataset)}"
    )
    print(f"Coord bounds: X({bounds[0]:.3f},{bounds[1]:.3f}) Y({bounds[2]:.3f},{bounds[3]:.3f}) Z({bounds[4]:.3f},{bounds[5]:.3f})")

    model = DualPlanarAcousticInverseModel(input_dim=7, feat_dim=64, grid_size=16, coord_bounds=bounds).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2, eta_min=1e-6)
    best_path = CHECKPOINT_DIR / "best_v2_single_coverage_model.pth"
    scaler_path = CHECKPOINT_DIR / "scaler_X_single_coverage.pkl"
    joblib.dump({"scaler": scaler, "preprocess": "normalize_acoustic_per_sample_v1", "coord_bounds": bounds}, scaler_path)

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
    interior_loss, interior_err = evaluate(model, interior_loader, device)
    boundary_loss, boundary_err = evaluate(model, boundary_loader, device)
    in_df = base.save_predictions(model, interior_loader, device, meta_in, OUTPUT_DIR / "interior_test_predictions.csv")
    bd_df = base.save_predictions(model, boundary_loader, device, meta_bd, OUTPUT_DIR / "boundary_test_predictions.csv")

    summary = {
        "best_val_err_cm": best_val,
        "interior_loss": interior_loss,
        "interior_err_cm": interior_err,
        "boundary_loss": boundary_loss,
        "boundary_err_cm": boundary_err,
        **summarize_predictions("interior", in_df),
        **summarize_predictions("boundary", bd_df),
        "model_path": str(best_path),
        "scaler_path": str(scaler_path),
        "interior_prediction_csv": str(OUTPUT_DIR / "interior_test_predictions.csv"),
        "boundary_prediction_csv": str(OUTPUT_DIR / "boundary_test_predictions.csv"),
        "case_split_csv": str(OUTPUT_DIR / "coverage_case_splits.csv"),
    }
    pd.Series(summary).to_csv(OUTPUT_DIR / "summary.csv", header=False)
    print("Final summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
