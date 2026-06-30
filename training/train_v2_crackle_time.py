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
from torch.utils.data import DataLoader, Dataset

from network.model_v2 import CrossPanelFusion, PlanarEncoder, VolumeReconstructor
from training import train_v2_separate as base
from training.train_v2 import compute_metrics, hungarian_mse_loss


WAVEFORM_NPZ = Path(os.environ.get("CRACKLE_TIME_NPZ", "4cm/crackle_time_waveforms_preview.npz"))
METADATA_CSV = Path(os.environ.get("CRACKLE_TIME_METADATA", "4cm/metadata.csv"))
OUTPUT_DIR = Path(os.environ.get("CRACKLE_TIME_OUTPUT_DIR", "outputs_v2/crackle_4cm_time"))
CHECKPOINT_DIR = Path(os.environ.get("CRACKLE_TIME_CHECKPOINT_DIR", "checkpoints/crackle_4cm_time"))


class TimeWaveformDataset(Dataset):
    def __init__(self, signals, targets, n_sources, augment=False):
        self.signals = torch.tensor(signals, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)
        self.n_sources = torch.tensor(n_sources, dtype=torch.float32)
        self.augment = augment

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        x = self.signals[idx].clone()
        y = self.targets[idx]
        n_src = self.n_sources[idx]
        if self.augment:
            gain = torch.exp(torch.randn(1) * 0.08)
            x = x * gain
            x = x + torch.randn_like(x) * 0.015
            if torch.rand(1).item() < 0.20:
                keep = (torch.rand(x.shape[0], 1) > 0.04).float()
                x = x * keep
        return x, y, n_src


class TimeDomainAcousticInverseModel(nn.Module):
    def __init__(self, sensor_coords, feat_dim=64, grid_size=16, coord_bounds=None):
        super().__init__()
        self.grid_size = grid_size
        self.coord_bounds = coord_bounds
        sensor_coords = torch.tensor(sensor_coords, dtype=torch.float32)
        self.register_buffer("sensor_coords", sensor_coords)

        self.temporal_encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=21, stride=4, padding=10),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.Conv1d(16, 32, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, feat_dim, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(feat_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.coord_encoder = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 16), nn.GELU())
        panel_dim = feat_dim + 16
        self.panel_encoder = PlanarEncoder(in_channels=panel_dim, feat_dim=feat_dim)
        self.cross_fusion = CrossPanelFusion(feat_dim=feat_dim, nhead=4, num_layers=2)
        self.volume_reconstructor = VolumeReconstructor(input_dim=feat_dim * 2, grid_size=grid_size, num_sources=2)
        self.num_sources_head = nn.Sequential(nn.Linear(feat_dim * 2, 32), nn.ReLU(), nn.Linear(32, 1))

        z, y, x = torch.meshgrid(
            torch.arange(grid_size, dtype=torch.float32),
            torch.arange(grid_size, dtype=torch.float32),
            torch.arange(grid_size, dtype=torch.float32),
            indexing="ij",
        )
        z = z / (grid_size - 1)
        y = y / (grid_size - 1)
        x = x / (grid_size - 1)
        self.register_buffer("grid_coords", torch.stack([x, y, z], dim=0))

    def _voxel_to_coord(self, heatmap_logits):
        bsz = heatmap_logits.shape[0]
        grid_size = self.grid_size
        probs = torch.softmax(heatmap_logits.view(bsz, -1), dim=-1).view(bsz, 1, grid_size, grid_size, grid_size)
        coords_norm = (probs * self.grid_coords.unsqueeze(0)).sum(dim=(2, 3, 4))
        if self.coord_bounds is None:
            return coords_norm
        min_x, max_x, min_y, max_y, min_z, max_z = self.coord_bounds
        mins = torch.tensor([min_x, min_y, min_z], device=coords_norm.device, dtype=torch.float32)
        maxs = torch.tensor([max_x, max_y, max_z], device=coords_norm.device, dtype=torch.float32)
        ranges = torch.clamp(maxs - mins, min=1e-4)
        return (mins - 0.2 * ranges) + coords_norm * (1.4 * ranges)

    def forward(self, x):
        bsz, n_sensors, n_time = x.shape
        temporal = self.temporal_encoder(x.reshape(bsz * n_sensors, 1, n_time)).view(bsz, n_sensors, -1)
        coord_feat = self.coord_encoder(self.sensor_coords).unsqueeze(0).expand(bsz, -1, -1)
        sensor_feat = torch.cat([temporal, coord_feat], dim=-1)

        y_signs = self.sensor_coords[:, 1]
        front_mask = y_signs > 0
        back_mask = y_signs < 0
        front_data = sensor_feat[:, front_mask]
        back_data = sensor_feat[:, back_mask]
        channels = sensor_feat.shape[-1]
        front_panel = front_data.permute(0, 2, 1).reshape(bsz, channels, 6, 4)
        back_panel = back_data.permute(0, 2, 1).reshape(bsz, channels, 6, 4)

        front_feat = self.panel_encoder(front_panel)
        back_feat = self.panel_encoder(back_panel)
        fused = self.cross_fusion(front_feat, back_feat)
        n_src_logit = self.num_sources_head(fused)
        volume_logits = self.volume_reconstructor(fused)
        coord1 = self._voxel_to_coord(volume_logits[:, 0])
        coord2 = self._voxel_to_coord(volume_logits[:, 1])
        return torch.stack([coord1, coord2], dim=1), n_src_logit


def normalize_signals(signals, downsample):
    if downsample > 1:
        signals = signals[:, :, ::downsample]
    signals = signals.astype(np.float32, copy=True)
    med = np.median(signals, axis=2, keepdims=True)
    mad = np.median(np.abs(signals - med), axis=2, keepdims=True)
    scale = np.maximum(mad * 1.4826, 1e-6)
    signals = (signals - med) / scale
    return np.clip(signals, -8.0, 8.0).astype(np.float32)


def build_targets(meta):
    y, n_sources = [], []
    for _, row in meta.iterrows():
        n_src = int(row["n_sources"])
        coord1 = [float(row["Source_X"]), float(row["Source_Y"]), float(row["Source_Z"])]
        if n_src == 1:
            coord2 = coord1
        else:
            coord2 = [float(row["Source_X2"]), float(row["Source_Y2"]), float(row["Source_Z2"])]
        y.append(coord1 + coord2)
        n_sources.append(n_src)
    return np.asarray(y, dtype=np.float32), np.asarray(n_sources, dtype=np.float32)


def make_loaders(batch_size):
    downsample = int(os.environ.get("CRACKLE_TIME_DOWNSAMPLE", "4"))
    npz = np.load(WAVEFORM_NPZ)
    signals = normalize_signals(npz["signals"], downsample)
    sensor_coords = np.asarray(npz["sensor_coords"], dtype=np.float32)
    meta = pd.read_csv(METADATA_CSV)
    y, n_sources = build_targets(meta)

    train_pool = meta["dataset"].astype(str).str.startswith("train").to_numpy()
    external_mask = meta["dataset"].astype(str).str.startswith("test").to_numpy()
    indices = np.arange(len(meta))
    pool_indices = indices[train_pool]
    external_indices = indices[external_mask]

    train_idx, temp_idx = train_test_split(
        pool_indices, test_size=0.30, random_state=42, stratify=n_sources[pool_indices]
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=42, stratify=n_sources[temp_idx]
    )

    train_loader = DataLoader(
        TimeWaveformDataset(signals[train_idx], y[train_idx], n_sources[train_idx], augment=True),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TimeWaveformDataset(signals[val_idx], y[val_idx], n_sources[val_idx]), batch_size=batch_size, shuffle=False
    )
    test_loader = DataLoader(
        TimeWaveformDataset(signals[test_idx], y[test_idx], n_sources[test_idx]), batch_size=batch_size, shuffle=False
    )
    ext_loader = DataLoader(
        TimeWaveformDataset(signals[external_indices], y[external_indices], n_sources[external_indices]),
        batch_size=batch_size,
        shuffle=False,
    )
    all_y_for_bounds = y
    return (
        train_loader,
        val_loader,
        test_loader,
        ext_loader,
        meta.iloc[test_idx].reset_index(drop=True),
        meta.iloc[external_indices].reset_index(drop=True),
        sensor_coords,
        all_y_for_bounds,
        downsample,
    )


def run_batch(model, x, y, n_src, device):
    x, y, n_src = x.to(device), y.to(device), n_src.to(device)
    target = y.view(x.size(0), 2, 3)
    pred, logit = model(x)
    coord_loss = hungarian_mse_loss(pred, target, n_src)
    cls_loss = nn.functional.binary_cross_entropy_with_logits(logit, (n_src - 1).unsqueeze(1))
    loss = coord_loss + 0.5 * cls_loss
    err = compute_metrics(pred, target, n_src)
    return loss, err


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss, total_err, total_n = 0.0, 0.0, 0
    for x, y, n_src in loader:
        optimizer.zero_grad()
        loss, err = run_batch(model, x, y, n_src, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        total_err += err * x.size(0)
        total_n += x.size(0)
    return total_loss / total_n, total_err / total_n


def evaluate(model, loader, device):
    model.eval()
    total_loss, total_err, total_n = 0.0, 0.0, 0
    with torch.no_grad():
        for x, y, n_src in loader:
            loss, err = run_batch(model, x, y, n_src, device)
            total_loss += loss.item() * x.size(0)
            total_err += err * x.size(0)
            total_n += x.size(0)
    return total_loss / total_n, total_err / total_n


def save_predictions(model, loader, device, meta, output_csv):
    rows, cursor = [], 0
    model.eval()
    with torch.no_grad():
        for x, y, n_src in loader:
            pred = model(x.to(device))[0].cpu().numpy()
            target = y.view(x.size(0), 2, 3).numpy()
            ns = n_src.numpy().astype(int)
            for i in range(x.size(0)):
                row = meta.iloc[cursor].to_dict()
                cursor += 1
                true1, true2 = target[i, 0], target[i, 1]
                pred1, pred2 = pred[i, 0], pred[i, 1]
                if ns[i] == 1:
                    avg_err = float(np.linalg.norm(pred1 - true1))
                    true2 = np.array([np.nan, np.nan, np.nan])
                    pred2 = np.array([np.nan, np.nan, np.nan])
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
                        "dataset": row["dataset"],
                        "Scenario": row["scenario"],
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
    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    return df


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = int(os.environ.get("V2_BATCH_SIZE", "8"))
    epochs = int(os.environ.get("V2_EPOCHS", "300"))

    train_loader, val_loader, test_loader, ext_loader, test_meta, ext_meta, sensor_coords, all_y, downsample = make_loaders(
        batch_size
    )
    all_coords = np.concatenate([all_y[:, :3], all_y[:, 3:]], axis=0)
    bounds = (
        float(all_coords[:, 0].min()),
        float(all_coords[:, 0].max()),
        float(all_coords[:, 1].min()),
        float(all_coords[:, 1].max()),
        float(all_coords[:, 2].min()),
        float(all_coords[:, 2].max()),
    )
    print(f"Device: {device}", flush=True)
    print(f"Downsample: {downsample}", flush=True)
    print(
        f"Cases: train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, "
        f"test={len(test_loader.dataset)}, external={len(ext_loader.dataset)}",
        flush=True,
    )
    print(f"Coord bounds: X({bounds[0]:.3f},{bounds[1]:.3f}) Y({bounds[2]:.3f},{bounds[3]:.3f}) Z({bounds[4]:.3f},{bounds[5]:.3f})", flush=True)

    model = TimeDomainAcousticInverseModel(sensor_coords, feat_dim=48, grid_size=16, coord_bounds=bounds).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=40, T_mult=2, eta_min=1e-6)
    best_path = CHECKPOINT_DIR / "best_v2_crackle_time_model.pth"
    scaler_path = CHECKPOINT_DIR / "time_preprocess.pkl"
    joblib.dump({"preprocess": "per_sensor_mad_normalize", "downsample": downsample, "coord_bounds": bounds}, scaler_path)

    best_val = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        train_loss, train_err = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_err = evaluate(model, val_loader, device)
        scheduler.step(epoch)
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "train_err_cm": train_err, "val_loss": val_loss, "val_err_cm": val_err}
        )
        if val_err < best_val:
            best_val = val_err
            torch.save(model.state_dict(), best_path)
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:03d}/{epochs} | train err {train_err:.3f} cm | val err {val_err:.3f} cm", flush=True)

    pd.DataFrame(history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    test_loss, test_err = evaluate(model, test_loader, device)
    ext_loss, ext_err = evaluate(model, ext_loader, device)
    pred_df = save_predictions(model, test_loader, device, test_meta, OUTPUT_DIR / "test_predictions.csv")
    ext_df = save_predictions(model, ext_loader, device, ext_meta, OUTPUT_DIR / "external_single_test_predictions.csv")
    summary = {
        "best_val_err_cm": best_val,
        "test_loss": test_loss,
        "test_err_cm": test_err,
        "test_mean_error_cm": float(pred_df["Avg_Error_cm"].mean()),
        "test_median_error_cm": float(pred_df["Avg_Error_cm"].median()),
        "test_p90_error_cm": float(pred_df["Avg_Error_cm"].quantile(0.90)),
        "test_max_error_cm": float(pred_df["Avg_Error_cm"].max()),
        "external_single_loss": ext_loss,
        "external_single_err_cm": ext_err,
        "external_single_mean_error_cm": float(ext_df["Avg_Error_cm"].mean()),
        "external_single_median_error_cm": float(ext_df["Avg_Error_cm"].median()),
        "external_single_p90_error_cm": float(ext_df["Avg_Error_cm"].quantile(0.90)),
        "external_single_max_error_cm": float(ext_df["Avg_Error_cm"].max()),
        "model_path": str(best_path),
        "preprocess_path": str(scaler_path),
        "prediction_csv": str(OUTPUT_DIR / "test_predictions.csv"),
        "external_prediction_csv": str(OUTPUT_DIR / "external_single_test_predictions.csv"),
    }
    pd.Series(summary).to_csv(OUTPUT_DIR / "summary.csv", header=False)
    print("Final summary:", flush=True)
    for key, value in summary.items():
        print(f"  {key}: {value}", flush=True)


if __name__ == "__main__":
    main()
