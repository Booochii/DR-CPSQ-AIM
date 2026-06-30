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
from torch.utils.data import DataLoader, Dataset

from network.model_v2 import CrossPanelFusion, PlanarEncoder, VolumeReconstructor
from training import train_v2_separate as base
from training.train_v2_crackle import save_frequency_fusion
from training.train_v2 import compute_metrics, hungarian_mse_loss


SINGLE_CLEAN = os.environ.get("CRACKLE_SINGLE_CSV", "4cm/Clean_4cm_crackle_single.csv")
DUAL_CLEAN = os.environ.get("CRACKLE_DUAL_CSV", "4cm/Clean_4cm_crackle_dual.csv")
EXTERNAL_SINGLE_TEST = os.environ.get("CRACKLE_TEST_SINGLE_CSV", "4cm/Clean_4cm_crackle_test_single.csv")
WAVEFORM_NPZ = Path(os.environ.get("CRACKLE_TIME_NPZ", "4cm/crackle_time_waveforms_preview.npz"))
METADATA_CSV = Path(os.environ.get("CRACKLE_TIME_METADATA", "4cm/metadata.csv"))
OUTPUT_DIR = Path(os.environ.get("FUSION_OUTPUT_DIR", "outputs_v2/crackle_4cm_freq_time_fusion"))
CHECKPOINT_DIR = Path(os.environ.get("FUSION_CHECKPOINT_DIR", "checkpoints/crackle_4cm_freq_time_fusion"))


def filter_cases_by_mode(cases, mode):
    if mode == "mixed":
        return cases
    prefix = {"single": "S", "dual": "D"}[mode]
    return {case for case in cases if case[0] == prefix}


def normalize_acoustic_per_sample(x):
    x = x.astype(np.float32, copy=True)
    amp = np.maximum(np.abs(x[:, :, 5]), 1e-12)
    scale = np.median(amp, axis=1, keepdims=True)
    scale = np.maximum(scale, 1e-12)
    x[:, :, 3] = x[:, :, 3] / scale
    x[:, :, 4] = x[:, :, 4] / scale
    x[:, :, 5] = np.log(amp / scale + 1e-6)
    x[:, :, 6] = np.arctan2(np.sin(x[:, :, 6]), np.cos(x[:, :, 6]))
    return x


def normalize_signals(signals, downsample):
    if downsample > 1:
        signals = signals[:, :, ::downsample]
    signals = signals.astype(np.float32, copy=True)
    med = np.median(signals, axis=2, keepdims=True)
    mad = np.median(np.abs(signals - med), axis=2, keepdims=True)
    scale = np.maximum(mad * 1.4826, 1e-6)
    signals = (signals - med) / scale
    return np.clip(signals, -8.0, 8.0).astype(np.float32)


def coord_key(values, n_sources):
    vals = [round(float(v), 4) for v in values]
    if int(n_sources) == 1:
        return ("S", vals[0], vals[1], vals[2])
    a = tuple(vals[:3])
    b = tuple(vals[3:6])
    return ("D",) + tuple(sorted([a, b]))


def build_waveform_lookup():
    downsample = int(os.environ.get("CRACKLE_TIME_DOWNSAMPLE", "8"))
    npz = np.load(WAVEFORM_NPZ)
    signals = normalize_signals(npz["signals"], downsample)
    sensor_coords = np.asarray(npz["sensor_coords"], dtype=np.float32)
    meta = pd.read_csv(METADATA_CSV)
    lookup = {}
    for idx, row in meta.iterrows():
        n_src = int(row["n_sources"])
        values = [row["Source_X"], row["Source_Y"], row["Source_Z"]]
        if n_src == 2:
            values += [row["Source_X2"], row["Source_Y2"], row["Source_Z2"]]
        lookup[coord_key(values, n_src)] = signals[idx]
    return lookup, sensor_coords, downsample


def build_single_external(single_csv, allowed_cases=None, return_meta=False):
    feature_cols = ["Sensor_X", "Sensor_Y", "Sensor_Z", "Real", "Imag", "Abs", "Phase"]
    x_list, y_list, n_list, meta_rows, keys = [], [], [], [], []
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
        x_list.append(group[feature_cols].to_numpy(dtype=np.float32))
        y_list.append(coord + coord)
        n_list.append(1)
        keys.append(coord_key(coord, 1))
        meta_rows.append({"Scenario": f"Single ({coord[0]:.6g},{coord[1]:.6g},{coord[2]:.6g})", "Frequency": float(name[0])})
    out = (
        np.asarray(x_list, dtype=np.float32),
        np.asarray(y_list, dtype=np.float32),
        np.asarray(n_list, dtype=np.float32),
        keys,
        pd.DataFrame(meta_rows),
    )
    return out if return_meta else out[:4]


def build_train_arrays(single_csv, double_csv, allowed_cases=None, return_meta=False):
    x, y, n, meta = base.build_arrays(single_csv, double_csv, allowed_cases, return_meta=True)
    keys = []
    for row in y:
        if np.allclose(row[:3], row[3:6]):
            keys.append(coord_key(row[:3], 1))
        else:
            keys.append(coord_key(row, 2))
    return (x, y, n, keys, meta) if return_meta else (x, y, n, keys)


class FusionDataset(Dataset):
    def __init__(self, x_freq, x_time, y, n_sources, augment=False):
        self.x_freq = torch.tensor(x_freq, dtype=torch.float32)
        self.x_time = torch.tensor(x_time, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.n_sources = torch.tensor(n_sources, dtype=torch.float32)
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        xf = self.x_freq[idx].clone()
        xt = self.x_time[idx].clone()
        y = self.y[idx]
        n_src = self.n_sources[idx]
        if self.augment:
            gain = torch.exp(torch.randn(1) * 0.08)
            xf[:, 3:6] *= gain
            xf[:, 3:6] += torch.randn_like(xf[:, 3:6]) * 0.02
            xf[:, 6] += torch.randn_like(xf[:, 6]) * 0.012
            xt = xt * gain + torch.randn_like(xt) * 0.012
        return xf, xt, y, n_src


class FrequencyTimeFusionModel(nn.Module):
    def __init__(
        self,
        sensor_coords,
        feat_dim=64,
        grid_size=16,
        coord_bounds=None,
        fusion_mode="concat",
        time_scale=0.1,
        time_dropout=0.0,
        residual_l2_weight=0.0,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.coord_bounds = coord_bounds
        self.fusion_mode = fusion_mode
        self.time_scale = time_scale
        self.time_dropout = time_dropout
        self.residual_l2_weight = residual_l2_weight
        self.last_residual_penalty = None
        self.acoustic_features = [3, 4, 5, 6]
        sensor_coords = torch.tensor(sensor_coords, dtype=torch.float32)
        self.register_buffer("sensor_coords", sensor_coords)

        self.freq_panel_encoder = PlanarEncoder(in_channels=4, feat_dim=feat_dim)
        self.freq_cross_fusion = CrossPanelFusion(feat_dim=feat_dim, nhead=4, num_layers=2)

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
        self.time_panel_encoder = PlanarEncoder(in_channels=feat_dim + 16, feat_dim=feat_dim)
        self.time_cross_fusion = CrossPanelFusion(feat_dim=feat_dim, nhead=4, num_layers=2)

        self.fusion_gate = nn.Sequential(
            nn.Linear(feat_dim * 4, feat_dim * 2),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(feat_dim * 2, feat_dim * 2),
            nn.GELU(),
        )
        self.time_residual = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(feat_dim, feat_dim * 2),
        )
        nn.init.zeros_(self.time_residual[-1].weight)
        nn.init.zeros_(self.time_residual[-1].bias)
        self.volume_reconstructor = VolumeReconstructor(input_dim=feat_dim * 2, grid_size=grid_size, num_sources=2)
        self.num_sources_head = nn.Sequential(nn.Linear(feat_dim * 2, 32), nn.ReLU(), nn.Linear(32, 1))

        z, y, x = torch.meshgrid(
            torch.arange(grid_size, dtype=torch.float32),
            torch.arange(grid_size, dtype=torch.float32),
            torch.arange(grid_size, dtype=torch.float32),
            indexing="ij",
        )
        self.register_buffer("grid_coords", torch.stack([x / (grid_size - 1), y / (grid_size - 1), z / (grid_size - 1)], dim=0))

    def _split_freq_panels(self, x):
        bsz = x.shape[0]
        y_sign = x[0, :, 1]
        front_mask = y_sign > 0
        back_mask = y_sign < 0
        front = x[:, front_mask][:, :, self.acoustic_features].permute(0, 2, 1).reshape(bsz, 4, 6, 4)
        back = x[:, back_mask][:, :, self.acoustic_features].permute(0, 2, 1).reshape(bsz, 4, 6, 4)
        return front, back

    def _split_sensor_features(self, feat):
        bsz, _, channels = feat.shape
        y_sign = self.sensor_coords[:, 1]
        front_mask = y_sign > 0
        back_mask = y_sign < 0
        front = feat[:, front_mask].permute(0, 2, 1).reshape(bsz, channels, 6, 4)
        back = feat[:, back_mask].permute(0, 2, 1).reshape(bsz, channels, 6, 4)
        return front, back

    def _voxel_to_coord(self, heatmap_logits):
        bsz = heatmap_logits.shape[0]
        probs = torch.softmax(heatmap_logits.view(bsz, -1), dim=-1).view(bsz, 1, self.grid_size, self.grid_size, self.grid_size)
        coords_norm = (probs * self.grid_coords.unsqueeze(0)).sum(dim=(2, 3, 4))
        if self.coord_bounds is None:
            return coords_norm
        min_x, max_x, min_y, max_y, min_z, max_z = self.coord_bounds
        mins = torch.tensor([min_x, min_y, min_z], device=coords_norm.device, dtype=torch.float32)
        maxs = torch.tensor([max_x, max_y, max_z], device=coords_norm.device, dtype=torch.float32)
        ranges = torch.clamp(maxs - mins, min=1e-4)
        return (mins - 0.2 * ranges) + coords_norm * (1.4 * ranges)

    def forward(self, x_freq, x_time):
        bsz, n_sensors, n_time = x_time.shape
        f_front, f_back = self._split_freq_panels(x_freq)
        f_feat = self.freq_cross_fusion(self.freq_panel_encoder(f_front), self.freq_panel_encoder(f_back))

        temporal = self.temporal_encoder(x_time.reshape(bsz * n_sensors, 1, n_time)).view(bsz, n_sensors, -1)
        coord_feat = self.coord_encoder(self.sensor_coords).unsqueeze(0).expand(bsz, -1, -1)
        t_front, t_back = self._split_sensor_features(torch.cat([temporal, coord_feat], dim=-1))
        t_feat = self.time_cross_fusion(self.time_panel_encoder(t_front), self.time_panel_encoder(t_back))

        if self.fusion_mode == "residual":
            residual = torch.tanh(self.time_residual(t_feat))
            if self.training and self.time_dropout > 0:
                keep = (torch.rand(bsz, 1, device=residual.device) >= self.time_dropout).to(residual.dtype)
                residual = residual * keep
            self.last_residual_penalty = residual.pow(2).mean()
            fused = f_feat + self.time_scale * residual
        else:
            self.last_residual_penalty = None
            fused = self.fusion_gate(torch.cat([f_feat, t_feat], dim=-1))
        volume_logits = self.volume_reconstructor(fused)
        coord1 = self._voxel_to_coord(volume_logits[:, 0])
        coord2 = self._voxel_to_coord(volume_logits[:, 1])
        return torch.stack([coord1, coord2], dim=1), self.num_sources_head(fused)


def attach_waveforms(keys, lookup):
    missing = [k for k in keys if k not in lookup]
    if missing:
        raise RuntimeError(f"Missing waveform cases: {len(missing)}; first={missing[0]}")
    return np.stack([lookup[k] for k in keys]).astype(np.float32)


def make_loaders(batch_size):
    lookup, sensor_coords, downsample = build_waveform_lookup()
    source_mode = os.environ.get("TRAIN_SOURCE_MODE", "mixed").strip().lower()
    if source_mode not in {"mixed", "single", "dual"}:
        raise ValueError("TRAIN_SOURCE_MODE must be 'mixed', 'single', or 'dual'")
    train_cases, val_cases, test_cases = base.split_cases(SINGLE_CLEAN, DUAL_CLEAN)
    train_cases = filter_cases_by_mode(train_cases, source_mode)
    val_cases = filter_cases_by_mode(val_cases, source_mode)
    test_cases = filter_cases_by_mode(test_cases, source_mode)
    x_train, y_train, n_train, k_train = build_train_arrays(SINGLE_CLEAN, DUAL_CLEAN, train_cases)
    x_val, y_val, n_val, k_val = build_train_arrays(SINGLE_CLEAN, DUAL_CLEAN, val_cases)
    x_test, y_test, n_test, k_test, test_meta = build_train_arrays(SINGLE_CLEAN, DUAL_CLEAN, test_cases, return_meta=True)
    x_ext, y_ext, n_ext, k_ext, ext_meta = build_single_external(EXTERNAL_SINGLE_TEST, return_meta=True)

    if len(x_train) and not np.allclose(x_train[0, :, :3], sensor_coords, atol=1e-5):
        raise RuntimeError(
            "Time-domain sensor_coords order does not match frequency-domain sensor order. "
            "Regenerate crackle_time_waveforms_preview.npz with utils/synthesize_crackle_time_domain.py."
        )

    x_train = normalize_acoustic_per_sample(x_train)
    x_val = normalize_acoustic_per_sample(x_val)
    x_test = normalize_acoustic_per_sample(x_test)
    x_ext = normalize_acoustic_per_sample(x_ext)
    scaler = StandardScaler()
    nf = x_train.shape[-1]
    x_train = scaler.fit_transform(x_train.reshape(-1, nf)).reshape(x_train.shape).astype(np.float32)
    x_val = scaler.transform(x_val.reshape(-1, nf)).reshape(x_val.shape).astype(np.float32)
    x_test = scaler.transform(x_test.reshape(-1, nf)).reshape(x_test.shape).astype(np.float32)
    x_ext = scaler.transform(x_ext.reshape(-1, nf)).reshape(x_ext.shape).astype(np.float32)

    t_train = attach_waveforms(k_train, lookup)
    t_val = attach_waveforms(k_val, lookup)
    t_test = attach_waveforms(k_test, lookup)
    t_ext = attach_waveforms(k_ext, lookup)

    return (
        DataLoader(FusionDataset(x_train, t_train, y_train, n_train, augment=True), batch_size=batch_size, shuffle=True),
        DataLoader(FusionDataset(x_val, t_val, y_val, n_val), batch_size=batch_size, shuffle=False),
        DataLoader(FusionDataset(x_test, t_test, y_test, n_test), batch_size=batch_size, shuffle=False),
        DataLoader(FusionDataset(x_ext, t_ext, y_ext, n_ext), batch_size=batch_size, shuffle=False),
        scaler,
        test_meta,
        ext_meta,
        sensor_coords,
        np.concatenate([y_train, y_val, y_test, y_ext], axis=0),
        downsample,
    )


def run_batch(model, xf, xt, y, n_src, device):
    xf, xt, y, n_src = xf.to(device), xt.to(device), y.to(device), n_src.to(device)
    target = y.view(xf.size(0), 2, 3)
    pred, logit = model(xf, xt)
    coord_loss = hungarian_mse_loss(pred, target, n_src)
    cls_loss = nn.functional.binary_cross_entropy_with_logits(logit, (n_src - 1).unsqueeze(1))
    loss = coord_loss + 0.5 * cls_loss
    pair_weight = float(os.environ.get("V2_PAIR_DIST_WEIGHT", "0.0"))
    if pair_weight > 0:
        dual_mask = n_src.view(-1) > 1.5
        if dual_mask.any():
            pred_dist = torch.linalg.norm(pred[dual_mask, 0] - pred[dual_mask, 1], dim=1)
            true_dist = torch.linalg.norm(target[dual_mask, 0] - target[dual_mask, 1], dim=1)
            loss = loss + pair_weight * torch.mean((pred_dist - true_dist) ** 2)
    if getattr(model, "residual_l2_weight", 0.0) > 0 and model.last_residual_penalty is not None:
        loss = loss + model.residual_l2_weight * model.last_residual_penalty
    err = compute_metrics(pred, target, n_src)
    return loss, err, pred


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss, total_err, total_n = 0.0, 0.0, 0
    for xf, xt, y, n_src in loader:
        optimizer.zero_grad()
        loss, err, _ = run_batch(model, xf, xt, y, n_src, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += loss.item() * xf.size(0)
        total_err += err * xf.size(0)
        total_n += xf.size(0)
    return total_loss / total_n, total_err / total_n


def evaluate(model, loader, device):
    model.eval()
    total_loss, total_err, total_n = 0.0, 0.0, 0
    with torch.no_grad():
        for xf, xt, y, n_src in loader:
            loss, err, _ = run_batch(model, xf, xt, y, n_src, device)
            total_loss += loss.item() * xf.size(0)
            total_err += err * xf.size(0)
            total_n += xf.size(0)
    return total_loss / total_n, total_err / total_n


def save_predictions(model, loader, device, meta, output_csv):
    model.eval()
    rows, cursor = [], 0
    with torch.no_grad():
        for xf, xt, y, n_src in loader:
            xf, xt = xf.to(device), xt.to(device)
            target = y.view(xf.size(0), 2, 3).numpy()
            pred = model(xf, xt)[0].cpu().numpy()
            ns = n_src.numpy().astype(int)
            for i in range(xf.size(0)):
                row = meta.iloc[cursor].to_dict()
                cursor += 1
                true1, true2 = target[i, 0], target[i, 1]
                pred1, pred2 = pred[i, 0], pred[i, 1]
                if ns[i] == 1:
                    avg_err = float(np.linalg.norm(pred1 - true1))
                    true2 = pred2 = np.array([np.nan, np.nan, np.nan])
                else:
                    err_a = np.linalg.norm(pred1 - true1) + np.linalg.norm(pred2 - true2)
                    err_b = np.linalg.norm(pred1 - true2) + np.linalg.norm(pred2 - true1)
                    if err_b < err_a:
                        pred1, pred2 = pred2, pred1
                        avg_err = float(err_b / 2)
                    else:
                        avg_err = float(err_a / 2)
                rows.append({
                    **row,
                    "N_sources": ns[i],
                    "True_X1": true1[0], "True_Y1": true1[1], "True_Z1": true1[2],
                    "Pred_X1": pred1[0], "Pred_Y1": pred1[1], "Pred_Z1": pred1[2],
                    "True_X2": true2[0], "True_Y2": true2[1], "True_Z2": true2[2],
                    "Pred_X2": pred2[0], "Pred_Y2": pred2[1], "Pred_Z2": pred2[2],
                    "Avg_Error_cm": avg_err,
                })
    out = pd.DataFrame(rows)
    out.to_csv(output_csv, index=False)
    return out


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = int(os.environ.get("V2_BATCH_SIZE", "128"))
    epochs = int(os.environ.get("V2_EPOCHS", "300"))
    train_loader, val_loader, test_loader, ext_loader, scaler, test_meta, ext_meta, sensor_coords, all_y, downsample = make_loaders(batch_size)

    coords = np.concatenate([all_y[:, :3], all_y[:, 3:]], axis=0)
    bounds = (
        float(coords[:, 0].min()), float(coords[:, 0].max()),
        float(coords[:, 1].min()), float(coords[:, 1].max()),
        float(coords[:, 2].min()), float(coords[:, 2].max()),
    )
    print(f"Device: {device}")
    print(f"Downsample: {downsample}")
    print(f"Train source mode: {os.environ.get('TRAIN_SOURCE_MODE', 'mixed').strip().lower()}")
    print(f"Pair distance weight: {float(os.environ.get('V2_PAIR_DIST_WEIGHT', '0.0'))}")
    print(f"Samples: train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, test={len(test_loader.dataset)}, external={len(ext_loader.dataset)}")
    print(f"Coord bounds: X({bounds[0]:.3f},{bounds[1]:.3f}) Y({bounds[2]:.3f},{bounds[3]:.3f}) Z({bounds[4]:.3f},{bounds[5]:.3f})")
    fusion_mode = os.environ.get("FUSION_MODE", "concat").strip().lower()
    time_scale = float(os.environ.get("FUSION_TIME_SCALE", "0.1"))
    time_dropout = float(os.environ.get("FUSION_TIME_DROPOUT", "0.0"))
    residual_l2_weight = float(os.environ.get("FUSION_RESIDUAL_L2", "0.0"))
    if fusion_mode not in {"concat", "residual"}:
        raise ValueError("FUSION_MODE must be 'concat' or 'residual'")
    print(
        f"Fusion mode: {fusion_mode}, time_scale={time_scale}, "
        f"time_dropout={time_dropout}, residual_l2={residual_l2_weight}"
    )

    model = FrequencyTimeFusionModel(
        sensor_coords,
        feat_dim=64,
        grid_size=16,
        coord_bounds=bounds,
        fusion_mode=fusion_mode,
        time_scale=time_scale,
        time_dropout=time_dropout,
        residual_l2_weight=residual_l2_weight,
    ).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=float(os.environ.get("V2_LR", "3e-4")), weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2, eta_min=1e-6)
    best_path = CHECKPOINT_DIR / "best_v2_crackle_freq_time_fusion_model.pth"
    scaler_path = CHECKPOINT_DIR / "scaler_X_freq_time_fusion.pkl"
    history, best_val = [], float("inf")

    for epoch in range(1, epochs + 1):
        tr_loss, tr_err = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_err = evaluate(model, val_loader, device)
        scheduler.step(epoch)
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_err_cm": tr_err, "val_loss": val_loss, "val_err_cm": val_err})
        if val_err < best_val:
            best_val = val_err
            torch.save({"model_state_dict": model.state_dict(), "coord_bounds": bounds, "sensor_coords": sensor_coords}, best_path)
            joblib.dump({"scaler": scaler, "preprocess": "freq_per_sample_plus_time_mad_v1"}, scaler_path)
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:03d}/{epochs} | train err {tr_err:.3f} cm | val err {val_err:.3f} cm | val loss {val_loss:.4f}")

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_err = evaluate(model, test_loader, device)
    ext_loss, ext_err = evaluate(model, ext_loader, device)
    pred_df = save_predictions(model, test_loader, device, test_meta, OUTPUT_DIR / "test_predictions.csv")
    ext_df = save_predictions(model, ext_loader, device, ext_meta, OUTPUT_DIR / "external_single_test_predictions.csv")
    fused_df = save_frequency_fusion(OUTPUT_DIR / "test_predictions.csv", OUTPUT_DIR / "frequency_fused_predictions.csv")
    ext_fused_df = save_frequency_fusion(
        OUTPUT_DIR / "external_single_test_predictions.csv",
        OUTPUT_DIR / "external_single_frequency_fused_predictions.csv",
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
        "fusion_p90_error_cm": float(fused_df["Avg_Fusion_Error_cm"].quantile(0.90)),
        "fusion_max_error_cm": float(fused_df["Avg_Fusion_Error_cm"].max()),
        "external_single_loss": ext_loss,
        "external_single_err_cm": ext_err,
        "external_single_mean_error_cm": float(ext_df["Avg_Error_cm"].mean()),
        "external_single_median_error_cm": float(ext_df["Avg_Error_cm"].median()),
        "external_single_p90_error_cm": float(ext_df["Avg_Error_cm"].quantile(0.90)),
        "external_single_max_error_cm": float(ext_df["Avg_Error_cm"].max()),
        "external_single_fusion_mean_error_cm": float(ext_fused_df["Avg_Fusion_Error_cm"].mean()),
        "external_single_fusion_median_error_cm": float(ext_fused_df["Avg_Fusion_Error_cm"].median()),
        "external_single_fusion_p90_error_cm": float(ext_fused_df["Avg_Fusion_Error_cm"].quantile(0.90)),
        "external_single_fusion_max_error_cm": float(ext_fused_df["Avg_Fusion_Error_cm"].max()),
        "model_path": str(best_path),
        "scaler_path": str(scaler_path),
        "prediction_csv": str(OUTPUT_DIR / "test_predictions.csv"),
        "frequency_fusion_csv": str(OUTPUT_DIR / "frequency_fused_predictions.csv"),
        "external_prediction_csv": str(OUTPUT_DIR / "external_single_test_predictions.csv"),
        "external_frequency_fusion_csv": str(OUTPUT_DIR / "external_single_frequency_fused_predictions.csv"),
    }
    pd.DataFrame(history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)
    pd.DataFrame([summary]).to_csv(OUTPUT_DIR / "summary.csv", index=False)
    print("Final summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
