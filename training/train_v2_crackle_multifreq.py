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

from network.model_v2 import DualPlanarAcousticInverseModel
from training import train_v2_separate as base
from training.train_v2 import compute_metrics, hungarian_mse_loss
from training.train_v2_crackle import normalize_acoustic_per_sample


SINGLE_CLEAN = os.environ.get("CRACKLE_SINGLE_CSV", "4cm/Clean_4cm_crackle_single.csv")
DUAL_CLEAN = os.environ.get("CRACKLE_DUAL_CSV", "4cm/Clean_4cm_crackle_dual.csv")
EXTERNAL_SINGLE_TEST = os.environ.get("CRACKLE_TEST_SINGLE_CSV", "4cm/Clean_4cm_crackle_test_single.csv")
OUTPUT_DIR = Path(os.environ.get("CRACKLE_MF_OUTPUT_DIR", "outputs_v2/crackle_4cm_multifreq"))
CHECKPOINT_DIR = Path(os.environ.get("CRACKLE_MF_CHECKPOINT_DIR", "checkpoints/crackle_4cm_multifreq"))


FEATURE_COLS = ["Sensor_X", "Sensor_Y", "Sensor_Z", "Real", "Imag", "Abs", "Phase"]
GROUP_COLS_DUAL = ["Source_X", "Source_Y", "Source_Z", "Source_X2", "Source_Y2", "Source_Z2"]


def _scenario_single(coord):
    return f"Single ({coord[0]:.6g},{coord[1]:.6g},{coord[2]:.6g})"


def _scenario_double(coord1, coord2):
    return (
        f"Double ({coord1[0]:.6g},{coord1[1]:.6g},{coord1[2]:.6g})+"
        f"({coord2[0]:.6g},{coord2[1]:.6g},{coord2[2]:.6g})"
    )


def _prepare_sensor_block(group):
    group = group.sort_values(["Sensor_Z", "Sensor_Y", "Sensor_X"]).drop_duplicates(
        ["Sensor_X", "Sensor_Y", "Sensor_Z"], keep="first"
    )
    if len(group) != 48:
        return None
    return group[FEATURE_COLS].to_numpy(dtype=np.float32)


def read_frequency_values(*csv_paths):
    freqs = set()
    for csv_path in csv_paths:
        if not csv_path or not Path(csv_path).exists():
            continue
        df = pd.read_csv(csv_path, usecols=["Frequency"])
        freqs.update(float(v) for v in df["Frequency"].dropna().unique())
    return np.asarray(sorted(freqs), dtype=np.float32)


def build_multifreq_arrays(single_csv, dual_csv=None, allowed_cases=None, frequencies=None, return_meta=False):
    X_list, Y_list, N_list, meta_rows = [], [], [], []
    if frequencies is None:
        frequencies = read_frequency_values(single_csv, dual_csv)
    frequencies = np.asarray(sorted(float(v) for v in frequencies), dtype=np.float32)
    freq_set = set(float(v) for v in frequencies)

    single_df = pd.read_csv(single_csv)
    for name, source_group in single_df.groupby(["Source_X", "Source_Y", "Source_Z"], sort=False):
        case_key = ("S", float(name[0]), float(name[1]), float(name[2]))
        if allowed_cases is not None and case_key not in allowed_cases:
            continue
        by_freq = {}
        for freq, freq_group in source_group.groupby("Frequency", sort=False):
            if float(freq) not in freq_set:
                continue
            block = _prepare_sensor_block(freq_group)
            if block is not None:
                by_freq[float(freq)] = block
        if len(by_freq) != len(frequencies):
            continue
        coord = [float(name[0]), float(name[1]), float(name[2])]
        X_list.append(np.stack([by_freq[float(freq)] for freq in frequencies], axis=0))
        Y_list.append(coord + coord)
        N_list.append(1)
        meta_rows.append({"Scenario": _scenario_single(coord), "N_freqs": len(frequencies)})

    if dual_csv:
        dual_df = pd.read_csv(dual_csv)
        for name, source_group in dual_df.groupby(GROUP_COLS_DUAL, sort=False):
            case_key = ("D", *(float(v) for v in name))
            if allowed_cases is not None and case_key not in allowed_cases:
                continue
            by_freq = {}
            for freq, freq_group in source_group.groupby("Frequency", sort=False):
                if float(freq) not in freq_set:
                    continue
                block = _prepare_sensor_block(freq_group)
                if block is not None:
                    by_freq[float(freq)] = block
            if len(by_freq) != len(frequencies):
                continue
            coord1 = [float(name[0]), float(name[1]), float(name[2])]
            coord2 = [float(name[3]), float(name[4]), float(name[5])]
            X_list.append(np.stack([by_freq[float(freq)] for freq in frequencies], axis=0))
            Y_list.append(coord1 + coord2)
            N_list.append(2)
            meta_rows.append({"Scenario": _scenario_double(coord1, coord2), "N_freqs": len(frequencies)})

    X = np.asarray(X_list, dtype=np.float32)
    Y = np.asarray(Y_list, dtype=np.float32)
    N = np.asarray(N_list, dtype=np.float32)
    meta = pd.DataFrame(meta_rows)
    if return_meta:
        return X, Y, N, meta
    return X, Y, N


def normalize_multifreq(X):
    shape = X.shape
    flat = X.reshape(-1, shape[-2], shape[-1])
    flat = normalize_acoustic_per_sample(flat)
    return flat.reshape(shape).astype(np.float32)


class MultiFrequencyDataset(Dataset):
    def __init__(self, X, Y, N_sources, augment=False):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)
        self.N = torch.tensor(N_sources, dtype=torch.float32)
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].clone()
        y = self.Y[idx]
        n_src = self.N[idx]
        if self.augment:
            gain = torch.exp(torch.randn(x.shape[0], 1, 1) * 0.08)
            x[:, :, 3:6] *= gain
            x[:, :, 3:6] += torch.randn_like(x[:, :, 3:6]) * 0.025
            x[:, :, 6] += torch.randn_like(x[:, :, 6]) * 0.015
            keep = (torch.rand(x.shape[0], x.shape[1], 1) > 0.04).float()
            x[:, :, 3:7] *= keep
        return x, y, n_src


class MultiFrequencyAcousticInverseModel(nn.Module):
    def __init__(self, frequencies, feat_dim=64, grid_size=16, coord_bounds=None):
        super().__init__()
        frequencies = torch.tensor(frequencies, dtype=torch.float32)
        freq_log = torch.log(frequencies)
        freq_norm = (freq_log - freq_log.mean()) / torch.clamp(freq_log.std(), min=1e-6)
        self.register_buffer("freq_norm", freq_norm.view(1, -1, 1))
        self.backbone = DualPlanarAcousticInverseModel(
            input_dim=7, feat_dim=feat_dim, grid_size=grid_size, coord_bounds=coord_bounds
        )
        self.freq_attention = nn.Sequential(
            nn.Linear(feat_dim * 2 + 1, feat_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(feat_dim, 1),
        )

    def forward(self, x, return_details=False):
        bsz, n_freqs, n_sensors, n_features = x.shape
        flat_x = x.reshape(bsz * n_freqs, n_sensors, n_features)
        coords, logits, details = self.backbone(flat_x, return_details=True)
        coords = coords.view(bsz, n_freqs, 2, 3)
        logits = logits.view(bsz, n_freqs, 1)
        fused = details["fused"].view(bsz, n_freqs, -1)
        freq_feat = self.freq_norm.expand(bsz, n_freqs, 1)
        score = self.freq_attention(torch.cat([fused, freq_feat], dim=-1)).squeeze(-1)
        weights = torch.softmax(score, dim=1)
        final_coords = (coords * weights[:, :, None, None]).sum(dim=1)
        final_logit = (logits * weights[:, :, None]).sum(dim=1)
        if return_details:
            return final_coords, final_logit, {"freq_coords": coords, "freq_logits": logits, "freq_weights": weights}
        return final_coords, final_logit


def make_loaders(batch_size=32):
    frequencies = read_frequency_values(SINGLE_CLEAN, DUAL_CLEAN)
    train_cases, val_cases, test_cases = base.split_cases(SINGLE_CLEAN, DUAL_CLEAN)
    X_train, Y_train, N_train = build_multifreq_arrays(SINGLE_CLEAN, DUAL_CLEAN, train_cases, frequencies)
    X_val, Y_val, N_val = build_multifreq_arrays(SINGLE_CLEAN, DUAL_CLEAN, val_cases, frequencies)
    X_test, Y_test, N_test, test_meta = build_multifreq_arrays(
        SINGLE_CLEAN, DUAL_CLEAN, test_cases, frequencies, return_meta=True
    )
    X_ext, Y_ext, N_ext, ext_meta = build_multifreq_arrays(
        EXTERNAL_SINGLE_TEST, None, None, frequencies, return_meta=True
    )

    X_train = normalize_multifreq(X_train)
    X_val = normalize_multifreq(X_val)
    X_test = normalize_multifreq(X_test)
    X_ext = normalize_multifreq(X_ext)

    scaler = StandardScaler()
    num_features = X_train.shape[-1]
    X_train = scaler.fit_transform(X_train.reshape(-1, num_features)).reshape(X_train.shape).astype(np.float32)
    X_val = scaler.transform(X_val.reshape(-1, num_features)).reshape(X_val.shape).astype(np.float32)
    X_test = scaler.transform(X_test.reshape(-1, num_features)).reshape(X_test.shape).astype(np.float32)
    X_ext = scaler.transform(X_ext.reshape(-1, num_features)).reshape(X_ext.shape).astype(np.float32)

    return (
        DataLoader(MultiFrequencyDataset(X_train, Y_train, N_train, augment=True), batch_size=batch_size, shuffle=True),
        DataLoader(MultiFrequencyDataset(X_val, Y_val, N_val), batch_size=batch_size, shuffle=False),
        DataLoader(MultiFrequencyDataset(X_test, Y_test, N_test), batch_size=batch_size, shuffle=False),
        DataLoader(MultiFrequencyDataset(X_ext, Y_ext, N_ext), batch_size=batch_size, shuffle=False),
        scaler,
        test_meta,
        ext_meta,
        frequencies,
        np.concatenate([Y_train, Y_val, Y_test], axis=0),
        Y_ext,
    )


def frequency_consistency_loss(freq_coords, target, n_src):
    losses = []
    for freq_idx in range(freq_coords.shape[1]):
        losses.append(hungarian_mse_loss(freq_coords[:, freq_idx], target, n_src))
    return torch.stack(losses).mean()


def run_batch(model, x, y, n_src, consistency_weight=0.15):
    batch_size = x.size(0)
    target = y.view(batch_size, 2, 3)
    pred, logit, details = model(x, return_details=True)
    coord_loss = hungarian_mse_loss(pred, target, n_src)
    cls_loss = nn.functional.binary_cross_entropy_with_logits(logit, (n_src - 1).unsqueeze(1))
    freq_loss = frequency_consistency_loss(details["freq_coords"], target, n_src)
    loss = coord_loss + 0.5 * cls_loss + consistency_weight * freq_loss
    err = compute_metrics(pred, target, n_src)
    return loss, err, coord_loss.detach(), freq_loss.detach()


def train_one_epoch(model, loader, optimizer, device, consistency_weight):
    model.train()
    total_loss, total_err, total_n = 0.0, 0.0, 0
    for x, y, n_src in loader:
        x, y, n_src = x.to(device), y.to(device), n_src.to(device)
        optimizer.zero_grad()
        loss, err, _, _ = run_batch(model, x, y, n_src, consistency_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        total_err += err * x.size(0)
        total_n += x.size(0)
    return total_loss / total_n, total_err / total_n


def evaluate(model, loader, device, consistency_weight):
    model.eval()
    total_loss, total_err, total_n = 0.0, 0.0, 0
    with torch.no_grad():
        for x, y, n_src in loader:
            x, y, n_src = x.to(device), y.to(device), n_src.to(device)
            loss, err, _, _ = run_batch(model, x, y, n_src, consistency_weight)
            total_loss += loss.item() * x.size(0)
            total_err += err * x.size(0)
            total_n += x.size(0)
    return total_loss / total_n, total_err / total_n


def save_multifreq_predictions(model, loader, device, meta, frequencies, output_csv, weights_csv):
    model.eval()
    rows, weight_rows, cursor = [], [], 0
    with torch.no_grad():
        for x, y, n_src in loader:
            x, y, n_src = x.to(device), y.to(device), n_src.to(device)
            batch_size = x.size(0)
            target = y.view(batch_size, 2, 3).cpu().numpy()
            pred, _, details = model(x, return_details=True)
            pred = pred.cpu().numpy()
            weights = details["freq_weights"].cpu().numpy()
            freq_coords = details["freq_coords"].cpu().numpy()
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
                most_trusted_idx = int(np.argmax(weights[i]))
                rows.append(
                    {
                        **row,
                        "N_sources": ns[i],
                        "Most_Trusted_Frequency": float(frequencies[most_trusted_idx]),
                        "Most_Trusted_Weight": float(weights[i, most_trusted_idx]),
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
                for f_idx, freq in enumerate(frequencies):
                    weight_rows.append(
                        {
                            "Scenario": row["Scenario"],
                            "N_sources": ns[i],
                            "Frequency": float(freq),
                            "Weight": float(weights[i, f_idx]),
                            "Pred_X1": float(freq_coords[i, f_idx, 0, 0]),
                            "Pred_Y1": float(freq_coords[i, f_idx, 0, 1]),
                            "Pred_Z1": float(freq_coords[i, f_idx, 0, 2]),
                            "Pred_X2": float(freq_coords[i, f_idx, 1, 0]) if ns[i] == 2 else np.nan,
                            "Pred_Y2": float(freq_coords[i, f_idx, 1, 1]) if ns[i] == 2 else np.nan,
                            "Pred_Z2": float(freq_coords[i, f_idx, 1, 2]) if ns[i] == 2 else np.nan,
                        }
                    )
    df = pd.DataFrame(rows).sort_values(["N_sources", "Scenario"]).reset_index(drop=True)
    weights_df = pd.DataFrame(weight_rows).sort_values(["N_sources", "Scenario", "Frequency"]).reset_index(drop=True)
    df.to_csv(output_csv, index=False)
    weights_df.to_csv(weights_csv, index=False)
    return df, weights_df


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = int(os.environ.get("V2_BATCH_SIZE", "32"))
    epochs = int(os.environ.get("V2_EPOCHS", "300"))
    consistency_weight = float(os.environ.get("V2_CONSISTENCY_WEIGHT", "0.15"))

    (
        train_loader,
        val_loader,
        test_loader,
        ext_loader,
        scaler,
        test_meta,
        ext_meta,
        frequencies,
        all_y,
        ext_y,
    ) = make_loaders(batch_size)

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
    print(f"Frequencies: {' '.join(f'{v:g}' for v in frequencies)}")
    print(f"Cases: train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, test={len(test_loader.dataset)}")
    print(f"External single test cases: {len(ext_loader.dataset)}")
    print(f"Coord bounds: X({bounds[0]:.3f},{bounds[1]:.3f}) Y({bounds[2]:.3f},{bounds[3]:.3f}) Z({bounds[4]:.3f},{bounds[5]:.3f})")

    model = MultiFrequencyAcousticInverseModel(frequencies, feat_dim=64, grid_size=16, coord_bounds=bounds).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2, eta_min=1e-6)
    best_path = CHECKPOINT_DIR / "best_v2_crackle_multifreq_model.pth"
    scaler_path = CHECKPOINT_DIR / "scaler_X_crackle_multifreq.pkl"
    joblib.dump(
        {
            "scaler": scaler,
            "preprocess": "normalize_acoustic_per_sample_v1",
            "frequencies": frequencies,
            "coord_bounds": bounds,
            "consistency_weight": consistency_weight,
        },
        scaler_path,
    )

    best_val = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        train_loss, train_err = train_one_epoch(model, train_loader, optimizer, device, consistency_weight)
        val_loss, val_err = evaluate(model, val_loader, device, consistency_weight)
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
    test_loss, test_err = evaluate(model, test_loader, device, consistency_weight)
    ext_loss, ext_err = evaluate(model, ext_loader, device, consistency_weight)

    pred_df, weight_df = save_multifreq_predictions(
        model,
        test_loader,
        device,
        test_meta,
        frequencies,
        OUTPUT_DIR / "test_predictions.csv",
        OUTPUT_DIR / "frequency_weights.csv",
    )
    ext_df, ext_weight_df = save_multifreq_predictions(
        model,
        ext_loader,
        device,
        ext_meta,
        frequencies,
        OUTPUT_DIR / "external_single_test_predictions.csv",
        OUTPUT_DIR / "external_single_frequency_weights.csv",
    )

    weight_summary = weight_df.groupby("Frequency")["Weight"].mean().reset_index()
    weight_summary.to_csv(OUTPUT_DIR / "frequency_weight_summary.csv", index=False)
    ext_weight_summary = ext_weight_df.groupby("Frequency")["Weight"].mean().reset_index()
    ext_weight_summary.to_csv(OUTPUT_DIR / "external_single_frequency_weight_summary.csv", index=False)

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
        "mean_top_frequency": float(weight_df.groupby("Frequency")["Weight"].mean().idxmax()),
        "external_mean_top_frequency": float(ext_weight_df.groupby("Frequency")["Weight"].mean().idxmax()),
        "model_path": str(best_path),
        "scaler_path": str(scaler_path),
        "prediction_csv": str(OUTPUT_DIR / "test_predictions.csv"),
        "frequency_weights_csv": str(OUTPUT_DIR / "frequency_weights.csv"),
        "external_prediction_csv": str(OUTPUT_DIR / "external_single_test_predictions.csv"),
        "external_frequency_weights_csv": str(OUTPUT_DIR / "external_single_frequency_weights.csv"),
    }
    pd.Series(summary).to_csv(OUTPUT_DIR / "summary.csv", header=False)
    print("Final summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
