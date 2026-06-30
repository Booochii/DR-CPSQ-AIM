import os
import sys
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset.data_loader_multi import MultiSourceDataset
from network.model_v2 import DualPlanarAcousticInverseModel
from training import train_v2_separate as base
from training.train_v2 import compute_metrics


SINGLE_CLEAN = Path("data/Clean_porous_single_30.csv")
DUAL_CLEAN = Path("data/Clean_porous_dual_24.csv")
OUTPUT_DIR = Path("outputs_v2/porous_eval")


def _load_scaler(path):
    obj = joblib.load(path)
    if isinstance(obj, dict) and "scaler" in obj:
        return obj["scaler"], obj.get("preprocess")
    return obj, None


def _normalize_acoustic_per_sample(X):
    X = X.astype(np.float32, copy=True)
    amp = np.maximum(np.abs(X[:, :, 5]), 1e-12)
    scale = np.median(amp, axis=1, keepdims=True)
    scale = np.maximum(scale, 1e-12)
    X[:, :, 3] = X[:, :, 3] / scale
    X[:, :, 4] = X[:, :, 4] / scale
    X[:, :, 5] = np.log(amp / scale + 1e-6)
    X[:, :, 6] = np.arctan2(np.sin(X[:, :, 6]), np.cos(X[:, :, 6]))
    return X


def _all_arrays():
    X, Y, N, meta = base.build_arrays(SINGLE_CLEAN, DUAL_CLEAN, allowed_cases=None, return_meta=True)
    return X, Y, N, meta


def _coord_bounds(Y):
    coords = np.concatenate([Y[:, :3], Y[:, 3:]], axis=0)
    return (
        float(coords[:, 0].min()),
        float(coords[:, 0].max()),
        float(coords[:, 1].min()),
        float(coords[:, 1].max()),
        float(coords[:, 2].min()),
        float(coords[:, 2].max()),
    )


def _save_predictions(model, loader, device, meta, output_csv):
    rows, cursor = [], 0
    model.eval()
    with torch.no_grad():
        for x, y, n_src in loader:
            x, y, n_src = x.to(device), y.to(device), n_src.to(device)
            target = y.view(x.size(0), 2, 3).cpu().numpy()
            pred = model(x)[0].cpu().numpy()
            ns = n_src.cpu().numpy().astype(int)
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
    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    return df


def _fusion_summary(pred_df):
    fused_rows = []
    for (scenario, n_sources), group in pred_df.groupby(["Scenario", "N_sources"], sort=False):
        row = {"Scenario": scenario, "N_sources": n_sources, "N_freqs": len(group)}
        errors = []
        for src_idx in [1, 2]:
            pred_cols = [f"Pred_X{src_idx}", f"Pred_Y{src_idx}", f"Pred_Z{src_idx}"]
            true_cols = [f"True_X{src_idx}", f"True_Y{src_idx}", f"True_Z{src_idx}"]
            pred = group[pred_cols].to_numpy(dtype=float)
            true = group[true_cols].iloc[0].to_numpy(dtype=float)
            if np.isnan(true).any():
                continue
            fused = np.nanmedian(pred, axis=0)
            err = float(np.linalg.norm(fused - true))
            row[f"Fusion_Error{src_idx}_cm"] = err
            errors.append(err)
        row["Avg_Fusion_Error_cm"] = float(np.nanmean(errors)) if errors else np.nan
        fused_rows.append(row)
    return pd.DataFrame(fused_rows)


def main():
    checkpoint = Path(os.environ.get("POROUS_EVAL_CHECKPOINT", "_archive_unused_20260512/checkpoints_old/checkpoints/final_run/best_v2_final_model.pth"))
    scaler_path = Path(os.environ.get("POROUS_EVAL_SCALER", "_archive_unused_20260512/checkpoints_old/checkpoints/final_run/scaler_X_final.pkl"))
    run_name = os.environ.get("POROUS_EVAL_NAME", checkpoint.stem)
    batch_size = int(os.environ.get("V2_BATCH_SIZE", "256"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X, Y, N, meta = _all_arrays()
    scaler, preprocess = _load_scaler(scaler_path)
    if preprocess == "normalize_acoustic_per_sample_v1":
        X = _normalize_acoustic_per_sample(X)
    X = scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape).astype(np.float32)

    bounds = _coord_bounds(Y)
    model = DualPlanarAcousticInverseModel(input_dim=7, feat_dim=64, grid_size=16, coord_bounds=bounds).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    loader = DataLoader(MultiSourceDataset(X, Y, N), batch_size=batch_size, shuffle=False)

    total_err, total_n = 0.0, 0
    model.eval()
    with torch.no_grad():
        for x, y, n_src in loader:
            x, y, n_src = x.to(device), y.to(device), n_src.to(device)
            pred = model(x)[0]
            target = y.view(x.size(0), 2, 3)
            total_err += compute_metrics(pred, target, n_src) * x.size(0)
            total_n += x.size(0)

    pred_csv = OUTPUT_DIR / f"{run_name}_on_porous_predictions.csv"
    fusion_csv = OUTPUT_DIR / f"{run_name}_on_porous_frequency_fusion.csv"
    summary_csv = OUTPUT_DIR / f"{run_name}_on_porous_summary.csv"
    pred_df = _save_predictions(model, loader, device, meta, pred_csv)
    fused_df = _fusion_summary(pred_df)
    fused_df.to_csv(fusion_csv, index=False)
    summary = {
        "checkpoint": str(checkpoint),
        "scaler": str(scaler_path),
        "preprocess": preprocess or "none",
        "device": str(device),
        "samples": int(total_n),
        "mean_error_cm": float(pred_df["Avg_Error_cm"].mean()),
        "median_error_cm": float(pred_df["Avg_Error_cm"].median()),
        "p90_error_cm": float(pred_df["Avg_Error_cm"].quantile(0.90)),
        "max_error_cm": float(pred_df["Avg_Error_cm"].max()),
        "loader_mean_error_cm": float(total_err / total_n),
        "fusion_mean_error_cm": float(fused_df["Avg_Fusion_Error_cm"].mean()),
        "fusion_median_error_cm": float(fused_df["Avg_Fusion_Error_cm"].median()),
        "prediction_csv": str(pred_csv),
        "fusion_csv": str(fusion_csv),
    }
    pd.Series(summary).to_csv(summary_csv, header=False)
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
