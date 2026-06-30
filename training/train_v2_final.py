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
from utils.process_final_origin import process_final_origin


FINAL_SINGLE = "data/Clean_final_single.csv"
FINAL_DOUBLE = "data/Clean_final_double.csv"
OUTPUT_DIR = Path("outputs_v2/final_run")
CHECKPOINT_DIR = Path("checkpoints/final_run")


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


def split_by_source_cases(single_csv, double_csv, test_size=0.15, val_size=0.15, random_state=42):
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

    cases = pd.concat([single_cases[["case_key", "n_sources"]], double_cases[["case_key", "n_sources"]]], ignore_index=True)

    train_cases, temp_cases = train_test_split(
        cases,
        test_size=test_size + val_size,
        random_state=random_state,
        stratify=cases["n_sources"],
    )
    val_ratio = val_size / (test_size + val_size)
    val_cases, test_cases = train_test_split(
        temp_cases,
        test_size=1 - val_ratio,
        random_state=random_state,
        stratify=temp_cases["n_sources"],
    )
    return set(train_cases["case_key"]), set(val_cases["case_key"]), set(test_cases["case_key"])


def build_arrays(single_csv, double_csv, allowed_cases=None, return_meta=False):
    feature_cols = ["Sensor_X", "Sensor_Y", "Sensor_Z", "Real", "Imag", "Abs", "Phase"]
    X_list, Y_list, N_list, meta_rows = [], [], [], []

    single_df = pd.read_csv(single_csv)
    for name, group in single_df.groupby(["Frequency", "Source_X", "Source_Y", "Source_Z"], sort=False):
        case_key = ("S", float(name[1]), float(name[2]), float(name[3]))
        if allowed_cases is not None and case_key not in allowed_cases:
            continue
        group = group.sort_values(by=["Sensor_Z", "Sensor_Y", "Sensor_X"])
        group = group.drop_duplicates(subset=["Sensor_X", "Sensor_Y", "Sensor_Z"], keep="first")
        if len(group) != 48:
            continue
        coord = [float(name[1]), float(name[2]), float(name[3])]
        X_list.append(group[feature_cols].to_numpy(dtype=np.float32))
        Y_list.append(coord + coord)
        N_list.append(1)
        meta_rows.append(
            {
                "Scenario": f"Single ({coord[0]:.6g},{coord[1]:.6g},{coord[2]:.6g})",
                "Frequency": float(name[0]),
            }
        )

    double_df = pd.read_csv(double_csv)
    group_cols = ["Frequency", "Source_X", "Source_Y", "Source_Z", "Source_X2", "Source_Y2", "Source_Z2"]
    for name, group in double_df.groupby(group_cols, sort=False):
        case_key = ("D", float(name[1]), float(name[2]), float(name[3]), float(name[4]), float(name[5]), float(name[6]))
        if allowed_cases is not None and case_key not in allowed_cases:
            continue
        group = group.sort_values(by=["Sensor_Z", "Sensor_Y", "Sensor_X"])
        group = group.drop_duplicates(subset=["Sensor_X", "Sensor_Y", "Sensor_Z"], keep="first")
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


def make_loaders(batch_size=32, random_state=42):
    train_cases, val_cases, test_cases = split_by_source_cases(FINAL_SINGLE, FINAL_DOUBLE, random_state=random_state)
    X_train, Y_train, N_train = build_arrays(FINAL_SINGLE, FINAL_DOUBLE, train_cases)
    X_val, Y_val, N_val = build_arrays(FINAL_SINGLE, FINAL_DOUBLE, val_cases)
    X_test, Y_test, N_test, test_meta = build_arrays(FINAL_SINGLE, FINAL_DOUBLE, test_cases, return_meta=True)

    scaler = StandardScaler()
    n_features = X_train.shape[-1]
    X_train = scaler.fit_transform(X_train.reshape(-1, n_features)).reshape(X_train.shape)
    X_val = scaler.transform(X_val.reshape(-1, n_features)).reshape(X_val.shape)
    X_test = scaler.transform(X_test.reshape(-1, n_features)).reshape(X_test.shape)

    train_ds = MultiSourceDataset(X_train, Y_train, N_train)
    val_ds = MultiSourceDataset(X_val, Y_val, N_val)
    test_ds = MultiSourceDataset(X_test, Y_test, N_test)

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False),
        scaler,
        test_meta,
        np.concatenate([Y_train, Y_val, Y_test], axis=0),
    )


def acoustic_signal_quality(single_csv, double_csv):
    reports = []
    for path, is_double in [(single_csv, False), (double_csv, True)]:
        df = pd.read_csv(path)
        group_cols = ["Frequency", "Source_X", "Source_Y", "Source_Z"]
        if is_double:
            group_cols += ["Source_X2", "Source_Y2", "Source_Z2"]
        case = (
            df.groupby(group_cols, sort=False)
            .agg(
                abs_sum=("Abs", "sum"),
                real_abs_sum=("Real", lambda s: np.abs(s).sum()),
                imag_abs_sum=("Imag", lambda s: np.abs(s).sum()),
            )
            .reset_index()
        )
        nonzero = case[(case["abs_sum"].abs() > 1e-12) | ((case["real_abs_sum"] + case["imag_abs_sum"]).abs() > 1e-12)]
        source_cols = group_cols[1:]
        reports.append(
            {
                "csv": path,
                "frequency_cases": len(case),
                "zero_frequency_cases": len(case) - len(nonzero),
                "nonzero_frequency_cases": len(nonzero),
                "unique_nonzero_source_cases": len(nonzero[source_cols].drop_duplicates()),
            }
        )
    return reports


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss, total_err, total_count = 0.0, 0.0, 0
    for x, y, n_src in loader:
        x, y, n_src = x.to(device), y.to(device), n_src.to(device)
        batch_size = x.size(0)
        target_coords = y.view(batch_size, 2, 3)
        optimizer.zero_grad()
        pred_coords, n_src_logit = model(x)
        coord_loss = hungarian_mse_loss(pred_coords, target_coords, n_src)
        cls_loss = nn.functional.binary_cross_entropy_with_logits(n_src_logit, (n_src - 1).unsqueeze(1))
        loss = coord_loss + 0.5 * cls_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += loss.item() * batch_size
        total_err += compute_metrics(pred_coords, target_coords, n_src) * batch_size
        total_count += batch_size
    return total_loss / total_count, total_err / total_count


def evaluate(model, loader, device):
    model.eval()
    total_loss, total_err, total_count = 0.0, 0.0, 0
    with torch.no_grad():
        for x, y, n_src in loader:
            x, y, n_src = x.to(device), y.to(device), n_src.to(device)
            batch_size = x.size(0)
            target_coords = y.view(batch_size, 2, 3)
            pred_coords, n_src_logit = model(x)
            coord_loss = hungarian_mse_loss(pred_coords, target_coords, n_src)
            cls_loss = nn.functional.binary_cross_entropy_with_logits(n_src_logit, (n_src - 1).unsqueeze(1))
            loss = coord_loss + 0.5 * cls_loss
            total_loss += loss.item() * batch_size
            total_err += compute_metrics(pred_coords, target_coords, n_src) * batch_size
            total_count += batch_size
    return total_loss / total_count, total_err / total_count


def save_predictions(model, loader, device, meta, output_csv):
    model.eval()
    rows = []
    cursor = 0
    with torch.no_grad():
        for x, y, n_src in loader:
            x, y, n_src = x.to(device), y.to(device), n_src.to(device)
            batch_size = x.size(0)
            target = y.view(batch_size, 2, 3).cpu().numpy()
            pred = model(x)[0].cpu().numpy()
            ns = n_src.cpu().numpy().astype(int)
            for i in range(batch_size):
                row_meta = meta.iloc[cursor].to_dict()
                cursor += 1
                true1, true2 = target[i, 0], target[i, 1]
                pred1, pred2 = pred[i, 0], pred[i, 1]
                if ns[i] == 1:
                    err = float(np.linalg.norm(pred1 - true1))
                    rows.append(
                        {
                            **row_meta,
                            "N_sources": 1,
                            "True_X1": true1[0],
                            "True_Y1": true1[1],
                            "True_Z1": true1[2],
                            "Pred_X1": pred1[0],
                            "Pred_Y1": pred1[1],
                            "Pred_Z1": pred1[2],
                            "True_X2": np.nan,
                            "True_Y2": np.nan,
                            "True_Z2": np.nan,
                            "Pred_X2": np.nan,
                            "Pred_Y2": np.nan,
                            "Pred_Z2": np.nan,
                            "Avg_Error_cm": err,
                        }
                    )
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
                            **row_meta,
                            "N_sources": 2,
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

    process_summary = process_final_origin("data/final_origindata.csv", FINAL_SINGLE, FINAL_DOUBLE)
    print("Processed final COMSOL export:")
    for key, value in process_summary.items():
        print(f"  {key}: {value}")

    quality_reports = acoustic_signal_quality(FINAL_SINGLE, FINAL_DOUBLE)
    print("Acoustic signal quality:")
    bad = False
    for report in quality_reports:
        zero_ratio = report["zero_frequency_cases"] / max(report["frequency_cases"], 1)
        print(
            f"  {report['csv']}: nonzero={report['nonzero_frequency_cases']}/"
            f"{report['frequency_cases']} freq-cases, "
            f"unique nonzero source cases={report['unique_nonzero_source_cases']}, "
            f"zero ratio={zero_ratio:.1%}"
        )
        if zero_ratio > 0.20:
            bad = True
    if bad and os.environ.get("V2_ALLOW_BAD_SIGNAL_DATA", "0") != "1":
        raise RuntimeError(
            "Most COMSOL cases have zero acoustic response. Stop training and regenerate "
            "valid source coordinates, or set V2_ALLOW_BAD_SIGNAL_DATA=1 to override."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    batch_size = int(os.environ.get("V2_FINAL_BATCH_SIZE", "128"))
    train_loader, val_loader, test_loader, scaler, test_meta, all_y = make_loaders(batch_size=batch_size)
    print(f"Split samples: train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, test={len(test_loader.dataset)}")

    all_coords = np.concatenate([all_y[:, :3], all_y[:, 3:]], axis=0)
    coord_bounds = tuple(float(v) for v in [
        all_coords[:, 0].min(),
        all_coords[:, 0].max(),
        all_coords[:, 1].min(),
        all_coords[:, 1].max(),
        all_coords[:, 2].min(),
        all_coords[:, 2].max(),
    ])
    print(
        "Coord bounds: "
        f"X({coord_bounds[0]:.3f},{coord_bounds[1]:.3f}) "
        f"Y({coord_bounds[2]:.3f},{coord_bounds[3]:.3f}) "
        f"Z({coord_bounds[4]:.3f},{coord_bounds[5]:.3f})"
    )

    model = DualPlanarAcousticInverseModel(input_dim=7, feat_dim=64, grid_size=16, coord_bounds=coord_bounds).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2, eta_min=1e-6)

    best_path = CHECKPOINT_DIR / "best_v2_final_model.pth"
    scaler_path = CHECKPOINT_DIR / "scaler_X_final.pkl"
    joblib.dump(scaler, scaler_path)

    best_val_err = float("inf")
    history = []
    epochs = int(os.environ.get("V2_FINAL_EPOCHS", "300"))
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
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        if epoch == 1 or epoch % 10 == 0 or val_err < best_val_err:
            print(
                f"Epoch {epoch:03d}/{epochs} | "
                f"train err {train_err:.3f} cm | val err {val_err:.3f} cm | "
                f"val loss {val_loss:.4f}"
            )
        if val_err < best_val_err:
            best_val_err = val_err
            torch.save(model.state_dict(), best_path)

    history_df = pd.DataFrame(history)
    history_df.to_csv(OUTPUT_DIR / "training_history.csv", index=False)

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    test_loss, test_err = evaluate(model, test_loader, device)
    pred_df = save_predictions(model, test_loader, device, test_meta, OUTPUT_DIR / "test_predictions.csv")

    summary = {
        "best_val_err_cm": best_val_err,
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
    pd.Series(summary).to_csv(OUTPUT_DIR / "summary.csv", header=False)
    print("Final summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
