import os
import sys
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import numpy as np
import pandas as pd
import torch
import torch.optim as optim

from network.model_v2 import DualPlanarAcousticInverseModel
from training import train_v2_separate as base


SINGLE_CLEAN = "data/Clean_porous_single_30.csv"
DUAL_CLEAN = "data/Clean_porous_dual_24.csv"
OUTPUT_DIR = Path("outputs_v2/porous_train")
CHECKPOINT_DIR = Path("checkpoints/porous_train")


def make_loaders(batch_size=256):
    train_cases, val_cases, test_cases = base.split_cases(SINGLE_CLEAN, DUAL_CLEAN)
    X_train, Y_train, N_train = base.build_arrays(SINGLE_CLEAN, DUAL_CLEAN, train_cases)
    X_val, Y_val, N_val = base.build_arrays(SINGLE_CLEAN, DUAL_CLEAN, val_cases)
    X_test, Y_test, N_test, test_meta = base.build_arrays(SINGLE_CLEAN, DUAL_CLEAN, test_cases, return_meta=True)

    scaler = base.StandardScaler()
    num_features = X_train.shape[-1]
    X_train = scaler.fit_transform(X_train.reshape(-1, num_features)).reshape(X_train.shape)
    X_val = scaler.transform(X_val.reshape(-1, num_features)).reshape(X_val.shape)
    X_test = scaler.transform(X_test.reshape(-1, num_features)).reshape(X_test.shape)

    return (
        base.DataLoader(base.MultiSourceDataset(X_train, Y_train, N_train), batch_size=batch_size, shuffle=True),
        base.DataLoader(base.MultiSourceDataset(X_val, Y_val, N_val), batch_size=batch_size, shuffle=False),
        base.DataLoader(base.MultiSourceDataset(X_test, Y_test, N_test), batch_size=batch_size, shuffle=False),
        scaler,
        test_meta,
        np.concatenate([Y_train, Y_val, Y_test], axis=0),
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = int(os.environ.get("V2_BATCH_SIZE", "256"))
    epochs = int(os.environ.get("V2_EPOCHS", "300"))
    train_loader, val_loader, test_loader, scaler, test_meta, all_y = make_loaders(batch_size=batch_size)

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
    print(f"Samples: train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, test={len(test_loader.dataset)}")
    print(f"Coord bounds: X({bounds[0]:.3f},{bounds[1]:.3f}) Y({bounds[2]:.3f},{bounds[3]:.3f}) Z({bounds[4]:.3f},{bounds[5]:.3f})")

    model = DualPlanarAcousticInverseModel(input_dim=7, feat_dim=64, grid_size=16, coord_bounds=bounds).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2, eta_min=1e-6)

    best_path = CHECKPOINT_DIR / "best_v2_porous_model.pth"
    scaler_path = CHECKPOINT_DIR / "scaler_X_porous.pkl"
    joblib.dump(scaler, scaler_path)

    best_val = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        train_loss, train_err = base.train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_err = base.evaluate(model, val_loader, device)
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
    test_loss, test_err = base.evaluate(model, test_loader, device)
    pred_df = base.save_predictions(model, test_loader, device, test_meta, OUTPUT_DIR / "test_predictions.csv")
    summary = {
        "best_val_err_cm": best_val,
        "test_loss": test_loss,
        "test_err_cm": test_err,
        "test_mean_error_cm": float(pred_df["Avg_Error_cm"].mean()),
        "test_median_error_cm": float(pred_df["Avg_Error_cm"].median()),
        "test_p90_error_cm": float(pred_df["Avg_Error_cm"].quantile(0.90)),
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
