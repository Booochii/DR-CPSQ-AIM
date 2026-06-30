import json
import os
import shutil
import sys
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from training import train_v2_crackle_freq_time_fusion as data
from training.train_v2_computer_review import (
    ReviewSourceQueryModel,
    make_loaders,
    save_predictions,
)
from training.train_v2_crackle import save_frequency_fusion


RUN_NAME = os.environ.get("REVIEW_ROBUST_RUN", "full_ecp_time")
ROOT = Path(os.environ.get("REVIEW_OUTPUT_ROOT", "outputs_v2/computer_review"))
CKPT_ROOT = Path(os.environ.get("REVIEW_CHECKPOINT_ROOT", "checkpoints/computer_review"))
OUTPUT_DIR = ROOT / "robustness"
SEED = int(os.environ.get("REVIEW_SEED", "42"))
BATCH_SIZE = int(os.environ.get("V2_BATCH_SIZE", "384"))
REPEATS = int(os.environ.get("REVIEW_ROBUST_REPEATS", "5"))


def perturb(raw_x, time_x, kind, level, rng):
    x = raw_x.copy()
    t = time_x.copy()
    pressure = x[:, :, 3].astype(np.float64) + 1j * x[:, :, 4].astype(np.float64)
    n_samples, n_sensors = pressure.shape

    if kind == "snr_db":
        signal_power = np.mean(np.abs(pressure) ** 2, axis=1, keepdims=True)
        noise_power = signal_power / (10.0 ** (float(level) / 10.0))
        sigma = np.sqrt(noise_power / 2.0)
        noise = rng.normal(size=pressure.shape) * sigma + 1j * rng.normal(size=pressure.shape) * sigma
        pressure = pressure + noise
        time_power = np.mean(t.astype(np.float64) ** 2, axis=2, keepdims=True)
        time_sigma = np.sqrt(time_power / (10.0 ** (float(level) / 10.0)))
        t = t + rng.normal(size=t.shape).astype(np.float32) * time_sigma.astype(np.float32)
    elif kind == "sensor_dropout":
        indices = rng.choice(n_sensors, size=int(level), replace=False)
        pressure[:, indices] = 0
        t[:, indices] = 0
    elif kind == "gain_std":
        gain = np.exp(rng.normal(0.0, float(level), size=(1, n_sensors)))
        pressure = pressure * gain
        t = t * gain[:, :, None].astype(np.float32)
    elif kind == "phase_deg":
        phase = np.deg2rad(rng.normal(0.0, float(level), size=(1, n_sensors)))
        pressure = pressure * np.exp(1j * phase)
    elif kind != "clean":
        raise ValueError(kind)

    x[:, :, 3] = pressure.real.astype(np.float32)
    x[:, :, 4] = pressure.imag.astype(np.float32)
    x[:, :, 5] = np.abs(pressure).astype(np.float32)
    x[:, :, 6] = np.angle(pressure).astype(np.float32)
    return x, t.astype(np.float32)


def transform_x(raw_x, scaler):
    normalized = data.normalize_acoustic_per_sample(raw_x)
    nf = normalized.shape[-1]
    return scaler.transform(normalized.reshape(-1, nf)).reshape(normalized.shape).astype(np.float32)


def bootstrap_ci(values, rng):
    means = np.mean(rng.choice(values, size=(20000, len(values)), replace=True), axis=1)
    return np.quantile(means, [0.025, 0.975])


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = CKPT_ROOT / RUN_NAME / "best_model.pth"
    scaler_path = CKPT_ROOT / RUN_NAME / "scaler.pkl"
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    scaler = joblib.load(scaler_path)

    (
        _,
        _,
        test_loader,
        _,
        _,
        sensor_coords,
        _,
        _,
        metadata,
    ) = make_loaders(BATCH_SIZE, config["seed"], config["cv_fold"])
    raw_x = metadata["raw_test"]
    _, time_tensor, target_tensor, source_count_tensor = test_loader.dataset.tensors
    time_x = time_tensor.numpy()
    y = target_tensor.numpy()
    n_sources = source_count_tensor.numpy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ReviewSourceQueryModel(
        sensor_coords=sensor_coords,
        feat_dim=config["feat_dim"],
        coord_bounds=tuple(config["coord_bounds"]),
        variant=config["variant"],
        time_scale=config["time_scale"],
        time_dropout=config["time_dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    conditions = [("clean", 0)]
    conditions += [("snr_db", value) for value in [40, 30, 20, 10, 0]]
    conditions += [("sensor_dropout", value) for value in [1, 2, 4, 8]]
    conditions += [("gain_std", value) for value in [0.05, 0.10, 0.20]]
    conditions += [("phase_deg", value) for value in [5, 10, 20]]
    summaries = []
    all_scene_rows = []
    temp_dir = OUTPUT_DIR / "_temp"
    temp_dir.mkdir(exist_ok=True)

    for kind, level in conditions:
        repeats = 1 if kind == "clean" else REPEATS
        for repeat in range(repeats):
            rng = np.random.default_rng(20260618 + repeat + int(float(level) * 1000))
            perturbed_x, perturbed_t = perturb(raw_x, time_x, kind, level, rng)
            transformed_x = transform_x(perturbed_x, scaler)
            loader = DataLoader(
                data.FusionDataset(transformed_x, perturbed_t, y, n_sources),
                batch_size=BATCH_SIZE,
                shuffle=False,
            )
            raw_csv = temp_dir / f"{kind}_{level}_{repeat}_raw.csv"
            fused_csv = temp_dir / f"{kind}_{level}_{repeat}_fused.csv"
            save_predictions(model, loader, device, metadata["test_meta"], raw_csv)
            fused = save_frequency_fusion(raw_csv, fused_csv)
            values = fused["Avg_Fusion_Error_cm"].to_numpy(dtype=float)
            single = fused.loc[fused["N_sources"] == 1, "Avg_Fusion_Error_cm"].to_numpy(dtype=float)
            dual = fused.loc[fused["N_sources"] == 2, "Avg_Fusion_Error_cm"].to_numpy(dtype=float)
            low, high = bootstrap_ci(values, rng)
            summaries.append(
                {
                    "perturbation": kind,
                    "level": level,
                    "repeat": repeat,
                    "mean_error_cm": values.mean(),
                    "median_error_cm": np.median(values),
                    "p90_error_cm": np.quantile(values, 0.90),
                    "max_error_cm": values.max(),
                    "single_mean_cm": single.mean(),
                    "dual_mean_cm": dual.mean(),
                    "mean_95ci_low_cm": low,
                    "mean_95ci_high_cm": high,
                }
            )
            fused.insert(0, "repeat", repeat)
            fused.insert(0, "level", level)
            fused.insert(0, "perturbation", kind)
            all_scene_rows.append(fused)
            print(kind, level, repeat, float(values.mean()), flush=True)

    pd.DataFrame(summaries).to_csv(OUTPUT_DIR / "robustness_repeats.csv", index=False)
    pd.concat(all_scene_rows, ignore_index=True).to_csv(
        OUTPUT_DIR / "robustness_scene_predictions.csv", index=False
    )
    aggregate = (
        pd.DataFrame(summaries)
        .groupby(["perturbation", "level"], as_index=False)
        .agg(
            mean_error_cm=("mean_error_cm", "mean"),
            between_repeat_sd_cm=("mean_error_cm", "std"),
            median_error_cm=("median_error_cm", "mean"),
            p90_error_cm=("p90_error_cm", "mean"),
            max_error_cm=("max_error_cm", "mean"),
            single_mean_cm=("single_mean_cm", "mean"),
            dual_mean_cm=("dual_mean_cm", "mean"),
        )
    )
    aggregate.to_csv(OUTPUT_DIR / "robustness_summary.csv", index=False)
    shutil.rmtree(temp_dir)
    print(aggregate.to_string(index=False))


if __name__ == "__main__":
    main()
