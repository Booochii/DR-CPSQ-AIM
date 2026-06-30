import os
import shutil
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from training import train_v2_crackle_freq_time_fusion as data
from training.domain_randomization import (
    config_from_env,
    randomize_batch,
    transform_raw_features,
)
from training.train_v2_computer_review import (
    ReviewSourceQueryModel,
    make_loaders,
    save_predictions,
)
from training.train_v2_crackle import save_frequency_fusion


OUTPUT_DIR = Path(
    os.environ.get(
        "DR_EVAL_OUTPUT_DIR", "outputs_v2/domain_randomization/evaluation"
    )
)
BATCH_SIZE = int(os.environ.get("V2_BATCH_SIZE", "384"))
REPEATS = int(os.environ.get("DR_EVAL_REPEATS", "10"))


def run_specifications():
    default = (
        "baseline:"
        "checkpoints/computer_review/ablation_no_time/best_model.pth:"
        "checkpoints/computer_review/ablation_no_time/scaler.pkl,"
        "domain_randomized:"
        "checkpoints/domain_randomization/domain_randomized_no_time/best_model.pth:"
        "checkpoints/domain_randomization/domain_randomized_no_time/scaler.pkl"
    )
    specs = []
    for item in os.environ.get("DR_EVAL_MODELS", default).split(","):
        name, checkpoint, scaler = item.strip().split(":", 2)
        specs.append((name, Path(checkpoint), Path(scaler)))
    return specs


def evaluate_model(name, checkpoint_path, scaler_path):
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    config = checkpoint["config"]
    scaler = joblib.load(scaler_path)
    previous = os.environ.get("REVIEW_DOMAIN_RANDOMIZATION")
    previous_variant = os.environ.get("REVIEW_VARIANT")
    os.environ["REVIEW_DOMAIN_RANDOMIZATION"] = "0"
    os.environ["REVIEW_VARIANT"] = config["variant"]
    try:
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
    finally:
        if previous is None:
            os.environ.pop("REVIEW_DOMAIN_RANDOMIZATION", None)
        else:
            os.environ["REVIEW_DOMAIN_RANDOMIZATION"] = previous
        if previous_variant is None:
            os.environ.pop("REVIEW_VARIANT", None)
        else:
            os.environ["REVIEW_VARIANT"] = previous_variant

    _, time_tensor, target_tensor, source_count_tensor = test_loader.dataset.tensors
    raw_x = metadata["raw_test"]
    time_x = time_tensor.numpy()
    frequencies = metadata["test_meta"]["Frequency"].to_numpy(dtype=np.float32)
    targets = target_tensor.numpy()
    counts = source_count_tensor.numpy()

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

    rows = []
    temp = OUTPUT_DIR / f"_temp_{name}"
    temp.mkdir(parents=True, exist_ok=True)
    conditions = [("clean", -1)] + [
        ("randomized", repeat) for repeat in range(REPEATS)
    ]
    for condition, repeat in conditions:
        if condition == "clean":
            eval_x, eval_time = raw_x, time_x
        else:
            eval_x, eval_time = randomize_batch(
                raw_x,
                time_x,
                frequencies,
                seed=20260622 + repeat,
                config=config_from_env(),
            )
        transformed = transform_raw_features(eval_x, scaler)
        loader = DataLoader(
            data.FusionDataset(
                transformed, eval_time, targets, counts, augment=False
            ),
            batch_size=BATCH_SIZE,
            shuffle=False,
        )
        raw_csv = temp / f"{condition}_{repeat}_raw.csv"
        fused_csv = temp / f"{condition}_{repeat}_fused.csv"
        save_predictions(
            model, loader, device, metadata["test_meta"], raw_csv
        )
        fused = save_frequency_fusion(raw_csv, fused_csv)
        values = fused["Avg_Fusion_Error_cm"].to_numpy(dtype=float)
        rows.append(
            {
                "model": name,
                "condition": condition,
                "repeat": repeat,
                "mean_error_cm": values.mean(),
                "median_error_cm": np.median(values),
                "p90_error_cm": np.quantile(values, 0.90),
                "max_error_cm": values.max(),
                "single_mean_cm": fused.loc[
                    fused["N_sources"] == 1, "Avg_Fusion_Error_cm"
                ].mean(),
                "dual_mean_cm": fused.loc[
                    fused["N_sources"] == 2, "Avg_Fusion_Error_cm"
                ].mean(),
            }
        )
        print(name, condition, repeat, rows[-1]["mean_error_cm"], flush=True)
    shutil.rmtree(temp)
    return rows


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, checkpoint, scaler in run_specifications():
        if not checkpoint.exists() or not scaler.exists():
            raise FileNotFoundError(
                f"Missing model files for {name}: {checkpoint}, {scaler}"
            )
        rows.extend(evaluate_model(name, checkpoint, scaler))
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_DIR / "domain_randomization_repeats.csv", index=False)
    summary = (
        result.groupby(["model", "condition"], as_index=False)
        .agg(
            mean_error_cm=("mean_error_cm", "mean"),
            repeat_sd_cm=("mean_error_cm", "std"),
            median_error_cm=("median_error_cm", "mean"),
            p90_error_cm=("p90_error_cm", "mean"),
            max_error_cm=("max_error_cm", "mean"),
            single_mean_cm=("single_mean_cm", "mean"),
            dual_mean_cm=("dual_mean_cm", "mean"),
        )
    )
    summary.to_csv(OUTPUT_DIR / "domain_randomization_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
