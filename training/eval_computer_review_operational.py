import os
import sys
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import numpy as np
import pandas as pd
import torch

from training.train_v2_computer_review import ReviewSourceQueryModel, make_loaders


RUN_NAME = os.environ.get("REVIEW_OPERATIONAL_RUN", "full_ecp_time")
ROOT = Path(os.environ.get("REVIEW_OUTPUT_ROOT", "outputs_v2/computer_review"))
CKPT_ROOT = Path(os.environ.get("REVIEW_CHECKPOINT_ROOT", "checkpoints/computer_review"))
BATCH_SIZE = int(os.environ.get("V2_BATCH_SIZE", "384"))


def robust_center(points):
    points = np.asarray(points, dtype=float)
    median = np.median(points, axis=0)
    distance = np.linalg.norm(points - median, axis=1)
    weights = 1.0 / (distance + 0.25)
    return np.sum(points * weights[:, None], axis=0) / np.sum(weights)


def align_dual_tracks(query_pairs, iterations=5):
    query_pairs = np.asarray(query_pairs, dtype=float)
    centers = query_pairs[0].copy()
    for _ in range(iterations):
        first, second = [], []
        for pair in query_pairs:
            direct = np.linalg.norm(pair[0] - centers[0]) + np.linalg.norm(pair[1] - centers[1])
            swapped = np.linalg.norm(pair[1] - centers[0]) + np.linalg.norm(pair[0] - centers[1])
            if swapped < direct:
                pair = pair[[1, 0]]
            first.append(pair[0])
            second.append(pair[1])
        centers = np.stack([robust_center(first), robust_center(second)])
    return centers


def matched_error(pred, true):
    if len(pred) != len(true):
        return np.nan
    if len(true) == 1:
        return float(np.linalg.norm(pred[0] - true[0]))
    direct = np.linalg.norm(pred[0] - true[0]) + np.linalg.norm(pred[1] - true[1])
    swapped = np.linalg.norm(pred[0] - true[1]) + np.linalg.norm(pred[1] - true[0])
    return float(min(direct, swapped) / 2)


def ospa_distance(pred, true, cutoff=15.0):
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    m, n = len(pred), len(true)
    if m == 0 and n == 0:
        return 0.0
    if m == 0 or n == 0:
        return cutoff
    if m <= n:
        if m == 1:
            assignment = min(np.linalg.norm(pred[0] - target) for target in true)
        else:
            direct = np.linalg.norm(pred[0] - true[0]) + np.linalg.norm(pred[1] - true[1])
            swapped = np.linalg.norm(pred[0] - true[1]) + np.linalg.norm(pred[1] - true[0])
            assignment = min(direct, swapped)
        return float((min(assignment, cutoff * m) + cutoff * (n - m)) / n)
    return ospa_distance(true, pred, cutoff)


def main():
    checkpoint_path = CKPT_ROOT / RUN_NAME / "best_model.pth"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ReviewSourceQueryModel(
        sensor_coords,
        config["feat_dim"],
        tuple(config["coord_bounds"]),
        config["variant"],
        config["time_scale"],
        config["time_dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    rows = []
    cursor = 0
    with torch.no_grad():
        for xf, xt, y, n_sources in test_loader:
            coords, presence, count = model(xf.to(device), xt.to(device))
            coords = coords.cpu().numpy()
            presence = torch.sigmoid(presence).cpu().numpy()
            count = torch.sigmoid(count).cpu().numpy().reshape(-1)
            target = y.view(-1, 2, 3).numpy()
            for i in range(len(xf)):
                meta = metadata["test_meta"].iloc[cursor].to_dict()
                cursor += 1
                rows.append(
                    {
                        **meta,
                        "True_N": int(n_sources[i].item()),
                        "Count_Prob_2": count[i],
                        "Presence_Q1": presence[i, 0],
                        "Presence_Q2": presence[i, 1],
                        "Q1_X": coords[i, 0, 0],
                        "Q1_Y": coords[i, 0, 1],
                        "Q1_Z": coords[i, 0, 2],
                        "Q2_X": coords[i, 1, 0],
                        "Q2_Y": coords[i, 1, 1],
                        "Q2_Z": coords[i, 1, 2],
                        "True_X1": target[i, 0, 0],
                        "True_Y1": target[i, 0, 1],
                        "True_Z1": target[i, 0, 2],
                        "True_X2": target[i, 1, 0],
                        "True_Y2": target[i, 1, 1],
                        "True_Z2": target[i, 1, 2],
                    }
                )
    frequency_df = pd.DataFrame(rows)
    frequency_df.to_csv(ROOT / RUN_NAME / "operational_frequency_predictions.csv", index=False)

    scenes = []
    for scenario, group in frequency_df.groupby("Scenario", sort=False):
        true_n = int(group["True_N"].iloc[0])
        count_prob = float(group["Count_Prob_2"].mean())
        pred_n = 2 if count_prob >= 0.5 else 1
        query_pairs = group[
            ["Q1_X", "Q1_Y", "Q1_Z", "Q2_X", "Q2_Y", "Q2_Z"]
        ].to_numpy(dtype=float).reshape(-1, 2, 3)
        presence = group[["Presence_Q1", "Presence_Q2"]].to_numpy(dtype=float)
        if pred_n == 1:
            chosen = query_pairs[np.arange(len(query_pairs)), np.argmax(presence, axis=1)]
            pred_set = np.asarray([robust_center(chosen)])
        else:
            pred_set = align_dual_tracks(query_pairs)
        true_set = group[["True_X1", "True_Y1", "True_Z1"]].iloc[0].to_numpy(dtype=float)[None, :]
        if true_n == 2:
            second = group[["True_X2", "True_Y2", "True_Z2"]].iloc[0].to_numpy(dtype=float)[None, :]
            true_set = np.concatenate([true_set, second], axis=0)
        scenes.append(
            {
                "Scenario": scenario,
                "True_N": true_n,
                "Pred_N": pred_n,
                "Count_Prob_2": count_prob,
                "Count_Correct": int(pred_n == true_n),
                "Matched_Error_cm": matched_error(pred_set, true_set),
                "OSPA_15cm": ospa_distance(pred_set, true_set, cutoff=15.0),
                "Predicted_Set": repr(pred_set.tolist()),
                "True_Set": repr(true_set.tolist()),
            }
        )
    scene_df = pd.DataFrame(scenes)
    scene_df.to_csv(ROOT / RUN_NAME / "operational_scene_predictions.csv", index=False)
    summary = {
        "run_name": RUN_NAME,
        "scenes": len(scene_df),
        "count_accuracy": float(scene_df["Count_Correct"].mean()),
        "count_accuracy_single": float(
            scene_df.loc[scene_df["True_N"] == 1, "Count_Correct"].mean()
        ),
        "count_accuracy_dual": float(
            scene_df.loc[scene_df["True_N"] == 2, "Count_Correct"].mean()
        ),
        "conditional_localization_mean_cm": float(scene_df["Matched_Error_cm"].mean()),
        "ospa_15cm_mean": float(scene_df["OSPA_15cm"].mean()),
        "ospa_15cm_median": float(scene_df["OSPA_15cm"].median()),
    }
    pd.DataFrame([summary]).to_csv(ROOT / RUN_NAME / "operational_summary.csv", index=False)
    print(pd.DataFrame([summary]).to_string(index=False))


if __name__ == "__main__":
    main()
