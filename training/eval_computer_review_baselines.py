import json
import os
import sys
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from training.train_v2_computer_review import DUAL_CLEAN, SINGLE_CLEAN, split_cases


OUTPUT_DIR = Path(os.environ.get("REVIEW_BASELINE_OUTPUT", "outputs_v2/computer_review/baselines"))
SEED = int(os.environ.get("REVIEW_SEED", "42"))


def canonical_pair(values):
    first = np.asarray(values[:3], dtype=np.float64)
    second = np.asarray(values[3:6], dtype=np.float64)
    if tuple(first) <= tuple(second):
        return np.concatenate([first, second])
    return np.concatenate([second, first])


def build_scene_table():
    rows = []
    feature_cols = ["Real", "Imag"]
    single = pd.read_csv(SINGLE_CLEAN)
    for coords, scene in single.groupby(["Source_X", "Source_Y", "Source_Z"], sort=False):
        vector = scene_vector(scene, feature_cols)
        rows.append(
            {
                "case_key": ("S", *map(float, coords)),
                "n_sources": 1,
                "target": np.asarray([*coords, *coords], dtype=np.float64),
                "vector": vector,
            }
        )
    dual = pd.read_csv(DUAL_CLEAN)
    group_cols = ["Source_X", "Source_Y", "Source_Z", "Source_X2", "Source_Y2", "Source_Z2"]
    for coords, scene in dual.groupby(group_cols, sort=False):
        vector = scene_vector(scene, feature_cols)
        target = canonical_pair(coords)
        rows.append(
            {
                "case_key": ("D", *map(float, coords)),
                "n_sources": 2,
                "target": target,
                "vector": vector,
            }
        )
    return rows


def scene_vector(scene, feature_cols):
    vectors = []
    for _, group in scene.groupby("Frequency", sort=True):
        group = group.sort_values(["Sensor_Z", "Sensor_Y", "Sensor_X"]).drop_duplicates(
            ["Sensor_X", "Sensor_Y", "Sensor_Z"], keep="first"
        )
        if len(group) != 48:
            raise RuntimeError(f"Expected 48 sensors, got {len(group)}")
        values = group[feature_cols].to_numpy(dtype=np.float64)
        pressure = values[:, 0] + 1j * values[:, 1]
        scale = np.median(np.abs(pressure))
        pressure = pressure / max(scale, 1e-12)
        pressure = pressure / max(np.linalg.norm(pressure), 1e-12)
        vectors.append(np.concatenate([pressure.real, pressure.imag]))
    return np.concatenate(vectors)


def matched_field_predict(x_train, y_train, x_test):
    train_complex = x_train.astype(np.float64)
    train_norm = np.linalg.norm(train_complex, axis=1, keepdims=True)
    test_norm = np.linalg.norm(x_test, axis=1, keepdims=True)
    normalized_train = train_complex / np.maximum(train_norm, 1e-12)
    normalized_test = x_test / np.maximum(test_norm, 1e-12)
    similarity = normalized_test @ normalized_train.T
    return y_train[np.argmax(similarity, axis=1)]


def error_cm(pred, target, n_sources):
    errors = []
    for p, t, n in zip(pred, target, n_sources):
        if n == 1:
            errors.append(float(np.linalg.norm(p[:3] - t[:3])))
        else:
            p1, p2 = p[:3], p[3:6]
            t1, t2 = t[:3], t[3:6]
            direct = np.linalg.norm(p1 - t1) + np.linalg.norm(p2 - t2)
            swapped = np.linalg.norm(p1 - t2) + np.linalg.norm(p2 - t1)
            errors.append(float(min(direct, swapped) / 2))
    return np.asarray(errors)


def bootstrap_ci(values, seed=20260618):
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(30000, len(values)), replace=True).mean(axis=1)
    return np.quantile(samples, [0.025, 0.975])


def summarize(method, errors, n_sources):
    low, high = bootstrap_ci(errors)
    single = errors[n_sources == 1]
    dual = errors[n_sources == 2]
    return {
        "method": method,
        "cases": len(errors),
        "mean_error_cm": float(errors.mean()),
        "median_error_cm": float(np.median(errors)),
        "p90_error_cm": float(np.quantile(errors, 0.90)),
        "max_error_cm": float(errors.max()),
        "mean_95ci_low_cm": float(low),
        "mean_95ci_high_cm": float(high),
        "single_mean_cm": float(single.mean()),
        "dual_mean_cm": float(dual.mean()),
        "source_count": "oracle",
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_cases, val_cases, test_cases, _ = split_cases(SEED, -1)
    rows = build_scene_table()
    train_rows = [row for row in rows if row["case_key"] in train_cases or row["case_key"] in val_cases]
    test_rows = [row for row in rows if row["case_key"] in test_cases]

    predictions = []
    summaries = []
    for n_sources in [1, 2]:
        train_n = [row for row in train_rows if row["n_sources"] == n_sources]
        test_n = [row for row in test_rows if row["n_sources"] == n_sources]
        x_train = np.stack([row["vector"] for row in train_n])
        y_train = np.stack([row["target"] for row in train_n])
        x_test = np.stack([row["vector"] for row in test_n])
        y_test = np.stack([row["target"] for row in test_n])
        keys = [row["case_key"] for row in test_n]

        models = {
            "matched_field_dictionary": None,
            "knn_k3": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=3, weights="distance")),
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
            "mlp": make_pipeline(
                StandardScaler(),
                MLPRegressor(
                    hidden_layer_sizes=(256, 128),
                    activation="relu",
                    alpha=1e-3,
                    max_iter=2500,
                    early_stopping=True,
                    random_state=SEED,
                ),
            ),
        }
        for method, model in models.items():
            if model is None:
                pred = matched_field_predict(x_train, y_train, x_test)
            else:
                model.fit(x_train, y_train)
                pred = model.predict(x_test)
            errors = error_cm(pred, y_test, np.full(len(y_test), n_sources))
            for key, target, estimate, error in zip(keys, y_test, pred, errors):
                predictions.append(
                    {
                        "method": method,
                        "n_sources": n_sources,
                        "case_key": repr(key),
                        "target": json.dumps(target.tolist()),
                        "prediction": json.dumps(np.asarray(estimate).tolist()),
                        "error_cm": error,
                    }
                )

    pred_df = pd.DataFrame(predictions)
    for method, group in pred_df.groupby("method"):
        errors = group["error_cm"].to_numpy(dtype=float)
        n_sources = group["n_sources"].to_numpy(dtype=int)
        summaries.append(summarize(method, errors, n_sources))
    pred_df.to_csv(OUTPUT_DIR / "baseline_predictions.csv", index=False)
    pd.DataFrame(summaries).sort_values("mean_error_cm").to_csv(
        OUTPUT_DIR / "baseline_summary.csv", index=False
    )
    print(pd.DataFrame(summaries).sort_values("mean_error_cm").to_string(index=False))


if __name__ == "__main__":
    main()
