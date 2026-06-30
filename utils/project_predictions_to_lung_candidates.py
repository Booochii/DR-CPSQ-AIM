import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load_candidates(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        cols = {c.strip().lower(): c for c in df.columns}
        xyz_cols = [cols.get("x"), cols.get("y"), cols.get("z")]
        if any(c is None for c in xyz_cols):
            xyz_cols = list(df.columns[:3])
        points = df[xyz_cols].to_numpy(dtype=float)
    else:
        points = np.loadtxt(path, dtype=float)
    points = np.asarray(points, dtype=float)
    if points.ndim == 1:
        points = points.reshape(1, -1)
    if points.shape[1] > 3:
        points = points[:, :3]
    points = points[~np.isnan(points).any(axis=1)]
    return np.unique(np.round(points, 6), axis=0)


def nearest_points(points, candidates):
    diff = points[:, None, :] - candidates[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    idx = np.argmin(dist2, axis=1)
    return candidates[idx], np.sqrt(dist2[np.arange(len(points)), idx])


def project_dataframe(df, candidates):
    out = df.copy()
    pred1 = out[["Pred_X1", "Pred_Y1", "Pred_Z1"]].to_numpy(dtype=float)
    proj1, dist1 = nearest_points(pred1, candidates)
    out[["Proj_X1", "Proj_Y1", "Proj_Z1"]] = proj1
    out["Projection_Distance1_cm"] = dist1

    has_second = out["N_sources"].to_numpy(dtype=int) == 2
    pred2 = out[["Pred_X2", "Pred_Y2", "Pred_Z2"]].to_numpy(dtype=float)
    proj2 = np.full_like(pred2, np.nan)
    dist2 = np.full(len(out), np.nan)
    if has_second.any():
        proj2_valid, dist2_valid = nearest_points(pred2[has_second], candidates)
        proj2[has_second] = proj2_valid
        dist2[has_second] = dist2_valid
    out[["Proj_X2", "Proj_Y2", "Proj_Z2"]] = proj2
    out["Projection_Distance2_cm"] = dist2

    errors = []
    final1 = []
    final2 = []
    for _, row in out.iterrows():
        n_src = int(row["N_sources"])
        true1 = np.array([row["True_X1"], row["True_Y1"], row["True_Z1"]], dtype=float)
        p1 = np.array([row["Proj_X1"], row["Proj_Y1"], row["Proj_Z1"]], dtype=float)
        if n_src == 1:
            errors.append(float(np.linalg.norm(p1 - true1)))
            final1.append(p1)
            final2.append(np.array([np.nan, np.nan, np.nan]))
            continue

        true2 = np.array([row["True_X2"], row["True_Y2"], row["True_Z2"]], dtype=float)
        p2 = np.array([row["Proj_X2"], row["Proj_Y2"], row["Proj_Z2"]], dtype=float)
        err_a = np.linalg.norm(p1 - true1) + np.linalg.norm(p2 - true2)
        err_b = np.linalg.norm(p1 - true2) + np.linalg.norm(p2 - true1)
        if err_b < err_a:
            errors.append(float(err_b / 2.0))
            final1.append(p2)
            final2.append(p1)
        else:
            errors.append(float(err_a / 2.0))
            final1.append(p1)
            final2.append(p2)

    final1 = np.asarray(final1)
    final2 = np.asarray(final2)
    out[["Pred_X1_lung", "Pred_Y1_lung", "Pred_Z1_lung"]] = final1
    out[["Pred_X2_lung", "Pred_Y2_lung", "Pred_Z2_lung"]] = final2
    out["Avg_Error_cm_lung_projected"] = errors
    out["Error_Delta_cm"] = out["Avg_Error_cm_lung_projected"] - out["Avg_Error_cm"]
    return out


def summarize(df, output_prefix):
    rows = [
        ("count", len(df)),
        ("original_mean_error_cm", float(df["Avg_Error_cm"].mean())),
        ("projected_mean_error_cm", float(df["Avg_Error_cm_lung_projected"].mean())),
        ("original_median_error_cm", float(df["Avg_Error_cm"].median())),
        ("projected_median_error_cm", float(df["Avg_Error_cm_lung_projected"].median())),
        ("original_p90_error_cm", float(df["Avg_Error_cm"].quantile(0.90))),
        ("projected_p90_error_cm", float(df["Avg_Error_cm_lung_projected"].quantile(0.90))),
        ("original_max_error_cm", float(df["Avg_Error_cm"].max())),
        ("projected_max_error_cm", float(df["Avg_Error_cm_lung_projected"].max())),
        ("mean_delta_cm", float(df["Error_Delta_cm"].mean())),
        ("improved_rows", int((df["Error_Delta_cm"] < 0).sum())),
        ("worse_rows", int((df["Error_Delta_cm"] > 0).sum())),
    ]
    summary = pd.DataFrame(rows, columns=["metric", "value"])
    summary.to_csv(f"{output_prefix}_summary.csv", index=False)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Project predicted source coordinates to nearest lung candidate points.")
    parser.add_argument("--pred-csv", required=True)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()

    candidates = load_candidates(args.candidates)
    df = pd.read_csv(args.pred_csv)
    out = project_dataframe(df, candidates)
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    summary = summarize(out, output_csv.with_suffix(""))
    print(f"candidates: {len(candidates)}")
    print(f"input: {args.pred_csv}")
    print(f"output: {output_csv}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
