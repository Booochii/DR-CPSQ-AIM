from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("outputs_v2/computer_review")


def bootstrap(values, seed=20260618):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(50000, len(values)), replace=True).mean(axis=1)
    return np.quantile(means, [0.025, 0.975])


def main():
    rows = []
    for summary_path in ROOT.glob("*/summary.csv"):
        if summary_path.parent.name == "smoke_full":
            continue
        df = pd.read_csv(summary_path)
        if "fusion_mean_error_cm" not in df.columns:
            continue
        row = df.iloc[0].to_dict()
        row["run_name"] = summary_path.parent.name
        fused_path = summary_path.parent / "frequency_fused_predictions.csv"
        if fused_path.exists():
            fused = pd.read_csv(fused_path)
            low, high = bootstrap(fused["Avg_Fusion_Error_cm"])
            row["fusion_mean_95ci_low_cm"] = low
            row["fusion_mean_95ci_high_cm"] = high
        rows.append(row)
    experiments = pd.DataFrame(rows)
    if not experiments.empty:
        preferred = [
            "run_name",
            "variant",
            "seed",
            "cv_fold",
            "parameter_count",
            "best_epoch",
            "best_val_err_cm",
            "fusion_mean_error_cm",
            "fusion_mean_95ci_low_cm",
            "fusion_mean_95ci_high_cm",
            "fusion_median_error_cm",
            "fusion_p90_error_cm",
            "fusion_max_error_cm",
            "fusion_single_mean_cm",
            "fusion_dual_mean_cm",
            "external_fusion_mean_cm",
        ]
        experiments = experiments[[c for c in preferred if c in experiments.columns]]
        experiments.to_csv(ROOT / "all_experiment_summary.csv", index=False)

    cv = experiments[experiments["run_name"].str.startswith("cv_fold", na=False)].copy()
    if not cv.empty:
        metrics = [
            "fusion_mean_error_cm",
            "fusion_median_error_cm",
            "fusion_p90_error_cm",
            "fusion_single_mean_cm",
            "fusion_dual_mean_cm",
        ]
        cv_summary = {}
        for metric in metrics:
            cv_summary[f"{metric}_mean"] = cv[metric].mean()
            cv_summary[f"{metric}_sd"] = cv[metric].std(ddof=1)
        pd.DataFrame([cv_summary]).to_csv(ROOT / "cross_validation_summary.csv", index=False)

    baseline = ROOT / "baselines" / "baseline_summary.csv"
    robustness = ROOT / "robustness" / "robustness_summary.csv"
    operational = ROOT / "full_ecp_time" / "operational_summary.csv"
    report = ["# Computer-review experiment summary", ""]
    if not experiments.empty:
        report += ["## Ablation and cross-validation runs", "", experiments.to_markdown(index=False), ""]
    if baseline.exists():
        report += ["## External baselines", "", pd.read_csv(baseline).to_markdown(index=False), ""]
    if robustness.exists():
        report += ["## Robustness", "", pd.read_csv(robustness).to_markdown(index=False), ""]
    if operational.exists():
        report += ["## Operational source-count evaluation", "", pd.read_csv(operational).to_markdown(index=False), ""]
    (ROOT / "computer_review_summary.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
