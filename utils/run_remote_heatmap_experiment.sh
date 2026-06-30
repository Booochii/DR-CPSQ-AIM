#!/usr/bin/env bash
set -euo pipefail

cd /root/sound_vest
PY=/root/miniconda3/bin/python

export CRACKLE_SINGLE_CSV=4cm/scan2/processed/Clean_4cm_crackle_single_with_scan2.csv
export CRACKLE_DUAL_CSV=4cm/scan2/processed/Clean_4cm_crackle_dual_with_scan2.csv
export CRACKLE_TEST_SINGLE_CSV=4cm/Clean_4cm_crackle_test_single.csv
export CRACKLE_TIME_NPZ=4cm/scan2/time_domain/crackle_time_waveforms_preview.npz
export CRACKLE_TIME_METADATA=4cm/scan2/time_domain/metadata.csv
export CRACKLE_TIME_DOWNSAMPLE=${CRACKLE_TIME_DOWNSAMPLE:-8}

export TRAIN_SOURCE_MODE=mixed
export V2_BATCH_SIZE=${V2_BATCH_SIZE:-384}
export V2_EPOCHS=${V2_EPOCHS:-300}
export FUSION_TIME_SCALE=0.03
export FUSION_TIME_DROPOUT=0.5
export FUSION_RESIDUAL_L2=0.02
export HEATMAP_GRID_SIZE=${HEATMAP_GRID_SIZE:-16}
export HEATMAP_SIGMA=${HEATMAP_SIGMA:-1.2}
export HEATMAP_NMS_RADIUS=${HEATMAP_NMS_RADIUS:-2}

echo "=== Environment ==="
$PY - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda:", torch.version.cuda, torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
PY

echo "=== Generate time-domain waveforms ==="
$PY utils/synthesize_crackle_time_domain.py \
  --max-scenarios-per-dataset 0 \
  --output-dir 4cm/scan2/time_domain \
  --single-csv "$CRACKLE_SINGLE_CSV" \
  --dual-csv "$CRACKLE_DUAL_CSV" \
  --test-single-csv "$CRACKLE_TEST_SINGLE_CSV"

run_exp () {
  local name="$1"
  local sigma="$2"
  local nms="$3"
  echo "=== Run heatmap: ${name} | sigma=${sigma} | nms=${nms} ==="
  export HEATMAP_SIGMA="$sigma"
  export HEATMAP_NMS_RADIUS="$nms"
  export HEATMAP_OUTPUT_DIR="outputs_v2/heatmap_experiments/${name}"
  export HEATMAP_CHECKPOINT_DIR="checkpoints/heatmap_experiments/${name}"
  rm -rf "$HEATMAP_OUTPUT_DIR" "$HEATMAP_CHECKPOINT_DIR"
  mkdir -p "$HEATMAP_OUTPUT_DIR" "$HEATMAP_CHECKPOINT_DIR"
  PYTHONUNBUFFERED=1 $PY -u training/train_v2_crackle_heatmap.py 2>&1 | tee "$HEATMAP_OUTPUT_DIR/train.log"
}

run_exp "heatmap_sigma12_nms2" "1.2" "2"

echo "=== Aggregate summaries ==="
$PY - <<'PY'
from pathlib import Path
import pandas as pd

root = Path("outputs_v2/heatmap_experiments")
rows = []
for summary in sorted(root.glob("*/summary.csv")):
    df = pd.read_csv(summary)
    row = df.iloc[0].to_dict()
    row["run"] = summary.parent.name
    rows.append(row)
out = pd.DataFrame(rows)
cols = [
    "run",
    "best_val_err_cm",
    "test_mean_error_cm",
    "test_median_error_cm",
    "test_p90_error_cm",
    "test_max_error_cm",
    "fusion_mean_error_cm",
    "fusion_median_error_cm",
    "fusion_p90_error_cm",
    "fusion_max_error_cm",
    "fusion_mean_n1_cm",
    "fusion_median_n1_cm",
    "fusion_mean_n2_cm",
    "fusion_median_n2_cm",
    "external_single_fusion_mean_error_cm",
    "external_single_fusion_median_error_cm",
    "prediction_csv",
    "frequency_fusion_csv",
]
existing = [c for c in cols if c in out.columns]
out[existing].to_csv(root / "experiment_summary.csv", index=False)
print(out[existing].to_string(index=False))
PY

echo "=== Done ==="
