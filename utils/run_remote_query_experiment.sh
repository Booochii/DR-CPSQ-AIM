#!/usr/bin/env bash
set -euo pipefail

cd /root/sound_vest

export CRACKLE_SINGLE_CSV="${CRACKLE_SINGLE_CSV:-4cm/scan2/processed/Clean_4cm_crackle_single_with_scan2.csv}"
export CRACKLE_DUAL_CSV="${CRACKLE_DUAL_CSV:-4cm/scan2/processed/Clean_4cm_crackle_dual_with_scan2.csv}"
export CRACKLE_TEST_SINGLE_CSV="${CRACKLE_TEST_SINGLE_CSV:-4cm/Clean_4cm_crackle_test_single.csv}"
export CRACKLE_TIME_NPZ="${CRACKLE_TIME_NPZ:-4cm/scan2/time_domain/crackle_time_waveforms_preview.npz}"
export CRACKLE_TIME_METADATA="${CRACKLE_TIME_METADATA:-4cm/scan2/time_domain/metadata.csv}"
export CRACKLE_TIME_DOWNSAMPLE="${CRACKLE_TIME_DOWNSAMPLE:-8}"
export TRAIN_SOURCE_MODE="${TRAIN_SOURCE_MODE:-mixed}"

export V2_BATCH_SIZE="${V2_BATCH_SIZE:-384}"
export V2_EPOCHS="${V2_EPOCHS:-300}"
export QUERY_OUTPUT_DIR="${QUERY_OUTPUT_DIR:-outputs_v2/query_experiments/source_query_mixed}"
export QUERY_CHECKPOINT_DIR="${QUERY_CHECKPOINT_DIR:-checkpoints/query_experiments/source_query_mixed}"
export FUSION_TIME_SCALE="${FUSION_TIME_SCALE:-0.03}"
export FUSION_TIME_DROPOUT="${FUSION_TIME_DROPOUT:-0.5}"
export FUSION_RESIDUAL_L2="${FUSION_RESIDUAL_L2:-0.02}"
export QUERY_PRESENCE_WEIGHT="${QUERY_PRESENCE_WEIGHT:-0.25}"
export QUERY_COUNT_WEIGHT="${QUERY_COUNT_WEIGHT:-0.35}"
export QUERY_FEAT_DIM="${QUERY_FEAT_DIM:-48}"

PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN=python
fi

mkdir -p "$(dirname "$CRACKLE_TIME_NPZ")" "$QUERY_OUTPUT_DIR" "$QUERY_CHECKPOINT_DIR"

if [ ! -f "$CRACKLE_TIME_NPZ" ] || [ ! -f "$CRACKLE_TIME_METADATA" ]; then
  "$PYTHON_BIN" utils/synthesize_crackle_time_domain.py \
    --max-scenarios-per-dataset 0 \
    --output-dir "$(dirname "$CRACKLE_TIME_NPZ")" \
    --single-csv "$CRACKLE_SINGLE_CSV" \
    --dual-csv "$CRACKLE_DUAL_CSV" \
    --test-single-csv "$CRACKLE_TEST_SINGLE_CSV"
fi

"$PYTHON_BIN" -u training/train_v2_crackle_query.py 2>&1 | tee "$QUERY_OUTPUT_DIR/train.log"
