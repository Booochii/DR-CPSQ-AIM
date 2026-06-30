# Domain Randomization Experiment

## Purpose

This experiment tests whether the 3.35 cm frequency-only model learned
position-dependent acoustic structure or relied too strongly on the idealized
Gaussian-source template.

Randomization is applied to raw complex pressure before feature normalization.
`Real`, `Imag`, `Abs`, and `Phase` are then recomputed together, preserving
their mathematical consistency.

## Randomized factors

| Factor | Default range |
|---|---|
| Source amplitude | log-normal, clipped to approximately 0.25x-4x |
| Frequency-dependent spectral tilt | standard deviation 0.35 |
| Global source phase | uniform from -180 to 180 degrees |
| Per-sensor gain | log-normal standard deviation 0.10 |
| Per-sensor phase | standard deviation 8 degrees |
| Additive complex noise | random SNR from 15 to 40 dB |
| Missing sensors | 25% probability, one or two sensors |

Validation and test samples are never randomized during training.

The current combined dual-source response cannot be decomposed into two
independent source fields. Therefore, unequal dual-source strengths are not
randomized in this version. That experiment requires individual transfer
fields for both source coordinates.

## Required files

Upload or retain:

- `training/domain_randomization.py`
- `training/train_v2_domain_randomized.py`
- `training/eval_domain_randomization.py`
- `training/train_v2_computer_review.py`
- `training/train_v2_crackle_freq_time_fusion.py`
- `training/train_v2_crackle.py`
- `training/train_v2_separate.py`
- `training/train_v2.py`
- `network/model_v2.py`
- `4cm/scan2/processed/Clean_4cm_crackle_single_with_scan2.csv`
- `4cm/scan2/processed/Clean_4cm_crackle_dual_with_scan2.csv`
- `4cm/Clean_4cm_crackle_test_single.csv`
- the current time-domain NPZ and metadata files (zero-filled automatically
  for missing cases because the selected model is frequency-only)

For the final comparison, also retain:

- `checkpoints/computer_review/ablation_no_time/best_model.pth`
- `checkpoints/computer_review/ablation_no_time/scaler.pkl`

## One-epoch smoke test

```bash
cd /root/sound_vest

export V2_EPOCHS=1
export V2_BATCH_SIZE=384
export REVIEW_RUN_NAME=domain_randomized_smoke

python training/train_v2_domain_randomized.py
```

Expected checks:

- `variant` is `no_time`
- `domain_randomization` appears in `config.json`
- train/validation/test scene counts are 104/22/23
- no missing-waveform error is raised
- a checkpoint and prediction CSV are written

## Full training

```bash
cd /root/sound_vest

export V2_EPOCHS=300
export V2_BATCH_SIZE=384
export REVIEW_RUN_NAME=domain_randomized_no_time
export REVIEW_EARLY_STOP_MIN_EPOCHS=120
export REVIEW_EARLY_STOP_PATIENCE=60

python training/train_v2_domain_randomized.py \
  2>&1 | tee outputs_v2/domain_randomization/domain_randomized_no_time.log
```

## Matched robustness comparison

The evaluation presents the original 3.35 cm model and the new randomized
model with exactly the same perturbation seeds.

```bash
cd /root/sound_vest

export V2_BATCH_SIZE=384
export DR_EVAL_REPEATS=10

python training/eval_domain_randomization.py \
  2>&1 | tee outputs_v2/domain_randomization/domain_randomization_eval.log
```

Main output:

```text
outputs_v2/domain_randomization/evaluation/domain_randomization_summary.csv
```

## Interpretation

A useful result does not require the randomized model to beat 3.35 cm on the
clean test set. The desired pattern is:

1. only a modest clean-set penalty;
2. clearly lower error under the matched randomized evaluation;
3. reduced variance across the ten perturbation repeats;
4. no disproportionate deterioration in dual-source cases.

If clean accuracy worsens by more than roughly 1 cm without a clear randomized
test benefit, reduce the randomization strength before changing the model.

## Optional environment controls

```bash
export DR_PROBABILITY=0.90
export DR_SOURCE_LOG_GAIN_STD=0.65
export DR_SOURCE_LOG_GAIN_LIMIT=1.386294
export DR_SPECTRAL_TILT_STD=0.35
export DR_GLOBAL_PHASE_MAX_DEG=180
export DR_SENSOR_GAIN_STD=0.10
export DR_SENSOR_PHASE_STD_DEG=8
export DR_SNR_DB_MIN=15
export DR_SNR_DB_MAX=40
export DR_DROPOUT_PROBABILITY=0.25
export DR_DROPOUT_MAX_SENSORS=2
```
