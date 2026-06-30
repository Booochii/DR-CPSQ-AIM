# DR-CPSQ-AIM

Domain-Randomized Cross-Panel Source-Query Acoustic Inverse Model for
three-dimensional localization of lung crackle-like acoustic sources from a
dual-planar sensor vest.

## Overview

This repository contains the code developed for a simulation-based acoustic
inverse localization study. COMSOL frequency-domain exports are converted into
front/back sensor feature matrices, then used to train neural inverse models for
single-source and dual-source localization inside a 3D lung volume.

The final model family uses:

- dual-planar sensing with 24 anterior and 24 posterior virtual sensors;
- seven per-sensor input features: sensor coordinates plus complex pressure
  features;
- shared-weight front/back panel convolutional encoders;
- explicit cross-panel attention;
- permutation-invariant source-query decoding;
- multi-frequency-fusion prediction;
- optional domain randomization for source and sensor perturbations.

## Repository Layout

```text
dataset/        Data loaders for single-source and dual-source CSV tables
network/        Neural inverse model definitions
training/       Training, evaluation, ablation, and robustness scripts
utils/          COMSOL export processing and figure-generation utilities
visualization/  Earlier visualization and analysis scripts
```

Generated outputs, checkpoints, COMSOL meshes, and datasets are intentionally
not tracked in Git. The dataset will be released separately and should be placed
under `data/` or `4cm/` using the paths documented in
`DOMAIN_RANDOMIZATION_RUNBOOK.md`.

## Environment

Python 3.10+ is recommended. Install the core dependencies with:

```bash
pip install -r requirements.txt
```

For GPU training, install a CUDA-enabled PyTorch build that matches the target
machine before installing the remaining packages.

## Typical Workflow

1. Export COMSOL probe tables for single-source and dual-source sweeps.
2. Process the raw COMSOL CSV files into clean training tables, for example:

```bash
python utils/process_4cm_inlung_exports.py
python utils/process_scan2_exports.py
```

3. Train the domain-randomized frequency-only model:

```bash
export V2_EPOCHS=300
export V2_BATCH_SIZE=384
export REVIEW_RUN_NAME=domain_randomized_no_time

python training/train_v2_domain_randomized.py
```

4. Evaluate matched source and sensor perturbations:

```bash
export V2_BATCH_SIZE=384
export DR_EVAL_REPEATS=10

python training/eval_domain_randomization.py
```

See `DOMAIN_RANDOMIZATION_RUNBOOK.md` for detailed run commands and expected
outputs.

## Data Availability

The simulation data are not included in this code repository because some files
are large and derived from COMSOL export workflows. A separate dataset archive
can be linked here once released.

