# DR-CPSQ-AIM

**Language:** English | [中文](README.zh-CN.md)

Domain-Randomized Cross-Panel Source-Query Acoustic Inverse Model
(**DR-CPSQ-AIM**) for simulation-based three-dimensional localization of
lung crackle-like acoustic sources using a dual-planar acoustic sensor vest.

This repository releases the model code. The processed simulation dataset is
published separately as **DR-SLCL v1.0** so that code and data can be versioned
and cited independently. Checkpoints and full COMSOL project files are not
included in the dataset release.

## Model Overview

The model estimates one or two intrapulmonary acoustic source locations from
multi-frequency complex pressure responses measured by 48 virtual body-surface
sensors. Each frequency sample is represented as a `48 x 7` sensor-feature
matrix containing sensor coordinates and complex acoustic response features.

![DR-CPSQ-AIM architecture](docs/figures/model_architecture.png)

The final frequency-domain model includes three key components:

- **Explicit cross-panel encoding (ECP):** front and back sensor panels are
  encoded with shared convolutional weights and aligned through bidirectional
  cross-panel attention.
- **Source-query decoding:** learnable source queries attend to the acoustic
  memory and predict unordered single-source or dual-source coordinates.
- **Multi-frequency-fusion prediction:** frequency-wise predictions are
  aggregated into a scene-level localization result.

### Explicit Cross-Panel Encoding

![Explicit cross-panel encoding](docs/figures/ecp.png)

The ECP module preserves the geometry of the dual-planar vest instead of simply
flattening all sensors. It learns front-to-back and back-to-front acoustic
correspondences before forming a 48-token acoustic memory.

### Source-Query Prediction

![Source-query prediction](docs/figures/source_query.png)

The source-query decoder avoids a fixed ordering assumption for dual-source
localization. During training, Hungarian matching is used to associate predicted
queries with ground-truth source coordinates.

## Repository Layout

```text
dataset/        Data loaders for clean single-source and dual-source tables
network/        Neural inverse model definitions
training/       Training, ablation, robustness, and evaluation scripts
utils/          COMSOL export processing and figure-generation utilities
visualization/  Earlier visualization and analysis scripts
docs/figures/   Lightweight README figures
```

## Environment

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
```

For GPU training, install a CUDA-enabled PyTorch build that matches the target
machine before installing the remaining packages.

## Typical Workflow

1. Export COMSOL probe tables for single-source and dual-source sweeps.
2. Process raw COMSOL CSV files into clean learning tables:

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

See [DOMAIN_RANDOMIZATION_RUNBOOK.md](DOMAIN_RANDOMIZATION_RUNBOOK.md) for the
detailed experiment protocol.

## Data Availability

The data are released as **DR-SLCL: DR-CPSQ-AIM Simulated Lung Crackle
Localization Dataset** under CC BY 4.0.

- [Dataset release and documentation](https://github.com/Booochii/DR-CPSQ-AIM/releases/tag/dataset-v1.0)
- [Direct download: DR-SLCL v1.0](https://github.com/Booochii/DR-CPSQ-AIM/releases/download/dataset-v1.0/DR-SLCL-v1.0.zip)

DR-SLCL v1.0 contains processed complex-pressure tables for 97 single-source
scenes, 52 dual-source scenes, and 8 independent single-source test scenes.
Each scene contains responses from 48 sensors at nine frequencies. The archive
includes a data dictionary and SHA-256 checksums.

## Citation

This repository is under active manuscript preparation. Citation information
will be added after the paper or dataset record is released.
