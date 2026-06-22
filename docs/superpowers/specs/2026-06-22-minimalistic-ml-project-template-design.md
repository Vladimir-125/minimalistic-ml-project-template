# minimalistic-ml-project-template — Design

**Date:** 2026-06-22
**Status:** Approved

## Purpose

A minimalistic, framework-agnostic ML project skeleton for teaching students. It
demonstrates a clean project layout, swappable model backbones, lightweight
config-driven experiments, and reproducible runs — using plain PyTorch (no
Lightning, no Hydra). The working example is MNIST classification with a
ResNet-based backbone.

Goals: readable over clever; every piece easy to understand and extend; a small
but genuinely working train → validate → infer loop students can run immediately.

## Stack

- **PyTorch + torchvision** for model and data.
- **Plain YAML config** loaded into a small dataclass (no Hydra).
- **TensorBoard** for logging.
- **Ruff** for lint + format, via pre-commit.
- **pytest** for a sample test.

## Directory Layout

```
minimalistic-ml-project-template/
├── config/
│   ├── config.yaml              # base config (epochs, lr, batch_size, paths, device, model.backbone, pretrained)
│   └── experiment/
│       ├── resnet50.yaml         # override: model.backbone=resnet50
│       └── mobilenet.yaml        # override: model.backbone=mobilenet_v3_small
├── data/                        # MNIST downloads here (gitignored, keeps .gitkeep)
├── docs/
│   └── overview.md              # project explanation + how to extend
├── logs/                        # run outputs (gitignored, keeps .gitkeep)
├── notebooks/
│   └── exploration.ipynb        # load data, peek at a batch
├── src/
│   ├── __init__.py
│   ├── config.py                # load + merge YAML -> dataclass
│   ├── data.py                  # MNIST datasets + dataloaders + transforms
│   ├── model.py                 # backbone registry + Classifier wrapper
│   ├── train.py                 # train + validation loop, TensorBoard, checkpoint
│   └── infer.py                 # load checkpoint, predict on a sample
├── tests/
│   └── test_model.py            # forward-pass shape check
├── .env.example                 # DATA_DIR and similar paths (copy to .env)
├── .gitignore                   # data/, logs/, __pycache__, .env, *.ckpt
├── .pre-commit-config.yaml      # Ruff lint + format
├── Makefile                     # install, train, infer, test, lint, tensorboard, clean
├── requirements.txt             # torch, torchvision, pyyaml, tensorboard, pytest, ruff, pre-commit
└── README.md
```

## Components

### `src/config.py`
- `load_config(path, experiment=None)`: `yaml.safe_load` the base config; if an
  experiment name is given, deep-merge `config/experiment/<name>.yaml` over it.
- Returns a small dataclass (or nested `SimpleNamespace`) so access is `cfg.model.backbone`.
- No magic — intentionally short and readable.

### `src/data.py`
- MNIST train/val datasets via torchvision (downloads to `DATA_DIR`).
- Transforms: ToTensor + normalize. Kept 1-channel 28×28.
- `get_dataloaders(cfg)` returns train + val loaders.

### `src/model.py`
- A backbone **registry**: `name -> builder` returning `(backbone, feature_dim)`.
  Supported out of the box: `resnet18` (default), `resnet50`, `mobilenet_v3_small`.
- A `Classifier(nn.Module)` that builds the chosen backbone, replaces its head
  with `nn.Linear(feature_dim, num_classes)`, and adapts the ResNet stem for
  MNIST (1-channel `conv1`, reduced downsampling) so 28×28 input trains sensibly.
- `pretrained` defaults to `false` (1-channel stem can't cleanly load ImageNet
  conv1 weights); documented with a comment.
- A commented "Add your own backbone" section showing the pattern for adding a
  ViT/transformer or any custom backbone: register a builder returning
  `(features, feature_dim)`; head logic is untouched.

### `src/train.py`
- Builds config (with optional `--experiment`), dataloaders, model, optimizer.
- Train + per-epoch validation loop.
- Logs train/val loss and accuracy to TensorBoard per epoch.
- Creates a run output dir `logs/<timestamp>_<name>/` containing:
  - `config_snapshot.yaml` (fully-resolved config),
  - TensorBoard event files,
  - the model checkpoint.
- Runnable via `python -m src.train [--experiment NAME]` and `make train`.

### `src/infer.py`
- Loads a checkpoint, runs a prediction on a sample MNIST image, prints the result.
- Runnable via `python -m src.infer` and `make infer`.

### `tests/test_model.py`
- Sample pytest: build the default `Classifier`, run a forward pass on a dummy
  batch, assert output shape `(batch, num_classes)`.

## Config Versioning / Experiment Tracking

- Base `config/config.yaml` + named overrides in `config/experiment/`.
- `train.py --experiment resnet50` merges that file over the base; no flag = base only.
- Every run snapshots the resolved config into its `logs/<timestamp>_<name>/` dir
  alongside TensorBoard events and the checkpoint, so each experiment is traceable
  and reproducible.
- README + `docs/overview.md` explain the loop: edit/add an experiment config →
  run → compare in TensorBoard → snapshot keeps each run traceable.

## Tooling

- **Ruff** (lint + format) via `.pre-commit-config.yaml`.
- **Makefile** targets: `install`, `train`, `infer`, `test`, `lint`, `tensorboard`, `clean`.
- `requirements.txt`: torch, torchvision, pyyaml, tensorboard, pytest, ruff, pre-commit.

## Out of Scope (Deliberately)

CI workflows, Optuna/hyperparameter sweeps, multi-GPU/SLURM, multiple loggers,
Hydra. Kept out to stay minimal and teachable.

## Notes

- The parent workspace `/home/vladimir/projects` is not a git repo. This template
  is created as plain files; `git init` is deferred to the user's choice.
