# Minimalistic ML Project Template

A small, readable PyTorch project template for teaching: a clean layout,
swappable model backbones, lightweight config-driven experiments, TensorBoard
logging, and reproducible runs. The worked example is MNIST classification.

## Directory structure

```
.
├── config/                  # YAML configs
│   ├── config.yaml          # base config (edit me)
│   └── experiment/          # named overrides for experiments
├── data/                    # datasets download here (gitignored)
├── docs/                    # project documentation
├── logs/                    # per-run outputs: snapshot + TensorBoard + checkpoint (gitignored)
├── notebooks/               # exploratory Jupyter notebooks
├── src/                     # source code
│   ├── config.py            # YAML loader + experiment merge
│   ├── data.py              # MNIST dataloaders
│   ├── model.py             # backbone registry + Classifier
│   ├── train.py             # train/validate loop
│   └── infer.py             # load checkpoint + predict
├── tests/                   # pytest tests
├── Makefile                 # common commands
├── requirements.txt
├── ruff.toml                # lint/format config
└── .pre-commit-config.yaml
```

## Setup

```bash
pip install -r requirements.txt
pre-commit install
# or simply: make install
```

## Usage

```bash
make train          # train with config/config.yaml
make tensorboard    # view metrics at http://localhost:6006
make infer          # predict a sample image with the latest checkpoint
make test           # run the test suite
make lint           # ruff check + format check
```

Run a backbone experiment:

```bash
python -m src.train --experiment resnet50     # config/experiment/resnet50.yaml
python -m src.train --experiment mobilenet     # config/experiment/mobilenet.yaml
```

## Configs & experiments

`config/config.yaml` is the base. Files in `config/experiment/` override parts of
it — `--experiment NAME` deep-merges `config/experiment/NAME.yaml` on top of the
base. Each run writes `logs/<timestamp>_<backbone>/` containing:

- `config_snapshot.yaml` — the fully-resolved config for that run,
- TensorBoard event files,
- `model.ckpt` — the trained weights.

Because every run snapshots its own config, you can swap configs freely and still
trace exactly which settings produced which result. To add an experiment, drop a
new YAML in `config/experiment/` overriding only the keys you want to change.

## Swapping / adding backbones

The backbone is chosen by `model.backbone` in the config. Built-in options:
`resnet18` (default), `resnet50`, `mobilenet_v3_small`. To add your own (e.g. a
Vision Transformer), register a builder in `src/model.py` that returns
`(backbone, feature_dim)` — the classification head logic stays untouched. See
the comments in `src/model.py` and `docs/overview.md`.

## Extending to your own data

Swap the dataset in `src/data.py` (keep the `get_dataloaders(cfg)` signature),
adjust `model.num_classes` and the input-channel handling in the backbone stem,
and you are off.
