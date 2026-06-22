# minimalistic-ml-project-template Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a minimalistic, framework-agnostic ML project template (plain PyTorch) demonstrating a clean layout, swappable model backbones, lightweight config-driven experiments, TensorBoard logging, and reproducible runs — with a working MNIST train → validate → infer loop.

**Architecture:** Plain PyTorch + torchvision. A YAML base config plus named experiment overrides are merged into an attribute-accessible config object. A backbone registry returns `(backbone, feature_dim)`; a `Classifier` wraps any backbone with a fresh linear head. `train.py` runs train/validation, logs to TensorBoard, and writes each run to `logs/<timestamp>_<name>/` with a config snapshot + checkpoint. `infer.py` loads a checkpoint and predicts.

**Tech Stack:** Python, PyTorch, torchvision, PyYAML, TensorBoard, pytest, Ruff, pre-commit.

## Global Constraints

- All code lives under the project root `/home/vladimir/projects/minimalistic-ml-project-template`.
- No Lightning, no Hydra, no CI, no sweeps, no multi-GPU/SLURM. Keep it minimal and readable.
- Dependencies pinned loosely in `requirements.txt`: `torch`, `torchvision`, `pyyaml`, `tensorboard`, `pytest`, `ruff`, `pre-commit`.
- Ruff config: `line-length = 100`, lint rules `["E", "F", "I"]`.
- Default backbone is `resnet18`. Supported backbones: `resnet18`, `resnet50`, `mobilenet_v3_small`.
- ResNet stem adapted for MNIST: 1-channel `conv1` (3×3, stride 1), `maxpool` → `Identity`.
- `pretrained` defaults to `false`.
- Commit messages: single line, lowercase, prefix `add:`/`update:`/`fix:`/`delete:`, no trailers, no co-author.
- Modules importable as `src.<name>`; scripts run via `python -m src.train` / `python -m src.infer` from project root.

---

### Task 1: Project scaffolding & tooling

**Files:**
- Create: `.gitignore`, `.env.example`, `requirements.txt`, `ruff.toml`, `.pre-commit-config.yaml`, `Makefile`
- Create: `data/.gitkeep`, `logs/.gitkeep`, `src/__init__.py`, `tests/__init__.py`

**Interfaces:**
- Consumes: nothing.
- Produces: a runnable repo skeleton; `ruff` and `pip install -r requirements.txt` work.

- [ ] **Step 1: Initialize git repo and directories**

```bash
cd /home/vladimir/projects/minimalistic-ml-project-template
git init
mkdir -p config/experiment data docs logs notebooks src tests
touch data/.gitkeep logs/.gitkeep src/__init__.py tests/__init__.py
```

- [ ] **Step 2: Create `requirements.txt`**

```
torch
torchvision
pyyaml
tensorboard
pytest
ruff
pre-commit
```

- [ ] **Step 3: Create `.gitignore`**

```
__pycache__/
*.py[cod]
.env
data/*
!data/.gitkeep
logs/*
!logs/.gitkeep
*.ckpt
.pytest_cache/
.ruff_cache/
.ipynb_checkpoints/
```

- [ ] **Step 4: Create `.env.example`**

```
# Copy to .env and adjust if you want to override config paths.
DATA_DIR=data
LOG_DIR=logs
```

- [ ] **Step 5: Create `ruff.toml`**

```toml
line-length = 100

[lint]
select = ["E", "F", "I"]
```

- [ ] **Step 6: Create `.pre-commit-config.yaml`**

```yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.6.9
    hooks:
      - id: ruff
        args: [--fix]
      - id: ruff-format
```

- [ ] **Step 7: Create `Makefile`**

```makefile
.PHONY: install train infer test lint tensorboard clean

install:
	pip install -r requirements.txt
	pre-commit install

train:
	python -m src.train

infer:
	python -m src.infer

test:
	pytest -v

lint:
	ruff check .
	ruff format --check .

tensorboard:
	tensorboard --logdir logs

clean:
	rm -rf logs/* data/MNIST .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
```

- [ ] **Step 8: Verify Ruff runs**

Run: `cd /home/vladimir/projects/minimalistic-ml-project-template && ruff check .`
Expected: `All checks passed!` (no Python files yet, exits 0)

- [ ] **Step 9: Commit**

```bash
git add -A
git commit -m "add: project scaffolding and tooling"
```

---

### Task 2: Config loader

**Files:**
- Create: `config/config.yaml`, `config/experiment/resnet50.yaml`, `config/experiment/mobilenet.yaml`
- Create: `src/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `class Config(dict)` — attribute access for nested dicts (`cfg.model.backbone`).
  - `load_config(config_path="config/config.yaml", experiment=None) -> Config`
  - `to_dict(cfg) -> dict` — recursively converts a `Config` back to plain dict.

- [ ] **Step 1: Create `config/config.yaml`**

```yaml
seed: 42
device: auto   # auto | cpu | cuda

data:
  data_dir: data
  batch_size: 64
  num_workers: 2

model:
  backbone: resnet18
  num_classes: 10
  pretrained: false

train:
  epochs: 3
  lr: 0.001

paths:
  log_dir: logs
```

- [ ] **Step 2: Create `config/experiment/resnet50.yaml`**

```yaml
# Override the base config: swap to a heavier ResNet-50 backbone.
model:
  backbone: resnet50
```

- [ ] **Step 3: Create `config/experiment/mobilenet.yaml`**

```yaml
# Override the base config: swap to a lightweight MobileNetV3-Small backbone.
model:
  backbone: mobilenet_v3_small
```

- [ ] **Step 4: Write the failing test** — `tests/test_config.py`

```python
from src.config import Config, load_config, to_dict


def test_base_config_loads_defaults():
    cfg = load_config("config/config.yaml")
    assert cfg.model.backbone == "resnet18"
    assert cfg.train.epochs == 3
    assert cfg.data.batch_size == 64


def test_experiment_override_merges_over_base():
    cfg = load_config("config/config.yaml", experiment="resnet50")
    # overridden value
    assert cfg.model.backbone == "resnet50"
    # untouched base values still present
    assert cfg.model.num_classes == 10
    assert cfg.train.epochs == 3


def test_to_dict_returns_plain_nested_dict():
    cfg = load_config("config/config.yaml")
    plain = to_dict(cfg)
    assert type(plain) is dict
    assert type(plain["model"]) is dict
    assert plain["model"]["backbone"] == "resnet18"
```

- [ ] **Step 5: Run test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'src.config'`)

- [ ] **Step 6: Write `src/config.py`**

```python
"""Minimal YAML config loader with attribute access and experiment merging."""

import copy
from pathlib import Path

import yaml


class Config(dict):
    """A dict that also allows attribute access, e.g. ``cfg.model.backbone``.

    Nested dicts are wrapped lazily so the whole tree is attribute-accessible.
    """

    def __getattr__(self, key):
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        if isinstance(value, dict) and not isinstance(value, Config):
            value = Config(value)
            self[key] = value
        return value


def _deep_merge(base: dict, override: dict) -> dict:
    """Return a deep copy of ``base`` with ``override`` recursively merged in."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(config_path: str = "config/config.yaml", experiment: str | None = None) -> Config:
    """Load the base YAML config, optionally merging an experiment override on top."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if experiment:
        exp_path = Path(config_path).parent / "experiment" / f"{experiment}.yaml"
        with open(exp_path) as f:
            override = yaml.safe_load(f)
        cfg = _deep_merge(cfg, override)
    return Config(cfg)


def to_dict(cfg) -> dict:
    """Recursively convert a Config (or any dict) into plain dicts for serialization."""
    if isinstance(cfg, dict):
        return {key: to_dict(value) for key, value in cfg.items()}
    return cfg
```

- [ ] **Step 7: Run test to verify it passes**

Run: `pytest tests/test_config.py -v`
Expected: PASS (3 passed)

- [ ] **Step 8: Commit**

```bash
git add config src/config.py tests/test_config.py
git commit -m "add: yaml config loader with experiment overrides"
```

---

### Task 3: Model registry & Classifier

**Files:**
- Create: `src/model.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Consumes: nothing (uses torchvision).
- Produces:
  - `BACKBONES: dict[str, callable]` — name → builder; builder signature `build(pretrained: bool) -> tuple[nn.Module, int]` returning `(backbone, feature_dim)`.
  - `class Classifier(nn.Module)` — `__init__(self, backbone_name: str, num_classes: int = 10, pretrained: bool = False)`; `forward(x) -> Tensor` of shape `(batch, num_classes)`.

- [ ] **Step 1: Write the failing test** — `tests/test_model.py`

```python
import pytest
import torch

from src.model import BACKBONES, Classifier


def test_default_classifier_forward_shape():
    model = Classifier("resnet18", num_classes=10)
    x = torch.randn(2, 1, 28, 28)
    out = model(x)
    assert out.shape == (2, 10)


@pytest.mark.parametrize("backbone", ["resnet18", "resnet50", "mobilenet_v3_small"])
def test_all_backbones_forward_shape(backbone):
    model = Classifier(backbone, num_classes=10)
    x = torch.randn(2, 1, 28, 28)
    out = model(x)
    assert out.shape == (2, 10)


def test_unknown_backbone_raises():
    with pytest.raises(ValueError):
        Classifier("not_a_real_backbone")


def test_registry_contains_expected_backbones():
    assert set(BACKBONES) == {"resnet18", "resnet50", "mobilenet_v3_small"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_model.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'src.model'`)

- [ ] **Step 3: Write `src/model.py`**

```python
"""Model definitions: a small backbone registry plus a Classifier wrapper.

The registry maps a backbone name to a builder that returns
``(backbone, feature_dim)``. ``Classifier`` then attaches a fresh linear head of
``num_classes`` outputs. This keeps the head decoupled from the backbone, so
swapping backbones (or adding your own) does not touch the head logic.
"""

import torch.nn as nn
import torchvision


def _resnet_builder(name: str):
    """Builder for torchvision ResNets, with the stem adapted for 1-channel 28x28 MNIST."""

    def build(pretrained: bool):
        weights = "DEFAULT" if pretrained else None
        net = getattr(torchvision.models, name)(weights=weights)
        # Adapt the stem for small, single-channel images: a 3x3 stride-1 conv and
        # no aggressive max-pool keeps enough spatial resolution for 28x28 inputs.
        # (Replacing conv1 discards any pretrained first-layer weights — expected
        # since ImageNet conv1 is 3-channel.)
        net.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
        feature_dim = net.fc.in_features
        net.fc = nn.Identity()  # expose pooled features; Classifier adds the head
        return net, feature_dim

    return build


def _mobilenet_v3_small_builder():
    """Builder for MobileNetV3-Small, with the first conv adapted to 1 channel."""

    def build(pretrained: bool):
        weights = "DEFAULT" if pretrained else None
        net = torchvision.models.mobilenet_v3_small(weights=weights)
        old = net.features[0][0]
        net.features[0][0] = nn.Conv2d(
            1,
            old.out_channels,
            kernel_size=old.kernel_size,
            stride=old.stride,
            padding=old.padding,
            bias=False,
        )
        feature_dim = net.classifier[0].in_features
        net.classifier = nn.Identity()  # expose pooled features; Classifier adds the head
        return net, feature_dim

    return build


# Registry: backbone name -> builder(pretrained) -> (backbone, feature_dim).
#
# Add your own backbone:
#   1. Write a builder that returns (backbone_module, feature_dim), where the
#      module outputs a flat feature vector of size feature_dim per sample
#      (replace the model's own classifier/head with nn.Identity).
#   2. Register it below under a new name.
# The Classifier head logic stays untouched. This is how you would plug in a
# Vision Transformer (e.g. torchvision.models.vit_b_16) or any custom backbone.
BACKBONES = {
    "resnet18": _resnet_builder("resnet18"),
    "resnet50": _resnet_builder("resnet50"),
    "mobilenet_v3_small": _mobilenet_v3_small_builder(),
}


class Classifier(nn.Module):
    """A backbone (from BACKBONES) plus a fresh linear classification head."""

    def __init__(self, backbone_name: str, num_classes: int = 10, pretrained: bool = False):
        super().__init__()
        if backbone_name not in BACKBONES:
            raise ValueError(
                f"Unknown backbone '{backbone_name}'. Available: {sorted(BACKBONES)}"
            )
        self.backbone, feature_dim = BACKBONES[backbone_name](pretrained)
        self.head = nn.Linear(feature_dim, num_classes)

    def forward(self, x):
        return self.head(self.backbone(x))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_model.py -v`
Expected: PASS (6 passed — note backbone downloads are skipped since `pretrained=False`)

- [ ] **Step 5: Commit**

```bash
git add src/model.py tests/test_model.py
git commit -m "add: backbone registry and classifier model"
```

---

### Task 4: Data module

**Files:**
- Create: `src/data.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Consumes: a `Config` (uses `cfg.data.data_dir`, `cfg.data.batch_size`, `cfg.data.num_workers`).
- Produces:
  - `get_transforms() -> transforms.Compose`
  - `get_dataloaders(cfg) -> tuple[DataLoader, DataLoader]` (train, val)

- [ ] **Step 1: Write the failing test** — `tests/test_data.py`

```python
import torch

from src.data import get_transforms


def test_transforms_produce_normalized_single_channel_tensor():
    from PIL import Image

    tfm = get_transforms()
    # a fake 28x28 grayscale image
    img = Image.new("L", (28, 28), color=128)
    out = tfm(img)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (1, 28, 28)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_data.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'src.data'`)

- [ ] **Step 3: Write `src/data.py`**

```python
"""MNIST data loading. torchvision downloads the dataset into ``cfg.data.data_dir``."""

import torch
from torchvision import datasets, transforms


def get_transforms() -> transforms.Compose:
    """Standard MNIST transforms: to tensor + normalize with dataset mean/std."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )


def get_dataloaders(cfg):
    """Return (train_loader, val_loader) for MNIST, downloading data if needed."""
    tfm = get_transforms()
    data_dir = cfg.data.data_dir
    train_ds = datasets.MNIST(data_dir, train=True, download=True, transform=tfm)
    val_ds = datasets.MNIST(data_dir, train=False, download=True, transform=tfm)

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
    )
    return train_loader, val_loader
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_data.py -v`
Expected: PASS (1 passed — no network needed; only transforms are tested)

- [ ] **Step 5: Commit**

```bash
git add src/data.py tests/test_data.py
git commit -m "add: mnist data module"
```

---

### Task 5: Training script

**Files:**
- Create: `src/train.py`
- Test: `tests/test_train.py`

**Interfaces:**
- Consumes: `load_config`, `to_dict` (from `src.config`); `get_dataloaders` (from `src.data`); `Classifier` (from `src.model`).
- Produces:
  - `resolve_device(device: str) -> str`
  - `run_epoch(model, loader, criterion, optimizer, device, train: bool) -> tuple[float, float]` (avg loss, accuracy)
  - `main()` — CLI entry; writes `logs/<timestamp>_<backbone>/` with `config_snapshot.yaml`, TensorBoard events, and `model.ckpt`.

- [ ] **Step 1: Write the failing test** — `tests/test_train.py`

```python
from src.train import resolve_device


def test_resolve_device_explicit_cpu():
    assert resolve_device("cpu") == "cpu"


def test_resolve_device_auto_returns_valid_device():
    dev = resolve_device("auto")
    assert dev in ("cpu", "cuda")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_train.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'src.train'`)

- [ ] **Step 3: Write `src/train.py`**

```python
"""Train + validate a Classifier on MNIST, logging to TensorBoard.

Each run writes to ``logs/<timestamp>_<backbone>/`` containing a snapshot of the
fully-resolved config, TensorBoard event files, and the model checkpoint — so
every experiment is reproducible and traceable.
"""

import argparse
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.utils.tensorboard import SummaryWriter

from src.config import load_config, to_dict
from src.data import get_dataloaders
from src.model import Classifier


def resolve_device(device: str) -> str:
    """Resolve 'auto' to 'cuda' when available, else 'cpu'. Pass through otherwise."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    """Run one epoch. Returns (average loss, accuracy). Trains if ``train`` is True."""
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser(description="Train a Classifier on MNIST.")
    parser.add_argument("--config", default="config/config.yaml", help="Base config path.")
    parser.add_argument(
        "--experiment",
        default=None,
        help="Experiment override name in config/experiment/ (without .yaml).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config, args.experiment)
    torch.manual_seed(cfg.seed)
    device = resolve_device(cfg.device)

    train_loader, val_loader = get_dataloaders(cfg)
    model = Classifier(cfg.model.backbone, cfg.model.num_classes, cfg.model.pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.train.lr)

    run_name = f"{datetime.now():%Y%m%d_%H%M%S}_{cfg.model.backbone}"
    run_dir = Path(cfg.paths.log_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot the resolved config so this run is reproducible.
    with open(run_dir / "config_snapshot.yaml", "w") as f:
        yaml.safe_dump(to_dict(cfg), f, sort_keys=False)

    writer = SummaryWriter(str(run_dir))
    print(f"Run: {run_dir}  |  device: {device}  |  backbone: {cfg.model.backbone}")

    for epoch in range(cfg.train.epochs):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, False)

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("acc/train", train_acc, epoch)
        writer.add_scalar("acc/val", val_acc, epoch)
        print(
            f"epoch {epoch + 1}/{cfg.train.epochs}  "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

    ckpt_path = run_dir / "model.ckpt"
    torch.save({"model_state": model.state_dict(), "config": to_dict(cfg)}, ckpt_path)
    writer.close()
    print(f"Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_train.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Smoke-test a real (short) training run**

First, temporarily confirm it trains end-to-end with a tiny run (downloads MNIST):
Run: `python -m src.train --config config/config.yaml` (optionally lower `epochs` to 1 in `config/config.yaml` first to keep it quick)
Expected: prints per-epoch metrics and `Saved checkpoint: logs/<timestamp>_resnet18/model.ckpt`; a `logs/<timestamp>_resnet18/` dir exists containing `config_snapshot.yaml`, `model.ckpt`, and TensorBoard event files.
Restore `epochs` to 3 afterward if you changed it.

- [ ] **Step 6: Commit**

```bash
git add src/train.py tests/test_train.py
git commit -m "add: training script with tensorboard logging and run snapshots"
```

---

### Task 6: Inference script

**Files:**
- Create: `src/infer.py`
- Test: `tests/test_infer.py`

**Interfaces:**
- Consumes: `load_config` (from `src.config`); `get_transforms` (from `src.data`); `Classifier` (from `src.model`).
- Produces:
  - `find_latest_checkpoint(log_dir: str) -> Path`
  - `main()` — CLI entry; loads a checkpoint, predicts on one MNIST test image, prints true vs predicted label.

- [ ] **Step 1: Write the failing test** — `tests/test_infer.py`

```python
import pytest

from src.infer import find_latest_checkpoint


def test_find_latest_checkpoint_raises_when_none(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_latest_checkpoint(str(tmp_path))


def test_find_latest_checkpoint_returns_path(tmp_path):
    run = tmp_path / "20260101_000000_resnet18"
    run.mkdir()
    ckpt = run / "model.ckpt"
    ckpt.write_text("dummy")
    found = find_latest_checkpoint(str(tmp_path))
    assert found == ckpt
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_infer.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'src.infer'`)

- [ ] **Step 3: Write `src/infer.py`**

```python
"""Run inference with a trained checkpoint on a single MNIST test image."""

import argparse
from pathlib import Path

import torch
from torchvision import datasets

from src.config import load_config
from src.data import get_transforms
from src.model import Classifier


def find_latest_checkpoint(log_dir: str) -> Path:
    """Return the most recent ``*/model.ckpt`` under ``log_dir`` (lexicographic = newest)."""
    checkpoints = sorted(Path(log_dir).glob("*/model.ckpt"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found under '{log_dir}'. Train a model first.")
    return checkpoints[-1]


def main():
    parser = argparse.ArgumentParser(description="Predict a single MNIST test image.")
    parser.add_argument("--config", default="config/config.yaml", help="Base config path.")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to a model.ckpt. Defaults to the latest run under the log dir.",
    )
    parser.add_argument("--index", type=int, default=0, help="MNIST test set index to predict.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else find_latest_checkpoint(cfg.paths.log_dir)
    ckpt = torch.load(ckpt_path, map_location="cpu")

    # Rebuild the exact model the checkpoint was trained with.
    model_cfg = ckpt["config"]["model"]
    model = Classifier(model_cfg["backbone"], model_cfg["num_classes"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    dataset = datasets.MNIST(
        cfg.data.data_dir, train=False, download=True, transform=get_transforms()
    )
    image, label = dataset[args.index]
    with torch.no_grad():
        prediction = model(image.unsqueeze(0)).argmax(1).item()

    print(f"Checkpoint: {ckpt_path}")
    print(f"True label: {label}  |  Predicted: {prediction}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_infer.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Smoke-test inference (requires a checkpoint from Task 5)**

Run: `python -m src.infer`
Expected: prints the checkpoint path and a `True label: X | Predicted: Y` line.

- [ ] **Step 6: Commit**

```bash
git add src/infer.py tests/test_infer.py
git commit -m "add: inference script"
```

---

### Task 7: Documentation & notebook

**Files:**
- Create: `README.md`, `docs/overview.md`, `notebooks/exploration.ipynb`

**Interfaces:**
- Consumes: the finished project structure and commands.
- Produces: user-facing docs and a starter notebook.

- [ ] **Step 1: Create `README.md`**

````markdown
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
````

- [ ] **Step 2: Create `docs/overview.md`**

````markdown
# Project Overview

This template demonstrates a minimal but realistic PyTorch project. It is meant
to be read top to bottom and extended.

## The pieces

- **`src/config.py`** — loads `config/config.yaml` into an attribute-accessible
  object and deep-merges an optional experiment override. No Hydra; just YAML.
- **`src/data.py`** — builds MNIST dataloaders. Replace this to use your own data
  while keeping the `get_dataloaders(cfg)` interface.
- **`src/model.py`** — a backbone *registry* maps a name to a builder returning
  `(backbone, feature_dim)`; `Classifier` attaches a fresh linear head. The head
  is decoupled from the backbone, so swapping backbones never touches the head.
- **`src/train.py`** — a plain train/validation loop, TensorBoard logging, and a
  per-run output directory with a config snapshot + checkpoint.
- **`src/infer.py`** — loads a checkpoint (rebuilding the exact backbone it was
  trained with) and predicts a single image.

## The experiment loop

1. Edit `config/config.yaml`, or add `config/experiment/<name>.yaml` overriding
   just the keys you care about.
2. `python -m src.train --experiment <name>`.
3. `make tensorboard` and compare runs.
4. The `logs/<timestamp>_<backbone>/config_snapshot.yaml` keeps each run
   reproducible — you always know which config produced which numbers.

## Adding a backbone (e.g. a Vision Transformer)

In `src/model.py`:

```python
def _vit_builder():
    def build(pretrained: bool):
        weights = "DEFAULT" if pretrained else None
        net = torchvision.models.vit_b_16(weights=weights)
        feature_dim = net.heads.head.in_features
        net.heads = nn.Identity()  # expose features; Classifier adds the head
        # NOTE: ViTs expect larger 3-channel inputs — adjust transforms in
        # src/data.py (resize + repeat channels) before using on MNIST.
        return net, feature_dim
    return build

BACKBONES["vit_b_16"] = _vit_builder()
```

Then set `model.backbone: vit_b_16` in a config. The same pattern applies to any
custom backbone: return `(features, feature_dim)` and register it.

## Why ResNet on MNIST needs a stem tweak

ResNet's default stem (7×7 stride-2 conv + max-pool) and 3-channel input are
designed for large ImageNet photos. MNIST is 1-channel 28×28, so `src/model.py`
replaces `conv1` with a 1-channel 3×3 stride-1 conv and drops the max-pool. This
keeps enough spatial resolution to learn. `pretrained` defaults to `false`
because the ImageNet first-layer weights do not transfer to a 1-channel stem.
````

- [ ] **Step 3: Create `notebooks/exploration.ipynb`**

```json
{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Data Exploration\n",
    "Load the config, build the MNIST dataloaders, and peek at a batch."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import sys, os\n",
    "sys.path.append(os.path.abspath('..'))\n",
    "\n",
    "from src.config import load_config\n",
    "from src.data import get_dataloaders\n",
    "\n",
    "cfg = load_config('../config/config.yaml')\n",
    "train_loader, val_loader = get_dataloaders(cfg)\n",
    "images, labels = next(iter(train_loader))\n",
    "print('batch images:', images.shape, '| labels:', labels[:8].tolist())"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import matplotlib.pyplot as plt\n",
    "\n",
    "fig, axes = plt.subplots(1, 8, figsize=(12, 2))\n",
    "for ax, img, lbl in zip(axes, images[:8], labels[:8]):\n",
    "    ax.imshow(img.squeeze(), cmap='gray')\n",
    "    ax.set_title(int(lbl))\n",
    "    ax.axis('off')\n",
    "plt.show()"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
  "language_info": {"name": "python", "version": "3.10"}
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
```

- [ ] **Step 4: Run the full suite + lint as a final check**

Run: `pytest -v && ruff check . && ruff format --check .`
Expected: all tests pass; ruff reports no errors (run `ruff format .` first if the format check complains).

- [ ] **Step 5: Commit**

```bash
git add README.md docs/overview.md notebooks/exploration.ipynb
git commit -m "add: readme, overview docs, and exploration notebook"
```

---

## Notes for the implementer

- Run everything from the project root so `src.*` imports and relative config paths resolve.
- Tests are designed to avoid network access except the optional smoke-test steps (Task 5 Step 5, Task 6 Step 5), which download MNIST (~10 MB).
- `matplotlib` is used only in the optional notebook; it is intentionally not in `requirements.txt` to keep deps minimal — `pip install matplotlib` when running the notebook.
