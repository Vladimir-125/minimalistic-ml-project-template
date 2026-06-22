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
custom backbone: return `(backbone_module, feature_dim)` and register it.

## Why ResNet on MNIST needs a stem tweak

ResNet's default stem (7×7 stride-2 conv + max-pool) and 3-channel input are
designed for large ImageNet photos. MNIST is 1-channel 28×28, so `src/model.py`
replaces `conv1` with a 1-channel 3×3 stride-1 conv and drops the max-pool. This
keeps enough spatial resolution to learn. `pretrained` defaults to `false`
because the ImageNet first-layer weights do not transfer to a 1-channel stem.
