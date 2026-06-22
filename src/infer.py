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
    ckpt_path = (
        Path(args.checkpoint) if args.checkpoint else find_latest_checkpoint(cfg.paths.log_dir)
    )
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
