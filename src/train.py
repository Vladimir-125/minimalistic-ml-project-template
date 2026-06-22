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
    """Resolve 'auto' to 'cuda', then Apple Silicon 'mps', else 'cpu'. Pass through otherwise."""
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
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
