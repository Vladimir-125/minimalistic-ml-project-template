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
