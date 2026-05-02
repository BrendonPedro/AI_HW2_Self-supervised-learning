"""
CIFAR-10 dataloaders for HW2.

Three regimes:
1) SSL SimCLR training: dataset samples TWO augmented views per image via `TwoCropsTransform`.
2) Linear probing / kNN monitoring eval: plain resized/normalized images (no SSL augmentations).
3) Supervised training: light standard augmentation (crop+flip), typical for CIFAR-10 supervision.

Why `drop_last=True` for SSL:
NT-Xent pairs batch indices across views; dropping the final partial batch avoids misaligned pairs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from src.transforms import (
    build_eval_transform,
    build_ssl_transform,
    build_supervised_train_transform,
)


def _get_data_root(cfg: dict[str, Any]) -> str:
    data_cfg = cfg.get("data", {})
    return data_cfg.get("data_root", "./data")


def build_ssl_dataloaders(cfg: dict[str, Any]) -> tuple[DataLoader, DataLoader, CIFAR10, CIFAR10]:
    image_size = cfg["data"]["image_size"]
    batch_size = cfg["ssl"]["batch_size"]
    num_workers = cfg["data"]["num_workers"]
    data_root = _get_data_root(cfg)

    ssl_transform = build_ssl_transform(image_size=image_size)
    eval_transform = build_eval_transform(image_size=image_size)

    train_ssl = CIFAR10(root=data_root, train=True, transform=ssl_transform, download=True)
    test_eval = CIFAR10(root=data_root, train=False, transform=eval_transform, download=True)

    # `drop_last=True` keeps each SSL minibatch a strict multiple of paired views for stable NT-Xent.
    train_loader = DataLoader(
        train_ssl,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_eval,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader, train_ssl, test_eval


def build_linear_probe_dataloaders(cfg: dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    image_size = cfg["data"]["image_size"]
    batch_size = cfg["linear_probe"]["batch_size"]
    num_workers = cfg["data"]["num_workers"]
    data_root = _get_data_root(cfg)

    eval_transform = build_eval_transform(image_size=image_size)
    train_set = CIFAR10(root=data_root, train=True, transform=eval_transform, download=True)
    test_set = CIFAR10(root=data_root, train=False, transform=eval_transform, download=True)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader


def build_supervised_dataloaders(cfg: dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    image_size = cfg["data"]["image_size"]
    batch_size = cfg["supervised"]["batch_size"]
    num_workers = cfg["data"]["num_workers"]
    data_root = _get_data_root(cfg)

    train_transform = build_supervised_train_transform(image_size=image_size)
    eval_transform = build_eval_transform(image_size=image_size)

    train_set = CIFAR10(root=data_root, train=True, transform=train_transform, download=True)
    test_set = CIFAR10(root=data_root, train=False, transform=eval_transform, download=True)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader


def _unnormalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return x * std[:, None, None] + mean[:, None, None]


def save_ssl_view_grid(
    dataset: CIFAR10,
    save_path: str | Path,
    n_samples: int = 8,
) -> None:
    mean = torch.tensor([0.4914, 0.4822, 0.4465])
    std = torch.tensor([0.2470, 0.2435, 0.2616])

    fig, axes = plt.subplots(2, n_samples, figsize=(2 * n_samples, 4))
    for i in range(n_samples):
        (x_i, x_j), _ = dataset[i]
        x_i = _unnormalize(x_i, mean, std).clamp(0.0, 1.0)
        x_j = _unnormalize(x_j, mean, std).clamp(0.0, 1.0)

        axes[0, i].imshow(x_i.permute(1, 2, 0).cpu().numpy())
        axes[1, i].imshow(x_j.permute(1, 2, 0).cpu().numpy())
        axes[0, i].axis("off")
        axes[1, i].axis("off")

    axes[0, 0].set_title("View 1", loc="left")
    axes[1, 0].set_title("View 2", loc="left")
    fig.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
