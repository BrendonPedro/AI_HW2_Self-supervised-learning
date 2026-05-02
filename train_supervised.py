"""
Supervised baseline training on CIFAR-10 from scratch.

HW2 requirement:
- Same CIFAR-adapted ResNet-18 backbone as SSL, but trained end-to-end with labels.
- Classifier head maps 512-d features -> 10 classes.

This is the direct comparison point for the SSL+linear-probe test accuracy.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.config_utils import ensure_output_dirs, load_config
from src.data import build_supervised_dataloaders
from src.models import SupervisedResNet18
from src.train_utils import (
    build_adam,
    resolve_device,
    save_checkpoint,
    save_json,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train supervised baseline on CIFAR-10.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/simclr_baseline.yaml",
        help="Path to YAML config file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    ensure_output_dirs(cfg)
    seed_everything(cfg["seed"])
    device = resolve_device(cfg["device"])
    train_loader, test_loader = build_supervised_dataloaders(cfg)

    print("Loaded supervised baseline config:")
    print(cfg["supervised"])
    print(f"Using device: {device}")
    print(f"Supervised train batches/epoch: {len(train_loader)}")
    print(f"Supervised eval batches: {len(test_loader)}")

    # `build_cifar10_resnet18_encoder` uses `weights=None` (no ImageNet pretraining).
    model = SupervisedResNet18(in_dim=512, num_classes=10).to(device)
    x, _ = next(iter(train_loader))
    x = x.to(device)
    with torch.no_grad():
        logits = model(x)
    print(f"Supervised logits shape: {tuple(logits.shape)}")

    optimizer = build_adam(
        model.parameters(),
        learning_rate=cfg["supervised"]["learning_rate"],
        weight_decay=cfg["supervised"]["weight_decay"],
    )
    epochs = cfg["supervised"]["epochs"]
    rows: list[dict] = []
    best_acc = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        n = 0
        pbar = tqdm(train_loader, desc=f"SL Epoch {epoch}/{epochs}", leave=False)
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            bs = images.size(0)
            running_loss += loss.item() * bs
            running_correct += (torch.argmax(logits, dim=1) == labels).sum().item()
            n += bs

        train_loss = running_loss / max(n, 1)
        train_acc = 100.0 * running_correct / max(n, 1)

        model.eval()
        test_correct = 0
        test_n = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                logits = model(images)
                test_correct += (torch.argmax(logits, dim=1) == labels).sum().item()
                test_n += images.size(0)
        test_acc = 100.0 * test_correct / max(test_n, 1)
        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f}, train_acc={train_acc:.2f}%, test_acc={test_acc:.2f}%"
        )

        rows.append(
            {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, "test_acc": test_acc}
        )
        if test_acc > best_acc:
            best_acc = test_acc
            save_checkpoint(
                Path(cfg["paths"]["checkpoints_dir"]) / "supervised_best.pt",
                model=model,
                extra={"epoch": epoch, "best_test_acc": best_acc, "config": cfg},
            )
        save_checkpoint(
            Path(cfg["paths"]["checkpoints_dir"]) / "supervised_last.pt",
            model=model,
            extra={"epoch": epoch, "config": cfg},
        )
        save_json(Path(cfg["paths"]["logs_dir"]) / "supervised_log.json", {"rows": rows, "best_test_acc": best_acc})

    logs_dir = Path(cfg["paths"]["logs_dir"])
    marker = logs_dir / "supervised_done.txt"
    marker.write_text("Supervised training completed.\n", encoding="utf-8")


if __name__ == "__main__":
    main()
