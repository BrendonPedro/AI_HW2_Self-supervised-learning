"""
Linear evaluation (linear probing) on top of a frozen SSL encoder.

HW2 protocol:
- Freeze the ResNet-18 encoder completely.
- Train only a linear classifier on encoder features `h` (512-d).
- This matches "throw away the projector" for evaluation: we never use projector outputs here.

Typical command:
  python linear_probe.py --config <yaml> --ssl-checkpoint outputs/checkpoints/ssl_best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.config_utils import ensure_output_dirs, load_config
from src.data import build_linear_probe_dataloaders
from src.models import LinearClassifier, build_cifar10_resnet18_encoder
from src.train_utils import (
    build_adam,
    resolve_device,
    save_checkpoint,
    save_json,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run linear probing on frozen encoder.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/simclr_baseline.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--ssl-checkpoint",
        type=str,
        default="outputs/checkpoints/ssl_last.pt",
        help="Checkpoint path for pretrained SSL encoder.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    ensure_output_dirs(cfg)
    seed_everything(cfg["seed"])
    device = resolve_device(cfg["device"])
    train_loader, test_loader = build_linear_probe_dataloaders(cfg)

    print("Loaded linear probing config:")
    print(cfg["linear_probe"])
    print(f"Using device: {device}")
    print(f"Linear probe train batches/epoch: {len(train_loader)}")
    print(f"Linear probe eval batches: {len(test_loader)}")

    encoder = build_cifar10_resnet18_encoder().to(device)
    head = LinearClassifier(in_dim=512, num_classes=10).to(device)

    # `ssl_*.pt` checkpoints are saved from `SimCLRModel`, so keys are prefixed with `encoder.*`.
    # We only load the encoder weights for linear probing.
    ckpt = torch.load(args.ssl_checkpoint, map_location=device)
    state = ckpt["model_state_dict"]
    enc_state = {k.replace("encoder.", "", 1): v for k, v in state.items() if k.startswith("encoder.")}
    encoder.load_state_dict(enc_state, strict=True)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    x, _ = next(iter(train_loader))
    x = x.to(device)
    with torch.no_grad():
        h = encoder(x)
        logits = head(h)
    print(f"Frozen encoder feature shape h: {tuple(h.shape)}")
    print(f"Linear probe logits shape: {tuple(logits.shape)}")

    optimizer = build_adam(
        head.parameters(),
        learning_rate=cfg["linear_probe"]["learning_rate"],
        weight_decay=cfg["linear_probe"]["weight_decay"],
    )
    epochs = cfg["linear_probe"]["epochs"]
    best_acc = -1.0
    rows: list[dict] = []

    for epoch in range(1, epochs + 1):
        head.train()
        running_loss = 0.0
        running_acc = 0.0
        n = 0
        pbar = tqdm(train_loader, desc=f"LP Epoch {epoch}/{epochs}", leave=False)
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # No gradients through encoder; only the linear head is updated.
            with torch.no_grad():
                feats = encoder(images)
            logits = head(feats)
            loss = F.cross_entropy(logits, labels)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            bs = images.size(0)
            running_loss += loss.item() * bs
            running_acc += (torch.argmax(logits, dim=1) == labels).sum().item()
            n += bs

        train_loss = running_loss / max(n, 1)
        train_acc = 100.0 * running_acc / max(n, 1)

        head.eval()
        test_correct = 0
        test_n = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                feats = encoder(images)
                logits = head(feats)
                test_correct += (torch.argmax(logits, dim=1) == labels).sum().item()
                test_n += images.size(0)
        test_acc = 100.0 * test_correct / max(test_n, 1)

        rows.append(
            {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, "test_acc": test_acc}
        )
        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f}, train_acc={train_acc:.2f}%, test_acc={test_acc:.2f}%"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            save_checkpoint(
                Path(cfg["paths"]["checkpoints_dir"]) / "linear_probe_best.pt",
                model=head,
                extra={"epoch": epoch, "best_test_acc": best_acc, "config": cfg},
            )

        save_checkpoint(
            Path(cfg["paths"]["checkpoints_dir"]) / "linear_probe_last.pt",
            model=head,
            extra={"epoch": epoch, "config": cfg},
        )
        save_json(Path(cfg["paths"]["logs_dir"]) / "linear_probe_log.json", {"rows": rows, "best_test_acc": best_acc})

    logs_dir = Path(cfg["paths"]["logs_dir"])
    marker = logs_dir / "linear_probe_done.txt"
    marker.write_text("Linear probing completed.\n", encoding="utf-8")


if __name__ == "__main__":
    main()
