"""
SimCLR self-supervised pretraining on CIFAR-10.

HW2 alignment notes:
- Backbone is a CIFAR-modified ResNet-18 (see `src/models.py`): smaller stem conv + no early maxpool.
- Two augmented views per image are trained with NT-Xent on projector outputs `z`.
- After training, linear probing should use encoder outputs `h` (512-d), not `z` (see `linear_probe.py`).
- This script logs:
  - mean NT-Xent loss per epoch
  - periodic kNN monitoring accuracy on encoder features (assignment suggestion)

Artifacts:
- Checkpoints: `outputs/checkpoints/ssl_last.pt` and `outputs/checkpoints/ssl_best.pt` (best kNN)
- JSON log: `outputs/logs/ssl_train_log.json`
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from src.config_utils import ensure_output_dirs, load_config
from src.data import (
    build_linear_probe_dataloaders,
    build_ssl_dataloaders,
    save_ssl_view_grid,
)
from src.knn_monitor import extract_features, knn_accuracy
from src.losses import nt_xent_loss
from src.models import SimCLRModel
from src.train_utils import (
    build_adam,
    resolve_device,
    save_checkpoint,
    save_json,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SimCLR on CIFAR-10.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/simclr_baseline.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--save-aug-preview",
        action="store_true",
        help="Save a grid image showing paired SSL augmentations.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    ensure_output_dirs(cfg)
    seed_everything(cfg["seed"])
    device = resolve_device(cfg["device"])

    # SSL training uses strong augmentations via `build_ssl_dataloaders`.
    # We also build LP-style eval loaders here ONLY for kNN monitoring during SSL training.
    train_loader, test_loader, train_ssl_set, test_eval_set = build_ssl_dataloaders(cfg)
    lp_train_loader, lp_test_loader = build_linear_probe_dataloaders(cfg)

    print("Loaded SSL config:")
    print(cfg["ssl"])
    print(f"Using device: {device}")
    print(f"SSL train samples: {len(train_ssl_set)}")
    print(f"SSL eval samples: {len(test_eval_set)}")
    print(f"SSL train batches/epoch: {len(train_loader)}")
    print(f"SSL eval batches: {len(test_loader)}")

    # `weights=None` inside the encoder builder guarantees training-from-scratch (no pretrained weights).
    model = SimCLRModel(projector_dims=cfg["ssl"]["projector_dims"]).to(device)
    (x_i, _x_j), _ = next(iter(train_loader))
    x_i = x_i.to(device)
    with torch.no_grad():
        h, z = model(x_i)
    print(f"Encoder output shape h: {tuple(h.shape)}")
    print(f"Projector output shape z: {tuple(z.shape)}")

    if args.save_aug_preview:
        preview_path = Path(cfg["paths"]["figures_dir"]) / "ssl_aug_pairs_preview.png"
        save_ssl_view_grid(train_ssl_set, preview_path, n_samples=8)
        print(f"Saved SSL augmentation preview to: {preview_path}")

    optimizer = build_adam(
        model.parameters(),
        learning_rate=cfg["ssl"]["learning_rate"],
        weight_decay=cfg["ssl"]["weight_decay"],
    )

    temperature = cfg["ssl"]["temperature"]
    epochs = cfg["ssl"]["epochs"]
    logs: list[dict] = []
    best_knn = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"SSL Epoch {epoch}/{epochs}", leave=False)
        for (x_i, x_j), _ in pbar:
            x_i = x_i.to(device, non_blocking=True)
            x_j = x_j.to(device, non_blocking=True)

            # Contrastive loss is computed on projected features z (NT-Xent).
            # Encoder features h are not directly optimized by NT-Xent, but are what we evaluate via kNN / LP.
            _h_i, z_i = model(x_i)
            _h_j, z_j = model(x_j)
            loss = nt_xent_loss(z_i, z_j, temperature=temperature)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            num_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = running_loss / max(num_batches, 1)
        row = {"epoch": epoch, "ssl_loss": avg_loss}

        if cfg["knn_monitor"]["enabled"] and epoch % cfg["knn_monitor"]["eval_every_n_epochs"] == 0:
            # kNN monitor uses encoder embeddings (post-backbone, pre-projector), consistent with the assignment notes.
            train_feats, train_labels = extract_features(model.encoder, lp_train_loader, device)
            test_feats, test_labels = extract_features(model.encoder, lp_test_loader, device)
            knn_acc = knn_accuracy(
                train_feats=train_feats,
                train_labels=train_labels,
                test_feats=test_feats,
                test_labels=test_labels,
                k=cfg["knn_monitor"]["k"],
                num_classes=10,
            )
            row["knn_acc"] = knn_acc
            print(f"Epoch {epoch}: loss={avg_loss:.4f}, knn@{cfg['knn_monitor']['k']}={knn_acc:.2f}%")

            if knn_acc > best_knn:
                best_knn = knn_acc
                # Save full SimCLR checkpoint (encoder+projector) for reproducibility.
                # Linear probing strips the projector weights when loading the encoder.
                save_checkpoint(
                    Path(cfg["paths"]["checkpoints_dir"]) / "ssl_best.pt",
                    model=model,
                    extra={"epoch": epoch, "best_knn_acc": best_knn, "config": cfg},
                )
        else:
            print(f"Epoch {epoch}: loss={avg_loss:.4f}")

        logs.append(row)
        save_json(Path(cfg["paths"]["logs_dir"]) / "ssl_train_log.json", {"rows": logs})
        save_checkpoint(
            Path(cfg["paths"]["checkpoints_dir"]) / "ssl_last.pt",
            model=model,
            extra={"epoch": epoch, "config": cfg},
        )

    logs_dir = Path(cfg["paths"]["logs_dir"])
    marker = logs_dir / "ssl_done.txt"
    marker.write_text("SSL training completed.\n", encoding="utf-8")


if __name__ == "__main__":
    main()
