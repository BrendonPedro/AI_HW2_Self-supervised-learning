"""
kNN evaluation utilities for training-time monitoring.

Assignment intent:
- Use encoder embeddings (not projector outputs) to measure whether representation quality improves.
- Use cosine similarity; with L2-normalized features, dot product equals cosine similarity.

Implementation note:
We chunk test batches against the full training feature bank to reduce peak memory use on CPU.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader


@torch.no_grad()
def extract_features(
    encoder: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    was_training = encoder.training
    encoder.eval()

    feats = []
    labels = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        h = encoder(x)
        # Normalize so dot-product similarity matches cosine similarity for kNN scoring.
        h = F.normalize(h, dim=1)
        feats.append(h.cpu())
        labels.append(y.cpu())

    if was_training:
        encoder.train()

    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


@torch.no_grad()
def knn_accuracy(
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    test_feats: torch.Tensor,
    test_labels: torch.Tensor,
    k: int = 20,
    num_classes: int = 10,
    chunk_size: int = 256,
) -> float:
    correct = 0
    total = test_feats.size(0)

    train_feats_t = train_feats.T.contiguous()

    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        tf = test_feats[start:end]  # [c, d]
        sims = torch.matmul(tf, train_feats_t)  # [c, n_train]
        topk_idx = torch.topk(sims, k=k, dim=1).indices  # [c, k]
        topk_labels = train_labels[topk_idx]  # [c, k]

        preds = []
        for row in topk_labels:
            counts = torch.bincount(row, minlength=num_classes)
            preds.append(torch.argmax(counts))
        preds = torch.stack(preds)

        correct += (preds == test_labels[start:end]).sum().item()

    return 100.0 * correct / total
