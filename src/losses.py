"""
Contrastive losses for SimCLR.

NT-Xent implementation notes:
- Concatenate both views into a batch of size 2N and L2-normalize embeddings.
- Compute cosine similarity via dot products on normalized vectors.
- Build a classification problem where each row's positive label is its paired view index.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def nt_xent_loss(z_i: torch.Tensor, z_j: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    Normalized Temperature-scaled Cross Entropy (NT-Xent) loss.
    z_i, z_j: [B, D] projected features from two views.
    """
    if z_i.shape != z_j.shape:
        raise ValueError(f"z_i shape {z_i.shape} != z_j shape {z_j.shape}")

    batch_size = z_i.size(0)
    z = torch.cat([z_i, z_j], dim=0)  # [2B, D]
    z = F.normalize(z, dim=1)

    sim = torch.matmul(z, z.T) / temperature  # [2B, 2B]

    # Remove trivial self-match from denominator.
    mask = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(mask, -1e9)

    # Positive pairing corresponds to the SimCLR paper's (2k-1, 2k) ordering when views are
    # concatenated as [view1_batch ; view2_batch] with equal batch indices aligned.
    positives = torch.arange(batch_size, device=z.device)
    positives = torch.cat([positives + batch_size, positives], dim=0)  # [2B]

    return F.cross_entropy(sim, positives)
