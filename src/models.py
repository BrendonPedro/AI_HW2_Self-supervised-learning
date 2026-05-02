"""
Model definitions for HW2 SimCLR on CIFAR-10.

Key implementation choices (also described in the report):
- CIFAR-friendly ResNet-18 stem: replace 7x7/stride-2 conv with 3x3/stride-1 and remove maxpool.
- SimCLR uses a nonlinear projector `g` applied to backbone features `h`.
  NT-Xent is computed on `z = g(h)`, but downstream evaluation uses `h` (encoder output).
- Training-from-scratch is enforced via `resnet18(weights=None)` (no pretrained weights).
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
from torchvision.models import resnet18


def build_cifar10_resnet18_encoder() -> nn.Module:
    """
    Build a ResNet-18 encoder adapted for CIFAR-10 (32x32).

    Required assignment changes:
    - conv1: 3x3, stride=1, padding=1
    - maxpool: identity
    """
    # torchvision pretrained weights intentionally disabled (assignment: train from scratch).
    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(
        in_channels=3,
        out_channels=64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False,
    )
    model.maxpool = nn.Identity()
    # Remove the final ImageNet classification layer; global average pooling output is 512-d for ResNet-18.
    model.fc = nn.Identity()  # exposes 512-dim features after avgpool+flatten
    return model


class ProjectionHead(nn.Module):
    """Two-layer MLP projector, default 512 -> 512 -> 128."""

    def __init__(self, dims: Sequence[int]) -> None:
        super().__init__()
        if len(dims) != 3:
            raise ValueError(f"Expected 3 projector dims, got {dims}.")
        d_in, d_hidden, d_out = dims
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(d_hidden, d_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SimCLRModel(nn.Module):
    """Encoder + projector. Returns both h and z."""

    def __init__(self, projector_dims: Sequence[int]) -> None:
        super().__init__()
        self.encoder = build_cifar10_resnet18_encoder()
        self.projector = ProjectionHead(projector_dims)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)  # [B, 512]
        z = self.projector(h)  # [B, projector_out]
        return h, z


class LinearClassifier(nn.Module):
    """Linear probe / classifier head."""

    def __init__(self, in_dim: int = 512, num_classes: int = 10) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class SupervisedResNet18(nn.Module):
    """Modified CIFAR-10 ResNet-18 + classification head."""

    def __init__(self, in_dim: int = 512, num_classes: int = 10) -> None:
        super().__init__()
        self.encoder = build_cifar10_resnet18_encoder()
        self.classifier = LinearClassifier(in_dim=in_dim, num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        return self.classifier(h)
