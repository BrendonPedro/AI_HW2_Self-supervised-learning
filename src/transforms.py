"""
Data augmentation utilities for CIFAR-10.

SimCLR (Chen et al., 2020) uses a strong augmentation family; for CIFAR-10 sized images, a
common setup is:
- random resized crop + flip
- color distortion (jitter + optional grayscale)
- (optional) Gaussian blur (used heavily in the paper's ImageNet setup; sometimes omitted on CIFAR)

This project implements the handout's core ingredients (crop/flip/jitter/grayscale + normalize).
If you want to match the paper's *default* policy more closely, you can add a `GaussianBlur` stage
with random application (e.g., p=0.5) in `build_ssl_transform`.
"""

from __future__ import annotations

from dataclasses import dataclass

from torchvision import transforms


@dataclass(frozen=True)
class Cifar10Norm:
    mean: tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
    std: tuple[float, float, float] = (0.2470, 0.2435, 0.2616)


class TwoCropsTransform:
    """Create two independent augmented views for SimCLR."""

    def __init__(self, base_transform: transforms.Compose) -> None:
        self.base_transform = base_transform

    def __call__(self, x):
        x_i = self.base_transform(x)
        x_j = self.base_transform(x)
        return x_i, x_j


def build_ssl_transform(image_size: int) -> TwoCropsTransform:
    norm = Cifar10Norm()
    color_jitter = transforms.ColorJitter(0.8, 0.8, 0.8, 0.2)

    base_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(size=image_size, scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([color_jitter], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=norm.mean, std=norm.std),
        ]
    )
    return TwoCropsTransform(base_transform)


def build_eval_transform(image_size: int) -> transforms.Compose:
    norm = Cifar10Norm()
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=norm.mean, std=norm.std),
        ]
    )


def build_supervised_train_transform(image_size: int) -> transforms.Compose:
    norm = Cifar10Norm()
    return transforms.Compose(
        [
            transforms.RandomCrop(image_size, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=norm.mean, std=norm.std),
        ]
    )
