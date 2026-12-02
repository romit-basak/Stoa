"""A small U-Net in plain PyTorch, trained from scratch (no pretrained weights)."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional


class ConvBlock(nn.Sequential):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    """Encoder-decoder with skip connections. Input sides must be multiples of 2**depth."""

    def __init__(
        self, in_channels: int = 4, n_classes: int = 3, base: int = 24, depth: int = 4
    ) -> None:
        super().__init__()
        chans = [base * 2**i for i in range(depth + 1)]
        self.down = nn.ModuleList()
        c = in_channels
        for ch in chans:
            self.down.append(ConvBlock(c, ch))
            c = ch
        self.up = nn.ModuleList()
        self.merge = nn.ModuleList()
        for ch in reversed(chans[:-1]):
            self.up.append(nn.ConvTranspose2d(c, ch, 2, stride=2))
            self.merge.append(ConvBlock(2 * ch, ch))
            c = ch
        self.head = nn.Conv2d(c, n_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, block in enumerate(self.down):
            x = block(x)
            if i < len(self.down) - 1:
                skips.append(x)
                x = functional.max_pool2d(x, 2)
        for up, merge in zip(self.up, self.merge):
            x = up(x)
            x = merge(torch.cat([x, skips.pop()], dim=1))
        return self.head(x)


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    class_weights: torch.Tensor,
    dice_weight: float,
    ignore_index: int = 255,
    path_class: int = 1,
) -> torch.Tensor:
    """Weighted cross-entropy plus a soft Dice term on the path class, ignoring `ignore_index`."""
    ce = functional.cross_entropy(
        logits, target, weight=class_weights, ignore_index=ignore_index
    )
    if dice_weight <= 0:
        return ce
    keep = (target != ignore_index).float()
    p = torch.softmax(logits, dim=1)[:, path_class] * keep
    t = (target == path_class).float() * keep
    inter = (p * t).sum()
    dice = 1 - (2 * inter + 1) / (p.sum() + t.sum() + 1)
    return ce + dice_weight * dice
