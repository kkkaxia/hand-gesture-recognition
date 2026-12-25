"""3D ResNet-18 pretrained on Kinetics-400, with a new last layer for 13 gestures."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.video import R3D_18_Weights, r3d_18

from .labels import CODES

FROZEN = ("stem", "layer1")  # edges and small movements stay as learned on Kinetics


class FoldedConv3d(nn.Conv3d):
    """The same result as Conv3d, computed as a 2D convolution.

    A kernel that covers three frames equals a 2D kernel over those three frames stacked as channels.
    On the GPU of a Mac the gradient of Conv3d is slow, and this makes a training step much shorter.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad, size, step = self.padding[0], self.kernel_size[0], self.stride[0]
        windows = F.pad(x, (0, 0, 0, 0, pad, pad)).unfold(2, size, step)
        batch, channels, frames, height, width, _ = windows.shape
        stacked = windows.permute(0, 2, 1, 5, 3, 4).reshape(batch * frames, channels * size, height, width)
        out = F.conv2d(stacked, self.weight.flatten(1, 2), None, self.stride[1:], self.padding[1:])
        return out.unflatten(0, (batch, frames)).transpose(1, 2)


def fold(module: nn.Module) -> nn.Module:
    """Replace the convolutions in place. Names and weights do not change."""
    for child in module.modules():
        if isinstance(child, nn.Conv3d):
            child.__class__ = FoldedConv3d
    return module


class GestureNet(nn.Module):
    """The first stages are frozen, so they run without gradients and keep their statistics."""

    def __init__(self, pretrained: bool = True, classes: int = len(CODES)) -> None:
        super().__init__()
        self.body = fold(r3d_18(weights=R3D_18_Weights.KINETICS400_V1 if pretrained else None))
        self.body.fc = nn.Linear(self.body.fc.in_features, classes)
        for name in FROZEN:
            getattr(self.body, name).requires_grad_(False)

    def train(self, mode: bool = True) -> GestureNet:
        super().train(mode)
        for name in FROZEN:
            getattr(self.body, name).eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x = self.body.layer1(self.body.stem(x))
        x = self.body.layer4(self.body.layer3(self.body.layer2(x)))
        return self.body.fc(self.body.avgpool(x).flatten(1))


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
