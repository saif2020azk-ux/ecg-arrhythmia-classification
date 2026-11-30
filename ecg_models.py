"""Residual architectures for prepared 187-sample heartbeats.

``resnet1d`` architecture version 1 uses a 16-channel stem, three residual
blocks with 16/32/64 channels, and temporal downsampling only in the last two
blocks. It returns raw logits; apply softmax only during inference.

``se_resnet1d`` version 1 adds squeeze-and-excitation channel attention and
coarse temporal pooling. It is trained from scratch, not a pretrained image
ResNet or the standard ResNet-18 architecture.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class _ResidualBlock1D(nn.Module):
    """Two convolutions and an identity or projected residual connection."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 5, stride=stride, padding=2, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, 5, padding=2, bias=False),
            nn.BatchNorm1d(out_channels),
        )
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels and stride == 1
            else nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.main(x) + self.shortcut(x))


class ECGResNet1D(nn.Module):
    """Small residual network accepting ``(batch, 1, 187)`` waveforms.

    The default output contains five logits in the class order supplied by the
    shared pipeline. ``num_classes`` supports other explicit integer class
    counts for architectural reuse; the project's checkpoint loader is
    responsible for enforcing its five-class label contract.
    """

    architecture_name = "resnet1d"
    architecture_version = 1
    input_length = 187

    def __init__(self, dropout: float = 0.3, num_classes: int = 5):
        super().__init__()
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
            raise ValueError("dropout must be a finite number in [0, 1).")
        if not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("dropout must be a finite number in [0, 1).")
        if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2:
            raise ValueError("num_classes must be an integer of at least 2.")
        self.stem = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3, bias=False),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            _ResidualBlock1D(16, 16),
            _ResidualBlock1D(16, 32, stride=2),
            _ResidualBlock1D(32, 64, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(float(dropout)),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (1, self.input_length) or x.shape[0] == 0:
            raise ValueError("Expected a nonempty tensor shaped (batch, 1, 187).")
        return self.classifier(self.blocks(self.stem(x)))


class _SqueezeExcitation1D(nn.Module):
    """Learn channel gates from each waveform's global channel summaries."""

    def __init__(self, channels: int):
        super().__init__()
        self.scale = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, max(1, channels // 8), 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(max(1, channels // 8), channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale(x)


class _SEResidualBlock1D(nn.Module):
    """Residual transformation with channel gates before shortcut addition."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 5, stride=stride, padding=2, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, 5, padding=2, bias=False),
            nn.BatchNorm1d(out_channels),
        )
        self.attention = _SqueezeExcitation1D(out_channels)
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels and stride == 1
            else nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.attention(self.main(x)) + self.shortcut(x))


class _TemporalAveragePool1D(nn.Module):
    """Adaptive average pooling using portable slice means.

    The final feature length is 47, which is not divisible by four. Explicit
    adaptive-bin means avoid relying on non-divisible adaptive-pool support
    in accelerator backends, while using the same floor/ceil bin boundaries.
    """

    def __init__(self, bins: int):
        super().__init__()
        self.bins = bins

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[-1]
        return torch.cat([
            x[..., (index * length) // self.bins:
              ((index + 1) * length + self.bins - 1) // self.bins].mean(dim=-1, keepdim=True)
            for index in range(self.bins)
        ], dim=-1)


class ECGSEResNet1D(nn.Module):
    """Residual ECG network with channel attention and temporal summaries.

    ``base_channels`` controls all three residual stages. ``pool_bins=4``
    retains coarse waveform position in the classifier instead of reducing
    the entire feature sequence to a single average for each channel.
    Outputs are five raw logits under the shared pipeline's class contract.
    """

    architecture_name = "se_resnet1d"
    architecture_version = 1
    input_length = 187

    def __init__(self, dropout: float = 0.1, base_channels: int = 32,
                 pool_bins: int = 4, num_classes: int = 5):
        super().__init__()
        if (isinstance(dropout, bool) or not isinstance(dropout, (int, float))
                or not math.isfinite(dropout) or not 0 <= dropout < 1):
            raise ValueError("dropout must be a finite number in [0, 1).")
        if isinstance(base_channels, bool) or not isinstance(base_channels, int) or base_channels not in (16, 32):
            raise ValueError("base_channels must be 16 or 32.")
        if isinstance(pool_bins, bool) or not isinstance(pool_bins, int) or pool_bins not in (1, 4):
            raise ValueError("pool_bins must be 1 or 4.")
        if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2:
            raise ValueError("num_classes must be an integer of at least 2.")
        self.stem = nn.Sequential(
            nn.Conv1d(1, base_channels, 7, padding=3, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            _SEResidualBlock1D(base_channels, base_channels),
            _SEResidualBlock1D(base_channels, 2 * base_channels, stride=2),
            _SEResidualBlock1D(2 * base_channels, 4 * base_channels, stride=2),
        )
        self.pool = _TemporalAveragePool1D(pool_bins)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4 * base_channels * pool_bins, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(float(dropout)),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (1, self.input_length) or x.shape[0] == 0:
            raise ValueError("Expected a nonempty tensor shaped (batch, 1, 187).")
        return self.classifier(self.pool(self.blocks(self.stem(x))))
