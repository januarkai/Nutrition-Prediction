"""
Simple CNN Model for Nutrition Estimation
==========================================
A lightweight custom CNN with 6 convolutional blocks followed by a
multi-task regression head that predicts 5 nutritional values:
    [calories, mass, fat, carbohydrates, protein]

Architecture summary:
    Input  →  Block1(32)  →  Block2(64)  →  Block3(128)
           →  Block4(256) →  Block5(256) →  GlobalAvgPool
           →  FC(512) → ReLU → Dropout
           →  5 × task-specific FC(1)

~2.5M parameters
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv → BN → ReLU → MaxPool"""

    def __init__(self, in_channels: int, out_channels: int, pool: bool = True):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2, 2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SimpleCNN(nn.Module):
    """
    Simple custom CNN for multi-task nutritional content regression.

    Args:
        num_targets: Number of regression outputs (default 5).
        dropout:     Dropout probability in the FC head.
        img_size:    Expected input spatial resolution (used to verify shapes).
    """

    def __init__(self, num_targets: int = 5, dropout: float = 0.4):
        super().__init__()

        self.features = nn.Sequential(
            ConvBlock(3, 32, pool=True),    # → 128×128
            ConvBlock(32, 64, pool=True),   # → 64×64
            ConvBlock(64, 128, pool=True),  # → 32×32
            ConvBlock(128, 256, pool=True), # → 16×16
            ConvBlock(256, 256, pool=True), # → 8×8
        )

        self.pool = nn.AdaptiveAvgPool2d(1)  # → 256×1×1

        self.shared_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # One output head per target
        self.task_heads = nn.ModuleList(
            [nn.Linear(512, 1) for _ in range(num_targets)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = self.shared_head(x)
        out = torch.cat([head(x) for head in self.task_heads], dim=1)
        return out  # shape: (B, num_targets)
