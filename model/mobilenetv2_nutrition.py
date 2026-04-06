"""
MobileNetV2 Transfer Learning Model for Nutrition Estimation
=============================================================
Uses a pre-trained MobileNetV2 backbone (ImageNet weights) with a
custom multi-task regression head that predicts 5 nutritional values:
    [calories, mass, fat, carbohydrates, protein]

Two training modes are supported via the `frozen_backbone` flag:
    - Frozen backbone: only the regression head is trained (fast, few epochs).
    - Full fine-tuning: entire network is trained end-to-end.

Architecture summary:
    MobileNetV2 backbone (ImageNet pre-trained)
        → GlobalAvgPool (1280-dim feature)
        → Shared FC(512) → BN → ReLU → Dropout
        → 5 × task-specific FC(1)

~3.4M parameters (backbone) + ~0.7M (head) ≈ 4.1M total
"""

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


class MobileNetV2Nutrition(nn.Module):
    """
    Transfer-learning model based on MobileNetV2.

    Args:
        num_targets:      Number of regression outputs (default 5).
        frozen_backbone:  If True, freeze all backbone parameters.
        dropout:          Dropout probability in the head.
    """

    BACKBONE_OUT_DIM = 1280  # MobileNetV2 last-layer feature size

    def __init__(
        self,
        num_targets: int = 5,
        frozen_backbone: bool = False,
        dropout: float = 0.4,
    ):
        super().__init__()

        # ── Backbone ───────────────────────────────────────────────────────────
        backbone = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        # Remove the original classifier; keep only the feature extractor
        self.features = backbone.features

        if frozen_backbone:
            for param in self.features.parameters():
                param.requires_grad = False

        self.pool = nn.AdaptiveAvgPool2d(1)

        # ── Shared head ────────────────────────────────────────────────────────
        self.shared_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.BACKBONE_OUT_DIM, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # ── Task-specific heads ────────────────────────────────────────────────
        self.task_heads = nn.ModuleList(
            [nn.Linear(512, 1) for _ in range(num_targets)]
        )

    def unfreeze_backbone(self):
        """Call to enable full fine-tuning after initial head-only training."""
        for param in self.features.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = self.shared_head(x)
        out = torch.cat([head(x) for head in self.task_heads], dim=1)
        return out  # shape: (B, num_targets)
