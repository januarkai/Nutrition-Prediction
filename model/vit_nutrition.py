"""
ViT-B/16 Model for Nutrition Estimation (Reference 3)
======================================================
Based on:
    "Investigating the Impact of Large-Scale Pre-training on Nutritional
     Content Estimation from 2D Images"
    Andrade et al., 2025 — arXiv:2508.03996
    Code reference: https://github.com/michele-andrade/Nutricao-Inteligente

Architecture:
    ViT-B/16 backbone (ImageNet-21k pre-trained, via timm)
        → [CLS] token embedding (768-dim)
        → Shared FC(4096) → BN → GELU → Dropout
        → Shared FC(4096) → BN → GELU → Dropout
        → Task-specific branches:
              mass       → FC(4096) → GELU → FC(1)
              calories   → FC(4096) → GELU → FC(1)
              macros (fat, carb, protein) → FC(4096) → GELU → FC(3)

Total: ~86M params (backbone) + ~67M (head) ≈ 153M
    → In practice, head can be slimmed by reducing 4096 → 512; see `head_dim`.

Args:
    num_targets:  Total regression outputs (default 5).
    head_dim:     Hidden size of the task-specific FC layers (paper uses 4096;
                  reduce to 512 for low-VRAM setups).
    pretrained:   Load ImageNet-21k pre-trained ViT-B/16 weights (default True).
    dropout:      Dropout probability in the shared head.
"""

import torch
import torch.nn as nn

try:
    import timm
except ImportError as e:
    raise ImportError(
        "timm is required for ViT. Install with: pip install timm>=0.9.12"
    ) from e


class MultiTaskHead(nn.Module):
    """
    Multi-task regression head following Reference 3 design.
    Two shared FC layers, then separate task branches.
    """

    def __init__(self, in_dim: int, head_dim: int, dropout: float):
        super().__init__()

        # Shared layers
        self.shared = nn.Sequential(
            nn.Linear(in_dim, head_dim),
            nn.BatchNorm1d(head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_dim, head_dim),
            nn.BatchNorm1d(head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Task-specific branches (mass, calories, macronutrients)
        self.mass_head = nn.Sequential(
            nn.Linear(head_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, 1),
        )
        self.calorie_head = nn.Sequential(
            nn.Linear(head_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, 1),
        )
        self.macro_head = nn.Sequential(
            nn.Linear(head_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, 3),  # fat, carb, protein
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shared_feat = self.shared(x)
        mass = self.mass_head(shared_feat)           # (B, 1)
        calories = self.calorie_head(shared_feat)    # (B, 1)
        macros = self.macro_head(shared_feat)        # (B, 3)
        # Output order: [calories, mass, fat, carb, protein]
        return torch.cat([calories, mass, macros], dim=1)  # (B, 5)


class ViTNutrition(nn.Module):
    """
    Vision Transformer (ViT-B/16) fine-tuned for nutritional regression.

    Input:  RGB image tensor of shape (B, 3, H, W) — recommended 224×224.
    Output: Tensor of shape (B, 5) → [calories, mass, fat, carb, protein]
    """

    def __init__(
        self,
        num_targets: int = 5,
        head_dim: int = 512,
        pretrained: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()

        # ── Backbone ───────────────────────────────────────────────────────────
        # vit_base_patch16_224 uses 224×224 input and produces 768-dim [CLS] token
        self.backbone = timm.create_model(
            "vit_base_patch16_224",
            pretrained=pretrained,
            num_classes=0,   # Remove classification head; output = [CLS] token
        )
        backbone_out_dim = self.backbone.num_features  # 768 for ViT-B/16

        # ── Multi-task head ────────────────────────────────────────────────────
        self.head = MultiTaskHead(
            in_dim=backbone_out_dim,
            head_dim=head_dim,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)   # (B, 768) — the [CLS] token
        return self.head(features)    # (B, 5)

    def freeze_backbone(self):
        """Freeze all backbone parameters (head-only training)."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze all backbone parameters for full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
