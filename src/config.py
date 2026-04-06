"""
Project-wide configuration
===========================
Edit the values in this file, then run  src/train.py  or  src/evaluate.py.
"""

from dataclasses import dataclass, field
from pathlib import Path


# ── Root paths ─────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT   = PROJECT_ROOT / "dataset"          # <- set to your Nutrition5k root
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoint"
LOG_DIR        = PROJECT_ROOT / "logs"
VIS_DIR        = PROJECT_ROOT / "visualization"


# ── Target names (must match column names in the metadata CSV) ─────────────────
TARGET_COLS  = ["total_calories", "total_mass", "total_fat", "total_carb", "total_protein"]
TARGET_UNITS = ["kcal", "g", "g", "g", "g"]
NUM_TARGETS  = len(TARGET_COLS)


# ── Model registry ─────────────────────────────────────────────────────────────
MODELS = {
    "simple_cnn":    "model.simple_cnn.SimpleCNN",
    "mobilenetv2":   "model.mobilenetv2_nutrition.MobileNetV2Nutrition",
    "vit":           "model.vit_nutrition.ViTNutrition",
}


# ── Per-model training hyper-parameters ───────────────────────────────────────
@dataclass
class ModelConfig:
    # ------- shared --------
    img_size:     int   = 256
    batch_size:   int   = 32
    num_workers:  int   = 4
    epochs:       int   = 80
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    dropout:      float = 0.4
    seed:         int   = 42

    # ------- scheduler -----
    scheduler:    str   = "cosine"   # "cosine" | "step" | "plateau"
    lr_step_size: int   = 20
    lr_gamma:     float = 0.5
    patience:     int   = 10         # for ReduceLROnPlateau

    # ------- early stopping -----
    early_stop_patience: int = 20

    # ------- misc ------
    amp: bool = True   # automatic mixed precision


@dataclass
class SimpleCNNConfig(ModelConfig):
    img_size:     int   = 256
    batch_size:   int   = 64
    epochs:       int   = 80
    learning_rate: float = 1e-3
    dropout:      float = 0.4


@dataclass
class MobileNetV2Config(ModelConfig):
    img_size:      int   = 256
    batch_size:    int   = 32
    epochs:        int   = 60
    learning_rate: float = 1e-4
    dropout:       float = 0.4
    # Phase-1: head-only training for `warmup_epochs`, then full fine-tune
    warmup_epochs: int   = 10
    warmup_lr:     float = 1e-3


@dataclass
class ViTConfig(ModelConfig):
    img_size:      int   = 224    # ViT-B/16 expects 224×224
    batch_size:    int   = 16     # keep low for 8-12 GB VRAM
    epochs:        int   = 60
    learning_rate: float = 1e-4
    dropout:       float = 0.3
    head_dim:      int   = 512    # 4096 (paper) or 512 (low-VRAM)
    pretrained:    bool  = True
    amp:           bool  = True


CONFIGS = {
    "simple_cnn":  SimpleCNNConfig(),
    "mobilenetv2": MobileNetV2Config(),
    "vit":         ViTConfig(),
}
