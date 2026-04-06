"""
Shared utility functions
========================
"""

import os
import random
import importlib
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from dataset.nutrition5k_dataset import TARGET_COLS, TARGET_UNITS


# ── Logging ───────────────────────────────────────────────────────────────────
def get_logger(name: str, log_dir: Path = None, level=logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s",
                                datefmt="%Y-%m-%d %H:%M:%S")
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(ch)
        if log_dir is not None:
            log_dir = Path(log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_dir / f"{name}.log")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    return logger


# ── Reproducibility ────────────────────────────────────────────────────────────
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── Model factory ─────────────────────────────────────────────────────────────
def build_model(model_name: str, cfg) -> nn.Module:
    """
    Instantiate a model by name using the configuration dataclass.
    Supports: 'simple_cnn', 'mobilenetv2', 'vit'
    """
    from src.config import NUM_TARGETS

    if model_name == "simple_cnn":
        from model.simple_cnn import SimpleCNN
        return SimpleCNN(num_targets=NUM_TARGETS, dropout=cfg.dropout)

    elif model_name == "mobilenetv2":
        from model.mobilenetv2_nutrition import MobileNetV2Nutrition
        return MobileNetV2Nutrition(
            num_targets=NUM_TARGETS,
            frozen_backbone=True,   # start frozen; unfreeze after warmup
            dropout=cfg.dropout,
        )

    elif model_name == "vit":
        from model.vit_nutrition import ViTNutrition
        return ViTNutrition(
            num_targets=NUM_TARGETS,
            head_dim=cfg.head_dim,
            pretrained=cfg.pretrained,
            dropout=cfg.dropout,
        )

    else:
        raise ValueError(f"Unknown model: '{model_name}'. "
                         f"Choose from: simple_cnn, mobilenetv2, vit")


# ── Metrics ───────────────────────────────────────────────────────────────────
def compute_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
) -> dict:
    """
    Compute MAE and PMAE (percentage MAE) for each target column.

    PMAE uses a per-nutrient minimum denominator to avoid blowup on
    near-zero ground-truth values (e.g. a dish with 0.05 g fat).
    Floors match Nutrition5k paper conventions:
        calories  -> 10 kcal
        mass      -> 10 g
        fat/carb/protein -> 1 g

    Args:
        preds:   (N, 5) numpy array of predictions
        targets: (N, 5) numpy array of ground-truth values
    Returns:
        dict with keys '<col>_mae', '<col>_pmae', 'mean_pmae'
    """
    # Minimum denominator per target (same order as TARGET_COLS)
    MIN_DENOM = {
        "total_calories": 10.0,
        "total_mass":     10.0,
        "total_fat":       1.0,
        "total_carb":      1.0,
        "total_protein":   1.0,
    }

    metrics = {}
    pmaes = []
    for i, col in enumerate(TARGET_COLS):
        abs_err = np.abs(preds[:, i] - targets[:, i])
        mae = float(np.mean(abs_err))
        denom = np.maximum(np.abs(targets[:, i]), MIN_DENOM[col])
        pmae = float(np.mean(abs_err / denom) * 100)
        metrics[f"{col}_mae"]  = mae
        metrics[f"{col}_pmae"] = pmae
        pmaes.append(pmae)
    metrics["mean_pmae"] = float(np.mean(pmaes))
    return metrics


def format_metrics(metrics: dict) -> str:
    lines = []
    for col in TARGET_COLS:
        mae  = metrics.get(f"{col}_mae", float("nan"))
        pmae = metrics.get(f"{col}_pmae", float("nan"))
        lines.append(f"  {col:<20s}  MAE={mae:8.3f}   PMAE={pmae:6.2f}%")
    lines.append(f"  {'mean_pmae':<20s}  {metrics['mean_pmae']:6.2f}%")
    return "\n".join(lines)


# ── Checkpoint helpers ────────────────────────────────────────────────────────
def save_checkpoint(
    model: nn.Module,
    optimizer,
    epoch: int,
    metrics: dict,
    path: Path,
):
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
        },
        path,
    )


def load_checkpoint(model: nn.Module, path: Path, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    return ckpt


# ── Parameter count ───────────────────────────────────────────────────────────
def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
