"""
Preprocessing Visualisation
============================
Visualises image-level preprocessing (augmentation pipeline) and verifies that
target label distributions are well-balanced across splits.  Also computes and
saves channel statistics to  logs/dataset_stats.json.

Usage:
    python src/preprocess.py --dataset_root /path/to/nutrition5k

Outputs (saved to visualization/preprocessing/):
    01_augmentation_samples.png   — orig + 4 augmented versions for 4 dishes
    02_channel_stats.png          — R/G/B mean & std: dataset vs ImageNet
    03_target_split_comparison.png — violin plots per nutrient, train vs test
    04_normalization_effect.png   — raw vs z-score normalised histograms per target

logs/dataset_stats.json          — channel mean/std + target stats JSON

All logs → logs/preprocess/preprocess.log
"""

import sys
import json
import random
import argparse
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

import torch
import torchvision.transforms as T
from PIL import Image

from src.config import VIS_DIR, LOG_DIR, TARGET_COLS, TARGET_UNITS
from src.utils import get_logger
from dataset.nutrition5k_dataset import load_metadata

# ── Output directory ──────────────────────────────────────────────────────────
PREPROC_DIR = VIS_DIR / "preprocessing"
PREPROC_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants ─────────────────────────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

NUTRIENT_LABELS = {
    "total_calories": "Calories (kcal)",
    "total_mass":     "Mass (g)",
    "total_fat":      "Fat (g)",
    "total_carb":     "Carbs (g)",
    "total_protein":  "Protein (g)",
}
SPLIT_COLORS = {"train": "#457B9D", "test": "#E76F51"}


# ── Training augmentation pipeline (mirrors src/dataset loader) ───────────────
def _make_augmentations(img_size: int = 256):
    """Return a list of (label, torchvision transform) pairs."""
    aug_list = [
        ("Original (224×224 centre crop)",
         T.Compose([T.Resize(256), T.CenterCrop(224)])),
        ("Horizontal flip + ColorJitter",
         T.Compose([
             T.Resize(256), T.RandomCrop(224),
             T.RandomHorizontalFlip(p=1.0),
             T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
         ])),
        ("Random rotation ±20°",
         T.Compose([
             T.Resize(256), T.RandomCrop(224),
             T.RandomRotation(degrees=20),
         ])),
        ("Gaussian blur + vertical flip",
         T.Compose([
             T.Resize(256), T.RandomCrop(224),
             T.RandomVerticalFlip(p=1.0),
             T.GaussianBlur(kernel_size=5, sigma=(0.5, 2.0)),
         ])),
        ("Aggressive crop (80–100%) + brightness",
         T.Compose([
             T.Resize(256),
             T.RandomResizedCrop(224, scale=(0.80, 1.0)),
             T.ColorJitter(brightness=0.6, contrast=0.2, hue=0.05),
         ])),
    ]
    return aug_list


def _load_dish_images(imagery_dir: Path, dish_ids, n: int):
    """Return list of (dish_id, PIL Image) for up to n dishes."""
    result = []
    for dish_id in dish_ids:
        if len(result) >= n:
            break
        dish_dir = imagery_dir / dish_id
        for fname in ("rgb.png", "rgb.jpg", "0.jpg", "0.png"):
            p = dish_dir / fname
            if p.exists():
                try:
                    img = Image.open(p).convert("RGB")
                    result.append((dish_id, img))
                except Exception:
                    pass
                break
    return result


# ── 1. Augmentation sample grid ───────────────────────────────────────────────
def plot_augmentation_samples(
    dataset_root: Path, metadata: pd.DataFrame, logger, n_dishes: int = 4
):
    imagery_dir = dataset_root / "imagery" / "realsense_overhead"
    if not imagery_dir.exists():
        logger.warning(f"  Imagery dir not found: {imagery_dir} — skipping augmentation plot.")
        return

    rng = np.random.default_rng(42)
    train_ids = metadata[metadata["split"] == "train"]["dish_id"].tolist()
    cands = rng.choice(train_ids, size=min(n_dishes * 5, len(train_ids)), replace=False).tolist()
    dishes = _load_dish_images(imagery_dir, cands, n_dishes)

    if not dishes:
        logger.warning("  No dish images found — skipping augmentation plot.")
        return

    aug_list = _make_augmentations()
    n_cols = len(aug_list)
    n_rows = len(dishes)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.0, n_rows * 3.2))
    fig.suptitle(
        "Augmentation Pipeline — Original + 4 Augmented Versions",
        fontsize=13, fontweight="bold",
    )

    axes_2d = np.array(axes).reshape(n_rows, n_cols)
    for row_i, (dish_id, img) in enumerate(dishes):
        for col_i, (label, transform) in enumerate(aug_list):
            ax = axes_2d[row_i, col_i]
            aug_img = transform(img)
            ax.imshow(aug_img)
            ax.axis("off")
            if row_i == 0:
                ax.set_title(label, fontsize=7.5, pad=4)
            if col_i == 0:
                ax.set_ylabel(dish_id[:20], fontsize=7, rotation=0,
                              labelpad=60, va="center")

    plt.tight_layout()
    out = PREPROC_DIR / "01_augmentation_samples.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved: {out}")


# ── 2. Channel statistics ─────────────────────────────────────────────────────
def compute_channel_stats(
    dataset_root: Path, metadata: pd.DataFrame, logger, n_samples: int = 300
):
    """
    Randomly sample n_samples dishes, compute per-channel mean/std, compare to
    ImageNet reference values.  Returns (dataset_mean, dataset_std) as lists.
    """
    imagery_dir = dataset_root / "imagery" / "realsense_overhead"
    if not imagery_dir.exists():
        logger.warning("  Imagery dir not found — using dummy channel stats.")
        return IMAGENET_MEAN[:], IMAGENET_STD[:]

    rng = np.random.default_rng(0)
    ids = metadata["dish_id"].tolist()
    sample_ids = rng.choice(ids, size=min(n_samples, len(ids)), replace=False).tolist()

    resize = T.Compose([T.Resize((224, 224)), T.ToTensor()])
    channel_px: list[list[float]] = [[], [], []]

    for dish_id in sample_ids:
        dish_dir = imagery_dir / dish_id
        for fname in ("rgb.png", "rgb.jpg", "0.jpg", "0.png"):
            p = dish_dir / fname
            if p.exists():
                try:
                    t = resize(Image.open(p).convert("RGB"))  # (3, H, W)
                    for c in range(3):
                        channel_px[c].append(float(t[c].mean()))
                except Exception:
                    pass
                break

    if not channel_px[0]:
        return IMAGENET_MEAN[:], IMAGENET_STD[:]

    dataset_mean = [float(np.mean(x)) for x in channel_px]
    dataset_std  = [float(np.std(x))  for x in channel_px]
    return dataset_mean, dataset_std


def plot_channel_stats(
    dataset_root: Path, metadata: pd.DataFrame, logger, n_samples: int = 300
):
    logger.info(f"  Computing channel stats from {n_samples} sample images...")
    ds_mean, ds_std = compute_channel_stats(dataset_root, metadata, logger, n_samples)

    channels = ["Red", "Green", "Blue"]
    bar_colors = ["#E63946", "#52B788", "#457B9D"]
    x = np.arange(len(channels))
    width = 0.30

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.suptitle(
        "Channel Statistics: Dataset Sample vs. ImageNet Reference",
        fontsize=13, fontweight="bold",
    )

    for ax, title, ds_vals, imgnet_vals in [
        (axes[0], "Per-channel Mean", ds_mean, IMAGENET_MEAN),
        (axes[1], "Per-channel Std",  ds_std,  IMAGENET_STD),
    ]:
        bars1 = ax.bar(x - width / 2, ds_vals, width, label="Dataset", alpha=0.8,
                       color=bar_colors, edgecolor="white")
        bars2 = ax.bar(x + width / 2, imgnet_vals, width, label="ImageNet",
                       alpha=0.45, color=bar_colors, edgecolor="black",
                       linestyle="--", linewidth=1.0, hatch="//")
        for b in bars1:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.005,
                    f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8)
        for b in bars2:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.005,
                    f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(channels)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Value (0–1 scale)")
        ax.legend(frameon=False, fontsize=9)
        ax.set_ylim(0, max(max(ds_vals), max(imgnet_vals)) * 1.20)
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    out = PREPROC_DIR / "02_channel_stats.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved: {out}")

    return ds_mean, ds_std


# ── 3. Target split comparison (violin plots) ─────────────────────────────────
def plot_target_split_comparison(metadata: pd.DataFrame, logger):
    subset = metadata[metadata["split"].isin(["train", "test"])].copy()
    n_targets = len(TARGET_COLS)

    fig, axes = plt.subplots(1, n_targets, figsize=(n_targets * 4.0, 5))
    fig.suptitle(
        "Nutrition5k — Target Label Distribution: Train vs Test  (Violin Plots)",
        fontsize=13, fontweight="bold",
    )

    palette = {k: v for k, v in SPLIT_COLORS.items()}
    for ax, col, unit in zip(axes, TARGET_COLS, TARGET_UNITS):
        data = subset[["split", col]].dropna()
        sns.violinplot(
            data=data, x="split", y=col,
            palette=palette, ax=ax,
            inner="box",
            order=["train", "test"],
            linewidth=1.0, cut=0.5,
        )
        for split_label in ("train", "test"):
            m = data[data["split"] == split_label][col].median()
            x_pos = ["train", "test"].index(split_label)
            ax.text(x_pos, m, f" {m:.0f}", va="center", fontsize=7.5,
                    color="black", fontweight="bold")

        short = NUTRIENT_LABELS[col].split(" (")[0].replace("Total ", "")
        ax.set_title(f"{short}", fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel(f"{unit}")
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    out = PREPROC_DIR / "03_target_split_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved: {out}")


# ── 4. Normalisation effect (raw vs z-scored histograms) ─────────────────────
def plot_normalization_effect(metadata: pd.DataFrame, logger):
    n_targets = len(TARGET_COLS)
    fig, axes = plt.subplots(2, n_targets, figsize=(n_targets * 3.6, 7))
    fig.suptitle(
        "Normalisation Effect: Raw Values (top) vs Z-score Normalised (bottom)",
        fontsize=12, fontweight="bold",
    )

    train = metadata[metadata["split"] == "train"]
    for col_i, (col, unit) in enumerate(zip(TARGET_COLS, TARGET_UNITS)):
        raw = train[col].dropna()
        mean_, std_ = raw.mean(), raw.std()
        normed = (raw - mean_) / (std_ + 1e-8)

        # Raw
        ax_raw = axes[0, col_i]
        ax_raw.hist(raw, bins=40, color="#457B9D", alpha=0.7, edgecolor="none")
        ax_raw.axvline(mean_, color="#E63946", linewidth=2, label=f"μ={mean_:.1f}")
        ax_raw.set_title(
            NUTRIENT_LABELS[col].replace("Total ", "").split(" (")[0], fontsize=9
        )
        ax_raw.set_xlabel(unit, fontsize=8)
        ax_raw.set_ylabel("Count" if col_i == 0 else "", fontsize=8)
        ax_raw.legend(fontsize=7, frameon=False)
        ax_raw.spines[["top", "right"]].set_visible(False)

        # Z-scored
        ax_z = axes[1, col_i]
        ax_z.hist(normed, bins=40, color="#2A9D8F", alpha=0.7, edgecolor="none")
        ax_z.axvline(0.0, color="#E63946", linewidth=2, label="μ=0")
        ax_z.set_xlabel("z-score", fontsize=8)
        ax_z.set_ylabel("Count" if col_i == 0 else "", fontsize=8)
        ax_z.legend(fontsize=7, frameon=False)
        ax_z.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    out = PREPROC_DIR / "04_normalization_effect.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved: {out}")


# ── Dataset stats JSON ────────────────────────────────────────────────────────
def save_dataset_stats(
    metadata: pd.DataFrame,
    ds_mean: list,
    ds_std: list,
    logger,
):
    stats = {
        "channel_stats": {
            "dataset": {"mean": ds_mean, "std": ds_std},
            "imagenet": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        },
        "target_stats": {},
    }
    for split in ("train", "test", "all"):
        d = metadata if split == "all" else metadata[metadata["split"] == split]
        stats["target_stats"][split] = {}
        for col in TARGET_COLS:
            s = d[col].dropna()
            stats["target_stats"][split][col] = {
                "count":  int(len(s)),
                "mean":   round(float(s.mean()),   3),
                "std":    round(float(s.std()),    3),
                "min":    round(float(s.min()),    3),
                "median": round(float(s.median()), 3),
                "max":    round(float(s.max()),    3),
            }

    out = LOG_DIR / "dataset_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(stats, f, indent=2)
    logger.info(f"  Saved: {out}")


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Preprocessing visualisation for Nutrition5k")
    parser.add_argument(
        "--dataset_root", type=str, default=str(PROJECT_ROOT / "dataset"),
        help="Path to the Nutrition5k dataset root directory.",
    )
    parser.add_argument(
        "--n_samples", type=int, default=300,
        help="Number of images to sample for channel statistics.",
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    (LOG_DIR / "preprocess").mkdir(parents=True, exist_ok=True)
    logger = get_logger("preprocess", LOG_DIR / "preprocess")

    logger.info(f"Dataset root : {dataset_root}")
    logger.info(f"Output dir   : {PREPROC_DIR}")

    logger.info("\nLoading metadata...")
    metadata = load_metadata(str(dataset_root))
    logger.info(f"Total dishes : {len(metadata):,}")

    logger.info("\n[1/4] Augmentation sample grid...")
    plot_augmentation_samples(dataset_root, metadata, logger)

    logger.info("[2/4] Channel statistics...")
    ds_mean, ds_std = plot_channel_stats(dataset_root, metadata, logger, args.n_samples)

    logger.info("[3/4] Target split comparison (violin plots)...")
    plot_target_split_comparison(metadata, logger)

    logger.info("[4/4] Normalisation effect histograms...")
    plot_normalization_effect(metadata, logger)

    logger.info("Saving dataset_stats.json...")
    save_dataset_stats(metadata, ds_mean, ds_std, logger)

    logger.info(f"\nPreprocessing visualisation complete.  Outputs → {PREPROC_DIR}")


if __name__ == "__main__":
    main()
