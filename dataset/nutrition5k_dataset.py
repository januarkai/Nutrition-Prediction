"""
Nutrition5k Dataset Loader
==========================
Handles loading RGB images and nutritional labels from the Nutrition5k dataset.

Expected dataset directory layout (from Kaggle: gillesokhin/nutrition5k-dataset):
    <root>/
        dish_nutrition_values.csv          # dish_id, calories, mass, fat, carb, protein
        dish_ingredients.csv               # (not used for training)
        ingredients_metadata.csv           # (not used for training)
        imagery/
            realsense_overhead/
                dish_<id>/
                    rgb.png
                    depth_color.png
                    depth_raw.png
            side_angles/
                ...

Train/test split: generated automatically (80/20, seed=42) from dishes
that have a realsense_overhead image directory.
"""

import os
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# ── Nutritional targets we regress ────────────────────────────────────────────
TARGET_COLS  = ["total_calories", "total_mass", "total_fat", "total_carb", "total_protein"]
TARGET_UNITS = ["kcal", "g", "g", "g", "g"]

# Mapping from raw CSV column names → canonical TARGET_COLS names
COL_MAP = {
    "calories": "total_calories",
    "mass":     "total_mass",
    "fat":      "total_fat",
    "carb":     "total_carb",
    "protein":  "total_protein",
}


# ── Default image transforms ───────────────────────────────────────────────────
def get_train_transforms(img_size: int = 256) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_val_transforms(img_size: int = 256) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# ── Helper: locate the RGB image for a dish ───────────────────────────────────
def _find_rgb_image(dish_dir: Path) -> Path:
    """Return path to the RGB image for a dish, trying common filenames."""
    candidates = ["rgb.png", "rgb.jpg", "0.jpg", "0.png", "frame0.jpg", "frame0.png"]
    for name in candidates:
        p = dish_dir / name
        if p.exists():
            return p
    # Fall back to the first JPEG/PNG found
    for ext in ("*.jpg", "*.png"):
        matches = sorted(dish_dir.glob(ext))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"No RGB image found in {dish_dir}")


# ── Dataset class ─────────────────────────────────────────────────────────────
class Nutrition5kDataset(Dataset):
    """
    PyTorch Dataset for Nutrition5k.

    Args:
        root_dir:   Path to the Nutrition5k root folder (contains dish_ids/, metadata/, imagery/).
        split:      'train' or 'test'.
        transform:  torchvision transform applied to each image.
        normalize_targets: If True, return z-score-normalised targets.
        stats:      (mean, std) dict for target normalisation. Computed from
                    training set if None and normalize_targets=True.
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        transform=None,
        normalize_targets: bool = False,
        stats: dict = None,
    ):
        assert split in ("train", "test"), "split must be 'train' or 'test'"
        self.root_dir = Path(root_dir)
        self.split = split
        self.normalize_targets = normalize_targets
        self.transform = transform or (
            get_train_transforms() if split == "train" else get_val_transforms()
        )

        # ── Locate imagery directory ──────────────────────────────────────────
        imagery_dir = self.root_dir / "imagery" / "realsense_overhead"
        if not imagery_dir.exists():
            alt = self.root_dir / "imagery"
            if alt.exists():
                imagery_dir = alt
            else:
                raise FileNotFoundError(f"Imagery directory not found under {self.root_dir}")

        # ── Load nutrition metadata CSV ───────────────────────────────────────
        csv_path = self.root_dir / "dish_nutrition_values.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Nutrition CSV not found: {csv_path}")
        metadata = pd.read_csv(csv_path, low_memory=False)
        metadata.columns = [c.strip().lower().replace(" ", "_") for c in metadata.columns]
        metadata = metadata.rename(columns=COL_MAP)

        if "dish_id" not in metadata.columns:
            raise KeyError(f"'dish_id' column not found. Available: {list(metadata.columns)}")

        # ── Deterministic 80/20 train/test split (reproducible across calls) ──
        available_ids = sorted(d.name for d in imagery_dir.iterdir() if d.is_dir())
        rng = np.random.default_rng(42)
        available_arr = np.array(available_ids)
        rng.shuffle(available_arr)
        cut = int(len(available_arr) * 0.8)
        split_ids = set(available_arr[:cut]) if split == "train" else set(available_arr[cut:])

        # Keep only dishes in this split that also exist in the CSV
        metadata = metadata[metadata["dish_id"].isin(split_ids)].reset_index(drop=True)

        # Drop rows with missing target values
        metadata = metadata.dropna(subset=TARGET_COLS).reset_index(drop=True)

        # ── Build sample list: (image_path, targets_dict) ────────────────────
        self.samples = []
        for _, row in metadata.iterrows():
            dish_id = row["dish_id"]
            dish_dir = imagery_dir / dish_id
            if not dish_dir.exists():
                continue
            try:
                img_path = _find_rgb_image(dish_dir)
            except FileNotFoundError:
                continue
            targets = {col: float(row[col]) for col in TARGET_COLS}
            self.samples.append((img_path, targets))

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No valid samples found for split='{split}'. "
                "Check that the dataset root is correct and imagery exists."
            )

        # ── Target normalisation stats ────────────────────────────────────────
        self.stats = stats
        if normalize_targets and stats is None and split == "train":
            self.stats = self._compute_stats()

    # ── Target normalisation stats (computed once on training set) ────────────
    def _compute_stats(self) -> dict:
        all_targets = {col: [] for col in TARGET_COLS}
        for _, targets in self.samples:
            for col in TARGET_COLS:
                all_targets[col].append(targets[col])
        stats = {}
        for col in TARGET_COLS:
            arr = np.array(all_targets[col])
            stats[col] = {"mean": float(arr.mean()), "std": float(arr.std() + 1e-8)}
        return stats

    # ── Core Dataset API ──────────────────────────────────────────────────────
    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, targets = self.samples[idx]

        # Load image
        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)

        # Build target tensor [calories, mass, fat, carb, protein]
        target_values = [targets[col] for col in TARGET_COLS]
        if self.normalize_targets and self.stats is not None:
            target_values = [
                (v - self.stats[col]["mean"]) / self.stats[col]["std"]
                for col, v in zip(TARGET_COLS, target_values)
            ]
        target_tensor = torch.tensor(target_values, dtype=torch.float32)

        return img, target_tensor


# ── Convenience factory ───────────────────────────────────────────────────────
def build_dataloaders(
    root_dir: str,
    img_size: int = 256,
    batch_size: int = 32,
    num_workers: int = 4,
    normalize_targets: bool = False,
) -> tuple:
    """
    Build train and test DataLoaders.

    Returns:
        (train_loader, test_loader, train_stats)
        train_stats is None if normalize_targets=False.
    """
    train_ds = Nutrition5kDataset(
        root_dir=root_dir,
        split="train",
        transform=get_train_transforms(img_size),
        normalize_targets=normalize_targets,
    )
    test_ds = Nutrition5kDataset(
        root_dir=root_dir,
        split="test",
        transform=get_val_transforms(img_size),
        normalize_targets=normalize_targets,
        stats=train_ds.stats,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader, train_ds.stats


# ── Standalone metadata loader (used by EDA / preprocessing scripts) ──────────
def load_metadata(root_dir: str) -> "pd.DataFrame":
    """
    Load and merge all metadata CSVs, attach split labels ('train'/'test'/'unknown').
    Returns a DataFrame with all columns from the metadata CSVs plus a 'split' column.
    Does NOT require imagery to be present — metadata-only operation.
    """
    root_dir = Path(root_dir)
    csv_path = root_dir / "dish_nutrition_values.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Nutrition CSV not found: {csv_path}")
    metadata = pd.read_csv(csv_path, low_memory=False)
    metadata.columns = [c.strip().lower().replace(" ", "_") for c in metadata.columns]
    metadata = metadata.rename(columns=COL_MAP)
    metadata = metadata.dropna(subset=TARGET_COLS).reset_index(drop=True)

    # Attach split labels using the same deterministic 80/20 split
    imagery_dir = root_dir / "imagery" / "realsense_overhead"
    if imagery_dir.exists():
        available_ids = sorted(d.name for d in imagery_dir.iterdir() if d.is_dir())
    else:
        available_ids = metadata["dish_id"].tolist()
    rng = np.random.default_rng(42)
    available_arr = np.array(available_ids)
    rng.shuffle(available_arr)
    cut = int(len(available_arr) * 0.8)
    train_set = set(available_arr[:cut])
    test_set  = set(available_arr[cut:])

    metadata["split"] = "unknown"
    metadata.loc[metadata["dish_id"].isin(train_set), "split"] = "train"
    metadata.loc[metadata["dish_id"].isin(test_set),  "split"] = "test"

    return metadata
