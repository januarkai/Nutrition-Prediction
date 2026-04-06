"""
Exploratory Data Analysis (EDA)
================================
Run this BEFORE training to understand the Nutrition5k dataset.

Usage:
    python src/eda.py --dataset_root /path/to/nutrition5k

Outputs (saved to visualization/eda/):
    01_target_distributions.png  — histograms w/ KDE per nutrient, train vs test
    02_correlations.png          — Pearson correlation heatmap of the 5 targets
    03_boxplots.png              — box plots showing outlier spread per split
    04_scatter_matrix.png        — pairplot of all 5 targets
    05_sample_images.png         — 12 random food images from the training split
    06_split_sizes.png           — sample counts + pie chart per split
    07_calorie_analysis.png      — calories vs macro scatter coloured by mass
    summary_stats.csv            — descriptive statistics table (mean/std/min/max/skew)

All logs → logs/eda/eda.log
"""

import sys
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
import matplotlib.ticker as mticker
import seaborn as sns
from PIL import Image

from src.config import VIS_DIR, LOG_DIR, TARGET_COLS, TARGET_UNITS
from src.utils import get_logger
from dataset.nutrition5k_dataset import load_metadata

# ── Output directory ──────────────────────────────────────────────────────────
EDA_DIR = VIS_DIR / "eda"
EDA_DIR.mkdir(parents=True, exist_ok=True)

# ── Shared style constants ────────────────────────────────────────────────────
SPLIT_COLORS = {"train": "#457B9D", "test": "#E76F51", "unknown": "#999999"}
NUTRIENT_COLORS = ["#E63946", "#457B9D", "#2A9D8F", "#E9C46A", "#F4A261"]
NUTRIENT_SHORT  = ["Calories", "Mass", "Fat", "Carbs", "Protein"]
NUTRIENT_LABELS = {
    "total_calories": "Total Calories (kcal)",
    "total_mass":     "Total Mass (g)",
    "total_fat":      "Total Fat (g)",
    "total_carb":     "Total Carbohydrates (g)",
    "total_protein":  "Total Protein (g)",
}


def _apply_style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")


# ── 1. Target distributions ───────────────────────────────────────────────────
def plot_target_distributions(metadata: pd.DataFrame, logger):
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    fig.suptitle(
        "Nutrition5k — Target Value Distributions (Train vs Test)",
        fontsize=14, fontweight="bold", y=1.01,
    )

    for idx, (col, unit) in enumerate(zip(TARGET_COLS, TARGET_UNITS)):
        ax = axes[idx // 3, idx % 3]
        for split in ("train", "test"):
            data = metadata[metadata["split"] == split][col].dropna()
            if len(data) == 0:
                continue
            ax.hist(
                data, bins=45, alpha=0.50,
                label=f"{split} (n={len(data):,})",
                color=SPLIT_COLORS[split], edgecolor="none", density=True,
            )
            ax.axvline(data.mean(), color=SPLIT_COLORS[split],
                       linestyle="--", linewidth=1.3, alpha=0.9)

        all_data = metadata[col].dropna()
        q1, q3 = all_data.quantile(0.25), all_data.quantile(0.75)
        stats_text = (
            f"μ = {all_data.mean():.1f}  σ = {all_data.std():.1f}\n"
            f"med = {all_data.median():.1f}  IQR = {q3-q1:.1f}\n"
            f"[{all_data.min():.0f} – {all_data.max():.0f}]"
        )
        ax.text(
            0.97, 0.97, stats_text,
            transform=ax.transAxes, fontsize=8, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.80),
        )
        ax.set_title(NUTRIENT_LABELS[col], fontsize=10)
        ax.set_xlabel(f"Value ({unit})", fontsize=9)
        ax.set_ylabel("Density", fontsize=9)
        ax.legend(fontsize=8, frameon=False)
        _apply_style(ax)

    axes[1, 2].set_visible(False)   # hide 6th empty panel
    plt.tight_layout()
    out = EDA_DIR / "01_target_distributions.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved: {out}")


# ── 2. Correlation heatmap ────────────────────────────────────────────────────
def plot_correlations(metadata: pd.DataFrame, logger):
    corr = metadata[TARGET_COLS].corr()
    short = [NUTRIENT_LABELS[c].replace(" (", "\n(") for c in TARGET_COLS]

    fig, ax = plt.subplots(figsize=(8, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)   # mask upper triangle
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdYlGn", center=0,
        vmin=-1, vmax=1, ax=ax, square=True, linewidths=0.6,
        mask=mask,
        cbar_kws={"shrink": 0.75, "label": "Pearson r"},
        xticklabels=short, yticklabels=short,
        annot_kws={"size": 10},
    )
    # Show diagonal as 1.0
    for i in range(len(TARGET_COLS)):
        ax.text(i + 0.5, i + 0.5, "1.00", ha="center", va="center",
                fontsize=10, fontweight="bold")

    ax.set_title("Correlation Matrix of Nutritional Targets", fontsize=12, pad=14)
    plt.tight_layout()
    out = EDA_DIR / "02_correlations.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved: {out}")


# ── 3. Box plots (outlier analysis) ──────────────────────────────────────────
def plot_boxplots(metadata: pd.DataFrame, logger):
    fig, axes = plt.subplots(1, len(TARGET_COLS), figsize=(18, 5))
    fig.suptitle(
        "Nutrition5k — Outlier Analysis: Box Plots per Nutrient",
        fontsize=13, fontweight="bold",
    )

    for ax, col, unit in zip(axes, TARGET_COLS, TARGET_UNITS):
        data_by_split = [
            metadata[metadata["split"] == s][col].dropna().values
            for s in ("train", "test")
        ]
        labels = [
            f"Train\n(n={len(data_by_split[0]):,})",
            f"Test\n(n={len(data_by_split[1]):,})",
        ]
        bp = ax.boxplot(
            data_by_split, labels=labels, patch_artist=True,
            medianprops=dict(color="black", linewidth=2),
            flierprops=dict(marker=".", alpha=0.25, markersize=4, color="grey"),
            whiskerprops=dict(linewidth=1.2), capprops=dict(linewidth=1.2),
        )
        for patch, color in zip(bp["boxes"], [SPLIT_COLORS["train"], SPLIT_COLORS["test"]]):
            patch.set_facecolor(color)
            patch.set_alpha(0.65)

        title = NUTRIENT_LABELS[col].replace("Total ", "").split(" (")[0]
        ax.set_title(f"{title}\n({unit})", fontsize=9)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    out = EDA_DIR / "03_boxplots.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved: {out}")


# ── 4. Scatter matrix (pairplot) ──────────────────────────────────────────────
def plot_scatter_matrix(metadata: pd.DataFrame, logger):
    subset = metadata[TARGET_COLS + ["split"]].dropna()
    # Sample to keep it responsive (seaborn pairplot is slow on large N)
    if len(subset) > 1500:
        subset = subset.sample(1500, random_state=42)

    # Rename columns for cleaner axis labels
    rename = {c: s for c, s in zip(TARGET_COLS, NUTRIENT_SHORT)}
    subset = subset.rename(columns=rename)

    palette = {s: SPLIT_COLORS[s] for s in subset["split"].unique()}
    g = sns.pairplot(
        subset,
        vars=NUTRIENT_SHORT,
        hue="split",
        palette=palette,
        plot_kws=dict(alpha=0.25, s=6, linewidth=0),
        diag_kws=dict(fill=True, alpha=0.45),
        height=1.8,
        aspect=1.0,
    )
    g.figure.suptitle(
        "Nutrition5k — Scatter Matrix of Nutritional Targets (sampled)",
        y=1.02, fontsize=12, fontweight="bold",
    )

    out = EDA_DIR / "04_scatter_matrix.png"
    g.savefig(out, dpi=130, bbox_inches="tight")
    plt.close("all")
    logger.info(f"  Saved: {out}")


# ── 5. Sample image grid ──────────────────────────────────────────────────────
def plot_sample_images(dataset_root: Path, metadata: pd.DataFrame, logger, n: int = 12):
    imagery_dir = dataset_root / "imagery" / "realsense_overhead"
    if not imagery_dir.exists():
        logger.warning(f"  Imagery directory not found: {imagery_dir} — skipping image grid.")
        return

    train_ids = metadata[metadata["split"] == "train"]["dish_id"].tolist()
    rng = np.random.default_rng(42)
    candidates = rng.choice(train_ids, size=min(n * 3, len(train_ids)), replace=False)

    images, labels = [], []
    for dish_id in candidates:
        if len(images) >= n:
            break
        dish_dir = imagery_dir / dish_id
        for fname in ("rgb.png", "rgb.jpg", "0.jpg", "0.png"):
            p = dish_dir / fname
            if p.exists():
                try:
                    img = Image.open(p).convert("RGB").resize((224, 224))
                    row = metadata[metadata["dish_id"] == dish_id].iloc[0]
                    label = (
                        f"{row['total_calories']:.0f} kcal\n"
                        f"mass={row['total_mass']:.0f}g\n"
                        f"fat={row['total_fat']:.1f}g  carb={row['total_carb']:.1f}g\n"
                        f"pro={row['total_protein']:.1f}g"
                    )
                    images.append(img)
                    labels.append(label)
                except Exception:
                    pass
                break

    if not images:
        logger.warning("  No images found for sample grid.")
        return

    cols = 4
    rows = (len(images) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.6, rows * 4.0))
    fig.suptitle(
        "Nutrition5k — Sample Food Images  (Training Split, random selection)",
        fontsize=13, fontweight="bold",
    )
    axes_flat = np.array(axes).flatten()
    for ax, img, lbl in zip(axes_flat, images, labels):
        ax.imshow(img)
        ax.set_title(lbl, fontsize=7.5, loc="left", pad=3)
        ax.axis("off")
    for ax in axes_flat[len(images):]:
        ax.axis("off")

    plt.tight_layout()
    out = EDA_DIR / "05_sample_images.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved: {out}")


# ── 6. Split sizes ────────────────────────────────────────────────────────────
def plot_split_sizes(metadata: pd.DataFrame, logger):
    counts = (
        metadata.groupby("split").size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.suptitle(
        "Nutrition5k — Dataset Split Sizes",
        fontsize=13, fontweight="bold",
    )

    # Bar chart
    ax = axes[0]
    for _, row in counts.iterrows():
        bar = ax.bar(
            row["split"], row["count"],
            color=SPLIT_COLORS.get(row["split"], "#888"),
            edgecolor="white", linewidth=0.8, width=0.5,
        )
    for _, row in counts.iterrows():
        ax.text(
            row["split"], row["count"] + 8, f"{row['count']:,}",
            ha="center", va="bottom", fontsize=11, fontweight="bold",
        )
    ax.set_ylabel("Number of Dishes")
    ax.set_title("Sample Count per Split")
    ax.spines[["top", "right"]].set_visible(False)

    # Pie chart
    ax = axes[1]
    sizes  = counts.set_index("split")["count"]
    labels = [f"{k}\n({v:,} dishes)" for k, v in sizes.items()]
    colors = [SPLIT_COLORS.get(k, "#888") for k in sizes.index]
    ax.pie(
        sizes.values, labels=labels, colors=colors,
        autopct="%1.1f%%", startangle=90,
        textprops={"fontsize": 10},
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    ax.set_title("Split Proportions")

    plt.tight_layout()
    out = EDA_DIR / "06_split_sizes.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved: {out}")


# ── 7. Calorie composition analysis ──────────────────────────────────────────
def plot_calorie_analysis(metadata: pd.DataFrame, logger):
    train = metadata[metadata["split"] == "train"].dropna(subset=TARGET_COLS)

    macro_cols   = ["total_fat", "total_carb", "total_protein"]
    macro_labels = ["Fat (g)", "Carbohydrates (g)", "Protein (g)"]
    cmaps        = ["YlOrBr", "Blues", "Greens"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "Nutrition5k — Caloric Composition Analysis  (Training Set)",
        fontsize=13, fontweight="bold",
    )

    for ax, col, label, cmap in zip(axes, macro_cols, macro_labels, cmaps):
        sc = ax.scatter(
            train[col], train["total_calories"],
            c=train["total_mass"], cmap=cmap,
            alpha=0.35, s=8, linewidths=0,
        )
        cbar = plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
        cbar.set_label("Total Mass (g)", fontsize=8)

        r = float(np.corrcoef(train[col], train["total_calories"])[0, 1])
        ax.text(
            0.05, 0.95, f"r = {r:.3f}",
            transform=ax.transAxes, fontsize=10, va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.80),
        )
        ax.set_xlabel(label, fontsize=10)
        ax.set_ylabel("Calories (kcal)", fontsize=10)
        macro_name = label.split(" ")[0]
        ax.set_title(f"Calories vs {macro_name}", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    out = EDA_DIR / "07_calorie_analysis.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved: {out}")


# ── Summary stats CSV ─────────────────────────────────────────────────────────
def save_summary_stats(metadata: pd.DataFrame, logger):
    records = []
    for split in ("train", "test", "all"):
        d = metadata if split == "all" else metadata[metadata["split"] == split]
        for col, unit in zip(TARGET_COLS, TARGET_UNITS):
            s = d[col].dropna()
            if len(s) == 0:
                continue
            records.append({
                "split":   split,
                "target":  col,
                "unit":    unit,
                "count":   len(s),
                "mean":    round(float(s.mean()),              2),
                "std":     round(float(s.std()),               2),
                "min":     round(float(s.min()),               2),
                "q25":     round(float(s.quantile(0.25)),      2),
                "median":  round(float(s.median()),            2),
                "q75":     round(float(s.quantile(0.75)),      2),
                "max":     round(float(s.max()),               2),
                "skew":    round(float(s.skew()),              4),
                "kurtosis":round(float(s.kurtosis()),          4),
            })

    df_stats = pd.DataFrame(records)
    out_csv = EDA_DIR / "summary_stats.csv"
    df_stats.to_csv(out_csv, index=False)

    logger.info("\n=== Dataset Statistics Summary ===")
    for split in ("train", "test"):
        rows = df_stats[df_stats["split"] == split]
        if len(rows) == 0:
            continue
        n = rows.iloc[0]["count"]
        logger.info(f"\n  [{split.upper()}]  n = {n:,}")
        for _, row in rows.iterrows():
            logger.info(
                f"    {row['target']:<22}  "
                f"mean={row['mean']:8.1f}  ±{row['std']:7.1f}  "
                f"[{row['min']:.0f} – {row['max']:.0f}]"
            )
    logger.info(f"\n  Full stats → {out_csv}")


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="EDA for Nutrition5k dataset")
    parser.add_argument(
        "--dataset_root", type=str, default=str(PROJECT_ROOT / "dataset"),
        help="Path to the Nutrition5k dataset root directory.",
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    (LOG_DIR / "eda").mkdir(parents=True, exist_ok=True)
    logger = get_logger("eda", LOG_DIR / "eda")

    logger.info(f"Dataset root : {dataset_root}")
    logger.info(f"Output dir   : {EDA_DIR}")

    logger.info("\nLoading metadata...")
    metadata = load_metadata(str(dataset_root))
    logger.info(f"Total dishes after dropna : {len(metadata):,}")

    logger.info("\n[1/7] Target distributions...")
    plot_target_distributions(metadata, logger)

    logger.info("[2/7] Correlation heatmap...")
    plot_correlations(metadata, logger)

    logger.info("[3/7] Box plots...")
    plot_boxplots(metadata, logger)

    logger.info("[4/7] Scatter matrix (pairplot)...")
    plot_scatter_matrix(metadata, logger)

    logger.info("[5/7] Sample image grid...")
    plot_sample_images(dataset_root, metadata, logger)

    logger.info("[6/7] Split size chart...")
    plot_split_sizes(metadata, logger)

    logger.info("[7/7] Calorie composition analysis...")
    plot_calorie_analysis(metadata, logger)

    logger.info("Summary stats CSV...")
    save_summary_stats(metadata, logger)

    logger.info(f"\nEDA complete. All outputs saved to {EDA_DIR}")


if __name__ == "__main__":
    main()
