"""
Visualization utilities
========================
Plots training curves and model comparison charts.

Usage (standalone):
    python visualization/plot_results.py --csv logs/comparison.csv
"""

import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe for servers
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import VIS_DIR, TARGET_COLS

VIS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_COLORS = {
    "simple_cnn":  "#4C72B0",
    "mobilenetv2": "#DD8452",
    "vit":         "#55A868",
}
MODEL_LABELS = {
    "simple_cnn":  "Simple CNN",
    "mobilenetv2": "MobileNetV2\n(Transfer Learning)",
    "vit":         "ViT-B/16\n(Reference 3)",
}
NUTRIENT_LABELS = {
    "total_calories": "Calories\n(kcal)",
    "total_mass":     "Mass\n(g)",
    "total_fat":      "Fat\n(g)",
    "total_carb":     "Carbohydrates\n(g)",
    "total_protein":  "Protein\n(g)",
}


# ── Grouped bar: PMAE per nutrient per model ──────────────────────────────────
def plot_comparison(table: pd.DataFrame, save: bool = True):
    models   = table["model"].tolist()
    n_models = len(models)
    n_nutr   = len(TARGET_COLS)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Model Comparison on Nutrition5k (Test Set)", fontsize=14, fontweight="bold")

    # ── Left: mean PMAE bar chart ─────────────────────────────────────────────
    ax = axes[0]
    colors = [MODEL_COLORS.get(m, "#888") for m in models]
    labels = [MODEL_LABELS.get(m, m) for m in models]
    bars   = ax.bar(labels, table["mean_pmae"].tolist(), color=colors, edgecolor="white",
                    linewidth=0.8, width=0.5)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.1f}%",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylabel("Mean PMAE (%)", fontsize=11)
    ax.set_title("Overall Accuracy (Mean PMAE ↓)", fontsize=11)
    ax.set_ylim(0, table["mean_pmae"].max() * 1.25)
    ax.spines[["top", "right"]].set_visible(False)

    # ── Right: per-nutrient grouped bar ──────────────────────────────────────
    ax = axes[1]
    x       = np.arange(n_nutr)
    width   = 0.25 if n_models == 3 else 0.8 / n_models
    offsets = np.linspace(-(n_models - 1) * width / 2, (n_models - 1) * width / 2, n_models)

    for i, (model, offset) in enumerate(zip(models, offsets)):
        pmae_vals = [table.loc[table["model"] == model, f"{c}_pmae"].values[0]
                     for c in TARGET_COLS]
        ax.bar(x + offset, pmae_vals,
               width=width,
               color=MODEL_COLORS.get(model, "#888"),
               label=MODEL_LABELS.get(model, model),
               edgecolor="white",
               linewidth=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels([NUTRIENT_LABELS.get(c, c) for c in TARGET_COLS], fontsize=9)
    ax.set_ylabel("PMAE (%)", fontsize=11)
    ax.set_title("Per-Nutrient PMAE ↓", fontsize=11)
    ax.legend(fontsize=9, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    if save:
        out = VIS_DIR / "model_comparison.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Saved: {out}")
    else:
        plt.show()
    plt.close(fig)


# ── Heatmap: per-nutrient PMAE across models ──────────────────────────────────
def plot_heatmap(table: pd.DataFrame, save: bool = True):
    pmae_cols = [f"{c}_pmae" for c in TARGET_COLS]
    heat_data = table.set_index("model")[pmae_cols].copy()
    heat_data.columns = [NUTRIENT_LABELS.get(c.replace("_pmae", ""), c) for c in pmae_cols]
    heat_data.index   = [MODEL_LABELS.get(m, m) for m in heat_data.index]

    fig, ax = plt.subplots(figsize=(10, max(3, len(table) * 1.2)))
    sns.heatmap(
        heat_data,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "PMAE (%)"},
    )
    ax.set_title("Per-Nutrient PMAE (%) — lower is better", fontsize=12, pad=12)
    ax.set_ylabel("")
    plt.tight_layout()
    if save:
        out = VIS_DIR / "pmae_heatmap.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Saved: {out}")
    else:
        plt.show()
    plt.close(fig)


# ── Parameter count bar ───────────────────────────────────────────────────────
def plot_params(table: pd.DataFrame, save: bool = True):
    models = table["model"].tolist()
    labels = [MODEL_LABELS.get(m, m) for m in models]
    params = (table["n_params"] / 1e6).tolist()   # millions
    colors = [MODEL_COLORS.get(m, "#888") for m in models]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, params, color=colors, edgecolor="white", linewidth=0.8, width=0.4)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}M",
                ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Trainable Parameters (M)", fontsize=11)
    ax.set_title("Model Size Comparison", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    if save:
        out = VIS_DIR / "param_count.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Saved: {out}")
    else:
        plt.show()
    plt.close(fig)


# ── Scatter & residual plots (per-model evaluation) ──────────────────────────
_NUTRIENT_SHORT = ["Calories", "Mass", "Fat", "Carbs", "Protein"]
_NUTRIENT_COLORS = ["#E63946", "#457B9D", "#2A9D8F", "#E9C46A", "#F4A261"]


def _scatter_grid(preds: np.ndarray, targets: np.ndarray, model_name: str, out_dir: Path):
    """2×3 grid: predicted vs true per nutrient with identity line & R² annotation."""
    from scipy.stats import pearsonr
    ncols, nrows = 3, 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5, nrows * 4.5))
    fig.suptitle(
        f"{MODEL_LABELS.get(model_name, model_name)} — Predicted vs True  (Test Set)",
        fontsize=13, fontweight="bold",
    )
    axes_flat = axes.flatten()
    for i, (col, short, color) in enumerate(zip(TARGET_COLS, _NUTRIENT_SHORT, _NUTRIENT_COLORS)):
        ax = axes_flat[i]
        p, t = preds[:, i], targets[:, i]
        ax.scatter(t, p, alpha=0.25, s=6, color=color, linewidths=0, rasterized=True)
        lo = min(t.min(), p.min())
        hi = max(t.max(), p.max())
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.2, label="Ideal")
        r, _ = pearsonr(t, p)
        mae  = float(np.mean(np.abs(p - t)))
        ax.text(
            0.05, 0.95,
            f"R = {r:.3f}\nR² = {r**2:.3f}\nMAE = {mae:.2f}",
            transform=ax.transAxes, fontsize=8, va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
        )
        nutrient_label = NUTRIENT_LABELS.get(col, col).replace("\n", " ")
        ax.set_title(short, fontsize=10)
        ax.set_xlabel(f"True  ({nutrient_label.split('(')[-1].rstrip(')')})", fontsize=9)
        ax.set_ylabel("Predicted", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    axes_flat[-1].set_visible(False)   # 6th panel hidden
    plt.tight_layout()
    out = out_dir / "scatter_per_target.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def _residual_grid(preds: np.ndarray, targets: np.ndarray, model_name: str, out_dir: Path):
    """1×5 residual (pred−true) histograms with mean/std annotations."""
    fig, axes = plt.subplots(1, len(TARGET_COLS), figsize=(len(TARGET_COLS) * 3.8, 4.5))
    fig.suptitle(
        f"{MODEL_LABELS.get(model_name, model_name)} — Residuals  (Pred − True)",
        fontsize=12, fontweight="bold",
    )
    for ax, col, short, color in zip(axes, TARGET_COLS, _NUTRIENT_SHORT, _NUTRIENT_COLORS):
        residuals = preds[:, TARGET_COLS.index(col)] - targets[:, TARGET_COLS.index(col)]
        ax.hist(residuals, bins=40, color=color, alpha=0.70, edgecolor="none")
        ax.axvline(0,                  color="black",  linestyle="--", linewidth=1.5)
        ax.axvline(residuals.mean(),   color="#9B2226", linestyle="-",  linewidth=1.3,
                   label=f"μ={residuals.mean():.2f}")
        ax.text(
            0.97, 0.97,
            f"μ = {residuals.mean():.2f}\nσ = {residuals.std():.2f}",
            transform=ax.transAxes, fontsize=8, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
        )
        ax.set_title(short, fontsize=10)
        ax.set_xlabel("Pred − True", fontsize=9)
        ax.set_ylabel("Count" if TARGET_COLS.index(col) == 0 else "", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    out = out_dir / "residuals.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_scatter_and_residuals(
    preds: np.ndarray,
    targets: np.ndarray,
    model_name: str,
    save: bool = True,
):
    """
    Generate scatter (pred vs true) and residual histogram plots for one model.

    Parameters
    ----------
    preds, targets : np.ndarray of shape (N, 5)
    model_name     : str  — used for titles and output sub-directory
    save           : bool — if False, plt.show() instead
    """
    out_dir = VIS_DIR / "evaluation" / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    scatter_path  = _scatter_grid(preds, targets, model_name, out_dir)
    residual_path = _residual_grid(preds, targets, model_name, out_dir)
    if save:
        print(f"[evaluate] Scatter plot  → {scatter_path}")
        print(f"[evaluate] Residual plot → {residual_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=str(PROJECT_ROOT / "logs" / "comparison.csv"))
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"CSV not found: {csv_path}. Run src/evaluate.py first.")
        return

    table = pd.read_csv(csv_path)
    plot_comparison(table)
    plot_heatmap(table)
    plot_params(table)
    print("All plots saved to visualization/")


if __name__ == "__main__":
    main()
