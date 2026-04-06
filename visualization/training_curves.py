"""
Training Visualisation
=======================
Read a per-epoch CSV log produced by src/train.py and generate publication-
quality plots for loss, PMAE metrics, and learning rate.

Standalone usage:
    python visualization/training_curves.py \
        --model_name simple_cnn \
        --log_csv    logs/simple_cnn/training_log.csv

Programmatic usage (called from train.py):
    from visualization.training_curves import save_all_training_plots
    save_all_training_plots("simple_cnn", Path("logs/simple_cnn/training_log.csv"))

Outputs saved to  visualization/training/<model_name>/:
    loss_curves.png       — train + validation loss, best-epoch marker
    pmae_curves.png       — mean PMAE + per-nutrient PMAE subplots
    lr_curve.png          — learning-rate schedule (log scale)
    training_summary.png  — 2×2 combined dashboard figure
"""

import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from src.config import VIS_DIR, TARGET_COLS

# ── Constants ─────────────────────────────────────────────────────────────────
NUTRIENT_SHORT = ["Calories", "Mass", "Fat", "Carbs", "Protein"]
NUTRIENT_COLORS = ["#E63946", "#457B9D", "#2A9D8F", "#E9C46A", "#F4A261"]
PMAE_COLS = [f"{c}_pmae" for c in TARGET_COLS]


def _out_dir(model_name: str) -> Path:
    d = VIS_DIR / "training" / model_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _apply_style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, alpha=0.25, linestyle="--")


def _best_epoch(df: pd.DataFrame) -> int:
    """Return 0-based index of the epoch with lowest val mean PMAE."""
    if "mean_pmae" not in df.columns:
        return int(df["val_loss"].idxmin())
    return int(df["mean_pmae"].idxmin())


# ── 1. Loss curves ─────────────────────────────────────────────────────────────
def plot_loss_curves(model_name: str, df: pd.DataFrame, out_dir: Path) -> Path:
    epochs = df["epoch"].values

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, df["train_loss"], label="Train Loss",
            color="#457B9D", linewidth=2.0)
    ax.plot(epochs, df["val_loss"],   label="Val Loss",
            color="#E76F51", linewidth=2.0)

    best_idx = _best_epoch(df)
    ax.axvline(epochs[best_idx], color="#2A9D8F", linestyle="--",
               linewidth=1.4, alpha=0.9, label=f"Best epoch ({epochs[best_idx]})")
    ax.scatter([epochs[best_idx]], [df["val_loss"].iloc[best_idx]],
               zorder=5, color="#2A9D8F", s=60)

    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Loss (MSE)", fontsize=11)
    ax.set_title(f"{model_name} — Training & Validation Loss", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, frameon=False)
    _apply_style(ax)

    plt.tight_layout()
    out = out_dir / "loss_curves.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── 2. PMAE curves ─────────────────────────────────────────────────────────────
def plot_pmae_curves(model_name: str, df: pd.DataFrame, out_dir: Path) -> Path:
    epochs = df["epoch"].values
    available_pmae = [c for c in PMAE_COLS if c in df.columns]

    n_sub = len(available_pmae) + 1   # +1 for mean
    ncols = min(3, n_sub)
    nrows = (n_sub + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5, nrows * 3.8))
    axes_flat = np.array(axes).flatten()
    fig.suptitle(
        f"{model_name} — PMAE per Epoch",
        fontsize=13, fontweight="bold",
    )

    best_idx = _best_epoch(df)

    # Mean PMAE in first panel
    ax = axes_flat[0]
    if "mean_pmae" in df.columns:
        ax.plot(epochs, df["mean_pmae"], color="#333", linewidth=2.0, label="Mean PMAE")
        ax.scatter([epochs[best_idx]], [df["mean_pmae"].iloc[best_idx]],
                   zorder=5, color="#2A9D8F", s=60,
                   label=f"Best = {df['mean_pmae'].iloc[best_idx]:.2f}%")
    ax.axvline(epochs[best_idx], color="#2A9D8F", linestyle="--", linewidth=1)
    ax.set_title("All Nutrients (Mean PMAE)", fontsize=9)
    ax.set_xlabel("Epoch"); ax.set_ylabel("PMAE (%)")
    ax.legend(fontsize=8, frameon=False)
    _apply_style(ax)

    for i, (pmae_col, short, color) in enumerate(
        zip(available_pmae, NUTRIENT_SHORT, NUTRIENT_COLORS), start=1
    ):
        ax = axes_flat[i]
        ax.plot(epochs, df[pmae_col], color=color, linewidth=1.8)
        ax.axvline(epochs[best_idx], color="grey", linestyle="--", linewidth=0.9)
        best_val = df[pmae_col].iloc[best_idx]
        ax.scatter([epochs[best_idx]], [best_val], color=color, s=50, zorder=5,
                   label=f"Best = {best_val:.2f}%")
        ax.set_title(short, fontsize=9)
        ax.set_xlabel("Epoch"); ax.set_ylabel("PMAE (%)")
        ax.legend(fontsize=7, frameon=False)
        _apply_style(ax)

    for ax in axes_flat[n_sub:]:
        ax.set_visible(False)

    plt.tight_layout()
    out = out_dir / "pmae_curves.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── 3. LR curve ───────────────────────────────────────────────────────────────
def plot_lr_curve(model_name: str, df: pd.DataFrame, out_dir: Path) -> Path:
    epochs = df["epoch"].values
    if "lr" not in df.columns:
        return None

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.semilogy(epochs, df["lr"], color="#9B2226", linewidth=2.0)
    ax.fill_between(epochs, df["lr"], alpha=0.15, color="#9B2226")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Learning Rate (log scale)", fontsize=11)
    ax.set_title(f"{model_name} — Learning Rate Schedule", fontsize=12, fontweight="bold")
    _apply_style(ax)
    ax.grid(True, which="both", alpha=0.2, linestyle="--")

    plt.tight_layout()
    out = out_dir / "lr_curve.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── 4. Summary dashboard (2×2) ────────────────────────────────────────────────
def plot_training_summary(model_name: str, df: pd.DataFrame, out_dir: Path) -> Path:
    epochs = df["epoch"].values
    best_idx = _best_epoch(df)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        f"{model_name} — Training Summary Dashboard",
        fontsize=14, fontweight="bold",
    )

    # ── top-left: loss ────────────────────────────────────────────────────────
    ax = axes[0, 0]
    ax.plot(epochs, df["train_loss"], label="Train Loss", color="#457B9D", lw=2)
    ax.plot(epochs, df["val_loss"],   label="Val Loss",   color="#E76F51", lw=2)
    ax.axvline(epochs[best_idx], color="#2A9D8F", linestyle="--", lw=1.4)
    ax.set_title("Loss", fontsize=10); ax.set_xlabel("Epoch"); ax.set_ylabel("MSE")
    ax.legend(fontsize=8, frameon=False)
    _apply_style(ax)

    # ── top-right: mean PMAE ──────────────────────────────────────────────────
    ax = axes[0, 1]
    if "mean_pmae" in df.columns:
        ax.plot(epochs, df["mean_pmae"], color="#333", lw=2, label="Mean PMAE")
        ax.scatter([epochs[best_idx]], [df["mean_pmae"].iloc[best_idx]],
                   color="#2A9D8F", s=60, zorder=5,
                   label=f"Best={df['mean_pmae'].iloc[best_idx]:.2f}%")
    ax.axvline(epochs[best_idx], color="#2A9D8F", linestyle="--", lw=1)
    ax.set_title("Mean PMAE (%)", fontsize=10); ax.set_xlabel("Epoch"); ax.set_ylabel("PMAE (%)")
    ax.legend(fontsize=8, frameon=False)
    _apply_style(ax)

    # ── bottom-left: per-nutrient PMAE ───────────────────────────────────────
    ax = axes[1, 0]
    available_pmae = [c for c in PMAE_COLS if c in df.columns]
    for col, short, color in zip(available_pmae, NUTRIENT_SHORT, NUTRIENT_COLORS):
        ax.plot(epochs, df[col], color=color, lw=1.5, label=short, alpha=0.85)
    ax.axvline(epochs[best_idx], color="grey", linestyle="--", lw=1)
    ax.set_title("Per-nutrient PMAE", fontsize=10); ax.set_xlabel("Epoch"); ax.set_ylabel("PMAE (%)")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    _apply_style(ax)

    # ── bottom-right: LR or elapsed time ─────────────────────────────────────
    ax = axes[1, 1]
    if "lr" in df.columns:
        ax.semilogy(epochs, df["lr"], color="#9B2226", lw=2)
        ax.fill_between(epochs, df["lr"], alpha=0.12, color="#9B2226")
        ax.set_title("Learning Rate", fontsize=10)
        ax.set_xlabel("Epoch"); ax.set_ylabel("LR (log scale)")
        ax.grid(True, which="both", alpha=0.2, linestyle="--")
    elif "elapsed_s" in df.columns:
        ax.bar(epochs, df["elapsed_s"], color="#457B9D", alpha=0.7, width=0.7)
        ax.set_title("Time per epoch (s)", fontsize=10)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Seconds")
    ax.spines[["top", "right"]].set_visible(False)

    # Summary text box
    if "mean_pmae" in df.columns:
        total_s = df["elapsed_s"].sum() if "elapsed_s" in df.columns else 0.0
        best_pmae = df["mean_pmae"].min()
        best_ep   = int(df.loc[df["mean_pmae"].idxmin(), "epoch"])
        info = (
            f"Best PMAE : {best_pmae:.2f}%  (epoch {best_ep})\n"
            f"Total epochs : {len(df)}\n"
            f"Train time : {total_s/60:.1f} min"
        )
        fig.text(
            0.99, 0.01, info, ha="right", va="bottom", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#f0f0f0", alpha=0.9),
        )

    plt.tight_layout()
    out = out_dir / "training_summary.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Main export ───────────────────────────────────────────────────────────────
def save_all_training_plots(model_name: str, log_csv):
    """
    Generate all training plots from a per-epoch CSV log.

    Parameters
    ----------
    model_name : str   — used for titles and output sub-directory name
    log_csv    : str | Path — path to the per-epoch CSV produced by train.py
    """
    log_csv = Path(log_csv)
    if not log_csv.exists():
        print(f"[training_curves] CSV not found: {log_csv} — skipping plots.")
        return

    df = pd.read_csv(log_csv)
    if df.empty:
        print("[training_curves] CSV is empty — skipping plots.")
        return

    out_dir = _out_dir(model_name)
    plot_loss_curves(model_name, df, out_dir)
    plot_pmae_curves(model_name, df, out_dir)
    plot_lr_curve(model_name, df, out_dir)
    plot_training_summary(model_name, df, out_dir)
    print(f"[training_curves] Plots saved to {out_dir}")


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Generate training visualisation from CSV log")
    parser.add_argument("--model_name", type=str, required=True, help="Model name (for titles)")
    parser.add_argument("--log_csv",    type=str, required=True, help="Path to training_log.csv")
    args = parser.parse_args()
    save_all_training_plots(args.model_name, args.log_csv)


if __name__ == "__main__":
    main()
