"""
Evaluation & Model Comparison Script
=====================================
Loads the best checkpoint for each model and evaluates on the test set.
Outputs a comparison table and saves results to logs/comparison.csv.

Usage:
    python src/evaluate.py --dataset_root /path/to/nutrition5k
    python src/evaluate.py --dataset_root /path/to/nutrition5k --model vit   # single model
"""

import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch

from src.config import CONFIGS, CHECKPOINT_DIR, LOG_DIR
from src.utils import (
    set_seed, build_model, compute_metrics, format_metrics,
    load_checkpoint, count_parameters, get_logger,
)
from dataset.nutrition5k_dataset import build_dataloaders, TARGET_COLS, TARGET_UNITS


# ── Inference pass ────────────────────────────────────────────────────────────
@torch.inference_mode()
def run_inference(model, loader, device):
    model.eval()
    all_preds   = []
    all_targets = []
    for imgs, targets in loader:
        imgs = imgs.to(device)
        preds = model(imgs)
        all_preds.append(preds.cpu().float())
        all_targets.append(targets.float())
    return (
        torch.cat(all_preds).numpy(),
        torch.cat(all_targets).numpy(),
    )


# ── Evaluate one model ────────────────────────────────────────────────────────
def evaluate_model(model_name: str, dataset_root: str, device: torch.device, logger):
    cfg  = CONFIGS[model_name]
    ckpt = CHECKPOINT_DIR / model_name / f"{model_name}_best.pth"

    if not ckpt.exists():
        logger.warning(f"  Checkpoint not found: {ckpt}  — skipping {model_name}")
        return None

    # Data
    _, test_loader, _ = build_dataloaders(
        root_dir=dataset_root,
        img_size=cfg.img_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
    )

    # Model
    model = build_model(model_name, cfg).to(device)
    info  = load_checkpoint(model, ckpt, device)
    epoch = info.get("epoch", "?")
    n_params = count_parameters(model)

    logger.info(f"\n{'─'*55}")
    logger.info(f"  {model_name.upper()}  |  Checkpoint epoch: {epoch}  |  Params: {n_params:,}")
    logger.info(f"{'─'*55}")

    preds, targets = run_inference(model, test_loader, device)
    metrics = compute_metrics(preds, targets)

    logger.info(format_metrics(metrics))
    metrics["model"]    = model_name
    metrics["n_params"] = n_params
    metrics["epoch"]    = epoch

    # Per-model scatter & residual plots
    try:
        from visualization.plot_results import plot_scatter_and_residuals
        plot_scatter_and_residuals(preds, targets, model_name)
    except Exception as exc:
        logger.warning(f"Scatter/residual plots skipped for {model_name}: {exc}")

    return metrics


# ── Build comparison DataFrame ────────────────────────────────────────────────
def build_comparison_table(all_metrics: list) -> pd.DataFrame:
    rows = []
    for m in all_metrics:
        row = {"model": m["model"], "n_params": m["n_params"]}
        for col in TARGET_COLS:
            row[f"{col}_mae"]  = round(m[f"{col}_mae"],  3)
            row[f"{col}_pmae"] = round(m[f"{col}_pmae"], 2)
        row["mean_pmae"] = round(m["mean_pmae"], 2)
        rows.append(row)
    return pd.DataFrame(rows)


# ── Main ──────────────────────────────────────────────────────────────────────
def main(args):
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = get_logger("evaluate", LOG_DIR)

    dataset_root = args.dataset_root or str(PROJECT_ROOT / "dataset")
    model_names  = [args.model] if args.model else list(CONFIGS.keys())

    all_metrics = []
    for name in model_names:
        result = evaluate_model(name, dataset_root, device, logger)
        if result is not None:
            all_metrics.append(result)

    if not all_metrics:
        logger.error("No models evaluated. Train models first with src/train.py")
        return

    # ── Comparison table ──────────────────────────────────────────────────────
    table = build_comparison_table(all_metrics)
    logger.info("\n\n=== MODEL COMPARISON (Test Set) ===")
    logger.info("\nMean PMAE (lower is better):")
    summary = table[["model", "n_params", "mean_pmae"]].copy()
    summary["n_params"] = summary["n_params"].apply(lambda x: f"{x:,}")
    logger.info(summary.to_string(index=False))

    logger.info("\nDetailed per-nutrient PMAE (%):")
    pmae_cols = [f"{c}_pmae" for c in TARGET_COLS]
    logger.info(table[["model"] + pmae_cols].to_string(index=False))

    # ── Save results ──────────────────────────────────────────────────────────
    out_csv = LOG_DIR / "comparison.csv"
    table.to_csv(out_csv, index=False)
    logger.info(f"\nResults saved to {out_csv}")

    # ── Trigger visualization ─────────────────────────────────────────────────
    try:
        from visualization.plot_results import plot_comparison, plot_heatmap, plot_params
        plot_comparison(table)
        plot_heatmap(table)
        plot_params(table)
        logger.info("Comparison plots saved to visualization/")
    except Exception as exc:
        logger.warning(f"Comparison visualisation skipped: {exc}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate and compare nutrition models.")
    parser.add_argument("--dataset_root", type=str, default=None)
    parser.add_argument("--model", type=str, default=None,
                        choices=["simple_cnn", "mobilenetv2", "vit"],
                        help="Evaluate a single model (default: all).")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
