"""
Training Script
===============
Trains a single model on Nutrition5k.

Usage:
    python src/train.py --model simple_cnn   --dataset_root /path/to/nutrition5k
    python src/train.py --model mobilenetv2  --dataset_root /path/to/nutrition5k
    python src/train.py --model vit          --dataset_root /path/to/nutrition5k

Optional flags:
    --epochs 60
    --batch_size 32
    --lr 1e-4
    --no_amp            # disable automatic mixed precision
    --seed 42
"""

import sys
import os
import csv
import argparse
import time
from pathlib import Path

# ── Make project root importable ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from src.config import CONFIGS, CHECKPOINT_DIR, LOG_DIR
from src.utils import (
    set_seed, build_model, compute_metrics, format_metrics,
    save_checkpoint, count_parameters, get_logger,
)
from dataset.nutrition5k_dataset import build_dataloaders, TARGET_COLS


# ── Multi-task L1 loss ────────────────────────────────────────────────────────
def multitask_loss(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Sum of per-task L1 (MAE) losses."""
    return sum(
        nn.functional.l1_loss(preds[:, i], targets[:, i])
        for i in range(targets.shape[1])
    )


# ── One epoch of training ─────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, scaler, device, use_amp):
    model.train()
    running_loss = 0.0
    for imgs, targets in loader:
        imgs, targets = imgs.to(device), targets.to(device)
        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, enabled=use_amp):
            preds = model(imgs)
            loss  = multitask_loss(preds, targets)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scaler.step(optimizer)
        scaler.update()
        running_loss += loss.item() * imgs.size(0)
    return running_loss / len(loader.dataset)


# ── One epoch of validation / evaluation ─────────────────────────────────────
@torch.inference_mode()
def evaluate(model, loader, device, use_amp):
    model.eval()
    all_preds   = []
    all_targets = []
    running_loss = 0.0
    for imgs, targets in loader:
        imgs, targets = imgs.to(device), targets.to(device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            preds = model(imgs)
            loss  = multitask_loss(preds, targets)
        running_loss += loss.item() * imgs.size(0)
        all_preds.append(preds.cpu().float())
        all_targets.append(targets.cpu().float())

    import numpy as np
    all_preds   = torch.cat(all_preds).numpy()
    all_targets = torch.cat(all_targets).numpy()
    metrics     = compute_metrics(all_preds, all_targets)
    val_loss    = running_loss / len(loader.dataset)
    return val_loss, metrics


# ── Build scheduler ───────────────────────────────────────────────────────────
def build_scheduler(optimizer, cfg, num_steps_per_epoch: int):
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.epochs, eta_min=1e-6
        )
    elif cfg.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=cfg.lr_step_size, gamma=cfg.lr_gamma
        )
    elif cfg.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=cfg.patience, factor=0.5
        )
    return None


# ── Main training routine ─────────────────────────────────────────────────────
def train(args):
    model_name = args.model
    cfg = CONFIGS[model_name]

    # CLI overrides
    if args.epochs:      cfg.epochs = args.epochs
    if args.batch_size:  cfg.batch_size = args.batch_size
    if args.lr:          cfg.learning_rate = args.lr
    if args.no_amp:      cfg.amp = False

    set_seed(cfg.seed)

    # ── Directories ──────────────────────────────────────────────────────────
    ckpt_dir = CHECKPOINT_DIR / model_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = LOG_DIR / model_name
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = get_logger(model_name, log_dir)
    writer = SummaryWriter(log_dir=str(log_dir))

    # ── Data ─────────────────────────────────────────────────────────────────
    dataset_root = args.dataset_root or str(PROJECT_ROOT / "dataset")
    train_loader, val_loader, _ = build_dataloaders(
        root_dir=dataset_root,
        img_size=cfg.img_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
    )
    logger.info(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    # ── Device ───────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # ── Model ────────────────────────────────────────────────────────────────
    model = build_model(model_name, cfg).to(device)
    logger.info(f"Model: {model_name}  |  Params: {count_parameters(model):,}")

    # ── Optimizer ────────────────────────────────────────────────────────────
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = build_scheduler(optimizer, cfg, len(train_loader))
    scaler    = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")

    # ── CSV training log ───────────────────────────────────────────────────────
    csv_path = log_dir / "training_log.csv"
    csv_fields = [
        "epoch", "train_loss", "val_loss", "mean_pmae",
        "total_calories_pmae", "total_mass_pmae", "total_fat_pmae",
        "total_carb_pmae", "total_protein_pmae",
        "lr", "elapsed_s",
    ]
    csv_file   = open(csv_path, "w", newline="")
    csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
    csv_writer.writeheader()

    # ── Training loop ────────────────────────────────────────────────────────
    best_pmae = float("inf")
    no_improve = 0

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()

        # --- MobileNetV2 phase-2: unfreeze backbone after warmup ----------------
        if model_name == "mobilenetv2" and epoch == cfg.warmup_epochs + 1:
            model.unfreeze_backbone()
            # Reset optimizer with lower LR for full fine-tuning
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=cfg.learning_rate,
                weight_decay=cfg.weight_decay,
            )
            scheduler = build_scheduler(optimizer, cfg, len(train_loader))
            logger.info("MobileNetV2 backbone unfrozen for full fine-tuning.")

        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, device, cfg.amp)
        val_loss, metrics = evaluate(model, val_loader, device, cfg.amp)

        # Scheduler step
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        elapsed = time.time() - t0
        logger.info(
            f"Epoch {epoch:3d}/{cfg.epochs}  "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"mean_pmae={metrics['mean_pmae']:.2f}%  "
            f"lr={optimizer.param_groups[0]['lr']:.2e}  "
            f"[{elapsed:.1f}s]"
        )

        # TensorBoard
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val",   val_loss,   epoch)
        writer.add_scalar("PMAE/mean",  metrics["mean_pmae"], epoch)
        for col in TARGET_COLS:
            writer.add_scalar(f"PMAE/{col}", metrics[f"{col}_pmae"], epoch)
        current_lr = optimizer.param_groups[0]["lr"]
        writer.add_scalar("LR", current_lr, epoch)

        # CSV log
        csv_writer.writerow({
            "epoch":               epoch,
            "train_loss":          round(train_loss, 6),
            "val_loss":            round(val_loss,   6),
            "mean_pmae":           round(metrics["mean_pmae"], 4),
            "total_calories_pmae": round(metrics["total_calories_pmae"], 4),
            "total_mass_pmae":     round(metrics["total_mass_pmae"],     4),
            "total_fat_pmae":      round(metrics["total_fat_pmae"],      4),
            "total_carb_pmae":     round(metrics["total_carb_pmae"],     4),
            "total_protein_pmae":  round(metrics["total_protein_pmae"],  4),
            "lr":                  current_lr,
            "elapsed_s":           round(elapsed, 2),
        })
        csv_file.flush()

        # Early stopping / checkpointing
        if metrics["mean_pmae"] < best_pmae:
            best_pmae = metrics["mean_pmae"]
            no_improve = 0
            save_checkpoint(model, optimizer, epoch, metrics,
                            ckpt_dir / f"{model_name}_best.pth")
            logger.info(f"  ✓ Saved best checkpoint (mean_pmae={best_pmae:.2f}%)")
        else:
            no_improve += 1

        if no_improve >= cfg.early_stop_patience:
            logger.info(f"Early stopping at epoch {epoch} (no improvement for {no_improve} epochs)")
            break

    # Save final checkpoint
    save_checkpoint(model, optimizer, epoch, metrics,
                    ckpt_dir / f"{model_name}_final.pth")
    csv_file.close()

    logger.info("\n=== Final validation metrics ===")
    logger.info(format_metrics(metrics))
    logger.info(f"\nBest mean PMAE: {best_pmae:.2f}%")
    writer.close()

    # Generate training plots from the CSV log
    try:
        from visualization.training_curves import save_all_training_plots
        save_all_training_plots(model_name, csv_path)
        logger.info(f"Training plots saved to visualization/training/{model_name}/")
    except Exception as exc:
        logger.warning(f"Training plot generation skipped: {exc}")


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="Train a nutrition estimation model.")
    parser.add_argument("--model",        type=str, required=True,
                        choices=["simple_cnn", "mobilenetv2", "vit"],
                        help="Model architecture to train.")
    parser.add_argument("--dataset_root", type=str, default=None,
                        help="Path to the Nutrition5k dataset root.")
    parser.add_argument("--epochs",       type=int,   default=None)
    parser.add_argument("--batch_size",   type=int,   default=None)
    parser.add_argument("--lr",           type=float, default=None)
    parser.add_argument("--no_amp",       action="store_true",
                        help="Disable automatic mixed precision.")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
