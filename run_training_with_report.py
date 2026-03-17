#!/usr/bin/env python3
"""Full training run with metric logging, plot generation, and report writing.

This script wraps the existing CaloriePredictor pipeline, captures every
epoch's metrics, and produces publication-quality plots + a Markdown summary.

Usage
-----
    uv run python run_training_with_report.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")  # headless backend — no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.food_calorie.calorie_predictor import CaloriePredictor
from src.food_calorie.torch_dataset import MMFoodDataset, _check_required_columns
from src.food_calorie.training_config import (
    TrainingConfig,
    apply_mixup_for_regression,
    build_criterion,
    build_optimizer,
    build_scheduler,
)
from src.food_calorie.train_pipeline import (
    _split_df,
    build_dataloaders,
    save_checkpoint,
    validate,
    _EarlyStopper,
)


# ═══════════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════════

PLOT_DIR     = Path("artifacts/plots")
LOG_DIR      = Path("artifacts/logs")
CKPT_DIR     = Path("artifacts/models")
REPORT_PATH  = Path("TRAINING_REPORT.md")

PLOT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

# Matplotlib style
plt.rcParams.update({
    "figure.dpi":        150,
    "savefig.dpi":       150,
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.labelsize":    11,
    "legend.fontsize":   10,
    "figure.figsize":    (10, 6),
    "savefig.bbox":      "tight",
    "savefig.pad_inches": 0.15,
})

_MAPE_EPS: float = 1e-8


# ═══════════════════════════════════════════════════════════════════════
# Training loop (extended with per-epoch logging)
# ═══════════════════════════════════════════════════════════════════════

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    cfg: TrainingConfig,
    device: torch.device,
    amp_enabled: bool = True,
) -> float:
    """One training epoch.  Returns mean Huber loss."""
    model.train()
    running = 0.0
    for rgb, calories in loader:
        rgb      = rgb.to(device, non_blocking=True)
        calories = calories.to(device, non_blocking=True)
        rgb, calories = apply_mixup_for_regression(rgb, calories, alpha=cfg.mixup_alpha)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            preds = model(rgb)
            loss  = criterion(preds, calories)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        running += loss.item() * rgb.size(0)
    return running / len(loader.dataset)


@torch.no_grad()
def validate_with_predictions(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """Evaluate and also return (all_preds, all_targets) arrays."""
    model.eval()
    total_loss = total_mae = total_mape = 0.0
    all_preds, all_targets = [], []
    for rgb, calories in loader:
        rgb      = rgb.to(device, non_blocking=True)
        calories = calories.to(device, non_blocking=True)
        preds    = model(rgb)
        loss     = criterion(preds, calories)
        abs_err  = (preds - calories).abs()
        pct_err  = abs_err / calories.abs().clamp(min=_MAPE_EPS) * 100.0
        n = rgb.size(0)
        total_loss += loss.item() * n
        total_mae  += abs_err.sum().item()
        total_mape += pct_err.sum().item()
        all_preds.append(preds.cpu().numpy())
        all_targets.append(calories.cpu().numpy())
    n_total = len(loader.dataset)
    preds_arr   = np.concatenate(all_preds)
    targets_arr = np.concatenate(all_targets)
    return total_loss / n_total, total_mae / n_total, total_mape / n_total, preds_arr, targets_arr


# ═══════════════════════════════════════════════════════════════════════
# Plot generators
# ═══════════════════════════════════════════════════════════════════════

def plot_training_curves(history: List[Dict], path: Path) -> None:
    """Loss curve (train vs val) over epochs."""
    epochs     = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss   = [h["val_loss"]   for h in history]

    fig, ax = plt.subplots()
    ax.plot(epochs, train_loss, "o-", label="Train Loss (Huber)", color="#2196F3", markersize=4)
    ax.plot(epochs, val_loss,   "s-", label="Val Loss (Huber)",   color="#F44336", markersize=4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Huber Loss")
    ax.set_title("Training & Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_mae_curve(history: List[Dict], path: Path) -> None:
    """MAE over epochs."""
    epochs = [h["epoch"] for h in history]
    mae    = [h["val_mae"] for h in history]

    fig, ax = plt.subplots()
    ax.plot(epochs, mae, "D-", color="#4CAF50", markersize=4, label="Val MAE")
    best_idx = int(np.argmin(mae))
    ax.axhline(mae[best_idx], color="#4CAF50", linestyle="--", alpha=0.5,
               label=f"Best MAE = {mae[best_idx]:.1f} kcal (epoch {epochs[best_idx]})")
    ax.scatter([epochs[best_idx]], [mae[best_idx]], color="red", s=100, zorder=5, marker="*")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MAE (kcal)")
    ax.set_title("Validation MAE Over Training")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_mape_curve(history: List[Dict], path: Path) -> None:
    """MAPE over epochs."""
    epochs = [h["epoch"] for h in history]
    mape   = [h["val_mape"] for h in history]

    fig, ax = plt.subplots()
    ax.plot(epochs, mape, "^-", color="#FF9800", markersize=4, label="Val MAPE")
    best_idx = int(np.argmin(mape))
    ax.axhline(mape[best_idx], color="#FF9800", linestyle="--", alpha=0.5,
               label=f"Best MAPE = {mape[best_idx]:.1f}% (epoch {epochs[best_idx]})")
    ax.scatter([epochs[best_idx]], [mape[best_idx]], color="red", s=100, zorder=5, marker="*")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MAPE (%)")
    ax.set_title("Validation MAPE Over Training")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_lr_schedule(history: List[Dict], path: Path) -> None:
    """Learning rate over epochs."""
    epochs = [h["epoch"] for h in history]
    lrs    = [h["lr"]    for h in history]

    fig, ax = plt.subplots()
    ax.plot(epochs, lrs, ".-", color="#9C27B0", markersize=4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate Schedule (Head)")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_predictions_scatter(preds: np.ndarray, targets: np.ndarray, path: Path) -> None:
    """Predicted vs actual calorie scatter plot."""
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(targets, preds, alpha=0.35, s=12, c="#2196F3", edgecolors="none")
    lim = max(targets.max(), preds.max()) * 1.05
    ax.plot([0, lim], [0, lim], "r--", linewidth=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual Calories (kcal)")
    ax.set_ylabel("Predicted Calories (kcal)")
    ax.set_title("Predicted vs Actual Calories (Validation Set)")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Stats annotation
    mae  = np.mean(np.abs(preds - targets))
    r2   = 1 - np.sum((targets - preds)**2) / np.sum((targets - np.mean(targets))**2)
    corr = np.corrcoef(targets, preds)[0, 1]
    ax.text(0.05, 0.92, f"MAE = {mae:.1f} kcal\nR$^2$ = {r2:.3f}\nPearson r = {corr:.3f}",
            transform=ax.transAxes, fontsize=11,
            verticalalignment="top", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))

    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_error_distribution(preds: np.ndarray, targets: np.ndarray, path: Path) -> None:
    """Histogram of prediction errors."""
    errors = preds - targets
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: signed error
    axes[0].hist(errors, bins=50, color="#2196F3", alpha=0.7, edgecolor="white")
    axes[0].axvline(0, color="red", linewidth=1.5, linestyle="--")
    axes[0].axvline(np.mean(errors), color="orange", linewidth=1.5, linestyle="-",
                    label=f"Mean bias = {np.mean(errors):.1f} kcal")
    axes[0].set_xlabel("Prediction Error (kcal)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Error Distribution (Signed)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Right: absolute error
    abs_errors = np.abs(errors)
    axes[1].hist(abs_errors, bins=50, color="#4CAF50", alpha=0.7, edgecolor="white")
    axes[1].axvline(np.mean(abs_errors), color="red", linewidth=1.5, linestyle="--",
                    label=f"MAE = {np.mean(abs_errors):.1f} kcal")
    axes[1].axvline(np.median(abs_errors), color="orange", linewidth=1.5, linestyle="-",
                    label=f"Median AE = {np.median(abs_errors):.1f} kcal")
    p90 = np.percentile(abs_errors, 90)
    axes[1].axvline(p90, color="purple", linewidth=1.5, linestyle=":",
                    label=f"90th pct = {p90:.0f} kcal")
    axes[1].set_xlabel("Absolute Error (kcal)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Absolute Error Distribution")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_per_range_accuracy(preds: np.ndarray, targets: np.ndarray, path: Path) -> None:
    """Bar chart of MAE per calorie range."""
    bins   = [0, 200, 400, 600, 800, 1000, 2001]
    labels = ["0-200", "200-400", "400-600", "600-800", "800-1000", "1000+"]
    ranges_mae  = []
    ranges_mape = []
    counts      = []

    for lo, hi, lab in zip(bins[:-1], bins[1:], labels):
        mask = (targets >= lo) & (targets < hi)
        n = mask.sum()
        counts.append(n)
        if n > 0:
            ranges_mae.append(np.mean(np.abs(preds[mask] - targets[mask])))
            ranges_mape.append(np.mean(np.abs(preds[mask] - targets[mask]) / np.clip(targets[mask], 1, None)) * 100)
        else:
            ranges_mae.append(0)
            ranges_mape.append(0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # MAE per range
    bars = axes[0].bar(labels, ranges_mae, color="#2196F3", alpha=0.8, edgecolor="white")
    for bar, c in zip(bars, counts):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                     f"n={c}", ha="center", va="bottom", fontsize=9)
    axes[0].set_xlabel("Calorie Range (kcal)")
    axes[0].set_ylabel("MAE (kcal)")
    axes[0].set_title("MAE by Calorie Range")
    axes[0].grid(True, alpha=0.3, axis="y")

    # MAPE per range
    bars2 = axes[1].bar(labels, ranges_mape, color="#FF9800", alpha=0.8, edgecolor="white")
    for bar, c in zip(bars2, counts):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                     f"n={c}", ha="center", va="bottom", fontsize=9)
    axes[1].set_xlabel("Calorie Range (kcal)")
    axes[1].set_ylabel("MAPE (%)")
    axes[1].set_title("MAPE by Calorie Range")
    axes[1].grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_calorie_distribution(df: pd.DataFrame, path: Path) -> None:
    """Histogram of calorie labels in the training data."""
    fig, ax = plt.subplots()
    ax.hist(df["calories"], bins=50, color="#9C27B0", alpha=0.7, edgecolor="white")
    ax.axvline(df["calories"].mean(), color="red", linewidth=1.5, linestyle="--",
               label=f"Mean = {df['calories'].mean():.0f} kcal")
    ax.axvline(df["calories"].median(), color="orange", linewidth=1.5, linestyle="-",
               label=f"Median = {df['calories'].median():.0f} kcal")
    ax.set_xlabel("Calories (kcal)")
    ax.set_ylabel("Count")
    ax.set_title("Calorie Distribution in Training Data")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_combined_dashboard(history: List[Dict], path: Path) -> None:
    """4-panel dashboard: loss, MAE, MAPE, LR."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    epochs = [h["epoch"] for h in history]

    # Panel 1: Loss
    ax = axes[0, 0]
    ax.plot(epochs, [h["train_loss"] for h in history], "o-", label="Train", color="#2196F3", ms=3)
    ax.plot(epochs, [h["val_loss"] for h in history],   "s-", label="Val",   color="#F44336", ms=3)
    ax.set_ylabel("Huber Loss"); ax.set_title("Loss Curve")
    ax.legend(); ax.grid(True, alpha=0.3)

    # Panel 2: MAE
    ax = axes[0, 1]
    mae = [h["val_mae"] for h in history]
    ax.plot(epochs, mae, "D-", color="#4CAF50", ms=3)
    best_i = int(np.argmin(mae))
    ax.scatter([epochs[best_i]], [mae[best_i]], color="red", s=80, zorder=5, marker="*")
    ax.axhline(mae[best_i], color="#4CAF50", ls="--", alpha=0.4)
    ax.set_ylabel("MAE (kcal)"); ax.set_title(f"Val MAE  (best={mae[best_i]:.1f})")
    ax.grid(True, alpha=0.3)

    # Panel 3: MAPE
    ax = axes[1, 0]
    mape = [h["val_mape"] for h in history]
    ax.plot(epochs, mape, "^-", color="#FF9800", ms=3)
    best_i = int(np.argmin(mape))
    ax.scatter([epochs[best_i]], [mape[best_i]], color="red", s=80, zorder=5, marker="*")
    ax.axhline(mape[best_i], color="#FF9800", ls="--", alpha=0.4)
    ax.set_ylabel("MAPE (%)"); ax.set_title(f"Val MAPE  (best={mape[best_i]:.1f}%)")
    ax.set_xlabel("Epoch"); ax.grid(True, alpha=0.3)

    # Panel 4: LR
    ax = axes[1, 1]
    ax.plot(epochs, [h["lr"] for h in history], ".-", color="#9C27B0", ms=3)
    ax.set_ylabel("Learning Rate"); ax.set_title("LR Schedule (Head)")
    ax.set_xlabel("Epoch"); ax.set_yscale("log"); ax.grid(True, alpha=0.3)

    for a in axes.flat:
        a.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    fig.suptitle("Training Dashboard", fontsize=15, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


# ═══════════════════════════════════════════════════════════════════════
# Main orchestration
# ═══════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train + Report pipeline")
    p.add_argument("--csv",          default="MM-Food-100K-train.csv")
    p.add_argument("--max-samples",  type=int, default=None)
    p.add_argument("--batch-size",   type=int, default=16)
    p.add_argument("--epochs",       type=int, default=30)
    p.add_argument("--lr",           type=float, default=2e-4)
    p.add_argument("--val-split",    type=float, default=0.1)
    p.add_argument("--num-workers",  type=int, default=2)
    p.add_argument("--seed",         type=int, default=42)
    p.add_argument("--patience",     type=int, default=10)
    p.add_argument("--img-size",     type=int, default=224)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.time()

    # ── Data ──────────────────────────────────────────────────────────
    print("=" * 80)
    print("Loading dataset ...")
    df = pd.read_csv(args.csv)
    _check_required_columns(df)
    if args.max_samples:
        df = df.iloc[:args.max_samples].copy()
    print(f"  Total samples: {len(df)}")

    # Save calorie distribution plot before training
    plot_calorie_distribution(df, PLOT_DIR / "01_calorie_distribution.png")

    train_df, val_df = _split_df(df, val_split=args.val_split, seed=args.seed)
    print(f"  Train: {len(train_df)}  |  Val: {len(val_df)}")

    # ── Config ────────────────────────────────────────────────────────
    cfg = TrainingConfig(
        epochs        = args.epochs,
        learning_rate = args.lr,
        warmup_epochs = 3,
        patience      = args.patience,
        mixup_alpha   = 0.3,
        huber_delta   = 50.0,
        grad_clip     = 1.0,
    )

    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = torch.cuda.is_available()
    print(f"  Device: {device}  |  AMP: {amp_enabled}")

    # ── DataLoaders ───────────────────────────────────────────────────
    train_loader, val_loader = build_dataloaders(
        train_df, val_df,
        img_size=args.img_size, batch_size=args.batch_size, num_workers=args.num_workers,
    )

    # ── Model ─────────────────────────────────────────────────────────
    print("Building model ...")
    model     = CaloriePredictor().to(device)
    criterion = build_criterion(delta=cfg.huber_delta)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    scaler    = torch.amp.GradScaler(device.type, enabled=amp_enabled)

    n_total     = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params:     {n_total:,}")
    print(f"  Trainable params: {n_trainable:,}  ({n_trainable/n_total*100:.1f}%)")

    best_ckpt = CKPT_DIR / "best_model.pth"
    best_mae  = float("inf")
    stopper   = _EarlyStopper(patience=cfg.patience)
    history: List[Dict] = []

    # ── Training loop ─────────────────────────────────────────────────
    sep = "=" * 80
    print(sep)
    print(f"Starting training:  {cfg.epochs} epochs  |  bs={args.batch_size}  |  lr={cfg.learning_rate}")
    print(sep)

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler,
            cfg, device, amp_enabled=amp_enabled,
        )
        val_loss, mae, mape, val_preds, val_targets = validate_with_predictions(
            model, val_loader, criterion, device,
        )
        scheduler.step()

        # Current LR (from the head param group — last group)
        current_lr = optimizer.param_groups[-1]["lr"]
        elapsed    = time.time() - t0

        improved = mae < best_mae
        if improved:
            best_mae = mae
            save_checkpoint(
                best_ckpt, model, optimizer, scheduler,
                epoch=epoch, val_mae=mae, val_mape=mape,
            )
            # Save best-epoch predictions for later plots
            np.savez(
                LOG_DIR / "best_predictions.npz",
                preds=val_preds, targets=val_targets, epoch=epoch,
            )

        marker = " *BEST*" if improved else ""
        print(
            f"Epoch {epoch:03d}/{cfg.epochs:03d} | "
            f"train={train_loss:.2f} | val={val_loss:.2f} | "
            f"MAE={mae:.1f} kcal | MAPE={mape:.1f}% | "
            f"lr={current_lr:.2e} | {elapsed:.0f}s"
            f"{marker}"
        )

        record = {
            "epoch":      epoch,
            "train_loss": round(train_loss, 4),
            "val_loss":   round(val_loss, 4),
            "val_mae":    round(mae, 2),
            "val_mape":   round(mape, 2),
            "lr":         current_lr,
            "time_s":     round(elapsed, 1),
            "improved":   improved,
        }
        history.append(record)

        if stopper.step(mae):
            print(f"\nEarly stopping triggered at epoch {epoch}.")
            break

    total_time = time.time() - t_start
    print(sep)
    print(f"Training complete in {total_time/60:.1f} minutes.  Best MAE: {best_mae:.1f} kcal")
    print(sep)

    # ── Save CSV log ──────────────────────────────────────────────────
    log_csv = LOG_DIR / "training_log.csv"
    with open(log_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=history[0].keys())
        w.writeheader()
        w.writerows(history)
    print(f"  Saved: {log_csv}")

    # Save history as JSON too
    with open(LOG_DIR / "training_log.json", "w") as f:
        json.dump(history, f, indent=2)

    # ── Generate all plots ────────────────────────────────────────────
    print("\nGenerating plots ...")
    plot_training_curves(history,      PLOT_DIR / "02_loss_curves.png")
    plot_mae_curve(history,            PLOT_DIR / "03_mae_curve.png")
    plot_mape_curve(history,           PLOT_DIR / "04_mape_curve.png")
    plot_lr_schedule(history,          PLOT_DIR / "05_lr_schedule.png")
    plot_combined_dashboard(history,   PLOT_DIR / "06_training_dashboard.png")

    # Load best predictions for scatter + error plots
    best_data = np.load(LOG_DIR / "best_predictions.npz")
    best_preds   = best_data["preds"]
    best_targets = best_data["targets"]

    plot_predictions_scatter(best_preds, best_targets,  PLOT_DIR / "07_predictions_scatter.png")
    plot_error_distribution(best_preds, best_targets,   PLOT_DIR / "08_error_distribution.png")
    plot_per_range_accuracy(best_preds, best_targets,   PLOT_DIR / "09_per_range_accuracy.png")

    # ── Generate Markdown report ──────────────────────────────────────
    print("\nWriting report ...")
    best_epoch_rec = min(history, key=lambda h: h["val_mae"])
    last_rec       = history[-1]
    final_preds    = best_preds
    final_targets  = best_targets
    errors         = final_preds - final_targets
    abs_errors     = np.abs(errors)

    r2   = 1 - np.sum((final_targets - final_preds)**2) / np.sum((final_targets - np.mean(final_targets))**2)
    corr = np.corrcoef(final_targets, final_preds)[0, 1]

    report = f"""# Training Report — Food Calorie Prediction

> **Date**: {time.strftime('%Y-%m-%d %H:%M')}
> **Hardware**: Tesla T4 GPU (14.7 GB VRAM), 4 CPU cores
> **Training Time**: {total_time/60:.1f} minutes ({total_time:.0f} seconds)

---

## 1. Training Configuration

| Parameter | Value |
|-----------|-------|
| **Dataset** | MM-Food-100K-train.csv |
| **Total Samples** | {len(df):,} |
| **Train / Val Split** | {len(train_df):,} / {len(val_df):,} ({args.val_split*100:.0f}%) |
| **Architecture** | CaloriePredictor (Swin-Tiny + Depth Anything V2 Small) |
| **Total Parameters** | {n_total:,} |
| **Trainable Parameters** | {n_trainable:,} ({n_trainable/n_total*100:.1f}%) |
| **Optimizer** | AdamW (lr={cfg.learning_rate}, wd={cfg.weight_decay}) |
| **LR Schedule** | Linear warmup ({cfg.warmup_epochs} epochs) + Cosine decay |
| **Loss Function** | Huber (delta={cfg.huber_delta} kcal) |
| **Batch Size** | {args.batch_size} |
| **Max Epochs** | {cfg.epochs} |
| **Early Stopping** | patience={cfg.patience} |
| **Mixup Alpha** | {cfg.mixup_alpha} |
| **Grad Clip** | {cfg.grad_clip} |
| **Seed** | {args.seed} |
| **AMP (fp16)** | {amp_enabled} |

---

## 2. Training Results

### 2.1 Best Checkpoint

| Metric | Value |
|--------|-------|
| **Best Epoch** | {best_epoch_rec['epoch']} / {cfg.epochs} |
| **Val MAE** | **{best_epoch_rec['val_mae']:.1f} kcal** |
| **Val MAPE** | **{best_epoch_rec['val_mape']:.1f}%** |
| **Val Loss** | {best_epoch_rec['val_loss']:.4f} |
| **Train Loss** | {best_epoch_rec['train_loss']:.4f} |

### 2.2 Regression Quality (Best Epoch)

| Metric | Value |
|--------|-------|
| **MAE** | {np.mean(abs_errors):.1f} kcal |
| **Median Absolute Error** | {np.median(abs_errors):.1f} kcal |
| **RMSE** | {np.sqrt(np.mean(errors**2)):.1f} kcal |
| **R-squared (R2)** | {r2:.4f} |
| **Pearson Correlation** | {corr:.4f} |
| **Mean Bias** | {np.mean(errors):.1f} kcal |
| **90th Percentile AE** | {np.percentile(abs_errors, 90):.0f} kcal |
| **95th Percentile AE** | {np.percentile(abs_errors, 95):.0f} kcal |
| **Max Error** | {np.max(abs_errors):.0f} kcal |

### 2.3 Per-Range Accuracy (Best Epoch)

| Calorie Range | Samples | MAE (kcal) | MAPE (%) |
|:--------------|--------:|-----------:|---------:|"""

    bins   = [0, 200, 400, 600, 800, 1000, 2001]
    labels_r = ["0-200", "200-400", "400-600", "600-800", "800-1000", "1000+"]
    for lo, hi, lab in zip(bins[:-1], bins[1:], labels_r):
        mask = (final_targets >= lo) & (final_targets < hi)
        n = mask.sum()
        if n > 0:
            rmae  = np.mean(np.abs(final_preds[mask] - final_targets[mask]))
            rmape = np.mean(np.abs(final_preds[mask] - final_targets[mask]) / np.clip(final_targets[mask], 1, None)) * 100
            report += f"\n| {lab} kcal | {n} | {rmae:.1f} | {rmape:.1f} |"
        else:
            report += f"\n| {lab} kcal | 0 | — | — |"

    report += f"""

### 2.4 Epoch-by-Epoch Log

| Epoch | Train Loss | Val Loss | MAE (kcal) | MAPE (%) | LR | Time |
|------:|-----------:|---------:|-----------:|---------:|---:|-----:|"""

    for h in history:
        star = " **" if h["improved"] else ""
        end  = "**" if h["improved"] else ""
        report += f"\n| {h['epoch']} | {h['train_loss']:.4f} | {h['val_loss']:.4f} | {star}{h['val_mae']:.1f}{end} | {h['val_mape']:.1f} | {h['lr']:.2e} | {h['time_s']:.0f}s |"

    report += f"""

---

## 3. Generated Plots

All plots saved to `artifacts/plots/`:

| File | Description |
|------|-------------|
| `01_calorie_distribution.png` | Label distribution in training data |
| `02_loss_curves.png` | Train vs validation Huber loss over epochs |
| `03_mae_curve.png` | Validation MAE over epochs with best marker |
| `04_mape_curve.png` | Validation MAPE over epochs with best marker |
| `05_lr_schedule.png` | Learning rate schedule (log scale) |
| `06_training_dashboard.png` | 4-panel combined dashboard |
| `07_predictions_scatter.png` | Predicted vs actual calories (best epoch) |
| `08_error_distribution.png` | Signed + absolute error histograms |
| `09_per_range_accuracy.png` | MAE and MAPE per calorie range |

---

## 4. Key Observations

1. **Training Duration**: {len(history)} epochs completed in {total_time/60:.1f} minutes
"""

    if len(history) < cfg.epochs:
        report += f"2. **Early Stopping**: Triggered at epoch {len(history)} (patience={cfg.patience})\n"
    else:
        report += f"2. **Full Training**: All {cfg.epochs} epochs completed\n"

    improvement = history[0]["val_mae"] - best_epoch_rec["val_mae"]
    report += f"""3. **MAE Improvement**: From {history[0]['val_mae']:.1f} (epoch 1) to {best_epoch_rec['val_mae']:.1f} (epoch {best_epoch_rec['epoch']}) = **{improvement:.1f} kcal reduction**
4. **R-squared**: {r2:.4f} — {'strong' if r2 > 0.5 else 'moderate' if r2 > 0.2 else 'weak'} correlation between predictions and actuals
5. **Bias**: Mean prediction bias of {np.mean(errors):.1f} kcal ({'overestimates' if np.mean(errors) > 0 else 'underestimates'} on average)

---

## 5. Checkpoint

- **Path**: `{best_ckpt}`
- **Size**: {best_ckpt.stat().st_size / (1024**2):.1f} MB
- **Format**: PyTorch state dict (epoch, model, optimizer, scheduler, val_mae, val_mape)

---

*Generated automatically by `run_training_with_report.py`*
"""

    REPORT_PATH.write_text(report)
    print(f"  Saved: {REPORT_PATH}")
    print("\n" + "=" * 80)
    print("ALL DONE!")
    print("=" * 80)


if __name__ == "__main__":
    main()
