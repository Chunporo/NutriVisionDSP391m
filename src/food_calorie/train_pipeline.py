"""PyTorch training + validation loop for CaloriePredictor.

Key features
------------
- RGB-only inputs: depth maps are generated on-the-fly by the model.
- Automatic Mixed Precision (AMP) via ``GradScaler`` (no-op on CPU).
- Mixup augmentation on RGB + labels every training step.
- Differential learning-rate scheduling: Swin backbone at 0.1× LR.
- Linear warm-up followed by cosine-annealing decay.
- Early stopping with configurable patience.
- Best checkpoint saved whenever val-MAE improves.
- Validation reports MAE and MAPE.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Tuple

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .calorie_predictor import CaloriePredictor
from .torch_dataset import MMFoodDataset, _check_required_columns
from .training_config import (
    TrainingConfig,
    apply_mixup_for_regression,
    build_criterion,
    build_optimizer,
    build_scheduler,
)

# Guard for MAPE denominator
_MAPE_EPS: float = 1e-8


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _split_df(
    df: pd.DataFrame,
    val_split: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Shuffle *df* with *seed* and split off the last *val_split* fraction.

    Returns
    -------
    train_df, val_df
    """
    df    = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    n_val = max(1, int(len(df) * val_split))
    return df.iloc[n_val:].copy(), df.iloc[:n_val].copy()


def build_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    img_size: int,
    batch_size: int,
    num_workers: int,
) -> Tuple[DataLoader, DataLoader]:
    """Return ``(train_loader, val_loader)`` for pre-split dataframes.

    Training loader applies augmentation; validation loader does not.
    """
    pin = torch.cuda.is_available()
    train_ds = MMFoodDataset(train_df, image_size=img_size, augment=True)
    val_ds   = MMFoodDataset(val_df,   image_size=img_size, augment=False)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin,
    )
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Training step
# ---------------------------------------------------------------------------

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
    """Run one full pass over *loader* and return the mean Huber loss.

    Steps per batch
    ---------------
    1. Move RGB and labels to *device*.
    2. Apply Mixup to RGB + labels (depth generated inside the model).
    3. Forward under ``torch.autocast`` (fp16 on CUDA, bf16-safe no-op on CPU).
    4. Backward with ``GradScaler``.
    5. Gradient-norm clip at ``cfg.grad_clip``.
    6. Optimiser step.
    """
    model.train()
    running_loss = 0.0

    for rgb, calories in loader:
        rgb      = rgb.to(device, non_blocking=True)
        calories = calories.to(device, non_blocking=True)

        rgb, calories = apply_mixup_for_regression(
            rgb, calories, alpha=cfg.mixup_alpha
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            preds = model(rgb)                           # (B,)
            loss  = criterion(preds, calories)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=cfg.grad_clip
        )
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * rgb.size(0)

    return running_loss / len(loader.dataset)


# ---------------------------------------------------------------------------
# Validation step
# ---------------------------------------------------------------------------

@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    """Evaluate *model* on *loader*.

    Returns
    -------
    avg_loss : float
        Mean Huber loss over the validation set.
    mae : float
        Mean Absolute Error (kcal).
    mape : float
        Mean Absolute Percentage Error (%).

    Notes
    -----
    MAPE denominators are clamped to ``_MAPE_EPS`` to guard against near-zero
    calorie ground-truth values.
    """
    model.eval()
    total_loss = total_mae = total_mape = 0.0

    for rgb, calories in loader:
        rgb      = rgb.to(device, non_blocking=True)
        calories = calories.to(device, non_blocking=True)

        preds    = model(rgb)                            # (B,)
        loss     = criterion(preds, calories)

        abs_err  = (preds - calories).abs()
        pct_err  = abs_err / calories.abs().clamp(min=_MAPE_EPS) * 100.0

        n = rgb.size(0)
        total_loss += loss.item() * n
        total_mae  += abs_err.sum().item()
        total_mape += pct_err.sum().item()

    n_total = len(loader.dataset)
    return total_loss / n_total, total_mae / n_total, total_mape / n_total


# ---------------------------------------------------------------------------
# Checkpoint helper
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: object,
    epoch: int,
    val_mae: float,
    val_mape: float,
) -> None:
    """Persist a training checkpoint to *path*."""
    torch.save(
        {
            "epoch":              epoch,
            "model_state_dict":   model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "val_mae":            val_mae,
            "val_mape":           val_mape,
        },
        path,
    )


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------

class _EarlyStopper:
    """Stop training when val-MAE has not improved for *patience* epochs."""

    def __init__(self, patience: int) -> None:
        self.patience = patience
        self.counter  = 0
        self.best_mae = float("inf")

    def step(self, mae: float) -> bool:
        """Return ``True`` if training should stop."""
        if mae < self.best_mae:
            self.best_mae = mae
            self.counter  = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


# ---------------------------------------------------------------------------
# CLI + orchestration
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train CaloriePredictor (Swin-Tiny + Depth Anything V2) "
                    "on an RGB food image CSV."
    )
    # Data
    parser.add_argument(
        "--csv", required=True,
        help="CSV with columns: rgb_path, calories",
    )
    parser.add_argument(
        "--max-samples", type=int, default=None,
        help="Cap the number of rows loaded (default: all)",
    )
    parser.add_argument("--val-split",   type=float, default=0.1)
    parser.add_argument("--img-size",    type=int,   default=224)
    parser.add_argument("--batch-size",  type=int,   default=16)
    parser.add_argument("--num-workers", type=int,   default=0)
    parser.add_argument("--seed",        type=int,   default=42)
    # Optimisation
    parser.add_argument("--epochs",        type=int,   default=50)
    parser.add_argument("--lr",            type=float, default=2e-4, dest="lr")
    parser.add_argument("--weight-decay",  type=float, default=1e-2)
    parser.add_argument("--huber-delta",   type=float, default=50.0)
    parser.add_argument("--mixup-alpha",   type=float, default=0.3)
    parser.add_argument("--warmup-epochs", type=int,   default=3)
    parser.add_argument("--patience",      type=int,   default=10)
    parser.add_argument("--grad-clip",     type=float, default=1.0)
    # Output
    parser.add_argument(
        "--checkpoint-dir", default="artifacts/models",
        help="Directory to write best_model.pth",
    )
    return parser


def run_training(args: argparse.Namespace) -> None:
    """End-to-end training run driven by *args*."""
    if not os.path.exists(args.csv):
        raise FileNotFoundError(f"CSV not found: {args.csv}")

    df = pd.read_csv(args.csv)
    _check_required_columns(df)

    if args.max_samples is not None:
        df = df.iloc[: args.max_samples].copy()

    train_df, val_df = _split_df(df, val_split=args.val_split, seed=args.seed)

    cfg = TrainingConfig(
        epochs        = args.epochs,
        learning_rate = args.lr,
        weight_decay  = args.weight_decay,
        huber_delta   = args.huber_delta,
        mixup_alpha   = args.mixup_alpha,
        warmup_epochs = args.warmup_epochs,
        patience      = args.patience,
        grad_clip     = args.grad_clip,
    )

    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = torch.cuda.is_available()
    print(f"Device: {device}  |  AMP: {amp_enabled}")

    train_loader, val_loader = build_dataloaders(
        train_df, val_df,
        img_size     = args.img_size,
        batch_size   = args.batch_size,
        num_workers  = args.num_workers,
    )

    model     = CaloriePredictor().to(device)
    criterion = build_criterion(delta=cfg.huber_delta)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    scaler    = torch.amp.GradScaler(device.type, enabled=amp_enabled)

    ckpt_dir  = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "best_model.pth"
    best_mae  = float("inf")
    stopper   = _EarlyStopper(patience=cfg.patience)

    sep = "=" * 80
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(sep)
    print(
        f"Trainable params: {n_train:,}  |  "
        f"train: {len(train_df)}  |  val: {len(val_df)}  |  "
        f"epochs: {cfg.epochs}"
    )
    print(sep)

    for epoch in range(1, cfg.epochs + 1):
        train_loss          = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler,
            cfg, device, amp_enabled=amp_enabled,
        )
        val_loss, mae, mape = validate(model, val_loader, criterion, device)
        scheduler.step()

        improved = mae < best_mae
        if improved:
            best_mae = mae
            save_checkpoint(
                best_ckpt, model, optimizer, scheduler,
                epoch=epoch, val_mae=mae, val_mape=mape,
            )

        marker = " ✓" if improved else ""
        print(
            f"Epoch {epoch:03d}/{cfg.epochs:03d} | "
            f"train={train_loss:.2f} | "
            f"val={val_loss:.2f} | "
            f"MAE={mae:.1f} kcal | "
            f"MAPE={mape:.1f}%"
            f"{marker}"
        )

        if stopper.step(mae):
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    print(sep)
    print(f"Best val MAE: {best_mae:.1f} kcal  →  {best_ckpt}")


def main() -> None:
    run_training(build_parser().parse_args())


if __name__ == "__main__":
    main()
