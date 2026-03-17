"""Fast head-only training on cached 896-dim backbone features.

Loads pre-extracted features from ``artifacts/features/cached_features.pt``,
trains a regression head (matching the existing CaloriePredictor architecture),
and saves the best head checkpoint.

Typical runtime: ~5-10 min for 500 epochs on GPU (vs ~80+ hours end-to-end).

Usage
-----
    python scripts/train_head.py
    python scripts/train_head.py --epochs 500 --lr 3e-4 --batch-size 1024
    python scripts/train_head.py --no-mixup --dropout 0.5
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = str(ROOT_DIR / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


# ---------------------------------------------------------------------------
# Head architecture (mirrors CaloriePredictor.head exactly)
# ---------------------------------------------------------------------------

def build_head(fused_dim: int = 896, hidden_dim: int = 256, dropout: float = 0.3) -> nn.Sequential:
    """Build a regression head matching ``CaloriePredictor.head``.

    Architecture: LayerNorm(896) → Linear(896→256) → GELU → Dropout → Linear(256→1)
    """
    return nn.Sequential(
        nn.LayerNorm(fused_dim),
        nn.Linear(fused_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, 1),
    )


# ---------------------------------------------------------------------------
# Feature-level Mixup
# ---------------------------------------------------------------------------

def apply_feature_mixup(
    features: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Mixup in feature space (896-dim vectors + labels).

    Parameters
    ----------
    features:
        ``(B, D)`` feature vectors.
    labels:
        ``(B,)`` calorie labels.
    alpha:
        Beta distribution parameter.  ``0.0`` disables Mixup.

    Returns
    -------
    mixed_features, mixed_labels
    """
    if alpha <= 0.0:
        return features, labels

    lam = float(np.random.beta(alpha, alpha))
    lam = max(lam, 1.0 - lam)  # ensure dominant sample ≥ 50%

    idx = torch.randperm(features.size(0), device=features.device)
    mixed_features = lam * features + (1.0 - lam) * features[idx]
    mixed_labels = lam * labels + (1.0 - lam) * labels[idx]

    return mixed_features, mixed_labels


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

_MAPE_EPS: float = 1e-8


def train_head(
    features_path: Path,
    output_path: Path,
    epochs: int = 500,
    batch_size: int = 512,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    huber_delta: float = 50.0,
    dropout: float = 0.3,
    mixup_alpha: float = 0.3,
    warmup_epochs: int = 10,
    eta_min: float = 1e-6,
    val_split: float = 0.1,
    seed: int = 42,
    device: torch.device | None = None,
    log_every: int = 1,
) -> None:
    """Train the regression head on cached features.

    Parameters
    ----------
    features_path:
        Path to ``cached_features.pt`` from ``extract_features.py``.
    output_path:
        Where to save the best head state dict.
    epochs:
        Number of training epochs.
    batch_size:
        Batch size (can be large since features are tiny).
    lr:
        Peak learning rate for AdamW.
    weight_decay:
        L2 regularisation weight.
    huber_delta:
        Huber loss threshold (kcal).
    dropout:
        Dropout probability in the head.
    mixup_alpha:
        Beta-distribution alpha for feature-level Mixup (0 disables).
    warmup_epochs:
        Linear LR warm-up epochs.
    eta_min:
        Cosine schedule minimum LR.
    val_split:
        Fraction of data for validation.
    seed:
        Random seed for reproducibility.
    device:
        Compute device (auto-detected if None).
    log_every:
        Print metrics every N epochs.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load cached features ───────────────────────────────────────────────
    print(f"Loading features: {features_path}")
    cache = torch.load(features_path, map_location="cpu", weights_only=True)
    features = cache["features"]  # (N, 896)
    labels = cache["labels"]      # (N,)
    print(f"  Features: {features.shape}  |  Labels: {labels.shape}")

    # ── Train/val split (seeded shuffle) ───────────────────────────────────
    torch.manual_seed(seed)
    np.random.seed(seed)

    n = features.size(0)
    perm = torch.randperm(n)
    n_val = max(1, int(n * val_split))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    train_features = features[train_idx]
    train_labels = labels[train_idx]
    val_features = features[val_idx].to(device)
    val_labels = labels[val_idx].to(device)

    print(f"  Train: {len(train_idx)}  |  Val: {len(val_idx)}")
    print(f"  Label range: {labels.min():.0f} – {labels.max():.0f} kcal")
    print(f"  Label mean:  {labels.mean():.1f} kcal")

    # ── DataLoader for training features ───────────────────────────────────
    train_dataset = TensorDataset(train_features, train_labels)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    # ── Model, criterion, optimiser, scheduler ─────────────────────────────
    fused_dim = features.shape[1]
    head = build_head(fused_dim=fused_dim, dropout=dropout).to(device)

    n_params = sum(p.numel() for p in head.parameters())
    print(f"  Head parameters: {n_params:,}")

    criterion = nn.HuberLoss(delta=huber_delta, reduction="mean")
    optimizer = AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)

    if warmup_epochs > 0:
        warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0,
                          total_iters=warmup_epochs)
        cosine_epochs = max(1, epochs - warmup_epochs)
        cosine = CosineAnnealingLR(optimizer, T_max=cosine_epochs, eta_min=eta_min)
        scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine],
                                 milestones=[warmup_epochs])
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta_min)

    # ── Training loop ──────────────────────────────────────────────────────
    best_mae = float("inf")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sep = "=" * 80
    print(sep)
    print(f"{'Epoch':>6} | {'Train Loss':>11} | {'Val Loss':>9} | "
          f"{'Val MAE':>10} | {'Val MAPE':>10} | {'LR':>10}")
    print(sep)

    t0 = time.time()

    for epoch in range(1, epochs + 1):
        # ── Train ──────────────────────────────────────────────────────────
        head.train()
        running_loss = 0.0
        n_train = 0

        for feat_batch, label_batch in train_loader:
            feat_batch = feat_batch.to(device, non_blocking=True)
            label_batch = label_batch.to(device, non_blocking=True)

            # Feature-level Mixup
            feat_batch, label_batch = apply_feature_mixup(
                feat_batch, label_batch, alpha=mixup_alpha
            )

            optimizer.zero_grad(set_to_none=True)
            preds = head(feat_batch).squeeze(1)
            loss = criterion(preds, label_batch)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * feat_batch.size(0)
            n_train += feat_batch.size(0)

        train_loss = running_loss / n_train
        scheduler.step()

        # ── Validate ───────────────────────────────────────────────────────
        head.eval()
        with torch.no_grad():
            val_preds = head(val_features).squeeze(1)
            val_loss = criterion(val_preds, val_labels).item()

            abs_err = (val_preds - val_labels).abs()
            mae = abs_err.mean().item()
            mape = (abs_err / val_labels.abs().clamp(min=_MAPE_EPS) * 100.0).mean().item()

        # ── Checkpoint best ────────────────────────────────────────────────
        improved = mae < best_mae
        if improved:
            best_mae = mae
            torch.save(head.state_dict(), output_path)

        # ── Log ────────────────────────────────────────────────────────────
        if epoch % log_every == 0 or epoch == 1 or improved:
            current_lr = optimizer.param_groups[0]["lr"]
            marker = " *" if improved else ""
            print(
                f"{epoch:>6} | {train_loss:>11.4f} | {val_loss:>9.4f} | "
                f"{mae:>8.1f} kcal | {mape:>8.1f}% | {current_lr:>10.2e}"
                f"{marker}"
            )

    elapsed = time.time() - t0
    print(sep)
    print(f"Training complete in {elapsed:.1f}s")
    print(f"Best val MAE: {best_mae:.1f} kcal")
    print(f"Saved: {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train a regression head on cached backbone features."
    )
    p.add_argument(
        "--features",
        default="artifacts/features/cached_features.pt",
        help="Path to cached features (default: artifacts/features/cached_features.pt)",
    )
    p.add_argument(
        "--output",
        default="artifacts/models/best_head.pth",
        help="Output path for best head state dict (default: artifacts/models/best_head.pth)",
    )
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--huber-delta", type=float, default=50.0)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--mixup-alpha", type=float, default=0.3,
                    help="Feature-level Mixup alpha (0 disables)")
    p.add_argument("--no-mixup", action="store_true",
                    help="Disable feature-level Mixup")
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--eta-min", type=float, default=1e-6)
    p.add_argument("--val-split", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    p.add_argument("--log-every", type=int, default=10,
                    help="Print metrics every N epochs (default: 10)")
    return p


def main() -> None:
    args = build_parser().parse_args()
    device = torch.device(args.device) if args.device else None
    mixup_alpha = 0.0 if args.no_mixup else args.mixup_alpha

    train_head(
        features_path=Path(args.features),
        output_path=Path(args.output),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        huber_delta=args.huber_delta,
        dropout=args.dropout,
        mixup_alpha=mixup_alpha,
        warmup_epochs=args.warmup_epochs,
        eta_min=args.eta_min,
        val_split=args.val_split,
        seed=args.seed,
        device=device,
        log_every=args.log_every,
    )


if __name__ == "__main__":
    main()
