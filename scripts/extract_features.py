"""One-time GPU feature extraction from CaloriePredictor backbone.

Hooks into the model to capture the 896-dim fused features (768 Swin + 128
depth) **before** the regression head, then saves features + labels to disk
for fast head-only training.

Usage
-----
    python scripts/extract_features.py
    python scripts/extract_features.py --checkpoint artifacts/models/best_model.pth
    python scripts/extract_features.py --batch-size 32 --num-workers 4
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = str(ROOT_DIR / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from food_calorie.calorie_predictor import CaloriePredictor
from food_calorie.torch_dataset import MMFoodDataset


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def extract_features(
    checkpoint: Path,
    csv_path: Path,
    output_path: Path,
    batch_size: int = 16,
    num_workers: int = 0,
    device: torch.device | None = None,
) -> None:
    """Extract 896-dim fused features from all images and save to disk.

    The function hooks into ``CaloriePredictor.head`` to capture the input
    to the regression head (i.e. the 896-dim concatenation of Swin pooler
    output and depth features).

    Parameters
    ----------
    checkpoint:
        Path to a CaloriePredictor checkpoint (``best_model.pth``).
    csv_path:
        CSV with ``rgb_path`` and ``calories`` columns.
    output_path:
        Destination ``.pt`` file for the cached features dict.
    batch_size:
        Inference batch size (no gradients, so can be larger than training).
    num_workers:
        DataLoader workers.
    device:
        Compute device (auto-detected if ``None``).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load model ─────────────────────────────────────────────────────────
    print(f"Loading checkpoint: {checkpoint}")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)

    model = CaloriePredictor()
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  Missing keys: {missing}")
    if unexpected:
        print(f"  Unexpected keys: {unexpected}")
    model.to(device).eval()

    # ── Hook to capture fused features before the head ─────────────────────
    captured_features: list[torch.Tensor] = []

    def _hook_fn(module, input, output):
        # input is a tuple; input[0] is the (B, 896) fused tensor
        captured_features.append(input[0].detach().cpu())

    # Register hook on the first layer of the head (LayerNorm)
    # This captures the input to self.head, which is the 896-dim fused vector
    hook_handle = model.head[0].register_forward_hook(_hook_fn)

    # ── Dataset (no augmentation) ──────────────────────────────────────────
    print(f"Loading dataset: {csv_path}")
    df = pd.read_csv(csv_path)
    dataset = MMFoodDataset(df, augment=False)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    print(f"Extracting features from {len(dataset)} images "
          f"(batch_size={batch_size}) ...")

    all_labels: list[torch.Tensor] = []
    all_paths: list[str] = dataset._rgb_paths  # preserve original order

    t0 = time.time()
    with torch.no_grad():
        for batch_idx, (rgb, calories) in enumerate(loader):
            rgb = rgb.to(device, non_blocking=True)
            _ = model(rgb)  # forward pass triggers the hook
            all_labels.append(calories)

            if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == len(loader):
                elapsed = time.time() - t0
                n_done = min((batch_idx + 1) * batch_size, len(dataset))
                rate = n_done / elapsed
                print(f"  [{n_done:>6}/{len(dataset)}] "
                      f"{elapsed:.1f}s ({rate:.1f} img/s)")

    hook_handle.remove()

    # ── Concatenate and save ───────────────────────────────────────────────
    features = torch.cat(captured_features, dim=0)  # (N, 896)
    labels = torch.cat(all_labels, dim=0)            # (N,)

    print(f"\nFeatures shape: {features.shape}")
    print(f"Labels shape:   {labels.shape}")
    assert features.shape[0] == labels.shape[0] == len(all_paths), (
        f"Size mismatch: features={features.shape[0]}, "
        f"labels={labels.shape[0]}, paths={len(all_paths)}"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cache = {
        "features": features,
        "labels": labels,
        "paths": all_paths,
    }
    torch.save(cache, output_path)

    file_size_mb = output_path.stat().st_size / 1024 / 1024
    total_time = time.time() - t0
    print(f"\nSaved: {output_path} ({file_size_mb:.1f} MB)")
    print(f"Total time: {total_time:.1f}s")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Extract cached 896-dim features from CaloriePredictor "
                    "backbone for fast head-only training."
    )
    p.add_argument(
        "--checkpoint",
        default="artifacts/models/best_model.pth",
        help="Path to CaloriePredictor checkpoint (default: artifacts/models/best_model.pth)",
    )
    p.add_argument(
        "--csv",
        default="MM-Food-100K-train.csv",
        help="Training CSV with rgb_path, calories columns (default: MM-Food-100K-train.csv)",
    )
    p.add_argument(
        "--output",
        default="artifacts/features/cached_features.pt",
        help="Output path for cached features (default: artifacts/features/cached_features.pt)",
    )
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default=None, help="Device (auto-detected if omitted)")
    return p


def main() -> None:
    args = build_parser().parse_args()
    device = torch.device(args.device) if args.device else None
    extract_features(
        checkpoint=Path(args.checkpoint),
        csv_path=Path(args.csv),
        output_path=Path(args.output),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
    )


if __name__ == "__main__":
    main()
