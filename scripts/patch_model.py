"""Reassemble the full CaloriePredictor with a retrained regression head.

Loads the original full model checkpoint, replaces the head state dict with
the trained head from ``train_head.py``, and saves a new full checkpoint that
is drop-in compatible with ``inference.py``.

Usage
-----
    python scripts/patch_model.py
    python scripts/patch_model.py --base artifacts/models/best_model.pth \
                                  --head artifacts/models/best_head.pth  \
                                  --output artifacts/models/best_model_v2.pth
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = str(ROOT_DIR / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from food_calorie.calorie_predictor import CaloriePredictor


def patch_model(
    base_checkpoint: Path,
    head_checkpoint: Path,
    output_path: Path,
) -> None:
    """Replace the regression head in a full checkpoint and save.

    Parameters
    ----------
    base_checkpoint:
        Path to the original ``best_model.pth`` (full CaloriePredictor).
    head_checkpoint:
        Path to ``best_head.pth`` (head-only state dict from ``train_head.py``).
    output_path:
        Where to save the patched full checkpoint.
    """
    device = torch.device("cpu")

    # ── Load original full model ───────────────────────────────────────────
    print(f"Loading base model:  {base_checkpoint}")
    ckpt = torch.load(base_checkpoint, map_location=device, weights_only=False)
    base_state = ckpt.get("model_state_dict", ckpt)

    model = CaloriePredictor()
    missing, unexpected = model.load_state_dict(base_state, strict=False)
    if missing:
        print(f"  Missing keys (base): {missing}")
    if unexpected:
        print(f"  Unexpected keys (base): {unexpected}")

    # ── Load trained head ──────────────────────────────────────────────────
    print(f"Loading trained head: {head_checkpoint}")
    head_state = torch.load(head_checkpoint, map_location=device, weights_only=True)

    # Verify head state dict keys match model.head
    model_head_keys = set(model.head.state_dict().keys())
    loaded_head_keys = set(head_state.keys())
    if model_head_keys != loaded_head_keys:
        print(f"  WARNING: Key mismatch!")
        print(f"    Expected: {sorted(model_head_keys)}")
        print(f"    Got:      {sorted(loaded_head_keys)}")

    model.head.load_state_dict(head_state)
    print("  Head weights replaced successfully.")

    # ── Quick sanity check ─────────────────────────────────────────────────
    # Verify the head is now different from the base model's head
    for key in head_state:
        full_key = f"head.{key}"
        if full_key in base_state:
            if not torch.equal(base_state[full_key], head_state[key]):
                print(f"  Confirmed: head.{key} has changed")
                break
    else:
        print("  NOTE: Head weights appear unchanged from base model")

    # ── Save patched checkpoint ────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save in the same format as train_pipeline.save_checkpoint
    patched_ckpt = {
        "epoch": ckpt.get("epoch", 0),
        "model_state_dict": model.state_dict(),
        "val_mae": ckpt.get("val_mae", None),
        "val_mape": ckpt.get("val_mape", None),
        "patched": True,  # mark as patched
        "base_checkpoint": str(base_checkpoint),
        "head_checkpoint": str(head_checkpoint),
    }
    torch.save(patched_ckpt, output_path)

    file_size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"\nSaved patched model: {output_path} ({file_size_mb:.1f} MB)")
    print(f"\nUsage:")
    print(f"  python inference.py --image <path> --checkpoint {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Patch CaloriePredictor with a retrained regression head."
    )
    p.add_argument(
        "--base",
        default="artifacts/models/best_model.pth",
        help="Base full model checkpoint (default: artifacts/models/best_model.pth)",
    )
    p.add_argument(
        "--head",
        default="artifacts/models/best_head.pth",
        help="Trained head state dict (default: artifacts/models/best_head.pth)",
    )
    p.add_argument(
        "--output",
        default="artifacts/models/best_model_v2.pth",
        help="Output path for patched model (default: artifacts/models/best_model_v2.pth)",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()
    patch_model(
        base_checkpoint=Path(args.base),
        head_checkpoint=Path(args.head),
        output_path=Path(args.output),
    )


if __name__ == "__main__":
    main()
