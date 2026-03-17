"""Prepare MM-Food-100K training CSV.

Extracts images from all H5 part files, parses calorie labels from the
nutritional_profile JSON column, and writes a CSV ready for train.py.

Output CSV columns: rgb_path, calories

Usage
-----
    uv run --python 3.12 scripts/prepare_mmfood_csv.py
    uv run --python 3.12 scripts/prepare_mmfood_csv.py --max-samples 20000
    uv run --python 3.12 scripts/prepare_mmfood_csv.py --out-dir /data/mmfood
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import warnings
from pathlib import Path

import h5py
import pandas as pd
from PIL import Image

# Suppress PIL decompression-bomb warning for very large food images
Image.MAX_IMAGE_PIXELS = None


# Default paths (adjust if your setup differs)
_DEFAULT_H5_DIR  = Path("/tmp")
_DEFAULT_H5_GLOB = "mm-food-100k-part*.h5"
_DEFAULT_CSV     = Path("MM-Food-100K.csv")
_DEFAULT_OUT_DIR = Path("data/mmfood")
_DEFAULT_OUT_CSV = Path("MM-Food-100K-train.csv")


def _sorted_h5_parts(h5_dir: Path, glob: str) -> list[Path]:
    parts = sorted(h5_dir.glob(glob), key=lambda p: _part_number(p.name))
    if not parts:
        raise FileNotFoundError(
            f"No H5 files found matching '{glob}' in {h5_dir}.\n"
            "Check --h5-dir or that the H5 files are present."
        )
    return parts


def _part_number(name: str) -> int:
    """Extract the numeric suffix from e.g. 'mm-food-100k-part3.h5' → 3."""
    import re
    m = re.search(r"part(\d+)", name)
    return int(m.group(1)) if m else 0


def prepare(
    meta_csv: Path,
    h5_dir: Path,
    h5_glob: str,
    out_dir: Path,
    out_csv: Path,
    max_samples: int | None,
    jpg_quality: int,
    skip_existing: bool,
) -> Path:
    """Extract images and labels; return path to the output CSV."""

    # ── Load metadata ─────────────────────────────────────────────────────────
    print(f"Reading metadata from {meta_csv} …")
    meta = pd.read_csv(meta_csv, usecols=["nutritional_profile"])

    # ── Collect H5 parts in sorted order ─────────────────────────────────────
    parts = _sorted_h5_parts(h5_dir, h5_glob)
    print(f"Found {len(parts)} H5 part(s): " + ", ".join(p.name for p in parts))

    # ── Prepare output directory ──────────────────────────────────────────────
    rgb_dir = out_dir / "rgb"
    rgb_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    global_idx = 0

    for part_path in parts:
        with h5py.File(part_path, "r") as f:
            images = f["images"]
            n_part = len(images)

            for local_idx in range(n_part):
                if max_samples is not None and global_idx >= max_samples:
                    break

                # ── Parse calories ─────────────────────────────────────────
                if global_idx >= len(meta):
                    break
                raw_profile = meta.iloc[global_idx]["nutritional_profile"]
                try:
                    profile  = json.loads(raw_profile)
                    calories = float(profile["calories_kcal"])
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    global_idx += 1
                    continue                     # skip rows with bad labels

                # ── Save image ─────────────────────────────────────────────
                img_path = rgb_dir / f"rgb_{global_idx:06d}.jpg"

                if not (skip_existing and img_path.exists()):
                    raw_bytes = images[local_idx]
                    if hasattr(raw_bytes, "tobytes"):
                        raw_bytes = raw_bytes.tobytes()
                    img = Image.open(io.BytesIO(bytes(raw_bytes))).convert("RGB")
                    img.save(img_path, quality=jpg_quality, optimize=True)

                rows.append({"rgb_path": str(img_path), "calories": calories})
                global_idx += 1

                if global_idx % 5_000 == 0:
                    print(f"  … {global_idx:,} images processed")

        if max_samples is not None and global_idx >= max_samples:
            break

    # ── Write output CSV ──────────────────────────────────────────────────────
    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    print(f"\nDone!  {len(df):,} samples  →  {out_csv}")
    print(f"Calorie range: {df['calories'].min():.0f} – {df['calories'].max():.0f} kcal")
    print(f"Image dir:     {rgb_dir}")
    print(f"\nNow train with:")
    print(f"  uv run train.py --csv {out_csv}")
    return out_csv


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Extract MM-Food-100K images from H5 files and create a "
                    "train-ready CSV (rgb_path, calories)."
    )
    p.add_argument(
        "--meta-csv", default=str(_DEFAULT_CSV),
        help=f"Path to MM-Food-100K.csv (default: {_DEFAULT_CSV})",
    )
    p.add_argument(
        "--h5-dir", default=str(_DEFAULT_H5_DIR),
        help=f"Directory containing H5 part files (default: {_DEFAULT_H5_DIR})",
    )
    p.add_argument(
        "--h5-glob", default=_DEFAULT_H5_GLOB,
        help=f"Glob pattern for H5 files (default: {_DEFAULT_H5_GLOB})",
    )
    p.add_argument(
        "--out-dir", default=str(_DEFAULT_OUT_DIR),
        help=f"Directory to write extracted images (default: {_DEFAULT_OUT_DIR})",
    )
    p.add_argument(
        "--out-csv", default=str(_DEFAULT_OUT_CSV),
        help=f"Output CSV path (default: {_DEFAULT_OUT_CSV})",
    )
    p.add_argument(
        "--max-samples", type=int, default=None,
        help="Limit total samples (default: all 100K)",
    )
    p.add_argument(
        "--jpg-quality", type=int, default=90,
        help="JPEG save quality 1-95 (default: 90)",
    )
    p.add_argument(
        "--skip-existing", action="store_true",
        help="Skip saving images that already exist on disk (resume mode)",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()
    prepare(
        meta_csv      = Path(args.meta_csv),
        h5_dir        = Path(args.h5_dir),
        h5_glob       = args.h5_glob,
        out_dir       = Path(args.out_dir),
        out_csv       = Path(args.out_csv),
        max_samples   = args.max_samples,
        jpg_quality   = args.jpg_quality,
        skip_existing = args.skip_existing,
    )


if __name__ == "__main__":
    main()
