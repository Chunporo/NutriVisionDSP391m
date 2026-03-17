import argparse
import os

import pandas as pd
from PIL import Image
import io

from .config import ProjectConfig
from .data import load_dataset_with_labels, load_image_bytes
from .parsing import parse_list_field, parse_nutritional_profile


def summarize_dataset(df):
    print("Dataset summary")
    print("=" * 80)
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Column names: {', '.join(df.columns)}")
    print()

    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        print("Missing values: none")
    else:
        print("Missing values by column:")
        for name, count in missing.items():
            print(f"  {name}: {count}")


def inspect_index(df, global_index, config: ProjectConfig, output_path=None):
    if global_index < 0 or global_index >= len(df):
        raise IndexError(f"Index {global_index} out of range. Valid range: 0 to {len(df)-1}")

    row = df.iloc[global_index]
    image_bytes, h5_path, part_number, inner_index = load_image_bytes(global_index, config)

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    if output_path is None:
        output_path = f"artifacts/inspection/dataset_index_{global_index}.png"
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    image.save(output_path)

    nutrition = parse_nutritional_profile(row.get("nutritional_profile"))
    ingredients = parse_list_field(row.get("ingredients"))
    portion_size = parse_list_field(row.get("portion_size"))

    print("Index inspection")
    print("=" * 80)
    print(f"Global CSV index: {global_index}")
    print(f"HDF5 file: {h5_path}")
    print(f"HDF5 part number: {part_number}")
    print(f"Inner HDF5 index: {inner_index}")
    print(f"Saved image: {output_path}")
    print()
    print("Row metadata")
    print(f"  image_url: {row.get('image_url', '')}")
    print(f"  dish_name: {row.get('dish_name', '')}")
    print(f"  food_type: {row.get('food_type', '')}")
    print(f"  cooking_method: {row.get('cooking_method', '')}")
    print(f"  ingredients: {ingredients}")
    print(f"  portion_size: {portion_size}")
    print(f"  nutritional_profile: {nutrition}")


def build_parser():
    cfg = ProjectConfig()
    parser = argparse.ArgumentParser(description="Inspect MM-Food-100K rows and linked HDF5 images")
    parser.add_argument("--csv", default=cfg.csv_path)
    parser.add_argument("--h5-pattern", default=cfg.h5_pattern)
    parser.add_argument("--images-per-part", type=int, default=cfg.images_per_part)
    parser.add_argument("--num-h5-parts", type=int, default=cfg.num_h5_parts)
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--skip-summary", action="store_true")
    parser.add_argument("--index", type=int)
    parser.add_argument("--output")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    config = ProjectConfig(
        csv_path=args.csv,
        h5_pattern=args.h5_pattern,
        images_per_part=args.images_per_part,
        num_h5_parts=args.num_h5_parts,
    )

    df, _, _, _, _ = load_dataset_with_labels(config)

    if not args.skip_summary:
        summarize_dataset(df)

    if args.summary_only:
        return

    if args.index is None:
        print("Provide --index to inspect a specific row/image pair.")
        return

    inspect_index(df, args.index, config, args.output)


if __name__ == "__main__":
    main()
