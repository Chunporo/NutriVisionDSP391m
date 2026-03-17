import io
import os

import h5py
import numpy as np
import pandas as pd
from PIL import Image

from .config import ProjectConfig
from .parsing import parse_calories


def resolve_h5_location(global_index: int, images_per_part: int):
    part_number = global_index // images_per_part + 1
    inner_index = global_index % images_per_part
    return part_number, inner_index


def load_image_bytes(global_index: int, config: ProjectConfig):
    part_number, inner_index = resolve_h5_location(global_index, config.images_per_part)
    h5_path = config.h5_pattern.format(part_number)

    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"HDF5 file not found: {h5_path}")

    with h5py.File(h5_path, "r") as f:
        if inner_index >= len(f["images"]):
            raise IndexError(f"Index {inner_index} out of range for {h5_path}")
        return f["images"][inner_index], h5_path, part_number, inner_index


def decode_image_to_array(image_bytes, image_size: int):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((image_size, image_size))
    return np.asarray(image, dtype=np.float32) / 255.0


def load_dataset_with_labels(config: ProjectConfig):
    df = pd.read_csv(config.csv_path)
    if len(df) > config.total_images:
        df = df.iloc[: config.total_images].copy()

    df["calories"] = df["nutritional_profile"].apply(parse_calories)
    valid = df["calories"].notna()
    valid_indices = df.index[valid].to_numpy(dtype=np.int64)

    if len(valid_indices) == 0:
        raise RuntimeError("No valid calorie labels found in CSV.")

    calories = df["calories"].to_numpy(dtype=np.float32)
    mean_cal = float(np.nanmean(calories[valid_indices]))
    std_cal = float(np.nanstd(calories[valid_indices]))
    if std_cal < 1e-6:
        std_cal = 1.0

    labels_scaled = np.zeros(len(df), dtype=np.float32)
    labels_scaled[valid_indices] = (calories[valid_indices] - mean_cal) / std_cal

    return df, valid_indices, labels_scaled, mean_cal, std_cal


def split_indices(valid_indices, train_split: float, val_split: float, seed: int):
    valid_indices = np.asarray(valid_indices, dtype=np.int64)
    if len(valid_indices) < 3:
        raise ValueError("At least 3 valid samples are required to create train/val/test splits.")
    if not (0.0 < train_split < 1.0):
        raise ValueError("train_split must be between 0 and 1.")
    if not (0.0 < val_split < 1.0):
        raise ValueError("val_split must be between 0 and 1.")
    if train_split + val_split >= 1.0:
        raise ValueError("train_split + val_split must be < 1.0 so test split is non-empty.")

    rng = np.random.default_rng(seed)
    shuffled = valid_indices.copy()
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = max(1, int(n_total * train_split))
    n_val = max(1, int(n_total * val_split))

    # Guarantee a non-empty test set while keeping train/val non-empty.
    while n_train + n_val >= n_total:
        if n_val > 1:
            n_val -= 1
        elif n_train > 1:
            n_train -= 1
        else:
            break

    train_idx = shuffled[:n_train]
    val_idx = shuffled[n_train:n_train + n_val]
    test_idx = shuffled[n_train + n_val:]

    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        raise ValueError("Unable to create non-empty train/val/test splits from provided inputs.")

    return train_idx, val_idx, test_idx
