import io
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from food_calorie.config import ProjectConfig
from food_calorie.data import (
    decode_image_to_array,
    load_dataset_with_labels,
    load_image_bytes,
    resolve_h5_location,
    split_indices,
)


def test_resolve_h5_location():
    part, inner = resolve_h5_location(20042, images_per_part=10000)
    assert part == 3
    assert inner == 42


def test_split_indices_is_disjoint_and_complete():
    valid_indices = list(range(100))
    train_idx, val_idx, test_idx = split_indices(valid_indices, train_split=0.8, val_split=0.1, seed=42)

    combined = set(train_idx.tolist() + val_idx.tolist() + test_idx.tolist())
    assert len(combined) == 100
    assert len(set(train_idx).intersection(set(val_idx))) == 0
    assert len(set(train_idx).intersection(set(test_idx))) == 0
    assert len(set(val_idx).intersection(set(test_idx))) == 0


def test_load_dataset_with_labels(tmp_path: Path):
    csv_path = tmp_path / "mini.csv"
    df = pd.DataFrame(
        {
            "nutritional_profile": [
                '{"calories_kcal": 100}',
                '{"calories_kcal": 200}',
                "{}",
            ]
        }
    )
    df.to_csv(csv_path, index=False)

    config = ProjectConfig(csv_path=str(csv_path), num_h5_parts=1, images_per_part=10)
    loaded_df, valid_indices, labels_scaled, mean_cal, std_cal = load_dataset_with_labels(config)

    assert len(loaded_df) == 3
    assert valid_indices.tolist() == [0, 1]
    assert mean_cal == 150.0
    assert std_cal > 0
    assert labels_scaled.shape[0] == 3


def test_decode_image_to_array_shape_and_range():
    img = Image.new("RGB", (4, 4), color=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    image_bytes = buf.getvalue()

    arr = decode_image_to_array(image_bytes, image_size=8)
    assert arr.shape == (8, 8, 3)
    assert arr.min() >= 0.0
    assert arr.max() <= 1.0


def test_load_image_bytes_raises_when_missing_h5(tmp_path: Path):
    config = ProjectConfig(h5_pattern=str(tmp_path / "missing-part{}.h5"), images_per_part=10000, num_h5_parts=1)
    with pytest.raises(FileNotFoundError):
        load_image_bytes(42, config)


def test_split_indices_small_dataset_non_empty_splits():
    train_idx, val_idx, test_idx = split_indices([0, 1, 2], train_split=0.8, val_split=0.1, seed=42)
    assert len(train_idx) == 1
    assert len(val_idx) == 1
    assert len(test_idx) == 1


def test_split_indices_rejects_invalid_splits():
    with pytest.raises(ValueError):
        split_indices([0, 1, 2, 3], train_split=0.8, val_split=0.2, seed=42)

    with pytest.raises(ValueError):
        split_indices([0, 1, 2, 3], train_split=0.0, val_split=0.1, seed=42)


def test_split_indices_requires_minimum_samples():
    with pytest.raises(ValueError):
        split_indices([0, 1], train_split=0.8, val_split=0.1, seed=42)
