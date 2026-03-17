"""MMFoodDataset: RGB-only food calorie dataset.

Depth maps are generated on-the-fly inside :class:`CaloriePredictor` by the
frozen Depth Anything V2 branch — no ``depth_path`` column needed.

Required CSV columns: ``rgb_path``, ``calories``.
"""
from __future__ import annotations

import warnings

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

# Some food images are very high-resolution; silence the decompression-bomb
# warning — images are trusted data from the MM-Food-100K dataset.
Image.MAX_IMAGE_PIXELS = None


def _check_required_columns(df: pd.DataFrame) -> None:
    required = {"rgb_path", "calories"}
    missing  = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")


class MMFoodDataset(Dataset):
    """PyTorch dataset for food calorie regression from RGB images.

    Depth maps are **not** loaded from disk.  They are produced on-the-fly by
    the frozen Depth Anything V2 branch inside :class:`CaloriePredictor`.

    Parameters
    ----------
    dataframe:
        A ``pandas.DataFrame`` with at minimum the columns ``rgb_path`` and
        ``calories``.  A ``DeprecationWarning`` is emitted if a ``depth_path``
        column is present (it is silently ignored).
    image_size:
        Spatial size to which every image is resized (default ``224``).
    augment:
        When ``True`` (default) apply random horizontal flip, RandAugment, and
        colour jitter to training images.  Set to ``False`` for validation /
        inference loaders.
    rgb_mean:
        Per-channel means for ImageNet normalisation.
    rgb_std:
        Per-channel standard deviations for ImageNet normalisation.

    Returns (per item)
    ------------------
    rgb_tensor : ``(3, image_size, image_size)`` float32, normalised.
    calorie    : scalar float32 tensor.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_size: int = 224,
        augment: bool = True,
        rgb_mean: tuple[float, ...] = (0.485, 0.456, 0.406),
        rgb_std:  tuple[float, ...] = (0.229, 0.224, 0.225),
    ) -> None:
        if "depth_path" in dataframe.columns:
            warnings.warn(
                "The 'depth_path' column is no longer used — depth maps are "
                "generated on-the-fly by Depth Anything V2 inside the model.",
                DeprecationWarning,
                stacklevel=2,
            )
        _check_required_columns(dataframe)
        df = dataframe.reset_index(drop=True)
        # Pre-extract columns as plain lists for O(1) __getitem__ (avoids
        # per-sample pandas iloc overhead over 100K iterations).
        self._rgb_paths: list[str]   = df["rgb_path"].tolist()
        self._calories:  list[float] = df["calories"].tolist()

        aug_ops: list = (
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandAugment(num_ops=2, magnitude=9),
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.1
                ),
            ]
            if augment
            else []
        )

        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    (image_size, image_size),
                    interpolation=InterpolationMode.BILINEAR,
                ),
                *aug_ops,
                transforms.ToTensor(),
                transforms.Normalize(mean=rgb_mean, std=rgb_std),
            ]
        )

    def __len__(self) -> int:
        return len(self._rgb_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img        = Image.open(self._rgb_paths[idx]).convert("RGB")
        rgb_tensor = self.transform(img)
        calorie    = torch.tensor(self._calories[idx], dtype=torch.float32)
        return rgb_tensor, calorie
