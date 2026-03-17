"""Tests for MMFoodDataset (torch_dataset.py)."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")
pd    = pytest.importorskip("pandas")

from food_calorie.torch_dataset import MMFoodDataset


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def rgb_df(tmp_path):
    """Minimal dataframe with rgb_path + calories (no depth_path)."""
    imgs = []
    for i in range(4):
        p = tmp_path / f"food_{i}.png"
        Image.new("RGB", (64, 64), color=(i * 60, 120, 80)).save(p)
        imgs.append({"rgb_path": str(p), "calories": 200.0 + i * 100})
    return pd.DataFrame(imgs)


@pytest.fixture()
def legacy_df(tmp_path):
    """Dataframe that still carries a depth_path column (legacy format)."""
    p = tmp_path / "food.png"
    Image.new("RGB", (64, 64)).save(p)
    return pd.DataFrame(
        [{"rgb_path": str(p), "depth_path": "/old/depth.png", "calories": 350.0}]
    )


# ---------------------------------------------------------------------------
# Basic behaviour
# ---------------------------------------------------------------------------

class TestMMFoodDataset:

    def test_returns_two_tuple(self, rgb_df):
        ds   = MMFoodDataset(rgb_df, image_size=64, augment=False)
        item = ds[0]
        assert len(item) == 2, (
            "Dataset must return (rgb, calorie) — not a 3-tuple"
        )

    def test_rgb_shape(self, rgb_df):
        ds  = MMFoodDataset(rgb_df, image_size=64, augment=False)
        rgb, _ = ds[0]
        assert rgb.shape == (3, 64, 64), f"Unexpected shape: {rgb.shape}"

    def test_rgb_dtype(self, rgb_df):
        ds  = MMFoodDataset(rgb_df, image_size=64, augment=False)
        rgb, _ = ds[0]
        assert rgb.dtype == torch.float32

    def test_calorie_is_scalar(self, rgb_df):
        ds  = MMFoodDataset(rgb_df, image_size=64, augment=False)
        _, calorie = ds[0]
        assert isinstance(calorie, torch.Tensor)
        assert calorie.ndim == 0, "Calorie must be a 0-d tensor"
        assert calorie.dtype == torch.float32

    def test_calorie_value(self, rgb_df):
        ds  = MMFoodDataset(rgb_df, image_size=64, augment=False)
        _, calorie = ds[0]
        assert float(calorie.item()) == pytest.approx(200.0)

    def test_length(self, rgb_df):
        ds = MMFoodDataset(rgb_df, image_size=64, augment=False)
        assert len(ds) == 4

    def test_no_depth_tensor_in_output(self, rgb_df):
        """Explicitly guard against accidental 3-tuple regression."""
        ds   = MMFoodDataset(rgb_df, image_size=64, augment=False)
        item = ds[0]
        assert not (
            len(item) == 3
            and isinstance(item[1], torch.Tensor)
            and item[1].ndim == 3
            and item[1].shape[0] == 1
        ), "Output looks like old (rgb, depth, calorie) 3-tuple"

    def test_missing_rgb_path_column_raises(self, tmp_path):
        bad_df = pd.DataFrame([{"calories": 300.0}])
        with pytest.raises(ValueError, match="rgb_path"):
            MMFoodDataset(bad_df)

    def test_missing_calories_column_raises(self, tmp_path):
        p = tmp_path / "img.png"
        Image.new("RGB", (32, 32)).save(p)
        bad_df = pd.DataFrame([{"rgb_path": str(p)}])
        with pytest.raises(ValueError, match="calories"):
            MMFoodDataset(bad_df)

    def test_legacy_depth_path_emits_deprecation_warning(self, legacy_df):
        with pytest.warns(DeprecationWarning, match="depth_path"):
            MMFoodDataset(legacy_df, image_size=64, augment=False)

    def test_legacy_dataset_still_usable(self, legacy_df):
        """Despite the warning, the dataset should work correctly."""
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            ds = MMFoodDataset(legacy_df, image_size=64, augment=False)
        assert len(ds) == 1
        rgb, calorie = ds[0]
        assert rgb.shape == (3, 64, 64)
        assert float(calorie.item()) == pytest.approx(350.0)

    def test_augment_false_val_no_error(self, rgb_df):
        ds = MMFoodDataset(rgb_df, image_size=32, augment=False)
        rgb, _ = ds[0]
        assert rgb.shape == (3, 32, 32)

    def test_custom_image_size(self, rgb_df):
        ds = MMFoodDataset(rgb_df, image_size=128, augment=False)
        rgb, _ = ds[0]
        assert rgb.shape == (3, 128, 128)
