"""Unit tests for train_pipeline: train_one_epoch, validate, _split_df,
save_checkpoint.  All tests run on CPU with a tiny synthetic model and
in-memory DataLoaders — no real images, no HuggingFace weights loaded."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pd    = pytest.importorskip("pandas")

import torch.nn as nn
from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

from food_calorie.train_pipeline import (
    _split_df,
    build_dataloaders,
    train_one_epoch,
    validate,
    save_checkpoint,
)
from food_calorie.training_config import (
    TrainingConfig,
    build_criterion,
    build_optimizer,
    build_scheduler,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

class _TinyRegressor(nn.Module):
    """Tiny single-input model mimicking CaloriePredictor.forward(rgb) → (B,)."""

    def __init__(self, img_size: int = 8) -> None:
        super().__init__()
        self.net = nn.Linear(3 * img_size * img_size, 1)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.net(rgb.flatten(1)).squeeze(1)   # (B,)


def _make_loader(n: int = 8, img_size: int = 8, batch_size: int = 4) -> DataLoader:
    """Return a DataLoader with synthetic (rgb, calories) 2-tuples."""
    rgb      = torch.rand(n, 3, img_size, img_size)
    calories = torch.rand(n) * 500 + 200
    ds = TensorDataset(rgb, calories)
    return DataLoader(ds, batch_size=batch_size, shuffle=False)


def _make_cfg(**overrides) -> TrainingConfig:
    defaults = dict(
        epochs=2, learning_rate=1e-3, mixup_alpha=0.2,
        huber_delta=50.0, warmup_epochs=0, patience=5, grad_clip=1.0,
    )
    defaults.update(overrides)
    return TrainingConfig(**defaults)


CPU = torch.device("cpu")


# ---------------------------------------------------------------------------
# _split_df
# ---------------------------------------------------------------------------

def test_split_df_total_rows_preserved():
    df = pd.DataFrame({"a": range(100)})
    train, val = _split_df(df, val_split=0.2, seed=0)
    assert len(train) + len(val) == 100


def test_split_df_val_fraction_approx():
    df = pd.DataFrame({"a": range(200)})
    _, val = _split_df(df, val_split=0.1, seed=42)
    assert len(val) == pytest.approx(20, abs=1)


def test_split_df_no_overlap():
    df = pd.DataFrame({"id": range(50)})
    train, val = _split_df(df, val_split=0.2, seed=7)
    assert set(train["id"]).isdisjoint(set(val["id"]))


def test_split_df_min_one_val_row():
    df = pd.DataFrame({"a": [42]})
    _, val = _split_df(df, val_split=0.1, seed=0)
    assert len(val) >= 1


# ---------------------------------------------------------------------------
# train_one_epoch
# ---------------------------------------------------------------------------

def test_train_one_epoch_returns_scalar():
    model     = _TinyRegressor()
    loader    = _make_loader()
    cfg       = _make_cfg()
    criterion = build_criterion(delta=cfg.huber_delta)
    optimizer = build_optimizer(model, cfg)
    scaler    = torch.amp.GradScaler("cuda", enabled=False)

    loss = train_one_epoch(
        model, loader, criterion, optimizer, scaler, cfg, CPU, amp_enabled=False
    )
    assert isinstance(loss, float)
    assert loss >= 0.0


def test_train_one_epoch_loss_is_finite():
    model     = _TinyRegressor()
    loader    = _make_loader(n=16, batch_size=8)
    cfg       = _make_cfg()
    criterion = build_criterion()
    optimizer = build_optimizer(model, cfg)
    scaler    = torch.amp.GradScaler("cuda", enabled=False)

    loss = train_one_epoch(
        model, loader, criterion, optimizer, scaler, cfg, CPU, amp_enabled=False
    )
    assert torch.isfinite(torch.tensor(loss))


def test_train_one_epoch_updates_weights():
    model     = _TinyRegressor()
    before    = [p.clone() for p in model.parameters()]
    loader    = _make_loader(n=16, batch_size=8)
    cfg       = _make_cfg(learning_rate=1e-2)
    criterion = build_criterion()
    optimizer = build_optimizer(model, cfg)
    scaler    = torch.amp.GradScaler("cuda", enabled=False)

    train_one_epoch(
        model, loader, criterion, optimizer, scaler, cfg, CPU, amp_enabled=False
    )
    assert any(not torch.equal(b, a) for b, a in zip(before, model.parameters()))


def test_train_one_epoch_mixup_disabled():
    model     = _TinyRegressor()
    loader    = _make_loader()
    cfg       = _make_cfg(mixup_alpha=0.0)
    criterion = build_criterion()
    optimizer = build_optimizer(model, cfg)
    scaler    = torch.amp.GradScaler("cuda", enabled=False)

    loss = train_one_epoch(
        model, loader, criterion, optimizer, scaler, cfg, CPU, amp_enabled=False
    )
    assert loss >= 0.0


def test_train_loader_produces_two_tuples():
    """Loader must yield (rgb, calories) 2-tuples, not 3-tuples."""
    loader = _make_loader()
    for batch in loader:
        assert len(batch) == 2
        rgb, cals = batch
        assert rgb.ndim == 4
        assert cals.ndim == 1
        break


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------

def test_validate_returns_three_floats():
    model     = _TinyRegressor()
    result    = validate(model, _make_loader(), build_criterion(), CPU)
    assert len(result) == 3
    avg_loss, mae, mape = result
    assert all(isinstance(v, float) for v in (avg_loss, mae, mape))


def test_validate_mae_non_negative():
    _, mae, _ = validate(_TinyRegressor(), _make_loader(n=20, batch_size=5),
                         build_criterion(), CPU)
    assert mae >= 0.0


def test_validate_mape_non_negative():
    _, _, mape = validate(_TinyRegressor(), _make_loader(n=20, batch_size=5),
                          build_criterion(), CPU)
    assert mape >= 0.0


def test_validate_perfect_predictions_zero_mae():
    class _PerfectModel(nn.Module):
        def forward(self, rgb: torch.Tensor) -> torch.Tensor:
            return torch.zeros(rgb.size(0))

    loader = DataLoader(
        TensorDataset(torch.rand(8, 3, 8, 8), torch.zeros(8)),
        batch_size=4,
    )
    _, mae, _ = validate(_PerfectModel(), loader, build_criterion(), CPU)
    assert mae == pytest.approx(0.0, abs=1e-6)


def test_validate_mape_near_zero_denominator_handled():
    loader = DataLoader(
        TensorDataset(
            torch.rand(4, 3, 8, 8),
            torch.tensor([1e-12, 1e-12, 1e-12, 1e-12]),
        ),
        batch_size=4,
    )
    _, _, mape = validate(_TinyRegressor(), loader, build_criterion(), CPU)
    assert torch.isfinite(torch.tensor(mape))


def test_validate_does_not_update_weights():
    model  = _TinyRegressor()
    before = [p.clone() for p in model.parameters()]
    validate(model, _make_loader(), build_criterion(), CPU)
    for b, a in zip(before, model.parameters()):
        assert torch.equal(b, a)


# ---------------------------------------------------------------------------
# save_checkpoint
# ---------------------------------------------------------------------------

def test_save_checkpoint_creates_file(tmp_path):
    model     = _TinyRegressor()
    cfg       = _make_cfg()
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    ckpt      = tmp_path / "best_model.pth"
    save_checkpoint(ckpt, model, optimizer, scheduler, epoch=3,
                    val_mae=42.0, val_mape=10.5)
    assert ckpt.exists()


def test_save_checkpoint_contains_required_keys(tmp_path):
    model     = _TinyRegressor()
    cfg       = _make_cfg()
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    ckpt      = tmp_path / "best_model.pth"
    save_checkpoint(ckpt, model, optimizer, scheduler, epoch=5,
                    val_mae=35.0, val_mape=8.0)
    data = torch.load(ckpt, weights_only=False)
    for key in ("epoch", "model_state_dict", "optimizer_state_dict",
                "scheduler_state_dict", "val_mae", "val_mape"):
        assert key in data, f"Missing key: {key}"


def test_save_checkpoint_values_round_trip(tmp_path):
    model     = _TinyRegressor()
    cfg       = _make_cfg()
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    ckpt      = tmp_path / "best_model.pth"
    save_checkpoint(ckpt, model, optimizer, scheduler, epoch=7,
                    val_mae=99.9, val_mape=14.2)
    data = torch.load(ckpt, weights_only=False)
    assert data["epoch"]    == 7
    assert data["val_mae"]  == pytest.approx(99.9)
    assert data["val_mape"] == pytest.approx(14.2)


def test_best_checkpoint_only_written_on_improvement(tmp_path):
    model     = _TinyRegressor()
    cfg       = _make_cfg()
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    best_ckpt = tmp_path / "best_model.pth"
    best_mae  = float("inf")

    rounds = [(100.0, True), (120.0, False), (80.0, True), (80.0, False)]
    for mae, should_save in rounds:
        improved = mae < best_mae
        if improved:
            best_mae = mae
            save_checkpoint(best_ckpt, model, optimizer, scheduler,
                            epoch=1, val_mae=mae, val_mape=0.0)
        assert improved == should_save, f"mae={mae}: expected improved={should_save}"

    data = torch.load(best_ckpt, weights_only=False)
    assert data["val_mae"] == pytest.approx(80.0)
