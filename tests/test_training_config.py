"""Tests for training_config: criterion, optimizer, scheduler, and Mixup."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, SequentialLR

from food_calorie.training_config import (
    TrainingConfig,
    apply_mixup_for_regression,
    build_criterion,
    build_optimizer,
    build_scheduler,
)


# ---------------------------------------------------------------------------
# build_criterion
# ---------------------------------------------------------------------------

def test_criterion_is_huber_loss():
    assert isinstance(build_criterion(), nn.HuberLoss)


def test_criterion_custom_delta():
    c = build_criterion(delta=25.0)
    assert c.delta == 25.0


def test_criterion_default_delta_50():
    c = build_criterion()
    assert c.delta == pytest.approx(50.0)


def test_criterion_reduction_mean():
    c   = build_criterion()
    out = c(torch.tensor([[2.0], [3.0]]), torch.tensor([[2.5], [2.5]]))
    assert out.shape == torch.Size([])    # scalar


# ---------------------------------------------------------------------------
# build_optimizer
# ---------------------------------------------------------------------------

def test_optimizer_is_adamw():
    model = nn.Linear(4, 1)
    cfg   = TrainingConfig(learning_rate=1e-3)
    assert isinstance(build_optimizer(model, cfg), AdamW)


def test_optimizer_two_param_groups_for_swin():
    """Swin params get a 0.1× LR group; others get the full LR."""

    class _FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.swin_layer = nn.Linear(4, 4)
            self.head       = nn.Linear(4, 1)

    model = _FakeModel()
    cfg   = TrainingConfig(learning_rate=1e-3)
    opt   = build_optimizer(model, cfg)

    # Should have exactly 2 groups (swin + head)
    assert len(opt.param_groups) == 2

    lrs = sorted(g["lr"] for g in opt.param_groups)
    assert lrs[0] == pytest.approx(1e-4)   # backbone: 0.1×
    assert lrs[1] == pytest.approx(1e-3)   # head: 1×


def test_optimizer_frozen_params_excluded():
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 1))
    for p in model[0].parameters():
        p.requires_grad = False

    cfg = TrainingConfig(learning_rate=1e-3)
    opt = build_optimizer(model, cfg)
    n_opt = sum(len(g["params"]) for g in opt.param_groups)
    n_trainable = sum(1 for p in model.parameters() if p.requires_grad)
    assert n_opt == n_trainable


# ---------------------------------------------------------------------------
# build_scheduler
# ---------------------------------------------------------------------------

def test_scheduler_with_warmup_is_sequential():
    model = nn.Linear(4, 1)
    cfg   = TrainingConfig(epochs=20, warmup_epochs=3, eta_min=1e-6)
    opt   = build_optimizer(model, cfg)
    sched = build_scheduler(opt, cfg)
    assert isinstance(sched, SequentialLR)


def test_scheduler_without_warmup_is_cosine():
    model = nn.Linear(4, 1)
    cfg   = TrainingConfig(epochs=20, warmup_epochs=0, eta_min=1e-6)
    opt   = build_optimizer(model, cfg)
    sched = build_scheduler(opt, cfg)
    assert isinstance(sched, CosineAnnealingLR)


def test_scheduler_lr_decreases_over_epochs():
    model = nn.Linear(4, 1)
    cfg   = TrainingConfig(epochs=10, warmup_epochs=0, learning_rate=1e-3, eta_min=1e-6)
    opt   = build_optimizer(model, cfg)
    sched = build_scheduler(opt, cfg)

    lrs = []
    for _ in range(cfg.epochs):
        lrs.append(opt.param_groups[-1]["lr"])
        opt.zero_grad()
        model(torch.randn(2, 4)).sum().backward()
        opt.step()
        sched.step()

    assert lrs[-1] < lrs[0], "LR should decrease over a cosine schedule"


# ---------------------------------------------------------------------------
# apply_mixup_for_regression
# ---------------------------------------------------------------------------

def test_mixup_two_arg_signature():
    """Function must accept (x, y) — NOT (x1, x2, y)."""
    import inspect
    params = list(inspect.signature(apply_mixup_for_regression).parameters)
    assert "x2" not in params, "x2 (depth) parameter must be removed"
    assert "depth" not in params


def test_mixup_shapes_preserved():
    x = torch.randn(4, 3, 224, 224)
    y = torch.randn(4)
    mx, my = apply_mixup_for_regression(x, y, alpha=0.3)
    assert mx.shape == x.shape
    assert my.shape == y.shape


def test_mixup_disabled_when_alpha_zero():
    x = torch.randn(4, 3, 8, 8)
    y = torch.randn(4)
    mx, my = apply_mixup_for_regression(x, y, alpha=0.0)
    assert torch.equal(mx, x)
    assert torch.equal(my, y)


def test_mixup_output_in_range():
    """Mixed output must lie in [0, 1] when inputs are in [0, 1]."""
    torch.manual_seed(0)
    x = torch.rand(8, 3, 8, 8)
    y = torch.rand(8)
    mx, my = apply_mixup_for_regression(x, y, alpha=0.4)
    assert mx.min() >= -1e-6 and mx.max() <= 1.0 + 1e-6
    assert my.min() >= -1e-6 and my.max() <= 1.0 + 1e-6


def test_mixup_dtype_preserved():
    x  = torch.randn(4, 3, 8, 8, dtype=torch.float32)
    y  = torch.randn(4, dtype=torch.float32)
    mx, my = apply_mixup_for_regression(x, y, alpha=0.2)
    assert mx.dtype == torch.float32
    assert my.dtype == torch.float32


def test_mixup_raises_on_batch_size_mismatch():
    x = torch.randn(4, 3, 8, 8)
    y = torch.randn(3)            # wrong batch size
    with pytest.raises(ValueError, match="Batch size mismatch"):
        apply_mixup_for_regression(x, y, alpha=0.2)


def test_mixup_lambda_dominant_side():
    """Mixed labels must be >= 0.5 when both y values are 1 (lam >= 0.5)."""
    torch.manual_seed(42)
    for _ in range(20):
        x  = torch.randn(8, 3, 8, 8)
        y  = torch.ones(8)
        _, my = apply_mixup_for_regression(x, y, alpha=0.3)
        assert float(my.min()) >= 0.5 - 1e-6
