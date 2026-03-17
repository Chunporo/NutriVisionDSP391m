"""Training setup utilities: criterion, optimiser, scheduler, and Mixup."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    SequentialLR,
)


# ---------------------------------------------------------------------------
# Hyper-parameters
# ---------------------------------------------------------------------------

@dataclass
class TrainingConfig:
    """All hyper-parameters for one training run.

    Attributes
    ----------
    epochs:
        Total training epochs (default ``50``).
    learning_rate:
        Peak LR for AdamW (default ``2e-4``).
    weight_decay:
        L2 penalty (default ``1e-2``).
    huber_delta:
        Huber-loss delta.  With raw calorie labels in the 50-2000 kcal range,
        ``50.0`` kcal separates the quadratic (small-error) region from the
        linear (large-error) region — appropriate for food regression
        (default ``50.0``).
    eta_min:
        Cosine-schedule floor LR (default ``1e-6``).
    mixup_alpha:
        Beta-distribution alpha for Mixup.  ``0.0`` disables Mixup
        (default ``0.3``).
    adamw_betas:
        AdamW momentum coefficients (default ``(0.9, 0.999)``).
    warmup_epochs:
        Number of linear warm-up epochs before cosine decay begins
        (default ``3``).
    patience:
        Early-stopping patience in epochs (default ``10``).
    grad_clip:
        Maximum gradient norm for gradient clipping (default ``1.0``).
    """

    epochs:         int   = 50
    learning_rate:  float = 2e-4
    weight_decay:   float = 1e-2
    huber_delta:    float = 50.0
    eta_min:        float = 1e-6
    mixup_alpha:    float = 0.3
    adamw_betas:    Tuple[float, float] = field(
        default_factory=lambda: (0.9, 0.999)
    )
    warmup_epochs:  int   = 3
    patience:       int   = 10
    grad_clip:      float = 1.0


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------

def build_criterion(delta: float = 50.0) -> nn.HuberLoss:
    """Return a :class:`~torch.nn.HuberLoss` with ``reduction='mean'``.

    Huber loss is robust to calorie outliers in real food datasets: residuals
    smaller than *delta* are penalised quadratically; larger ones linearly.

    Parameters
    ----------
    delta:
        Threshold separating the quadratic from the linear region.
        For raw kcal labels (50–2000 range) ``50.0`` is a reasonable default.
    """
    return nn.HuberLoss(delta=delta, reduction="mean")


def build_optimizer(model: nn.Module, cfg: TrainingConfig) -> AdamW:
    """Return an :class:`~torch.optim.AdamW` with differential learning rates.

    Three parameter groups are created by directly accessing named submodules:

    * **swin backbone** (``model.swin``): trained at ``cfg.learning_rate * 0.1``
      to prevent catastrophic forgetting.
    * **depth branch** (``model.depth_branch``): head + projection CNN at full LR.
    * **regression head** (``model.head``): full LR.

    Using explicit submodule references avoids fragile substring matching on
    parameter names.  Frozen parameters (``requires_grad=False``) are excluded.

    Parameters
    ----------
    model:
        The ``nn.Module`` to optimise (expected to have ``.swin``,
        ``.depth_branch``, and ``.head`` attributes).
    cfg:
        :class:`TrainingConfig` supplying LR, weight-decay, and betas.
    """
    def _trainable(module: nn.Module) -> list[nn.Parameter]:
        return [p for p in module.parameters() if p.requires_grad]

    param_groups = [
        {"params": _trainable(model.swin),         "lr": cfg.learning_rate * 0.1},
        {"params": _trainable(model.depth_branch),  "lr": cfg.learning_rate},
        {"params": _trainable(model.head),          "lr": cfg.learning_rate},
    ]
    return AdamW(
        param_groups,
        weight_decay=cfg.weight_decay,
        betas=cfg.adamw_betas,
    )


def build_scheduler(
    optimizer: AdamW,
    cfg: TrainingConfig,
) -> CosineAnnealingLR | SequentialLR:
    """Return a warm-up + cosine-annealing LR scheduler.

    If ``cfg.warmup_epochs > 0``, a :class:`~torch.optim.lr_scheduler.LinearLR`
    warms the LR from 10 % to 100 % over the first *warmup_epochs* epochs,
    then a :class:`~torch.optim.lr_scheduler.CosineAnnealingLR` decays it to
    ``cfg.eta_min`` over the remaining epochs.

    If ``cfg.warmup_epochs == 0``, a plain ``CosineAnnealingLR`` is returned.

    Parameters
    ----------
    optimizer:
        The optimiser whose LR groups will be updated.
    cfg:
        :class:`TrainingConfig` supplying ``epochs``, ``warmup_epochs``, and
        ``eta_min``.
    """
    if cfg.warmup_epochs > 0:
        warmup = LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=cfg.warmup_epochs,
        )
        cosine_epochs = max(1, cfg.epochs - cfg.warmup_epochs)
        cosine = CosineAnnealingLR(
            optimizer, T_max=cosine_epochs, eta_min=cfg.eta_min
        )
        return SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[cfg.warmup_epochs],
        )

    return CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.eta_min
    )


# ---------------------------------------------------------------------------
# Mixup for regression
# ---------------------------------------------------------------------------

def apply_mixup_for_regression(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 0.3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Mixup augmentation to RGB images and calorie labels.

    Depth is **not** mixed separately — it is generated on-the-fly by
    :class:`DepthAnythingBranch` from the already-mixed RGB, which is
    physically correct (mixing depth maps from different images would produce
    geometrically incoherent results).

    Procedure
    ---------
    1. Sample ``lam ~ Beta(alpha, alpha)``, clamp to ``[0.5, 1.0]`` so the
       dominant sample always contributes at least 50 %.
    2. Randomly permute the batch.
    3. ``x_mix = lam * x + (1 - lam) * x[perm]``
    4. ``y_mix = lam * y + (1 - lam) * y[perm]``

    Parameters
    ----------
    x:
        RGB batch, shape ``(B, 3, H, W)``.
    y:
        Calorie labels, shape ``(B,)``.
    alpha:
        Beta-distribution concentration parameter.  ``0.0`` disables Mixup.

    Returns
    -------
    x_mix, y_mix : tuple[Tensor, Tensor]
        Mixed tensors with the same shapes and dtypes as the inputs.

    Raises
    ------
    ValueError
        If ``x`` and ``y`` have different batch sizes.
    """
    if x.shape[0] != y.shape[0]:
        raise ValueError(
            f"Batch size mismatch: x={x.shape[0]}, y={y.shape[0]}"
        )

    if alpha <= 0.0:
        return x, y

    # numpy.random.beta is cheaper than constructing torch.distributions.Beta
    # for a single scalar sample (no Python object overhead per call).
    lam = float(np.random.beta(alpha, alpha))
    lam = max(lam, 1.0 - lam)

    idx   = torch.randperm(x.shape[0], device=x.device)
    x_mix = lam * x + (1.0 - lam) * x[idx]
    y_mix = lam * y + (1.0 - lam) * y[idx]

    return x_mix, y_mix
