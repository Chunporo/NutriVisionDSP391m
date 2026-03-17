"""Tests for CaloriePredictor and DepthAnythingBranch.

All HuggingFace model downloads are mocked so the tests run offline and fast.
"""
from __future__ import annotations

import pytest

torch        = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import torch.nn as nn
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Shared fake Swin stand-in
# ---------------------------------------------------------------------------

class _FakeEncoder:
    def __init__(self) -> None:
        self.layers = [nn.Linear(1, 1) for _ in range(4)]


class _FakeSwin(nn.Module):
    """Minimal SwinModel interface used by CaloriePredictor."""

    def __init__(self) -> None:
        super().__init__()
        self.embeddings = nn.Linear(1, 1)
        self.encoder    = _FakeEncoder()

    def forward(self, pixel_values: torch.Tensor):
        out = MagicMock()
        out.pooler_output = torch.zeros(pixel_values.shape[0], 768)
        return out


# ---------------------------------------------------------------------------
# DepthAnythingBranch tests
# ---------------------------------------------------------------------------

def _make_depth_branch(out_channels: int = 128):
    """Return a DepthAnythingBranch with mocked HF components."""
    with patch(
        "food_calorie.calorie_predictor.AutoImageProcessor.from_pretrained"
    ) as mock_proc_cls, patch(
        "food_calorie.calorie_predictor.AutoModelForDepthEstimation.from_pretrained"
    ) as mock_model_cls:

        # Processor mock: returns a dict with pixel_values
        mock_proc = MagicMock()
        mock_proc.return_value = {"pixel_values": torch.zeros(1, 3, 518, 518)}
        mock_proc_cls.return_value = mock_proc

        # Depth model mock: returns an object with .predicted_depth
        mock_depth_model = MagicMock(spec=nn.Module)
        mock_depth_model.parameters.return_value = iter(
            [nn.Parameter(torch.zeros(1))]
        )
        mock_model_cls.return_value = mock_depth_model

        from food_calorie.calorie_predictor import DepthAnythingBranch
        branch = DepthAnythingBranch(out_channels=out_channels, image_size=224)

    # After construction, wire depth_model to return correct batch-sized output.
    # The branch calls depth_model(**inputs) where inputs["pixel_values"] has
    # the batch size produced by the processor — we intercept here.
    def _forward_with_correct_batch(**kwargs):
        # Infer batch size from the original rgb passed to _estimate_depth.
        # We use the processor's stored last call to get the real batch size.
        pv = kwargs.get("pixel_values", None)
        b  = pv.shape[0] if pv is not None else 1
        out = MagicMock()
        out.predicted_depth = torch.rand(b, 518, 518)
        return out

    branch.depth_model.side_effect = _forward_with_correct_batch

    # Also fix the processor mock: it must return pixel_values with the right B.
    def _proc_with_correct_batch(images=None, return_tensors=None):
        b = len(images) if images is not None else 1
        return {"pixel_values": torch.zeros(b, 3, 518, 518)}

    branch.processor.side_effect = _proc_with_correct_batch

    return branch


class TestDepthAnythingBranch:

    def test_output_shape_batch2(self):
        branch = _make_depth_branch(out_channels=128)
        rgb    = torch.rand(2, 3, 224, 224)
        out    = branch(rgb)
        assert out.shape == (2, 128), f"Expected (2, 128), got {out.shape}"

    def test_output_shape_batch1(self):
        branch = _make_depth_branch(out_channels=64)
        rgb    = torch.rand(1, 3, 224, 224)
        out    = branch(rgb)
        assert out.shape == (1, 64)

    def test_output_dtype_float32(self):
        branch = _make_depth_branch()
        out    = _make_depth_branch()(torch.rand(2, 3, 224, 224))
        assert out.dtype == torch.float32

    def test_backbone_frozen(self):
        """All depth_model parameters must have requires_grad=False."""
        branch = _make_depth_branch()
        # Replace mock with a real module to test the freeze logic
        real_param = nn.Parameter(torch.randn(4, 4))
        branch.depth_model = nn.Linear(4, 4)
        branch._freeze_backbone()
        for p in branch.depth_model.parameters():
            assert not p.requires_grad, "depth_model params must be frozen"

    def test_projection_head_trainable(self):
        branch = _make_depth_branch()
        for name, param in branch.projection_head.named_parameters():
            assert param.requires_grad, (
                f"projection_head.{name} should be trainable"
            )

    def test_train_mode_keeps_backbone_eval(self):
        """branch.train() must not put the depth backbone into training mode."""
        branch = _make_depth_branch()
        branch.train(True)
        # The mock depth_model should have had .eval() called
        branch.depth_model.eval.assert_called()

    def test_no_nan_with_extreme_depth_values(self):
        """Extreme raw depth values must not cause NaN after normalisation."""
        branch = _make_depth_branch()

        def _extreme(**kwargs):
            b = kwargs.get("pixel_values", torch.zeros(1)).shape[0]
            out = MagicMock()
            out.predicted_depth = torch.rand(b, 518, 518) * 1e7
            return out

        branch.depth_model.side_effect = _extreme
        rgb = torch.rand(2, 3, 224, 224)
        out = branch(rgb)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_no_grad_in_depth_estimator(self):
        """_estimate_depth must not build a computation graph."""
        branch = _make_depth_branch()
        rgb    = torch.rand(2, 3, 224, 224, requires_grad=True)
        depth  = branch._estimate_depth(rgb)
        assert not depth.requires_grad


# ---------------------------------------------------------------------------
# CaloriePredictor tests
# ---------------------------------------------------------------------------

def _make_predictor():
    """Return a CaloriePredictor with all HF components mocked."""
    with patch(
        "food_calorie.calorie_predictor.AutoImageProcessor.from_pretrained"
    ), patch(
        "food_calorie.calorie_predictor.AutoModelForDepthEstimation.from_pretrained"
    ) as mock_da_cls, patch(
        "food_calorie.calorie_predictor.SwinModel.from_pretrained"
    ) as mock_swin_cls:

        mock_swin_cls.return_value = _FakeSwin()

        mock_da = MagicMock(spec=nn.Module)
        mock_da.parameters.return_value = iter([nn.Parameter(torch.zeros(1))])
        mock_da_cls.return_value = mock_da

        from food_calorie.calorie_predictor import CaloriePredictor
        model = CaloriePredictor(depth_out_dim=128)

    # Wire processor + depth model on the built branch for correct batch sizes
    def _proc(images=None, return_tensors=None):
        b = len(images) if images is not None else 1
        return {"pixel_values": torch.zeros(b, 3, 518, 518)}

    def _da_fwd(**kwargs):
        pv = kwargs.get("pixel_values", None)
        b  = pv.shape[0] if pv is not None else 1
        out = MagicMock()
        out.predicted_depth = torch.rand(b, 518, 518)
        return out

    model.depth_branch.processor.side_effect  = _proc
    model.depth_branch.depth_model.side_effect = _da_fwd
    return model


class TestCaloriePredictor:

    def test_forward_output_shape(self):
        model = _make_predictor()
        model.eval()
        rgb = torch.zeros(2, 3, 224, 224)
        with torch.no_grad():
            out = model(rgb)
        assert out.shape == (2,), f"Expected (2,), got {out.shape}"

    def test_forward_output_dtype(self):
        model = _make_predictor()
        model.eval()
        with torch.no_grad():
            out = model(torch.zeros(1, 3, 224, 224))
        assert out.dtype == torch.float32

    def test_single_rgb_argument(self):
        """forward() must accept exactly one positional argument (rgb)."""
        import inspect
        from food_calorie.calorie_predictor import CaloriePredictor
        sig    = inspect.signature(CaloriePredictor.forward)
        params = [k for k in sig.parameters if k != "self"]
        assert params == ["rgb"], (
            f"forward() should take only 'rgb'; got {params}"
        )

    def test_no_depth_cnn_attribute(self):
        model = _make_predictor()
        assert not hasattr(model, "depth_cnn"), (
            "depth_cnn should be removed; the new attribute is depth_branch"
        )

    def test_has_depth_branch_attribute(self):
        from food_calorie.calorie_predictor import DepthAnythingBranch
        model = _make_predictor()
        assert hasattr(model, "depth_branch")
        assert isinstance(model.depth_branch, DepthAnythingBranch)

    def test_fused_dim_is_896(self):
        """LayerNorm input features must equal SWIN_OUT_DIM + depth_out_dim = 896."""
        model     = _make_predictor()
        layer_norm = model.head[0]
        assert isinstance(layer_norm, nn.LayerNorm)
        assert layer_norm.normalized_shape == (896,), (
            f"Expected fused_dim=896, got {layer_norm.normalized_shape}"
        )

    def test_swin_embeddings_frozen(self):
        model = _make_predictor()
        for param in model.swin.embeddings.parameters():
            assert not param.requires_grad, "swin.embeddings must be frozen"

    def test_swin_stages_0_to_2_frozen(self):
        model = _make_predictor()
        for i in range(3):
            for param in model.swin.encoder.layers[i].parameters():
                assert not param.requires_grad, f"Swin stage {i} must be frozen"

    def test_swin_stage_3_trainable(self):
        model = _make_predictor()
        for param in model.swin.encoder.layers[3].parameters():
            assert param.requires_grad, "Swin stage 3 must be trainable"

    def test_trainable_parameters_non_empty(self):
        model = _make_predictor()
        assert len(model.trainable_parameters()) > 0
