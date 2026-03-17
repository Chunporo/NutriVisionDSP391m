"""CaloriePredictor: Swin-Tiny + Depth Anything V2 Small for calorie regression.

Architecture
------------
RGB  →  Swin-Tiny (frozen stages 0-2)       →  pooler_output  (B, 768)
RGB  →  DepthAnythingBranch (frozen)         →  depth map      (B, 1, H, W)
          └─ Projection Head (trainable CNN) →  depth_feat     (B, 128)

Fusion: LayerNorm( cat[768, 128] = 896 )
Head:   Linear(896→256) → GELU → Dropout(0.3) → Linear(256→1) → (B,)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModelForDepthEstimation, SwinModel


# ---------------------------------------------------------------------------
# Depth Anything V2 branch
# ---------------------------------------------------------------------------

class DepthAnythingBranch(nn.Module):
    """Frozen Depth Anything V2 Small backbone + trainable projection CNN.

    Pipeline
    --------
    1. Denormalise ImageNet-normalised RGB → ``[0, 1]`` pixel values.
    2. Pass through the frozen ``AutoModelForDepthEstimation`` to obtain a
       relative depth map ``(B, H', W')``.
    3. Upsample to ``(B, 1, image_size, image_size)`` and apply per-image
       min-max normalisation so the projection head always receives ``[0, 1]``.
    4. Run the trainable three-block CNN → ``(B, out_channels)``.

    The backbone is permanently frozen: all its parameters have
    ``requires_grad=False`` and :meth:`train` is overridden to keep it in
    eval mode even when the parent switches to training mode.

    Parameters
    ----------
    out_channels:
        Output dimensionality of the projection head (default ``128``).
    image_size:
        Spatial size (H = W) to which the raw depth map is upsampled before
        the projection head (default ``224``).
    """

    HF_MODEL_ID: str = "depth-anything/Depth-Anything-V2-Small-hf"

    # ImageNet statistics for denormalisation
    _MEAN: tuple[float, ...] = (0.485, 0.456, 0.406)
    _STD:  tuple[float, ...] = (0.229, 0.224, 0.225)

    def __init__(self, out_channels: int = 128, image_size: int = 224) -> None:
        super().__init__()
        self.image_size = image_size

        # ── Frozen Depth Anything backbone ────────────────────────────────────
        self.processor   = AutoImageProcessor.from_pretrained(self.HF_MODEL_ID)
        self.depth_model = AutoModelForDepthEstimation.from_pretrained(
            self.HF_MODEL_ID
        )
        self._freeze_backbone()

        # Register normalisation constants as buffers so they are allocated
        # once and automatically moved with .to(device) / .cuda().
        self.register_buffer(
            "_mean", torch.tensor(self._MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "_std", torch.tensor(self._STD).view(1, 3, 1, 1), persistent=False
        )

        # ── Trainable projection head ─────────────────────────────────────────
        # Input:  (B, 1, image_size, image_size)
        # Output: (B, out_channels)
        self.projection_head = nn.Sequential(
            # Block 1: 1 → 32 ch, spatial /2
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 2: 32 → 64 ch, spatial /4
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 3: 64 → 128 ch, collapse spatial dims
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, out_channels),
        )

    # ── Freezing ──────────────────────────────────────────────────────────────

    def _freeze_backbone(self) -> None:
        """Set all depth-model parameters to non-trainable and lock to eval."""
        for param in self.depth_model.parameters():
            param.requires_grad = False
        self.depth_model.eval()

    def train(self, mode: bool = True) -> "DepthAnythingBranch":
        """Keep the frozen backbone permanently in eval mode."""
        super().train(mode)
        self.depth_model.eval()
        return self

    # ── Depth estimation ──────────────────────────────────────────────────────

    @torch.no_grad()
    def _estimate_depth(self, rgb: torch.Tensor) -> torch.Tensor:
        """Run the frozen depth estimator and return a normalised depth map.

        Parameters
        ----------
        rgb:
            ``(B, 3, H, W)`` float32, **ImageNet-normalised**.

        Returns
        -------
        torch.Tensor
            ``(B, 1, image_size, image_size)`` float32 with values in
            ``[0, 1]`` (per-image min-max normalised).
        """
        # Denormalise: ImageNet → [0, 1]  (buffers already on correct device)
        rgb_01 = (rgb * self._std + self._mean).clamp(0.0, 1.0)

        # Processor expects a list of (H, W, 3) uint8 numpy arrays
        imgs_np = (rgb_01.permute(0, 2, 3, 1).cpu().numpy() * 255).astype("uint8")
        inputs  = self.processor(images=list(imgs_np), return_tensors="pt")
        inputs  = {k: v.to(rgb.device) for k, v in inputs.items()}

        # Forward through frozen backbone → (B, H', W')
        depth_raw = self.depth_model(**inputs).predicted_depth

        # Upsample to target spatial size → (B, 1, image_size, image_size)
        depth = F.interpolate(
            depth_raw.unsqueeze(1),
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )

        # Per-image min-max normalisation → [0, 1]
        b    = depth.shape[0]
        flat = depth.view(b, -1)
        mins = flat.min(dim=1).values.view(b, 1, 1, 1)
        maxs = flat.max(dim=1).values.view(b, 1, 1, 1)
        depth = (depth - mins) / (maxs - mins + 1e-8)

        return depth

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        """Estimate depth from RGB and extract depth features.

        Parameters
        ----------
        rgb:
            ``(B, 3, H, W)`` ImageNet-normalised float32.

        Returns
        -------
        torch.Tensor
            ``(B, out_channels)`` depth feature vector.
        """
        depth = self._estimate_depth(rgb)         # frozen — no gradient
        return self.projection_head(depth)        # trainable


# ---------------------------------------------------------------------------
# Calorie predictor
# ---------------------------------------------------------------------------

class CaloriePredictor(nn.Module):
    """Calorie regression: Swin-Tiny (RGB) ⊕ Depth Anything V2 Small (depth).

    Architecture
    ------------
    1. **Swin-Tiny** ``microsoft/swin-tiny-patch4-window7-224``: patch
       embeddings and encoder stages 0-2 are frozen; stage 3, layer norm, and
       pooler remain trainable.  Output: 768-d pooler vector.
    2. **DepthAnythingBranch**: frozen Depth Anything V2 Small generates a
       relative depth map on-the-fly from the same RGB input; a trainable
       projection CNN extracts 128-d depth features.
    3. **Fusion**: ``cat([rgb_feat, depth_feat])`` → 896-d; ``LayerNorm``
       stabilises early training.
    4. **Regression head**: Linear(896→256) → GELU → Dropout → Linear(256→1)
       → squeeze → ``(B,)`` calorie predictions.

    Parameters
    ----------
    depth_out_dim:
        Output dimensionality of :class:`DepthAnythingBranch` (default 128).
    dropout:
        Dropout probability in the regression head (default 0.3).
    freeze_swin_stages:
        Number of Swin encoder stages (0-4) to freeze (default 3).
    """

    SWIN_MODEL_ID: str = "microsoft/swin-tiny-patch4-window7-224"
    SWIN_OUT_DIM:  int = 768

    def __init__(
        self,
        depth_out_dim: int = 128,
        dropout: float = 0.3,
        freeze_swin_stages: int = 3,
    ) -> None:
        super().__init__()

        # ── Branch 1: Swin-Tiny RGB backbone ─────────────────────────────────
        self.swin: SwinModel = SwinModel.from_pretrained(self.SWIN_MODEL_ID)
        self._freeze_swin_stages(n_stages=freeze_swin_stages)

        # ── Branch 2: on-the-fly depth branch ────────────────────────────────
        self.depth_branch = DepthAnythingBranch(out_channels=depth_out_dim)

        # ── Fusion + regression head ──────────────────────────────────────────
        fused_dim = self.SWIN_OUT_DIM + depth_out_dim  # 896
        self.head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _freeze_swin_stages(self, n_stages: int) -> None:
        """Freeze Swin patch embeddings and the first *n_stages* encoder stages."""
        for param in self.swin.embeddings.parameters():
            param.requires_grad = False
        for i in range(n_stages):
            for param in self.swin.encoder.layers[i].parameters():
                param.requires_grad = False

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Return only the parameters that will be updated by the optimiser."""
        return [p for p in self.parameters() if p.requires_grad]

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        """Predict calories from a batch of RGB images.

        Parameters
        ----------
        rgb:
            ``(B, 3, 224, 224)`` float32, ImageNet-normalised.

        Returns
        -------
        torch.Tensor
            ``(B,)`` predicted calorie values (raw, no activation).
        """
        # Branch 1: Swin RGB features
        rgb_feat   = self.swin(pixel_values=rgb).pooler_output  # (B, 768)

        # Branch 2: on-the-fly depth features
        depth_feat = self.depth_branch(rgb)                     # (B, 128)

        # Fuse and regress
        fused = torch.cat([rgb_feat, depth_feat], dim=1)        # (B, 896)
        return self.head(fused).squeeze(1)                      # (B,)
