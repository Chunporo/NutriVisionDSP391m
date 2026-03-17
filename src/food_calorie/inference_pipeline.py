"""PyTorch inference pipeline for CaloriePredictor.

Usage
-----
Single image:
    python inference.py --image path/to/food.jpg --checkpoint artifacts/models/best_model.pth

Batch (directory):
    python inference.py --image-dir path/to/images/ --checkpoint artifacts/models/best_model.pth
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from .calorie_predictor import CaloriePredictor

# ImageNet normalisation (must match training)
_RGB_MEAN = (0.485, 0.456, 0.406)
_RGB_STD  = (0.229, 0.224, 0.225)
_IMAGE_SIZE = 224

_PREPROCESS = transforms.Compose(
    [
        transforms.Resize((_IMAGE_SIZE, _IMAGE_SIZE), interpolation=InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=_RGB_MEAN, std=_RGB_STD),
    ]
)

_IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def load_model(checkpoint_path: str | Path, device: torch.device) -> CaloriePredictor:
    """Load :class:`CaloriePredictor` weights from a checkpoint file.

    Parameters
    ----------
    checkpoint_path:
        Path to a ``.pth`` file saved by :func:`~food_calorie.train_pipeline.save_checkpoint`.
    device:
        Device to move the model to.

    Returns
    -------
    CaloriePredictor
        Model in eval mode on *device*.
    """
    ckpt  = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)   # support bare state-dicts too

    model = CaloriePredictor()
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[inference] Missing keys (expected for new arch): {missing}")
    if unexpected:
        print(f"[inference] Unexpected keys (old arch artefacts): {unexpected}")

    model.to(device).eval()
    return model


def predict_image(
    image_path: str | Path,
    model: CaloriePredictor,
    device: torch.device,
) -> float:
    """Predict calories for a single food image.

    Parameters
    ----------
    image_path:
        Path to an RGB image file.
    model:
        A loaded :class:`CaloriePredictor` in eval mode.
    device:
        Device the model lives on.

    Returns
    -------
    float
        Predicted calorie value (kcal).
    """
    img    = Image.open(image_path).convert("RGB")
    tensor = _PREPROCESS(img).unsqueeze(0).to(device)   # (1, 3, H, W)

    with torch.no_grad():
        kcal = float(model(tensor).item())

    return kcal


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Predict food calories from image(s) using CaloriePredictor."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--image", metavar="PATH",
        help="Path to a single food image.",
    )
    group.add_argument(
        "--image-dir", metavar="DIR",
        help="Directory of food images (processed in sorted order).",
    )
    parser.add_argument(
        "--checkpoint", required=True, metavar="PATH",
        help="Path to best_model.pth checkpoint.",
    )
    parser.add_argument(
        "--device", default=None,
        help="Compute device, e.g. 'cuda' or 'cpu' (auto-detected if omitted).",
    )
    return parser


def run_inference(args: argparse.Namespace) -> None:
    """Execute inference from parsed CLI arguments."""
    device = torch.device(
        args.device if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Device: {device}")

    model = load_model(args.checkpoint, device)

    sep = "=" * 60

    if args.image:
        kcal = predict_image(args.image, model, device)
        print(sep)
        print(f"Image     : {args.image}")
        print(f"Predicted : {kcal:.1f} kcal")
        print(sep)

    else:
        img_dir = Path(args.image_dir)
        images  = sorted(
            p for p in img_dir.iterdir()
            if p.suffix.lower() in _IMG_EXTENSIONS
        )
        if not images:
            print(f"No images found in {img_dir}")
            return

        print(sep)
        print(f"{'Image':<45}  {'Calories (kcal)':>15}")
        print(sep)
        for img_path in images:
            kcal = predict_image(img_path, model, device)
            print(f"{img_path.name:<45}  {kcal:>14.1f}")
        print(sep)


def main() -> None:
    run_inference(build_parser().parse_args())


if __name__ == "__main__":
    main()
