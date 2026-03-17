"""Food calorie modeling package."""

from .config import ProjectConfig
from .torch_dataset import MMFoodDataset
from .calorie_predictor import CaloriePredictor, DepthAnythingBranch
from .training_config import (
    TrainingConfig,
    build_criterion,
    build_optimizer,
    build_scheduler,
    apply_mixup_for_regression,
)
