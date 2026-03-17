from dataclasses import dataclass


@dataclass(frozen=True)
class ProjectConfig:
    csv_path: str = "MM-Food-100K.csv"
    h5_pattern: str = "/tmp/mm-food-100k-part{}.h5"
    images_per_part: int = 10000
    num_h5_parts: int = 10
    image_size: int = 224
    batch_size: int = 32
    epochs: int = 8
    learning_rate: float = 1e-4
    train_split: float = 0.8
    val_split: float = 0.1
    seed: int = 42
    model_path: str = "artifacts/models/food_calorie_model.keras"
    scaler_path: str = "artifacts/models/food_calorie_scaler.json"

    @property
    def total_images(self) -> int:
        return self.images_per_part * self.num_h5_parts
