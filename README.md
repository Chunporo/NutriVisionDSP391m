# MM-Food Calorie Model

Cleaned and modular training/inference project for calorie prediction from MM-Food-100K.

## Project Structure

- `src/food_calorie/config.py`: central runtime configuration
- `src/food_calorie/parsing.py`: robust parsing helpers for CSV JSON-like fields
- `src/food_calorie/data.py`: CSV loading, label prep, HDF5 image loading, split logic
- `src/food_calorie/model.py`: model definition (MobileNetV2 regression head)
- `src/food_calorie/train_pipeline.py`: training pipeline and CLI
- `src/food_calorie/inference_pipeline.py`: inference pipeline and CLI
- `src/food_calorie/inspect_pipeline.py`: dataset summary + row/image inspection
- `train.py`: root training entrypoint
- `inference.py`: root inference entrypoint
- `inspect_dataset.py`: root dataset inspection entrypoint

## Setup

```bash
uv sync --all-groups
```

Notes:

- TensorFlow support in this project requires Python 3.11-3.13.
- `.python-version` is pinned to `3.12` so uv picks a compatible interpreter.

## Data Assumptions

- CSV: `MM-Food-100K.csv`
- HDF5 image shards: `/tmp/mm-food-100k-part1.h5` ... `/tmp/mm-food-100k-part10.h5`
- Mapping from global row index to HDF5 image:
  - `part = index // 10000 + 1`
  - `inner_index = index % 10000`

## Commands

Train dataset loader (expects `rgb_path`, `depth_path`, `calories` columns):

```bash
uv run train.py --csv MM-Food-100K.csv --batch-size 16 --max-samples 10000
```

Smoke train (quick sanity run over first 10k rows):

```bash
uv run train.py --csv MM-Food-100K.csv --batch-size 8 --max-samples 10000 --img-size 224
```

Inference by global index:

```bash
uv run inference.py --index 42 --output artifacts/predictions/pred_42.png
```

Inspect dataset and validate row/image mapping:

```bash
uv run inspect_dataset.py --skip-summary --index 42 --output artifacts/inspection/dataset_index_42.png
```

Summary only:

```bash
uv run inspect_dataset.py --summary-only
```

Benchmark loader throughput:

```bash
uv run benchmark_loader.py --samples 256
```

## Development Workflow

Run tests:

```bash
make test
```

Run static compile check:

```bash
make lint
```

Install/update dependencies:

```bash
make setup
```

You can also run directly with uv:

```bash
uv sync --python 3.12 --all-groups
uv run --python 3.12 pytest -q tests
```

Run quick smoke training:

```bash
make smoke-train
```

Benchmark HDF5 image loader:

```bash
make benchmark-loader
```

Run full validation (compile, tests, CLI checks):

```bash
make ci
```
