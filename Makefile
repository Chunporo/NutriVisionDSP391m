UV ?= uv
UV_PY ?= 3.12

.PHONY: setup test lint check-cli ci train smoke-train infer inspect benchmark-loader

setup:
	$(UV) sync --python $(UV_PY) --all-groups

test:
	$(UV) run --python $(UV_PY) pytest -q tests

lint:
	$(UV) run --python $(UV_PY) python -m compileall -q src train.py inference.py inspect_dataset.py benchmark_loader.py

check-cli:
	$(UV) run --python $(UV_PY) train.py --help >/dev/null
	$(UV) run --python $(UV_PY) inference.py --help >/dev/null
	$(UV) run --python $(UV_PY) inspect_dataset.py --help >/dev/null
	$(UV) run --python $(UV_PY) benchmark_loader.py --help >/dev/null

ci: lint test check-cli

prepare:
	$(UV) run --python $(UV_PY) scripts/prepare_mmfood_csv.py

prepare-sample:
	$(UV) run --python $(UV_PY) scripts/prepare_mmfood_csv.py --max-samples 10000 --out-csv MM-Food-10K-train.csv

train:
	$(UV) run --python $(UV_PY) train.py --csv MM-Food-100K-train.csv

smoke-train:
	$(UV) run --python $(UV_PY) train.py --csv artifacts/smoke_data/train_smoke.csv --epochs 2 --batch-size 4

infer:
	$(UV) run --python $(UV_PY) inference.py --image artifacts/smoke_data/rgb/rgb_0.png --checkpoint artifacts/models/best_model.pth

inspect:
	$(UV) run --python $(UV_PY) inspect_dataset.py --index 0 --output artifacts/inspection/dataset_index_0.png

benchmark-loader:
	$(UV) run --python $(UV_PY) benchmark_loader.py --samples 256
