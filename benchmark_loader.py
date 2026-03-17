"""Root entrypoint for HDF5 loader benchmark."""

import importlib
import os
import sys


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


if __name__ == "__main__":
    main = importlib.import_module("food_calorie.benchmark_pipeline").main
    main()
