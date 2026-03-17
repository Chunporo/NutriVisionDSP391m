import argparse
import time

import numpy as np

from .config import ProjectConfig
from .data import decode_image_to_array, load_dataset_with_labels, load_image_bytes


def build_parser():
    cfg = ProjectConfig()
    parser = argparse.ArgumentParser(description="Benchmark HDF5 image loading throughput")
    parser.add_argument("--csv", default=cfg.csv_path)
    parser.add_argument("--h5-pattern", default=cfg.h5_pattern)
    parser.add_argument("--images-per-part", type=int, default=cfg.images_per_part)
    parser.add_argument("--num-h5-parts", type=int, default=cfg.num_h5_parts)
    parser.add_argument("--img-size", type=int, default=cfg.image_size)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=cfg.seed)
    return parser


def run_benchmark(args):
    config = ProjectConfig(
        csv_path=args.csv,
        h5_pattern=args.h5_pattern,
        images_per_part=args.images_per_part,
        num_h5_parts=args.num_h5_parts,
        image_size=args.img_size,
        seed=args.seed,
    )

    _, valid_indices, _, _, _ = load_dataset_with_labels(config)
    n_samples = min(args.samples, len(valid_indices))
    if n_samples == 0:
        raise RuntimeError("No valid samples available for benchmark.")

    rng = np.random.default_rng(config.seed)
    selected = rng.choice(valid_indices, size=n_samples, replace=False)

    t0 = time.perf_counter()
    bytes_total = 0
    for global_index in selected:
        image_bytes, _, _, _ = load_image_bytes(int(global_index), config)
        bytes_total += len(image_bytes)
        _ = decode_image_to_array(image_bytes, config.image_size)
    elapsed = time.perf_counter() - t0

    images_per_sec = n_samples / elapsed if elapsed > 0 else float("inf")
    mb_per_sec = (bytes_total / (1024 * 1024)) / elapsed if elapsed > 0 else float("inf")

    print("Loader benchmark")
    print("=" * 80)
    print(f"Samples processed: {n_samples}")
    print(f"Elapsed time: {elapsed:.3f}s")
    print(f"Throughput: {images_per_sec:.2f} images/s")
    print(f"Input bytes throughput: {mb_per_sec:.2f} MB/s")


def main():
    parser = build_parser()
    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
