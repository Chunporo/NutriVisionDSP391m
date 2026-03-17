from __future__ import annotations

import io
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image


def main() -> None:
    max_samples = 64
    h5_path = Path('/tmp/mm-food-100k-part1.h5')
    csv_path = Path('/teamspace/studios/this_studio/MM-Food-100K.csv')
    out_root = Path('/tmp/mmfood_torch_train')
    rgb_dir = out_root / 'rgb'
    depth_dir = out_root / 'depth'
    out_csv = out_root / 'mmfood_rgb_depth_calories.csv'

    rgb_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(csv_path, usecols=['nutritional_profile'])
    rows = []

    with h5py.File(h5_path, 'r') as f:
        images = f['images']
        n = min(max_samples, len(images), len(meta))
        for i in range(n):
            raw = images[i]
            if hasattr(raw, 'tobytes'):
                raw = raw.tobytes()

            rgb = Image.open(io.BytesIO(bytes(raw))).convert('RGB')
            rgb_path = rgb_dir / f'rgb_{i:05d}.jpg'
            depth_path = depth_dir / f'depth_{i:05d}.png'

            rgb.save(rgb_path, quality=90)
            depth_arr = np.array(rgb.convert('L'), dtype=np.uint8)
            Image.fromarray(depth_arr, mode='L').save(depth_path)

            profile = json.loads(meta.iloc[i]['nutritional_profile'])
            calories = float(profile.get('calories_kcal', 0.0))

            rows.append(
                {
                    'rgb_path': str(rgb_path),
                    'depth_path': str(depth_path),
                    'calories': calories,
                }
            )

    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(out_csv)
    print(f'rows={len(rows)}')


if __name__ == '__main__':
    main()
