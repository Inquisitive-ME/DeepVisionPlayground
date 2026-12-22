"""Run two real models on one shape as it grows, for how_far_a_model_sees.py.

    python -m animations.export_growing_shape --shallow runs/<depth 4 run> --deep runs/<depth 5 run>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.eval_sweep import _load_run

OUT = Path("docs/reports/data/02_growing_shape.npz")
BACKGROUND, SHAPE = (38, 70, 83), (233, 196, 106)
CENTER = (108, 140)
SIZES = np.arange(24, 127, 2)


def draw(size: int) -> np.ndarray:
    img = np.full((256, 256, 3), BACKGROUND, np.uint8)
    x, y, half_w, half_h = *CENTER, size / 2, size * 0.43
    img[round(y - half_h):round(y + half_h), round(x - half_w):round(x + half_w)] = SHAPE
    return img


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shallow", type=Path, required=True)
    p.add_argument("--deep", type=Path, required=True)
    args = p.parse_args()
    images = np.stack([draw(int(s)) for s in SIZES])
    maps = {}
    for name, run in (("shallow", args.shallow), ("deep", args.deep)):
        model, _, _, device = _load_run(run)
        x = torch.from_numpy(images).permute(0, 3, 1, 2).float().to(device) / 255
        maps[name] = torch.sigmoid(model(x).heatmap)[:, 0].cpu().numpy().astype(np.float16)
    np.savez_compressed(
        OUT, sizes=SIZES, images=images, center=np.array(CENTER), shallow=maps["shallow"], deep=maps["deep"],
    )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
