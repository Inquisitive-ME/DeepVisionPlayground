"""How far do hand-written rules get, without any training?

    python -m scripts.classical_finder --out docs/reports/data/my_study.json
    python -m scripts.classical_finder --test-images '{"add_noise": true, "noise_std": 25}' --out noise25.json

Two finders for one shape on a background, scored like the networks in ``eval_by_size``:

- ``same_color``: the most common color of the border is the background, the rest is the shape.
- ``smooth_and_split``: blur, split the pixels into two groups by their distance from the
  background color (Otsu), keep the largest piece and fill its holes.

Both answer with the average position of the shape's pixels. The name comes from how much of
its tightest box the shape fills: a triangle half, a circle 79%, a rectangle all of it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import torch

from data.annotations import ShapeType
from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts.eval_by_size import SIZES, TEST_SEED, score_images

if TYPE_CHECKING:
    from collections.abc import Callable

IMAGE_SIZE = (256, 256)
BLUR = 3.0  # px
ONE_COLOR = 5  # levels out of 255 that still count as the same color


def border(image: np.ndarray) -> np.ndarray:
    return np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])


def same_color(image: np.ndarray) -> np.ndarray:
    colors, counts = np.unique(border(image), axis=0, return_counts=True)
    off = np.abs(image.astype(int) - colors[counts.argmax()]).max(axis=2)
    return (off > ONE_COLOR).astype(np.uint8)


def smooth_and_split(image: np.ndarray, blur: float = BLUR) -> np.ndarray:
    smooth = (cv2.GaussianBlur(image, (0, 0), blur) if blur else image).astype(np.float32)
    off = np.linalg.norm(smooth - np.median(border(smooth), axis=0), axis=2)
    levels = (255 * off / max(float(off.max()), 1e-6)).astype(np.uint8)
    split = cv2.threshold(levels, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    pieces = cv2.findContours(split, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    filled = np.zeros_like(split)
    return np.asarray(cv2.drawContours(filled, [max(pieces, key=cv2.contourArea)], -1, 1, -1)) if pieces else filled


FINDERS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "same_color": same_color, "smooth_and_split": smooth_and_split,
}


def name_of(mask: np.ndarray) -> ShapeType:
    outline = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
    width, height = cv2.minAreaRect(outline)[1]
    fills = mask.sum() / ((width + 1) * (height + 1))  # the outline runs through pixel centers
    return ShapeType.TRIANGLE if fills < 0.64 else ShapeType.CIRCLE if fills < 0.89 else ShapeType.RECTANGLE


def answers(finder: Callable[[np.ndarray], np.ndarray], images: torch.Tensor) -> torch.Tensor:
    """What a network for one shape gives: x and y from 0 to 1, then a score for each name."""
    out = torch.zeros(len(images), 2 + len(ShapeType))
    for row, image in zip(out, (images * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()):
        mask = finder(image)
        if not mask.any():
            row[:2] = 0.5  # found nothing: say the middle
            continue
        ys, xs = mask.nonzero()
        row[0], row[1] = xs.mean() / image.shape[1], ys.mean() / image.shape[0]
        row[2 + name_of(mask).value] = 1
    return out


def score(finder: str, num_images: int, test_seed: int, test_images: dict[str, Any]) -> dict[str, Any]:
    by_size = {}
    for lo, hi in SIZES:
        loader = build_gpu_loader(
            DatasetConfig.default_for_task("single").merged({"shape_size_range": (lo, hi), **test_images}),
            batch_size=100, num_images=num_images, image_size=IMAGE_SIZE, seed=test_seed, device="cpu",
            reseed_each_epoch=True,
        )
        by_size[f"{lo}-{hi}"] = score_images(
            lambda images: answers(FINDERS[finder], images), "single", loader, torch.device("cpu"))
    return {"test_seed": test_seed, "run": finder, "params": 0, "test_images": test_images, "by_size": by_size}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--num-images", type=int, default=1000, help="Test images per size group")
    p.add_argument("--test-seed", type=int, default=TEST_SEED, help="Which test images to generate")
    p.add_argument("--test-images", type=json.loads, default={}, help="Generator settings to change, as JSON")
    args = p.parse_args()
    results = [score(f, args.num_images, args.test_seed, args.test_images) for f in FINDERS]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    for r in results:
        print(f"{r['run']:18}", "  ".join(
            f"{k}px {v['median_px']:6.2f}/{v['accuracy']:.3f}" for k, v in r["by_size"].items()))


if __name__ == "__main__":
    main()
