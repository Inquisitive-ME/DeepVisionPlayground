"""How far do hand-written rules get, without any training?

    python -m scripts.classical_finder --out docs/reports/data/my_study.json
    python -m scripts.classical_finder --test-images '{"add_noise": true, "noise_std": 25}' --out noise25.json

Three finders for one shape on a background, scored like the networks in ``eval_by_size``:

- ``same_color``: the most common color of the border is the background, the rest is the shape.
- ``smooth_and_split``: blur, split the pixels into two groups by their distance from the
  background color (Otsu), keep the largest piece and fill its holes.
- ``sum_over_areas``: for faint shapes in noise. Blur with small to large blurs, take the place
  that stands out most, and cut the shape out around it, halfway between its color and the rest.

All answer with the average position of the shape's pixels. The name comes from how much of
its tightest box the shape fills: a triangle half, a circle 79%, a rectangle all of it. With noise the
outline is ragged, so ``sum_over_areas`` takes the shape that fits best instead.

``peel_colors`` finds several shapes: it takes off one color after another.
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
AREAS = (5, 7, 10, 14, 20, 28)  # px, blurs that add up what small to large areas have to say
EDGE = 0.2  # blur for cutting the shape out, as a share of the area that found it


def border(image: np.ndarray) -> np.ndarray:
    return np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])


def same_color(image: np.ndarray) -> np.ndarray:
    colors, counts = np.unique(border(image), axis=0, return_counts=True)
    off = np.abs(image.astype(int) - colors[counts.argmax()]).max(axis=2)
    return (off > ONE_COLOR).astype(np.uint8)


def smooth_and_split(image: np.ndarray, blur: float | None = None) -> np.ndarray:
    blur = BLUR if blur is None else blur
    smooth = (cv2.GaussianBlur(image, (0, 0), blur) if blur else image).astype(np.float32)
    off = np.linalg.norm(smooth - np.median(border(smooth), axis=0), axis=2)
    levels = (255 * off / max(float(off.max()), 1e-6)).astype(np.uint8)
    split = cv2.threshold(levels, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    pieces = cv2.findContours(split, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    filled = np.zeros_like(split)
    return np.asarray(cv2.drawContours(filled, [max(pieces, key=cv2.contourArea)], -1, 1, -1)) if pieces else filled


def strongest_area(off: np.ndarray) -> tuple[float, int, int, int, np.ndarray]:
    """Where a blurred image is furthest from the average color: (how far, x, y, blur, color there).

    Twice the blur leaves half the noise, so distance times blur compares areas of all sizes."""
    half = cv2.resize(off, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)  # four times faster
    found = []
    for blur in AREAS:
        smooth = cv2.GaussianBlur(half, (0, 0), blur / 2, borderType=cv2.BORDER_CONSTANT)
        far = np.linalg.norm(smooth, axis=2) * blur
        y, x = np.unravel_index(far.argmax(), far.shape)
        found.append((float(far[y, x]), 2 * int(x), 2 * int(y), blur, smooth[y, x]))
    return max(found, key=lambda area: area[0])


def sum_over_areas(image: np.ndarray) -> np.ndarray:
    off = image - image.mean(axis=(0, 1), dtype=np.float32)
    far, x, y, blur, color = strongest_area(off)
    if far < 1e-3:
        return np.zeros(image.shape[:2], np.uint8)
    along = off @ (color / np.linalg.norm(color))  # drops the noise in the other two color directions
    smooth = cv2.GaussianBlur(along, (0, 0), max(EDGE * blur, 1.5))
    inside = cv2.GaussianBlur(along, (0, 0), blur / 2)[y, x]
    above = (smooth > (inside + np.median(border(smooth))) / 2).astype(np.uint8)
    above[y, x] = 1
    pieces = cv2.connectedComponents(above)[1]
    return (pieces == pieces[y, x]).astype(np.uint8)


FINDERS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "same_color": same_color, "smooth_and_split": smooth_and_split, "sum_over_areas": sum_over_areas,
}


def peel_colors(image: np.ndarray, noise: float, most: int = 8) -> list[np.ndarray]:
    """Several shapes: take the most common color that is left, cut out its largest piece, repeat."""
    near = max(8.0, 0.6 * noise)
    smooth = image.astype(np.float32)
    if noise:
        smooth = np.asarray(cv2.GaussianBlur(smooth, (0, 0), 1.0), np.float32)
    left = (np.linalg.norm(smooth - np.median(border(smooth), axis=0), axis=2) > max(20.0, near)).astype(np.uint8)
    if noise:
        left = cv2.erode(left, np.ones((5, 5), np.uint8))  # blurred borders are mixed colors
    found: list[np.ndarray] = []
    for _ in range(most):
        if left.sum() < 30:
            break
        colors = smooth[left > 0]
        bins = (colors // 16).astype(int) @ [256, 16, 1]
        values, counts = np.unique(bins, return_counts=True)
        off = np.linalg.norm(smooth - np.median(colors[bins == values[counts.argmax()]], axis=0), axis=2)
        same = (off < 2.5 * near).astype(np.uint8)
        count, pieces = cv2.connectedComponents(same)
        sizes = np.bincount(pieces[(left > 0) & (same > 0)], minlength=count)
        if not sizes[1:].any():
            left[off < 4 * near] = 0
            continue
        piece = (pieces == 1 + sizes[1:].argmax()).astype(np.uint8)
        if piece.sum() >= 120:
            found.append(piece)
        left[(cv2.dilate(piece, np.ones((7, 7), np.uint8)) if noise else piece) > 0] = 0
    return found


def name_of(mask: np.ndarray, triangle: float = 0.64, circle: float = 0.89) -> ShapeType:
    """A shape that fills less of its box than ``triangle`` is one, and then the same for ``circle``."""
    outline = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
    width, height = cv2.minAreaRect(outline)[1]
    fills = mask.sum() / ((width + 1) * (height + 1))  # the outline runs through pixel centers
    return ShapeType.TRIANGLE if fills < triangle else ShapeType.CIRCLE if fills < circle else ShapeType.RECTANGLE


def without_dents(mask: np.ndarray) -> np.ndarray:
    """The mask with everything filled in that a rubber band around it would hold: another shape may cover a part."""
    points = np.concatenate(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0])
    return np.asarray(cv2.fillConvexPoly(np.zeros_like(mask), cv2.convexHull(points), 1))


def best_fit(mask: np.ndarray) -> ShapeType:
    """For ragged outlines: draw the tightest rectangle, ellipse and triangle around the shape, and take the one that
    overlaps it most. Unlike ``name_of`` it needs no limits, which only fit one kind of edge."""
    edge = 10  # so that nothing drawn around the shape is cut off
    ys, xs = mask.nonzero()
    shape = np.pad(mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1], edge)
    outline = np.concatenate(cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0])
    hull = cv2.convexHull(outline)
    if len(hull) < 5:  # an ellipse takes five points, and a few pixels have no shape
        return name_of(mask)
    box = cv2.boxPoints(cv2.minAreaRect(outline))
    triangle = cv2.minEnclosingTriangle(hull)[1]
    drawn = {
        ShapeType.RECTANGLE: cv2.fillConvexPoly(np.zeros_like(shape), box.round().astype(np.int32), 1),
        ShapeType.CIRCLE: cv2.ellipse(np.zeros_like(shape), cv2.fitEllipse(hull), 1, -1),
        ShapeType.TRIANGLE: cv2.fillConvexPoly(np.zeros_like(shape), triangle.round().astype(np.int32), 1),
    }
    return max(drawn, key=lambda k: float((shape & drawn[k]).sum() / (shape | drawn[k]).sum()))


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
        row[2 + (best_fit if finder is sum_over_areas else name_of)(mask).value] = 1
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
