"""Can a model find the center of shapes it never saw in training, such as hexagons and cups?

    python -m scripts.unseen_shapes runs/<single-shape runs> --out docs/reports/data/my_study.json

Shapes get a random size, angle, place and color, like the training shapes. The true center
is the shape's center of mass, which is what "center" means for the training shapes too. For
cups, the distance to the middle of the body without its handle is measured as well. A model
only knows its three names, so the names it gives are counted, not scored.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from data.annotations import ShapeType
from data.gpu_shapes import _pixel_grid, _sample_color_avoiding
from scripts.eval_by_size import SIZES, TEST_SEED, predict
from scripts.image_variations import load

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


def hexagon(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Regular, with its corners on the unit circle."""
    sides = [(x * math.cos(a) + y * math.sin(a)).abs() for a in (math.pi / 6, math.pi / 2, 5 * math.pi / 6)]
    return torch.stack(sides).amax(dim=0) <= math.sqrt(3) / 2


CUP_BODY = (-0.95, 0.35, -0.75, 0.75)  # left, right, top, bottom


def cup_body(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    left, right, top, bottom = CUP_BODY
    return (x >= left) & (x <= right) & (y >= top) & (y <= bottom)


def cup(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A mug from the side: a body, and half a ring as its handle."""
    from_handle = torch.hypot(x - CUP_BODY[1], y)
    handle = (from_handle <= 0.55) & (from_handle >= 0.3) & (x >= CUP_BODY[1])
    return cup_body(x, y) | handle


def star(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Five points on the unit circle, with notches at 0.45."""
    fifth = 2 * math.pi / 5
    from_notch = (torch.atan2(y, x) % fifth - fifth / 2).abs()
    along, up = torch.hypot(x, y) * from_notch.cos(), torch.hypot(x, y) * from_notch.sin()
    # The edge runs from the notch at (0.45, 0) to a tip.
    return (along - 0.45) * math.sin(fifth / 2) <= up * (math.cos(fifth / 2) - 0.45)


def crescent(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Its center of mass lies at the very edge of the shape."""
    return (torch.hypot(x, y) <= 1) & (torch.hypot(x - 0.5, y) >= 0.8)


def ring(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Its center of mass lies in the hole, on background color."""
    return (torch.hypot(x, y) <= 1) & (torch.hypot(x, y) >= 0.55)


SHAPES: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "hexagon": hexagon, "cup": cup, "star": star, "crescent": crescent, "ring": ring}


def draw(
    shape: str, num_images: int, size_range: tuple[int, int], image_size: int, seed: int, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(images, centers of mass, centers of the body), both centers as (x, y) in px. ``size_range``
    is the length of the longest side of the box the shape is drawn in."""
    rng = random.Random(f"{shape}-{size_range}-{seed}")
    grid = _pixel_grid((image_size, image_size), device)
    images, masses, bodies = [], [], []
    for _ in range(num_images):
        half = rng.uniform(*size_range) / 2
        angle = rng.uniform(0, 2 * math.pi)
        # The corners of its box may stick out of the unit circle, so keep a little more room.
        cx, cy = (rng.uniform(1.25 * half, image_size - 1 - 1.25 * half) for _ in range(2))
        dx, dy = grid[..., 0] - cx, grid[..., 1] - cy
        x = (dx * math.cos(angle) + dy * math.sin(angle)) / half
        y = (dy * math.cos(angle) - dx * math.sin(angle)) / half
        mask = SHAPES[shape](x, y)
        background = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
        color = _sample_color_avoiding(rng, background)
        colors = torch.tensor([background, color], device=device, dtype=torch.float32) / 255
        images.append(colors[mask.long()].permute(2, 0, 1))
        masses.append(grid[mask].mean(dim=0))
        bodies.append(grid[cup_body(x, y)].mean(dim=0) if shape == "cup" else masses[-1])
    return torch.stack(images), torch.stack(masses), torch.stack(bodies)


def batches(shape: str, num_images: int, size: tuple[int, int], image_size: int, seed: int,
            device: torch.device) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    for start in range(0, num_images, 100):
        yield draw(shape, min(100, num_images - start), size, image_size, seed + start, device)


@torch.no_grad()
def score_run(run_dir: Path, num_images: int, test_seed: int) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load(run_dir)
    found: dict[str, Any] = {}
    for shape in SHAPES:
        found[shape] = {}
        for size in SIZES:
            to_mass, to_body, names = [], [], Counter[str]()
            for images, mass, body in batches(shape, num_images, size, cfg.get("image_size", 256), test_seed, device):
                centers, classes = predict(model, cfg["task"], images)
                to_mass.append((centers - mass).norm(dim=1))
                to_body.append((centers - body).norm(dim=1))
                names.update(ShapeType(c).name.lower() for c in classes.tolist())
            miss = torch.cat(to_mass)
            found[shape][f"{size[0]}-{size[1]}"] = {
                "median_px": round(miss.median().item(), 3),
                "within_5_px": round((miss < 5).float().mean().item(), 4),
                "median_px_to_body": round(torch.cat(to_body).median().item(), 3),
                "called": {k: round(n / num_images, 4) for k, n in names.most_common()},
            }
    return {"test_seed": test_seed, "run": run_dir.name, "params": sum(p.numel() for p in model.parameters()),
            "shapes": found}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--num-images", type=int, default=1000, help="Test images per shape and size group")
    p.add_argument("--test-seed", type=int, default=TEST_SEED, help="Which test images to generate")
    args = p.parse_args()
    results = [score_run(d, args.num_images, args.test_seed) for d in args.run_dirs]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    for r in results:
        for shape, by_size in r["shapes"].items():
            cells = "  ".join(f"{k}px {v['median_px']:6.2f}/{v['within_5_px']:.2f}" for k, v in by_size.items())
            print(f"{r['run']:26} {shape:8} {cells}  {by_size['64-96']['called']}")


if __name__ == "__main__":
    main()
