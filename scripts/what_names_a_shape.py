"""What does a model name a shape by? Change shapes step by step and see where the name flips.

    python -m scripts.what_names_a_shape runs/<single-shape runs> --out docs/reports/data/my_study.json

- ``rounded``: a square whose corners get rounder until it is a circle.
- ``hole_square``, ``hole_circle``, ``hole_triangle``: a hole of the same form grows until only an outline is left.
- ``erased_corners``, ``erased_edges``: a square loses a patch at every corner, or in the middle of every edge. Both
  take the same area and the same length of its outline.
- ``widened``: a triangle whose top gets wider until it is a rectangle.
- ``turned_ellipse_2`` and so on: an ellipse, here twice as long as wide, turned step by step. The training images
  only have upright ones. Its long side is near horizontal or near vertical, so 45 degrees is the most it can be turned.

Every step shows the same places, angles and colors, and a turned ellipse the same places and colors. The control is a
rule with one number, how much of its tightest box a shape fills (``classical_finder.name_of``). It is given the exact
shape, so it only has to name it.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from data.annotations import ShapeType
from data.gpu_shapes import _pixel_grid, _sample_color_avoiding
from scripts.classical_finder import name_of
from scripts.eval_sweep import _load_run

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    Form = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

SIDES = (20, 40, 80)  # px, the side of a square with the same area
IMAGE_SIZE = 256
RULE = "area over box"
TENTHS = tuple(range(0, 101, 10))


def square(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.maximum(x.abs(), y.abs()) <= 0.5


def circle(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.hypot(x, y) <= 1 / math.sqrt(math.pi)


def widened(x: torch.Tensor, y: torch.Tensor, top: float) -> torch.Tensor:
    """As high as its base is long. ``top`` is the length of the upper edge, as a share of the base."""
    base = math.sqrt(2 / (1 + top))
    down = y / base + 0.5  # 0 at the top, 1 at the base
    return (down >= 0) & (down <= 1) & (x.abs() <= base / 2 * (top + (1 - top) * down))


def ellipse(x: torch.Tensor, y: torch.Tensor, ratio: float) -> torch.Tensor:
    """``ratio`` times as long as wide, with the area of the circle."""
    return circle(x / math.sqrt(ratio), y * math.sqrt(ratio))


def triangle(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return widened(x, y, 0.0)


def rounded(x: torch.Tensor, y: torch.Tensor, radius: float) -> torch.Tensor:
    """``radius`` of the corners, as a share of half the side: 0 is a square, 1 a circle."""
    half = 1 / math.sqrt(4 - (4 - math.pi) * radius ** 2)
    x, y = x.abs() / half, y.abs() / half
    corner = torch.hypot((x - 1 + radius).clamp_min(0), (y - 1 + radius).clamp_min(0))
    return (torch.maximum(x, y) <= 1) & (corner <= radius + 1e-6)


def with_hole(form: Form, x: torch.Tensor, y: torch.Tensor, hole: float, middle: float = 0.0) -> torch.Tensor:
    """``hole`` is its width as a share of the shape's. Around ``middle`` the outline is equally thick everywhere."""
    return form(x, y) & ~form(x / hole, (y - middle) / hole + middle) if hole else form(x, y)


def erased(x: torch.Tensor, y: torch.Tensor, share: float, corners: bool) -> torch.Tensor:
    """A square without ``share`` of its outline."""
    x, y, patch = x.abs(), y.abs(), share / 2
    if corners:
        gone = (x > 0.5 - patch) & (y > 0.5 - patch)
    else:
        gone = ((x > 0.5 - patch / 2) & (y <= patch)) | ((y > 0.5 - patch / 2) & (x <= patch))
    return square(x, y) & ~gone


# The point of the triangle that is equally far from all edges, seen from the middle of its height.
TRIANGLE_MIDDLE = math.sqrt(2) * (0.5 - 1 / (1 + math.sqrt(5)))
RATIOS = (1.0, 1.5, 2.0, 3.0)
TURNS = (0, 15, 30, 45)
# name: (steps in %, the form at a share from 0 to 1). All in units of ``SIDES``. Turned ellipses have degrees as steps.
TESTS: dict[str, tuple[tuple[int, ...], Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor]]] = {
    "rounded": (TENTHS, rounded),
    "hole_square": (TENTHS[:-1], lambda x, y, s: with_hole(square, x, y, s)),
    "hole_circle": (TENTHS[:-1], lambda x, y, s: with_hole(circle, x, y, s)),
    "hole_triangle": (TENTHS[:-1], lambda x, y, s: with_hole(triangle, x, y, s, TRIANGLE_MIDDLE)),
    "erased_corners": (TENTHS[:6], lambda x, y, s: erased(x, y, s, corners=True)),
    "erased_edges": (TENTHS[:6], lambda x, y, s: erased(x, y, s, corners=False)),
    "widened": (TENTHS, widened),
    **{f"turned_ellipse_{ratio:g}": (TURNS, lambda x, y, _, ratio=ratio: ellipse(x, y, ratio)) for ratio in RATIOS},
}


def draw(test: str, share: float, side: int, num_images: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(images, masks). The place, angle and colors of image ``i`` depend on ``seed``, ``side`` and ``i`` only."""
    grid = _pixel_grid((IMAGE_SIZE, IMAGE_SIZE), torch.device("cpu"))
    images, masks = [], []
    for i in range(num_images):
        rng = random.Random(f"{seed}-{side}-{i}")
        angle = rng.uniform(0, 2 * math.pi)
        if test.startswith("turned"):
            angle = rng.choice((0, math.pi / 2)) + rng.choice((-1, 1)) * math.radians(100 * share)
        cx, cy = (rng.uniform(side + 1, IMAGE_SIZE - 2 - side) for _ in range(2))
        background = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
        colors = torch.tensor([background, _sample_color_avoiding(rng, background)], dtype=torch.float32) / 255
        dx, dy = (grid[..., 0] - cx) / side, (grid[..., 1] - cy) / side
        mask = TESTS[test][1](dx * math.cos(angle) + dy * math.sin(angle),
                              dy * math.cos(angle) - dx * math.sin(angle), share)
        images.append(colors[mask.long()].permute(2, 0, 1))
        masks.append(mask)
    return torch.stack(images), torch.stack(masks)


@torch.no_grad()
def name_scores(model: Any, task: str, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(a score for each name before the softmax (B, 3), the height of the map's peak from 0 to 1 (B,), if any)."""
    out = model(images)
    if task != "heatmap":
        return out[:, 2:], None
    if out.trust is not None:
        raise ValueError("maps with a second look are not supported")
    peak, cell = out.heatmap.flatten(1).max(dim=1)
    scores = out.class_logits.flatten(2)[torch.arange(len(images)), :, cell]
    return scores, peak.sigmoid()


def flip(steps: Sequence[float], shares: Sequence[float], level: float = 0.5) -> float | None:
    """The first step at which ``shares`` crosses ``level``, on straight lines between the steps."""
    for a, b, before, after in zip(steps, steps[1:], shares, shares[1:]):
        if before != after and min(before, after) <= level <= max(before, after):
            return a + (b - a) * (level - before) / (after - before)
    return None


def score_runs(
    run_dirs: Sequence[Path], tests: Sequence[str], sides: Sequence[int], num_images: int, seed: int,
) -> list[dict[str, Any]]:
    """Per run: how many shapes got each name, in the order of ``ShapeType``, and how many got the rule's name."""
    models = {d.name: _load_run(d)[:2] for d in run_dirs}
    rows: list[dict[str, Any]] = [
        {"run": name, "params": sum(p.numel() for p in model.parameters()) if model else 0, "seed": seed,
         "shapes_per_step": num_images, "called": {}, "same_as_rule": {}}
        for name, model in [(RULE, None), *((n, m) for n, (m, _) in models.items())]]
    for test in tests:
        for row in rows:
            row["called"][test] = {str(side): {} for side in sides}
            row["same_as_rule"][test] = {str(side): {} for side in sides}
        for side in sides:
            for step in TESTS[test][0]:
                images, masks = draw(test, step / 100, side, num_images, seed)
                ruled = torch.tensor([name_of(m).value for m in masks.numpy().astype(np.uint8)])
                for row in rows:
                    named = ruled
                    if row["run"] != RULE:
                        model, cfg = models[row["run"]]
                        named = torch.cat([name_scores(model, cfg["task"], b)[0].argmax(dim=1)
                                           for b in images.split(100)])
                    row["called"][test][str(side)][str(step)] = named.bincount(minlength=len(ShapeType)).tolist()
                    row["same_as_rule"][test][str(side)][str(step)] = int((named == ruled).sum())
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tests", nargs="+", choices=TESTS, default=[t for t in TESTS if not t.startswith("turned")])
    p.add_argument("--sides", nargs="+", type=int, default=SIDES, help="px, of a square with the same area")
    p.add_argument("--num-images", type=int, default=300, help="Shapes per step")
    p.add_argument("--test-seed", type=int, default=20270301, help="Which places, angles and colors")
    args = p.parse_args()
    rows = score_runs(args.run_dirs, args.tests, args.sides, args.num_images, args.test_seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows) + "\n")
    for row in rows:
        for test, by_side in row["called"].items():
            cells = "  ".join(f"{side}px " + " ".join("/".join(map(str, c)) for c in by_step.values())
                              for side, by_step in by_side.items())
            print(f"{row['run']:30} {test:15} {cells}")


if __name__ == "__main__":
    main()
