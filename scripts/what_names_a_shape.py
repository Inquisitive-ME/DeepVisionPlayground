"""What does a model name a shape by? Change shapes step by step and see where the name flips.

    python -m scripts.what_names_a_shape runs/<single-shape runs> --out docs/reports/data/my_study.json

- ``rounded``: a square whose corners get rounder until it is a circle.
- ``hole_square``, ``hole_circle``, ``hole_triangle``: a hole of the same form grows until only an outline is left.
- ``erased_corners``, ``erased_edges``: a square loses a patch at every corner, or in the middle of every edge. Both
  take the same area and the same length of its outline.
- ``widened``: a triangle whose top gets wider until it is a rectangle.
- ``turned_ellipse_2`` and so on: an ellipse, here twice as long as wide, turned step by step. The training images
  only have upright ones. Its long side is near horizontal or near vertical, so 45 degrees is the most it can be turned.
  ``leaning_ellipse_3`` turns all of them the same way, all the way around: at 45 degrees they fall from left to right,
  at 135 they rise.
- ``circle_steps``, ``circle_cogs``, ``circle_teeth``, ``circle_bumps``: a circle whose edge gets rougher. Steps are a
  staircase, cogs are square teeth all around. Both have right angles. Teeth are pointed (60 degrees) and bumps are half
  circles, so they have none. All three kinds around the edge are equally many, and the teeth stray from the circle as
  much as the cogs do.
- ``square_bumps``: a square with the same bumps all around, also at the corners. ``square_bumps_corners``: the same,
  but the fifth of each edge next to a corner is straight.

Every step shows the same places, angles and colors, and a turned ellipse the same places and colors. The control is a
rule with one number, how much of its tightest box a shape fills (``classical_finder.name_of``). It is given the exact
shape, so it only has to name it.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from functools import lru_cache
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
    Rough = Callable[[torch.Tensor, torch.Tensor, float, Any], torch.Tensor]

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


def around(x: torch.Tensor, y: torch.Tensor, count: int) -> torch.Tensor:
    """Which way a point lies from the middle, from -0.5 to 0.5 around the nearest of ``count`` directions."""
    turn = torch.atan2(y, x) * count / (2 * math.pi)
    return turn - turn.round()


def rough_circle(x: torch.Tensor, y: torch.Tensor, height: float, edge: str) -> torch.Tensor:
    """``height`` of the steps, cogs or bumps. Cogs are as wide as they are high, half circles twice as wide."""
    radius = 1 / math.sqrt(math.pi)
    if not height:
        return circle(x, y)
    if edge == "steps":  # drawn with square blocks
        return circle(((x / height).floor() + 0.5) * height, ((y / height).floor() + 0.5) * height)
    count = round(math.pi * radius / height)
    off, far = around(x, y, count), torch.hypot(x, y)
    if edge == "cogs":
        return far <= radius + height * ((off.abs() < 0.25).float() - 0.5)
    if edge == "teeth":  # a zigzag strays from its middle by its height / sqrt(12), cogs by half their height
        return far <= radius + math.sqrt(3) * height * (0.5 - 2 * off.abs())
    middles = radius - math.pi / 4 * height  # half circles are pi / 4 of their height on average
    from_bump = far ** 2 + middles ** 2 - 2 * far * middles * (2 * math.pi / count * off).cos()
    return (far <= middles) | (from_bump <= (middles * math.sin(math.pi / count)) ** 2)


def bumpy_square(x: torch.Tensor, y: torch.Tensor, height: float, corners: bool) -> torch.Tensor:
    """Half circles along all edges and at the corners. With ``corners``, a fifth of an edge is straight next to one."""
    if not height:
        return square(x, y)
    x, y = x.abs(), y.abs()
    middles = 0.5 - math.pi / 4 * height
    bump = middles / round(middles / height)  # so that a whole number fits
    out = torch.maximum(x, y) <= middles
    for across, along in ((x, y), (y, x)):
        nearest = (((along + middles) / (2 * bump)).round() * 2 * bump - middles).clamp(max=middles)
        out |= torch.hypot(across - middles, along - nearest) <= bump
    if corners:
        outer = middles + bump
        out |= (torch.maximum(x, y) <= outer) & (torch.minimum(x, y) >= 0.6 * outer)
    return out


@lru_cache
def _size(form: Rough, height: float, option: str | bool) -> float:
    """By how much to shrink a form so that its area is 1."""
    y, x = torch.meshgrid(*[torch.linspace(-1, 1, 2001)] * 2, indexing="ij")
    return math.sqrt(form(x, y, height, option).double().mean().item() * 2.001 ** 2)


def same_area(form: Rough, option: str | bool) -> Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor]:
    return lambda x, y, height: form(x * _size(form, height, option), y * _size(form, height, option), height, option)


# The point of the triangle that is equally far from all edges, seen from the middle of its height.
TRIANGLE_MIDDLE = math.sqrt(2) * (0.5 - 1 / (1 + math.sqrt(5)))
RATIOS = (1.0, 1.5, 2.0, 3.0)
TURNS = (0, 15, 30, 45)
ROUGH = tuple(range(0, 13, 2))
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
    **{f"circle_{edge}": (ROUGH, same_area(rough_circle, edge)) for edge in ("steps", "cogs", "teeth", "bumps")},
    "leaning_ellipse_3": (tuple(range(0, 180, 15)), lambda x, y, _: ellipse(x, y, 3.0)),
    "square_bumps": (ROUGH, same_area(bumpy_square, False)),
    "square_bumps_corners": (ROUGH, same_area(bumpy_square, True)),
}
STANDARD = list(TESTS)[:7]  # the graph of report 3


def draw(test: str, share: float, side: int, num_images: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(images, masks). The place, angle and colors of image ``i`` depend on ``seed``, ``side`` and ``i`` only."""
    grid = _pixel_grid((IMAGE_SIZE, IMAGE_SIZE), torch.device("cpu"))
    images, masks = [], []
    for i in range(num_images):
        rng = random.Random(f"{seed}-{side}-{i}")
        angle = rng.uniform(0, 2 * math.pi)
        if test.startswith("turned"):
            angle = rng.choice((0, math.pi / 2)) + rng.choice((-1, 1)) * math.radians(100 * share)
        elif test.startswith("leaning"):
            angle = math.radians(100 * share)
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
    models = {}
    for d in run_dirs:
        model, cfg, *_ = _load_run(d)
        models[d.name] = (model.cpu(), cfg)  # where the shapes are drawn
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
    p.add_argument("--tests", nargs="+", choices=TESTS, default=STANDARD)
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
