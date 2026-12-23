"""Shapes that no network here was trained on, to test whether it learned "the middle of a
shape" or only the middle of rectangles, ellipses and triangles. Only for testing."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    import random
    from collections.abc import Callable


def _ring(u: torch.Tensor, v: torch.Tensor, inner: float, outer: float) -> torch.Tensor:
    r = u.hypot(v)
    return (r >= inner) & (r <= outer)


def _star(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    fifth = 2 * math.pi / 5
    angle = (torch.atan2(v, u) % fifth - fifth / 2).abs()  # 0 in a notch, fifth / 2 at a tip
    x, y = u.hypot(v) * angle.cos(), u.hypot(v) * angle.sin()
    tip = (math.cos(fifth / 2), math.sin(fifth / 2))  # the edge runs from the notch (0.45, 0) to the tip
    return (x - 0.45) * tip[1] <= y * (tip[0] - 0.45)


# Each says which points (u, v) of a square from -1 to 1 belong to the shape.
NEW_SHAPES: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "hexagon": lambda u, v: torch.maximum(v.abs(), u.abs() * 0.75 ** 0.5 + v.abs() / 2) <= 0.75 ** 0.5,
    "star": _star,
    "cross": lambda u, v: (torch.minimum(u.abs(), v.abs()) <= 0.33) & (torch.maximum(u.abs(), v.abs()) <= 1),
    "L": lambda u, v: ((u <= -0.3) | (v >= 0.3)) & (torch.maximum(u.abs(), v.abs()) <= 1),
    "half circle": lambda u, v: (u.hypot(v) <= 1) & (v >= 0),
    "crescent": lambda u, v: (u.hypot(v) <= 1) & ((u - 0.5).hypot(v) >= 0.8),
    "cup": lambda u, v: ((u + 0.2).abs() <= 0.7) & (v.abs() <= 0.9) | _ring(u - 0.5, v, 0.28, 0.48) & (u > 0.45),
    "ring": lambda u, v: _ring(u, v, 0.55, 1.0),
}


def draw_new_shapes(
    names: list[str], rng: random.Random, image_size: int, device: torch.device, sizes: tuple[int, int] = (40, 128),
) -> tuple[torch.Tensor, torch.Tensor]:
    """One image per name: the shape at a random place, angle and size, in random colors
    chosen like those of the training images. Returns the images and the centers of mass."""
    line = torch.arange(image_size, device=device, dtype=torch.float32)
    ys, xs = torch.meshgrid(line, line, indexing="ij")
    images, centers = [], []
    for name in names:
        half, angle = rng.uniform(*sizes) / 2, rng.uniform(0, 2 * math.pi)
        reach = half * 2 ** 0.5
        cx, cy = (rng.uniform(reach, image_size - 1 - reach) for _ in range(2))
        while True:
            ink, ground = ([rng.randint(0, 255) for _ in range(3)] for _ in range(2))
            if math.dist(ink, ground) > 50:
                break
        x, y = (xs - cx) / half, (ys - cy) / half
        mask = NEW_SHAPES[name](x * math.cos(angle) + y * math.sin(angle), y * math.cos(angle) - x * math.sin(angle))
        ink_, ground_ = (torch.tensor(c, device=device)[:, None, None] / 255 for c in (ink, ground))
        images.append(torch.where(mask, ink_, ground_))
        centers.append(torch.stack([xs[mask].mean(), ys[mask].mean()]))
    return torch.stack(images), torch.stack(centers)
