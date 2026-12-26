"""Knowledge instead of training: undo a change in the picture before the network sees it.

Augmentation teaches a network to cope with a change. These functions need no training.
They rest on things we know about the pictures, and fail where those are not true:

- ``clean``: There is one object, and it hangs together. The edge of the picture is
  background. Neighboring pixels of one surface have the same color, so where they
  disagree, that is noise. What is inside a closed line belongs to the object. Which
  colors it has does not matter.
- ``familiar_pose``: an object stays the same object when it is moved, scaled or turned, so
  it can be shown to the network the way the network knows it.

``PREPARE`` holds the combinations report 10 tests. Each gives the pictures to show the
network, and a function that carries the centers it finds back to the original pictures.
``classical_finder`` uses such knowledge to answer without a network.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from scripts.classical_finder import smooth_and_split

if TYPE_CHECKING:
    from collections.abc import Callable

    Prepared = tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]

# Colors that every network in report 10 was trained on.
SHAPE, GROUND = (0.88, 0.35, 0.16), (0.18, 0.35, 0.82)
NOISY = 3 / 255  # typical difference between neighboring pixels from which a picture is smoothed
BLUR = 2.0  # px


def object_mask(x: torch.Tensor) -> torch.Tensor:
    """(B, H, W) True where the object is. Only pictures whose neighboring pixels disagree
    are smoothed first, because smoothing also rounds off corners."""
    noise = (x[..., 1:] - x[..., :-1]).abs().flatten(1).median(dim=1).values.tolist()
    pictures = (x * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    masks = [smooth_and_split(p, blur=BLUR if n > NOISY else 0.0) for p, n in zip(pictures, noise)]
    return torch.from_numpy(np.stack(masks) > 0).to(x.device)


def background(x: torch.Tensor) -> torch.Tensor:
    """(B, 3, 1, 1) The most ordinary color along the edge of each picture."""
    edge = torch.cat([x[:, :, 0], x[:, :, -1], x[:, :, :, 0], x[:, :, :, -1]], dim=2)
    return edge.median(dim=2).values[:, :, None, None]


def clean(x: torch.Tensor) -> torch.Tensor:
    """Redraw the picture as one flat, filled object on one flat background, in familiar colors."""
    shape, ground = (x.new_tensor(c)[None, :, None, None] for c in (SHAPE, GROUND))
    return torch.where(object_mask(x)[:, None], shape, ground)


def measure(mask: np.ndarray) -> tuple[np.ndarray, float, float]:
    """The tightest box around an object, trying all angles: its middle (x, y), its longer
    side and its angle. Of the four ways to turn the box upright, the angle is the one that
    puts the object's center of mass lowest."""
    rows = np.nonzero(mask.any(axis=1))[0]
    if not len(rows):
        return np.array(mask.shape[::-1]) / 2, 64.0, 0.0
    # The first and last pixel of every row are enough to find the box.
    first, last = mask[rows].argmax(axis=1), mask.shape[1] - 1 - mask[rows, ::-1].argmax(axis=1)
    points = np.stack([np.concatenate([first, last]), np.concatenate([rows, rows])], axis=1).astype(np.float64)
    mass = np.array([(mask.sum(axis=0) * np.arange(mask.shape[1])).sum(),
                     (mask.sum(axis=1) * np.arange(mask.shape[0])).sum()]) / mask.sum()
    angles = np.deg2rad(np.arange(0, 90, 2))
    axes = np.stack([np.cos(angles), np.sin(angles), -np.sin(angles), np.cos(angles)], axis=1).reshape(-1, 2, 2)
    along = points @ axes.transpose(0, 2, 1)  # (angles, pixels, 2): position along both sides of each box
    low, high = along.min(axis=1), along.max(axis=1)
    sides = high - low + 1
    best = int(sides.prod(axis=1).argmin())
    heavy = axes[best] @ mass - (low[best] + high[best]) / 2  # center of mass, seen from the box's middle
    quarter = int(np.argmax([heavy[1], -heavy[0], -heavy[1], heavy[0]]))
    middle = (low[best] + high[best]) / 2 @ axes[best]
    return middle, sides[best].max(), angles[best] + quarter * math.pi / 2


def familiar_pose(x: torch.Tensor, turn: bool = False, side: float = 64.0) -> Prepared:
    """Put the object in the middle of the picture, ``side`` px long and, with ``turn``, upright."""
    n, size = len(x), x.shape[-1]
    boxes = [measure(m) for m in object_mask(x).cpu().numpy()]
    middle = x.new_tensor(np.array([b[0] for b in boxes]))
    back = torch.stack([x.new_tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) * (longest / side)
                        for _, longest, angle in boxes for a in [angle if turn else 0.0]])  # new to old picture
    line = torch.arange(size, device=x.device) - size / 2
    grid = torch.stack(torch.meshgrid(line, line, indexing="xy"), dim=-1).view(1, -1, 2)
    where = (grid @ back.transpose(1, 2) + middle[:, None]).view(n, size, size, 2)
    empty = background(x)  # what lies beyond the edge of the old picture
    moved = F.grid_sample(x - empty, 2 * where / (size - 1) - 1, align_corners=True) + empty
    return moved, lambda centers: (back @ (centers - size / 2)[:, :, None])[:, :, 0] + middle


PREPARE: dict[str, Callable[[torch.Tensor], Prepared]] = {
    "nothing": lambda x: (x, lambda centers: centers),
    "clean": lambda x: (clean(x), lambda centers: centers),
    "clean and pose": lambda x: familiar_pose(clean(x)),
    "clean, pose and turn": lambda x: familiar_pose(clean(x), turn=True),
}
