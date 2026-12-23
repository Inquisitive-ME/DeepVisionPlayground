"""Knowledge instead of training: undo a change in the picture before the network sees it.

Augmentation teaches a network to cope with a change. These functions need no training.
They rest on something we know about the pictures, and fail where it is not true:

- ``smooth``: neighboring pixels of one surface have the same color, so where they
  disagree, that is noise.
- ``two_tone``: there is one object, in another color than the edge of the picture. Which
  colors these are does not matter.
- ``two_tone`` with ``fill``: what is inside a closed line belongs to the object.
- ``familiar_pose``: an object stays the same object when it is moved, scaled or turned, so
  it can be shown to the network the way the network knows it.

``PREPARE`` holds the combinations report 10 tests. Each gives the pictures to show the
network, and a function that carries the centers it finds back to the original pictures.
``rule`` takes the same knowledge to the end and answers without any network.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from data.gpu_shapes import gaussian_blur

if TYPE_CHECKING:
    from collections.abc import Callable

    Prepared = tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]

# Colors that every network in report 10 was trained on.
SHAPE, GROUND = (0.88, 0.35, 0.16), (0.18, 0.35, 0.82)
NOISY = 3 / 255  # typical difference between neighboring pixels from which a picture is smoothed


def smooth(x: torch.Tensor, sigma: float = 2.0) -> torch.Tensor:
    """Blur the pictures whose neighboring pixels disagree, and leave the others alone."""
    noise = (x[..., 1:] - x[..., :-1]).abs().flatten(1).median(dim=1).values
    # A blur of almost 0 px changes nothing.
    return gaussian_blur(x, torch.where(noise > NOISY, sigma, 1e-3))


def background(x: torch.Tensor) -> torch.Tensor:
    """(B, 3, 1, 1) The most ordinary color along the edge of each picture."""
    border = torch.cat([x[:, :, 0], x[:, :, -1], x[:, :, :, 0], x[:, :, :, -1]], dim=2)
    return border.median(dim=2).values[:, :, None, None]


def object_mask(x: torch.Tensor, fill: bool = False) -> torch.Tensor:
    """(B, H, W) True where the color is closer to the object's than to the background's, in
    one connected piece, and with ``fill`` also what that piece encloses."""
    away = x - background(x)
    strongest = away.square().sum(dim=1).flatten(1).argmax(dim=1)
    color = away.flatten(2)[torch.arange(len(x), device=x.device), :, strongest]  # the object's, seen from there
    share = (away * color[:, :, None, None]).sum(dim=1) / color.square().sum(dim=1).clamp_min(1e-9)[:, None, None]
    masks = []
    for mask in (share > 0.5).cpu().numpy():
        pieces, count = ndimage.label(mask, structure=np.ones((3, 3)))
        if count > 1:
            mask = pieces == np.bincount(pieces.ravel())[1:].argmax() + 1
        if fill:  # keep as background only what is connected to the edge of the picture
            pieces, _ = ndimage.label(~mask)
            edge = np.concatenate([pieces[0], pieces[-1], pieces[:, 0], pieces[:, -1]])
            mask = ~np.isin(pieces, edge[edge > 0])
        masks.append(mask)
    return torch.from_numpy(np.stack(masks)).to(x.device)


def two_tone(x: torch.Tensor, fill: bool = False) -> torch.Tensor:
    """Redraw the picture as one flat object on one flat background, in familiar colors."""
    shape, ground = (x.new_tensor(c)[None, :, None, None] for c in (SHAPE, GROUND))
    return torch.where(object_mask(x, fill)[:, None], shape, ground)


def measure(mask: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """The tightest box around an object, trying all angles: its middle (x, y), its longer
    side, its angle and how much of it the object fills. Of the four ways to turn the box
    upright, the angle is the one that puts the object's center of mass lowest."""
    rows = np.nonzero(mask.any(axis=1))[0]
    if not len(rows):
        return np.array(mask.shape[::-1]) / 2, 64.0, 0.0, 0.0
    # The first and last pixel of every row are enough to find the box.
    first, last = mask[rows].argmax(axis=1), mask.shape[1] - 1 - mask[rows, ::-1].argmax(axis=1)
    points = np.stack([np.concatenate([first, last]), np.concatenate([rows, rows])], axis=1).astype(np.float64)
    area = mask.sum()
    mass = np.array([(mask.sum(axis=0) * np.arange(mask.shape[1])).sum(),
                     (mask.sum(axis=1) * np.arange(mask.shape[0])).sum()]) / area
    angles = np.deg2rad(np.arange(0, 90, 2))
    axes = np.stack([np.cos(angles), np.sin(angles), -np.sin(angles), np.cos(angles)], axis=1).reshape(-1, 2, 2)
    along = points @ axes.transpose(0, 2, 1)  # (angles, pixels, 2): position along both sides of each box
    low, high = along.min(axis=1), along.max(axis=1)
    sides = high - low + 1
    best = int(sides.prod(axis=1).argmin())
    heavy = axes[best] @ mass - (low[best] + high[best]) / 2  # center of mass, seen from the box's middle
    quarter = int(np.argmax([heavy[1], -heavy[0], -heavy[1], heavy[0]]))
    middle = (low[best] + high[best]) / 2 @ axes[best]
    return middle, sides[best].max(), angles[best] + quarter * math.pi / 2, area / sides[best].prod()


def familiar_pose(x: torch.Tensor, turn: bool = False, side: float = 64.0) -> Prepared:
    """Put the object in the middle of the picture, ``side`` px long and, with ``turn``, upright."""
    n, size = len(x), x.shape[-1]
    boxes = [measure(m) for m in object_mask(x).cpu().numpy()]
    middle = x.new_tensor(np.array([b[0] for b in boxes]))
    back = torch.stack([x.new_tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) * (longest / side)
                        for _, longest, angle, _ in boxes for a in [angle if turn else 0.0]])  # new to old picture
    line = torch.arange(size, device=x.device) - size / 2
    grid = torch.stack(torch.meshgrid(line, line, indexing="xy"), dim=-1).view(1, -1, 2)
    where = (grid @ back.transpose(1, 2) + middle[:, None]).view(n, size, size, 2)
    empty = background(x)  # what lies beyond the edge of the old picture
    moved = F.grid_sample(x - empty, 2 * where / (size - 1) - 1, align_corners=True) + empty
    return moved, lambda centers: (back @ (centers - size / 2)[:, :, None])[:, :, 0] + middle


def clean(x: torch.Tensor) -> torch.Tensor:
    return two_tone(smooth(x), fill=True)


PREPARE: dict[str, Callable[[torch.Tensor], Prepared]] = {
    "nothing": lambda x: (x, lambda centers: centers),
    "clean": lambda x: (clean(x), lambda centers: centers),
    "clean and pose": lambda x: familiar_pose(clean(x)),
    "clean, pose and turn": lambda x: familiar_pose(clean(x), turn=True),
}


def rule(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """No network: the object's center of mass, and a name from how much of the tightest box
    around it the object fills. A rectangle fills all of it, an ellipse 79%, a triangle half."""
    masks = object_mask(smooth(x), fill=True)
    size = torch.arange(x.shape[-1], device=x.device, dtype=torch.float32)
    area = masks.sum(dim=(1, 2)).clamp_min(1)
    centers = torch.stack([(masks.sum(dim=1) * size).sum(dim=1), (masks.sum(dim=2) * size).sum(dim=1)], dim=1)
    filled = x.new_tensor([measure(m)[3] for m in masks.cpu().numpy()])
    return centers / area[:, None], (filled < 0.89).long() + (filled < 0.64).long()
