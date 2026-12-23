"""Augmentation: change finished training images at random, from their pixels alone.

``DatasetConfig`` decides what the generator draws. These functions change the picture
afterwards, the way one would with photographs that cannot be taken again. Every change
is made to a random half of the images, with a different strength for each image, and the
random numbers come from torch's global generators, which a run's seed sets.

Most changes keep the labels. ``zoom`` and ``rotate`` move the shapes, so they also
return new centers and boxes. (An annotation's ``color`` stays as it was drawn; nothing
is trained on it.)
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from data.annotations import BoundingBox
from data.gpu_shapes import gaussian_blur

Annotations = list[list[dict[Any, Any]]]


def _uniform(x: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """One random number per image, shaped to multiply with the images."""
    return low + (high - low) * torch.rand((len(x), 1, 1, 1), device=x.device)


def _gray(x: torch.Tensor) -> torch.Tensor:
    return (x * x.new_tensor([0.299, 0.587, 0.114])[:, None, None]).sum(dim=1, keepdim=True)


def _recolor(x: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Every output channel is a mix of the input channels: (B, 3, 3) times each pixel."""
    return torch.einsum("bij,bjhw->bihw", matrix, x)


def invert(x: torch.Tensor) -> torch.Tensor:
    return 1 - x


def grayscale(x: torch.Tensor) -> torch.Tensor:
    return _gray(x).expand_as(x)


def channel_shuffle(x: torch.Tensor) -> torch.Tensor:
    """Put red, green and blue in a random order."""
    order = torch.rand((len(x), 3), device=x.device).argsort(dim=1)
    return x.gather(1, order[:, :, None, None].expand_as(x))


def color_jitter(x: torch.Tensor) -> torch.Tensor:
    """The usual mild one: brightness, contrast and saturation +-40%, hue +-36 degrees."""
    x = x * _uniform(x, 0.6, 1.4)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = mean + (x - mean) * _uniform(x, 0.6, 1.4)
    gray = _gray(x)
    x = gray + (x - gray) * _uniform(x, 0.6, 1.4)
    # Turning the hue is a rotation of (R, G, B) about the gray axis.
    angle = _uniform(x, -0.2 * math.pi, 0.2 * math.pi)[:, :, :, 0]
    cross = x.new_tensor([[0, -1, 1], [1, 0, -1], [-1, 1, 0]]) / math.sqrt(3)
    turn = angle.cos() * torch.eye(3, device=x.device) + (1 - angle.cos()) / 3 + angle.sin() * cross
    return _recolor(x, turn).clamp(0, 1)


def color_mix(x: torch.Tensor) -> torch.Tensor:
    """Make every channel a random mix of the three, stretched to a random range. In a
    picture with two flat colors, this is the same as picking two new ones."""
    x = _recolor(x, torch.randn((len(x), 3, 3), device=x.device))
    low, high = x.amin(dim=(2, 3), keepdim=True), x.amax(dim=(2, 3), keepdim=True)
    start, end = torch.rand((2, len(x), 3, 1, 1), device=x.device)
    return start + (end - start) * (x - low) / (high - low).clamp_min(1e-3)


def low_contrast(x: torch.Tensor) -> torch.Tensor:
    """Pull all colors towards the image's mean, leaving 5% to 100% of the difference."""
    mean = x.mean(dim=(2, 3), keepdim=True)
    return mean + (x - mean) * 0.05 ** _uniform(x, 0, 1)


def noise(x: torch.Tensor) -> torch.Tensor:
    """Gaussian noise with a standard deviation of up to 64 color levels."""
    return (x + torch.randn_like(x) * _uniform(x, 0, 64 / 255)).clamp(0, 1)


def blur(x: torch.Tensor) -> torch.Tensor:
    """Gaussian blur with a radius of up to 4 px."""
    return gaussian_blur(x, _uniform(x, 0, 4).flatten())


def edges(x: torch.Tensor) -> torch.Tensor:
    """Keep only the edges: strokes 2 to 10 px wide along them, in two new random colors."""
    strokes = []
    for k in (3, 5, 7, 11):  # an edge gives a stroke k - 1 px wide
        reach = F.max_pool2d(x, k, 1, k // 2) + F.max_pool2d(-x, k, 1, k // 2)
        strokes.append(reach.amax(dim=1))
    pick = torch.randint(len(strokes), (len(x),), device=x.device)
    stroke = torch.stack(strokes, dim=1)[torch.arange(len(x), device=x.device), pick][:, None]
    stroke = stroke / stroke.amax(dim=(2, 3), keepdim=True).clamp_min(1e-3)
    ground, ink = torch.rand((2, len(x), 3, 1, 1), device=x.device)
    return ground + (ink - ground) * stroke


PIXELS = {f.__name__: f for f in (
    invert, grayscale, channel_shuffle, color_jitter, color_mix, low_contrast, noise, blur, edges)}
MOVES = ("zoom", "rotate")  # these change where the shapes are, so also the labels
AUGMENTATIONS = (*PIXELS, *MOVES)


def _move(x: torch.Tensor, annotations: Annotations, name: str) -> tuple[torch.Tensor, Annotations]:
    """Zoom (0.5x to 2x) or rotate (any angle) half of the images, and put the result at a
    random place where all shapes stay in view. New area gets the background color."""
    n, (h, w) = len(x), x.shape[-2:]
    moved = torch.rand(n) < 0.5
    boxes = torch.tensor([
        [min(a["bbox"][0] for a in anns), min(a["bbox"][1] for a in anns),
         max(a["bbox"][2] for a in anns), max(a["bbox"][3] for a in anns)] if anns else [0, 0, w, h]
        for anns in annotations
    ], dtype=torch.float32)
    middle, half = (boxes[:, :2] + boxes[:, 2:]) / 2, (boxes[:, 2:] - boxes[:, :2]) / 2
    canvas = torch.tensor([w, h], dtype=torch.float32)

    angle = torch.rand(n) * 2 * math.pi if name == "rotate" else torch.zeros(n)
    scale = 2 ** (torch.rand(n) * 2 - 1) if name == "zoom" else torch.ones(n)
    cos, sin = angle.cos() * scale, angle.sin() * scale
    matrix = torch.stack([torch.stack([cos, -sin], dim=-1), torch.stack([sin, cos], dim=-1)], dim=1)
    reach = (matrix.abs() @ half[:, :, None])[:, :, 0]  # half the size of the new box
    fit = (canvas / 2 / reach.clamp_min(1e-6)).amin(dim=1).clamp(max=1)
    matrix, reach = matrix * fit[:, None, None], reach * fit[:, None]
    target = reach + torch.rand(n, 2) * (canvas - 2 * reach)
    matrix[~moved], target[~moved] = torch.eye(2), middle[~moved]

    # Look up, for every output pixel, where it came from.
    rows, cols = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    grid = torch.stack([cols, rows], dim=-1).float().to(x.device)
    back = torch.linalg.inv(matrix).to(x.device)
    source = (grid - target.to(x.device)[:, None, None]) @ back.transpose(1, 2)[:, None] \
        + middle.to(x.device)[:, None, None]
    source = 2 * source / (canvas.to(x.device) - 1) - 1
    background = x[:, :, 0].median(dim=-1).values[:, :, None, None]  # a shape spans at most half the top row
    out = (F.grid_sample(x - background, source, align_corners=True) + background).clamp(0, 1)
    x = torch.where(moved.to(x.device)[:, None, None, None], out, x)

    new: Annotations = []
    for i, anns in enumerate(annotations):
        if not moved[i]:
            new.append(anns)
            continue
        new.append([])
        for a in anns:
            box = torch.tensor(a["bbox"], dtype=torch.float32)
            box_middle = matrix[i] @ ((box[:2] + box[2:]) / 2 - middle[i]) + target[i]
            box_half = matrix[i].abs() @ ((box[2:] - box[:2]) / 2)
            center = matrix[i] @ (torch.tensor(a["center"]) * canvas - middle[i]) + target[i]
            new[i].append({
                **a, "center": tuple((center / canvas).tolist()),
                "bbox": BoundingBox(*(int(v) for v in (*(box_middle - box_half), *(box_middle + box_half)))),
            })
    return x, new


def augment(
    images: torch.Tensor, annotations: Annotations, names: tuple[str, ...],
) -> tuple[torch.Tensor, Annotations]:
    """Apply the named changes in the given order, each to a random half of the images."""
    for name in names:
        if name in MOVES:
            images, annotations = _move(images, annotations, name)
        else:
            images = torch.where(_uniform(images, 0, 1) < 0.5, PIXELS[name](images), images)
    return images, annotations
