"""GPU-side synthetic shape generator.

The CPU dataset (``synthetic_shapes_dataset.ShapeDataset``) renders shapes
through PIL one image at a time, which is exactly the bottleneck that pinned
the 3090 at ~10% utilization in our earlier audit. This module replaces the
PIL pipeline with batched torch ops that run on the GPU:

- Sample every numeric parameter (positions, sizes, colors, classes, optional
  rotation angles) on the CPU with cheap Python / NumPy.
- Push those parameters to the GPU as small tensors.
- Fill backgrounds, then rasterize ellipses and polygons
  (rectangles + triangles, optionally rotated) with vectorized point-in-shape
  masks. An outline is the shape minus the same shape shrunk by the outline width.
- Add noise and blur to the finished images.
- Return ``(images, annotations)`` matching the shape that
  ``ShapeDataset.collate_function`` produces, so training scripts only need
  to swap their loader.

Scope: every ``DatasetConfig`` setting. Two details match the CPU dataset:

- Ellipses stay upright even when ``rotate_shapes`` is True (matches the
  CPU dataset), unless ``turned_ellipses`` is set.
- Rectangles and triangles can be rotated; rotation is computed on the CPU
  before rendering so the GPU kernel doesn't need to know. Like the CPU
  dataset, rotations are retried to stay in-bounds and ``max_overlap`` is
  enforced, so the two paths produce comparable distributions.

Known CPU/GPU rendering differences (small, but present — keep them in mind
when comparing ``--gpu-data`` runs against CPU runs):

- Circles: this renderer fills the exact analytic disc, which is a few percent
  SMALLER than PIL's inclusive-bbox ``draw.ellipse`` (largest at small sizes,
  ~10% area at the 20-px floor, <3% by 90 px). Rectangles/triangles match PIL.
- Blur is a true Gaussian; PIL approximates one with box blurs (the two differ by
  a color level or two).
- Batch count: ``len(loader) == ceil(num_images / batch_size)`` and every batch
  is full, so an epoch emits up to ``batch_size - 1`` more images than
  ``num_images`` (the CPU DataLoader instead emits exactly ``num_images`` with a
  smaller final batch). Throughput is reported off the actual emitted count.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from itertools import islice
from typing import Iterable, Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from data.annotations import (
    ANY_COLOR,
    BackgroundType,
    BoundingBox,
    ColorRange,
    ShapeOutline,
    ShapeType,
    colors_near,
    validate_shape_size_range,
)
from data.cup import cup

LINE_CLASS = len(ShapeType) + 1  # in semantic masks, after the shapes and the background
# With color_tells_shape: rectangles are reddish, circles greenish, triangles bluish.
SHAPE_COLORS: tuple[ColorRange, ...] = tuple(
    tuple((170, 255) if channel == shape else (0, 85) for channel in range(3)) for shape in range(3))


@dataclass
class _ShapeBatchPlan:
    """All the per-shape parameters for a batch, ready to push to GPU.

    Each field is shape (B, N_max, ...) with ``valid`` masking out unused
    slots; that lets every batch be a fixed-size tensor regardless of how
    many shapes individual images happened to want.
    """
    bg_colors: torch.Tensor          # (B, 3) uint8 0..255
    valid: torch.Tensor              # (B, N_max) bool
    is_ellipse: torch.Tensor         # (B, N_max) bool
    poly_vertices: torch.Tensor      # (B, N_max, 4, 2) float — pad triangles to 4 verts via repeat
    poly_v_count: torch.Tensor       # (B, N_max) long — number of real vertices (3 or 4)
    ellipse_center: torch.Tensor     # (B, N_max, 2) float
    ellipse_radii: torch.Tensor      # (B, N_max, 2) float
    ellipse_angle: torch.Tensor      # (B, N_max) float, radians
    colors: torch.Tensor             # (B, N_max, 3) uint8
    corner_colors: torch.Tensor      # (B, N_max, 4, 3) float, blended across each shape's box
    boxes: torch.Tensor              # (B, N_max, 4) float — x_min, y_min, x_max, y_max
    outline_width: torch.Tensor      # (B, N_max) float — 0 = filled
    textured: torch.Tensor           # (B,) bool — background is per-pixel color noise
    lines: torch.Tensor              # (B, 7) float — x at half height, slope, bend, width (0 = no line), color
    cups: torch.Tensor               # (B, C, 7) float — center x, y, half size (0 = no cup), angle, color
    noise_seeds: list[int]           # one per image, for texture and noise; empty if neither is on
    classes: torch.Tensor            # (B, N_max) long — ShapeType.value per slot (for seg masks)
    annotations: list[list[dict]]    # CPU side annotation dicts


def _sample_color_avoiding(
    rng: random.Random,
    bg: tuple[int, int, int],
    threshold: float = 50.0,
    color_range: ColorRange = ANY_COLOR,
    max_distance: float = 0.0,
) -> tuple[int, int, int]:
    red, green, blue = colors_near(color_range, bg, max_distance)
    for _ in range(10):
        c = (rng.randint(*red), rng.randint(*green), rng.randint(*blue))
        if threshold < math.hypot(*[a - b for a, b in zip(c, bg)]) <= (max_distance or math.inf):
            return c
    return c


def _blend(corners: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Color at (u, v), each from 0 to 1, between the colors (4, 3) of a box's corners:
    top left, top right, bottom left, bottom right."""
    weights = np.stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v], axis=-1)
    return weights @ corners


def _sample_corner_colors(
    rng: random.Random, bg: tuple[int, int, int], color: tuple[int, int, int], threshold: float,
    color_range: ColorRange, max_distance: float,
) -> np.ndarray:
    """Four corner colors (4, 3) whose every blend stays ``threshold`` away from the background,
    so that no part of the shape disappears into it. ``color`` is the first corner, and the
    whole shape if nothing else fits."""
    steps = np.linspace(0, 1, 7)
    u, v = (a.ravel() for a in np.meshgrid(steps, steps))
    for _ in range(100):
        others = [_sample_color_avoiding(rng, bg, threshold, color_range, max_distance) for _ in range(3)]
        corners = np.array([color, *others], dtype=np.float32)
        if np.linalg.norm(_blend(corners, u, v) - np.array(bg), axis=1).min() > threshold:
            return corners
    return np.array([color] * 4, dtype=np.float32)


def _rotate_points(points: list[tuple[float, float]],
                   center: tuple[float, float],
                   angle_rad: float) -> list[tuple[float, float]]:
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
    out = []
    for x, y in points:
        dx, dy = x - center[0], y - center[1]
        out.append((center[0] + dx * cos_a - dy * sin_a,
                    center[1] + dx * sin_a + dy * cos_a))
    return out


def _rotate_in_bounds(points: list[tuple[float, float]],
                      center: tuple[float, float],
                      w: int, h: int,
                      rng: random.Random,
                      max_attempts: int = 10) -> list[tuple[float, float]]:
    """Rotate ``points`` about ``center`` by a random angle that keeps the
    rotated shape inside [0, w] x [0, h].

    Mirrors ``ShapeDataset.rotate_shape_points`` on the CPU path: try a few
    angles with a shrinking range and accept the first whose bounding box is
    fully in-bounds, otherwise fall back to the unrotated shape. Without this
    the GPU path produced ~25% off-canvas (clipped) rotated shapes, so the two
    pipelines were not comparable for rotation studies.
    """
    max_angle = 2 * math.pi
    for _ in range(max_attempts):
        angle = rng.uniform(0, max_angle)
        rotated = _rotate_points(points, center, angle)
        xs, ys = zip(*rotated)
        if min(xs) >= 0 and min(ys) >= 0 and max(xs) <= w and max(ys) <= h:
            return rotated
        max_angle *= 0.25
    return points


def _turn_ellipse(center: tuple[float, float], rx: float, ry: float, w: int, h: int,
                  rng: random.Random) -> tuple[float, tuple[float, float, float, float]]:
    """A random angle that keeps the ellipse inside the image, chosen as in ``_rotate_in_bounds``, and the
    sides of its box."""
    max_angle = 2 * math.pi
    for _ in range(10):
        angle = rng.uniform(0, max_angle)
        half_w = math.hypot(rx * math.cos(angle), ry * math.sin(angle))
        half_h = math.hypot(rx * math.sin(angle), ry * math.cos(angle))
        if half_w <= center[0] <= w - half_w and half_h <= center[1] <= h - half_h:
            break
        max_angle *= 0.25
    else:
        angle, half_w, half_h = 0.0, rx, ry
    return angle, (center[0] - half_w, center[1] - half_h, center[0] + half_w, center[1] + half_h)


def _bbox_overlap_ratio(a: tuple[int, int, int, int],
                        b: tuple[int, int, int, int]) -> float:
    """Intersection area over the smaller box area (same measure the CPU
    dataset's ``compute_overlap_ratio`` uses). Boxes are (x0, y0, x1, y1)."""
    x_left = max(a[0], b[0])
    y_top = max(a[1], b[1])
    x_right = min(a[2], b[2])
    y_bottom = min(a[3], b[3])
    if x_right < x_left or y_bottom < y_top:
        return 0.0
    inter = (x_right - x_left) * (y_bottom - y_top)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    min_area = min(area_a, area_b)
    return inter / min_area if min_area > 0 else 0.0


def _is_overlapping(box: tuple[int, int, int, int],
                    existing: list[tuple[int, int, int, int]],
                    max_overlap: float) -> bool:
    return any(_bbox_overlap_ratio(box, e) > max_overlap for e in existing)


def plan_batch(
    *,
    batch_size: int,
    image_size: tuple[int, int],
    num_shapes_range: tuple[int, int],
    shape_size_range: tuple[int, int],
    shape_types: tuple[ShapeType, ...],
    rotate_shapes: bool,
    rng: random.Random,
    max_overlap: float = 0.6,
    color_threshold: float = 50.0,
    image_seeds: Sequence[str] | None = None,
    background: BackgroundType = BackgroundType.SOLID,
    shape_outline: ShapeOutline = ShapeOutline.FILL,
    outline_chance: float = 1.0,
    shape_color_range: ColorRange = ANY_COLOR,
    background_color_range: ColorRange = ANY_COLOR,
    max_color_distance: float = 0.0,
    center_x_range: tuple[float, float] = (0.0, 1.0),
    largest: float = 0.5,
    multicolor_chance: float = 0.0,
    unmarked_cups: tuple[int, int] = (0, 0),
    line_chance: float = 0.0,
    line_width: tuple[float, float] = (3.0, 3.0),
    color_tells_shape: float = 0.0,
    color_shift: int = 0,
    center_jitter: float = 0.0,
    center_shift: float = 0.0,
    wrong_names: float = 0.0,
    turned_ellipses: float = 0.0,
    odd_one_out: bool = False,
    boxes: bool = False,
    with_noise: bool = False,
) -> _ShapeBatchPlan:
    """Sample annotations on CPU and pack into fixed-size tensors.

    Tensors live on CPU here; ``GpuShapeLoader`` moves them to GPU before
    rasterization. ``max_overlap`` rejects placements whose intersection-over-
    min-area exceeds the threshold (matching the CPU dataset), so the GPU path
    produces the same shape-density distribution. With ``image_seeds``, image ``b``
    depends only on ``image_seeds[b]``, so it can be drawn again later.
    """
    n_max = max(num_shapes_range[1], 1)
    w, h = image_size

    bg_colors = np.zeros((batch_size, 3), dtype=np.uint8)
    valid = np.zeros((batch_size, n_max), dtype=bool)
    is_ellipse = np.zeros((batch_size, n_max), dtype=bool)
    poly_vertices = np.zeros((batch_size, n_max, 4, 2), dtype=np.float32)
    poly_v_count = np.zeros((batch_size, n_max), dtype=np.int64)
    ellipse_center = np.zeros((batch_size, n_max, 2), dtype=np.float32)
    ellipse_radii = np.zeros((batch_size, n_max, 2), dtype=np.float32)
    ellipse_angle = np.zeros((batch_size, n_max), dtype=np.float32)
    colors = np.zeros((batch_size, n_max, 3), dtype=np.uint8)
    corner_colors = np.zeros((batch_size, n_max, 4, 3), dtype=np.float32)
    box_px = np.zeros((batch_size, n_max, 4), dtype=np.float32)
    # Per-slot class for segmentation label maps; unused slots stay background
    # (= len(ShapeType), the class index just past the real shape classes).
    background_class = len(ShapeType)
    classes = np.full((batch_size, n_max), background_class, dtype=np.int64)
    outline_width = np.zeros((batch_size, n_max), dtype=np.float32)
    textured = np.zeros(batch_size, dtype=bool)
    cups = np.zeros((batch_size, unmarked_cups[1], 7), dtype=np.float32)
    lines = np.zeros((batch_size, 7), dtype=np.float32)
    noise_seeds: list[int] = []
    annotations: list[list[dict]] = []

    for b in range(batch_size):
        if image_seeds is not None:
            rng = random.Random(image_seeds[b])
        textured[b] = background is BackgroundType.TEXTURE or (
            background is BackgroundType.RANDOM and rng.random() < 0.5)
        if textured[b]:
            bg = (127, 127, 127)  # the mean of the texture, which shape colors must differ from
        else:
            red, green, blue = background_color_range
            bg = (rng.randint(*red), rng.randint(*green), rng.randint(*blue))
        bg_colors[b] = bg
        if with_noise or background is not BackgroundType.SOLID:
            noise_seeds.append(rng.getrandbits(63))

        n = rng.randint(*num_shapes_range)
        anns: list[dict] = []
        # Boxes placed so far in this image, for overlap rejection. Slots fill
        # contiguously; a shape that can't find a non-overlapping spot in 10
        # tries is dropped (matching the CPU dataset), so an image may end up
        # with fewer than n shapes.
        existing_boxes: list[tuple[int, int, int, int]] = []
        slot = 0
        odd_and_usual = rng.sample(shape_types, 2) if odd_one_out else []
        for k in range(n):
            shape = odd_and_usual[min(k, 1)] if odd_one_out else rng.choice(shape_types)
            told = bool(color_tells_shape) and rng.random() < color_tells_shape
            colors_of = SHAPE_COLORS[(shape.value + color_shift) % 3] if told else shape_color_range
            color = _sample_color_avoiding(rng, bg, color_threshold, colors_of, max_color_distance)
            min_size, max_size = shape_size_range
            sw = rng.randint(min_size, min(max_size, int(w * largest)))
            sh = rng.randint(min_size, min(max_size, int(h * largest)))

            placed_box: tuple[int, int, int, int] | None = None
            for _try in range(10):
                x0 = rng.randint(max(0, math.ceil(center_x_range[0] * w - sw / 2)),
                                 min(w - sw, math.floor(center_x_range[1] * w - sw / 2)))
                y0 = rng.randint(0, h - sh)
                cand = (x0, y0, x0 + sw, y0 + sh)
                if not _is_overlapping(cand, existing_boxes, max_overlap):
                    placed_box = cand
                    existing_boxes.append(cand)
                    break
            if placed_box is None:
                continue
            x0, y0, x1, y1 = placed_box
            cx_px = (x0 + x1) / 2
            cy_px = (y0 + y1) / 2

            i = slot
            valid[b, i] = True
            colors[b, i] = color
            corner_colors[b, i] = color
            if multicolor_chance and rng.random() < multicolor_chance:
                corner_colors[b, i] = _sample_corner_colors(
                    rng, bg, color, color_threshold, shape_color_range, max_color_distance)
            classes[b, i] = shape.value
            if shape_outline is not ShapeOutline.FILL and (outline_chance >= 1 or rng.random() < outline_chance):
                # Half the shape's size or more leaves no hole, as in the CPU dataset.
                full = round(min(sw, sh) / 2)
                width = rng.randint(ShapeOutline.THIN.value, full) if shape_outline is ShapeOutline.RANDOM \
                    else shape_outline.value
                outline_width[b, i] = width if width != full else 0

            if shape is ShapeType.CIRCLE:
                is_ellipse[b, i] = True
                ellipse_center[b, i] = (cx_px, cy_px)
                ellipse_radii[b, i] = ((x1 - x0) / 2, (y1 - y0) / 2)
                sides: tuple[float, float, float, float] = (x0, y0, x1, y1)
                if turned_ellipses and rng.random() < turned_ellipses:
                    ellipse_angle[b, i], sides = _turn_ellipse((cx_px, cy_px), (x1 - x0) / 2, (y1 - y0) / 2, w, h, rng)
            elif shape is ShapeType.RECTANGLE:
                corners: list[tuple[float, float]] = [
                    (float(x0), float(y0)), (float(x1), float(y0)),
                    (float(x1), float(y1)), (float(x0), float(y1)),
                ]
                if rotate_shapes:
                    corners = _rotate_in_bounds(corners, (cx_px, cy_px), w, h, rng)
                xs, ys = zip(*corners)
                sides = (min(xs), min(ys), max(xs), max(ys))
                poly_vertices[b, i] = corners
                poly_v_count[b, i] = 4
            elif shape is ShapeType.TRIANGLE:
                p1 = (float(x0 + rng.randint(0, sw)), float(y0))
                p2 = (float(x0), float(y1))
                p3 = (float(x1), float(y1))
                centroid = ((p1[0] + p2[0] + p3[0]) / 3.0, (p1[1] + p2[1] + p3[1]) / 3.0)
                pts: list[tuple[float, float]] = [p1, p2, p3]
                if rotate_shapes:
                    pts = _rotate_in_bounds(pts, centroid, w, h, rng)
                xs, ys = zip(*pts)
                sides = (min(xs), min(ys), max(xs), max(ys))
                # Pad to 4 vertices by repeating the last point so the polygon
                # rasterizer always sees a fixed-size buffer; the redundant
                # edge has zero length and contributes nothing.
                poly_vertices[b, i, :3] = pts
                poly_vertices[b, i, 3] = pts[2]
                poly_v_count[b, i] = 3
                cx_px = centroid[0]
                cy_px = centroid[1]
            else:
                raise ValueError(f"unsupported shape: {shape}")

            bbox = BoundingBox(*(int(side) for side in sides))
            box_px[b, i] = bbox
            if boxes:  # the middle of the box; for a triangle that is not the center of the shape
                cx_px, cy_px = (sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2
            # Wrong labels, always the same ones for the same image; the image itself stays right.
            name = shape.value
            if wrong_names and rng.random() < wrong_names:
                name = (name + rng.randint(1, len(ShapeType) - 1)) % len(ShapeType)
            cx_px += center_shift
            if center_jitter:
                cx_px, cy_px = rng.gauss(cx_px, center_jitter), rng.gauss(cy_px, center_jitter)
            anns.append({
                "shape": name,
                "bbox": bbox,
                "center": (cx_px / w, cy_px / h),
                "color": color,
                **({"box": (sides[0] / w, sides[1] / h, sides[2] / w, sides[3] / h)} if boxes else {}),
            })
            slot += 1
        annotations.append(anns)
        # Cups go where no shape is, look for a place as shapes do, and are in no annotation.
        for c in range(rng.randint(*unmarked_cups) if unmarked_cups[1] else 0):
            half = rng.randint(*shape_size_range) / 2
            room = math.ceil(1.25 * half)  # a turned cup sticks out of its circle a little
            for _try in range(10):
                x, y = rng.randint(room, w - 1 - room), rng.randint(room, h - 1 - room)
                cand = (x - room, y - room, x + room, y + room)
                if not _is_overlapping(cand, existing_boxes, 0.0):
                    existing_boxes.append(cand)
                    color = _sample_color_avoiding(rng, bg, color_threshold, shape_color_range, max_color_distance)
                    cups[b, c] = (x, y, half, rng.uniform(0, 2 * math.pi), *color)
                    break
        if line_chance and rng.random() < line_chance:
            color = _sample_color_avoiding(rng, bg, color_threshold, shape_color_range, max_color_distance)
            lines[b] = (rng.uniform(0.1, 0.9) * w, rng.uniform(-0.5, 0.5) * w, rng.uniform(-0.5, 0.5) * w,
                        rng.uniform(*line_width), *color)

    return _ShapeBatchPlan(
        bg_colors=torch.from_numpy(bg_colors),
        valid=torch.from_numpy(valid),
        is_ellipse=torch.from_numpy(is_ellipse),
        poly_vertices=torch.from_numpy(poly_vertices),
        poly_v_count=torch.from_numpy(poly_v_count),
        ellipse_center=torch.from_numpy(ellipse_center),
        ellipse_radii=torch.from_numpy(ellipse_radii),
        ellipse_angle=torch.from_numpy(ellipse_angle),
        colors=torch.from_numpy(colors),
        corner_colors=torch.from_numpy(corner_colors),
        boxes=torch.from_numpy(box_px),
        classes=torch.from_numpy(classes),
        outline_width=torch.from_numpy(outline_width),
        textured=torch.from_numpy(textured),
        cups=torch.from_numpy(cups),
        lines=torch.from_numpy(lines),
        noise_seeds=noise_seeds,
        annotations=annotations,
    )


def gaussian_blur(images: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Blur each (3, H, W) image with its own ``sigma`` in px (0 = unchanged), repeating the edge pixels."""
    reach = max(1, math.ceil(3 * float(sigma.max())))
    x = torch.arange(-reach, reach + 1, device=images.device, dtype=torch.float32)
    kernel = torch.exp(-x ** 2 / (2 * sigma.clamp_min(1e-3)[:, None] ** 2))
    kernel = (kernel / kernel.sum(dim=1, keepdim=True)).repeat_interleave(3, dim=0)[:, None]  # (3B, 1, K)
    out = F.pad(images, (reach,) * 4, mode="replicate").flatten(0, 1)[None]  # one image with 3B channels
    out = F.conv2d(out, kernel[:, :, None], groups=len(kernel))
    return F.conv2d(out, kernel[:, :, :, None], groups=len(kernel)).view_as(images)


def _pixel_grid(image_size: tuple[int, int], device: torch.device) -> torch.Tensor:
    """Returns (H, W, 2) tensor with pixel coordinates as floats [0, W-1]."""
    w, h = image_size
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return torch.stack([xx, yy], dim=-1)  # (H, W, 2)


def render_batch(
    plan: _ShapeBatchPlan,
    image_size: tuple[int, int],
    device: torch.device,
    with_masks: bool = False,
    with_instances: bool = False,
    noise_std: float = 0.0,
    blur: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Rasterize a planned batch on ``device``.

    Returns ``(images, labels)`` where images is (B, 3, H, W) float32 in [0, 1].
    The label map is composited in the same draw order as the image so it
    matches pixel-for-pixel (including overlaps):
    - ``with_masks``: (B, H, W) long SEMANTIC mask (pixel = ShapeType.value,
      background = len(ShapeType), line = LINE_CLASS).
    - ``with_instances``: (B, H, W) long INSTANCE mask (pixel = slot index + 1,
      background = 0) — each shape gets its own id.
    Otherwise labels is None. At most one of the two flags should be set.
    """
    plan_d = _ShapeBatchPlan(
        bg_colors=plan.bg_colors.to(device),
        valid=plan.valid.to(device),
        is_ellipse=plan.is_ellipse.to(device),
        poly_vertices=plan.poly_vertices.to(device),
        poly_v_count=plan.poly_v_count.to(device),
        ellipse_center=plan.ellipse_center.to(device),
        ellipse_radii=plan.ellipse_radii.to(device),
        ellipse_angle=plan.ellipse_angle.to(device),
        colors=plan.colors.to(device),
        corner_colors=plan.corner_colors.to(device),
        boxes=plan.boxes.to(device),
        classes=plan.classes.to(device),
        outline_width=plan.outline_width.to(device),
        textured=plan.textured.to(device),
        cups=plan.cups.to(device),
        lines=plan.lines.to(device),
        noise_seeds=plan.noise_seeds,
        annotations=plan.annotations,
    )

    w, h = image_size
    B, N_max = plan_d.valid.shape
    # Initialize canvas with solid background colors.
    canvas = plan_d.bg_colors[:, :, None, None].expand(B, 3, h, w).contiguous().float() / 255.0
    generators = [torch.Generator(device).manual_seed(s) for s in plan.noise_seeds]
    if plan.textured.any():
        texture = torch.stack([torch.rand((3, h, w), device=device, generator=g) for g in generators])
        canvas = torch.where(plan_d.textured[:, None, None, None], (texture * 255).floor() / 255.0, canvas)
    # Label map (background everywhere), filled in the same loop. Semantic uses
    # the class with background=len(ShapeType); instance uses slot+1 with bg=0.
    labels = None
    if with_instances:
        labels = torch.zeros((B, h, w), dtype=torch.long, device=device)
    elif with_masks:
        labels = torch.full((B, h, w), len(ShapeType), dtype=torch.long, device=device)

    grid = _pixel_grid(image_size, device)  # (H, W, 2)

    for c in range(plan_d.cups.shape[1]):
        cup_x, cup_y, half, angle = plan_d.cups[:, c, :4, None, None].unbind(dim=1)  # (B, 1, 1) each
        dx, dy = (grid[..., 0] - cup_x) / half.clamp_min(1), (grid[..., 1] - cup_y) / half.clamp_min(1)
        on_cup = cup(dx * angle.cos() + dy * angle.sin(), dy * angle.cos() - dx * angle.sin()) & (half > 0)
        canvas = torch.where(on_cup[:, None], plan_d.cups[:, c, 4:, None, None] / 255.0, canvas)

    if plan.lines.any():
        middle, slope, bend, line_width = plan_d.lines[:, :4, None, None].unbind(dim=1)  # (B, 1, 1) each
        down = (grid[..., 1] + 0.5) / h - 0.5  # -0.5 at the top, 0.5 at the bottom
        across = grid[..., 0] + 0.5 - (middle + slope * down + bend * down ** 2)
        steep = torch.hypot(torch.ones_like(down), (slope + 2 * bend * down) / h)  # so a slanted line stays as wide
        on_line = across.abs() / steep < line_width / 2
        canvas = torch.where(on_line[:, None], plan_d.lines[:, 4:, None, None] / 255.0, canvas)
        if with_masks and labels is not None:
            labels = labels.masked_fill(on_line, LINE_CLASS)

    # Compose shape by shape; later shapes paint over earlier ones, matching
    # the CPU dataset's draw order. N_max is small (typically 1-3), so this
    # Python loop is cheap.
    for n in range(N_max):
        slot_valid = plan_d.valid[:, n]                # (B,)
        if not slot_valid.any():
            continue
        is_ell = plan_d.is_ellipse[:, n]               # (B,)
        color = plan_d.colors[:, n].float()[:, :, None, None] / 255.0  # (B, 3, 1, 1)
        if (plan.corner_colors[:, n] != plan.corner_colors[:, n, :1]).any():
            x_min, y_min, x_max, y_max = plan_d.boxes[:, n, :, None, None].unbind(dim=1)
            u = ((grid[..., 0] - x_min) / (x_max - x_min)).clamp(0, 1)  # (B, H, W)
            v = ((grid[..., 1] - y_min) / (y_max - y_min)).clamp(0, 1)
            weights = torch.stack([(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v], dim=1)
            color = torch.einsum("bkhw,bkc->bchw", weights, plan_d.corner_colors[:, n]).round() / 255.0

        # Ellipse mask: (x / rx)^2 + (y / ry)^2 <= 1, with x and y along the ellipse's own axes
        cx = plan_d.ellipse_center[:, n, 0:1, None].unsqueeze(-1)  # (B, 1, 1, 1)
        cy = plan_d.ellipse_center[:, n, 1:2, None].unsqueeze(-1)
        rx = plan_d.ellipse_radii[:, n, 0:1, None].unsqueeze(-1).clamp_min(1e-3)
        ry = plan_d.ellipse_radii[:, n, 1:2, None].unsqueeze(-1).clamp_min(1e-3)
        gx = grid[..., 0].unsqueeze(0).unsqueeze(0)    # (1, 1, H, W)
        gy = grid[..., 1].unsqueeze(0).unsqueeze(0)
        turn = plan_d.ellipse_angle[:, n, None, None, None]
        along = (gx - cx) * turn.cos() + (gy - cy) * turn.sin()
        across = (gy - cy) * turn.cos() - (gx - cx) * turn.sin()
        ell_dist = (along / rx) ** 2 + (across / ry) ** 2
        ell_mask = ell_dist.squeeze(1) <= 1.0          # (B, H, W)

        # Polygon mask via signed-cross-product test on each edge. Vertex
        # buffer is always 4 long; for triangles we duplicated the last
        # vertex so the dummy edge has zero cross and doesn't break the
        # all-same-sign test.
        verts = plan_d.poly_vertices[:, n]             # (B, 4, 2)
        v_next = torch.roll(verts, shifts=-1, dims=1)  # (B, 4, 2)
        edge = v_next - verts                          # (B, 4, 2)
        # diff: pixel relative to each vertex -> (B, 4, H, W, 2)
        diff = grid[None, None] - verts[:, :, None, None, :]
        cross = edge[:, :, None, None, 0] * diff[..., 1] - edge[:, :, None, None, 1] * diff[..., 0]
        # all >= 0 OR all <= 0 means inside (CCW or CW polygon)
        all_pos = (cross >= 0).all(dim=1)
        all_neg = (cross <= 0).all(dim=1)
        poly_mask = all_pos | all_neg                  # (B, H, W)

        # Pick mask per image based on whether this slot is an ellipse.
        chosen = torch.where(is_ell[:, None, None], ell_mask, poly_mask)
        chosen = chosen & slot_valid[:, None, None]
        if plan.outline_width[:, n].any():
            stroke = plan_d.outline_width[:, n, None, None]  # (B, 1, 1)
            # Ellipse: cut out the ellipse whose radii are smaller by the outline width.
            hole_rx, hole_ry = rx[:, 0] - stroke, ry[:, 0] - stroke
            ell_hole = (along[:, 0] / hole_rx) ** 2 + (across[:, 0] / hole_ry) ** 2 <= 1.0
            ell_hole &= (hole_rx > 0) & (hole_ry > 0)
            # Polygon: cut out what is further than the outline width from every edge. (The
            # dummy edge of a triangle has no length and does not count.)
            length = edge.norm(dim=-1)[:, :, None, None]   # (B, 4, 1, 1)
            depth = torch.where(length > 0, cross.abs() / length.clamp_min(1e-6), torch.inf).amin(dim=1)
            hole = torch.where(is_ell[:, None, None], ell_hole, depth >= stroke - 0.5)
            chosen = chosen & ~(hole & (stroke > 0))

        # Composite: where chosen, replace with this slot's color.
        canvas = torch.where(
            chosen[:, None],          # (B, 1, H, W)
            color,                    # (B, 3, 1, 1), or (B, 3, H, W) with several colors
            canvas,
        )
        if labels is not None:
            if with_instances:
                # slot n -> instance id n+1 (slots fill contiguously in draw order)
                fill = torch.full((B,), n + 1, dtype=torch.long, device=device)
            else:
                fill = plan_d.classes[:, n]           # (B,) long, the class
            labels = torch.where(chosen, fill[:, None, None], labels)

    if noise_std > 0:
        noise = torch.stack([torch.randn((3, h, w), device=device, generator=g) for g in generators])
        canvas = (canvas * 255 + noise * noise_std).clamp(0, 255).floor() / 255.0
    if blur > 0:
        canvas = gaussian_blur(canvas, torch.full((B,), blur, device=device))
    return canvas, labels


class GpuShapeLoader(Iterable):
    """Yields (images, annotations) batches generated entirely on the GPU.

    Drop-in replacement for ``torch.utils.data.DataLoader`` for the subset
    of options ``ShapeDataset`` exposes — call as ``for imgs, anns in loader:``
    and the train script keeps working.

    ``len(loader) == num_images // batch_size`` (no partial last batch).
    """

    def __init__(
        self,
        *,
        batch_size: int,
        num_images: int,
        image_size: tuple[int, int] = (256, 256),
        num_shapes_range: tuple[int, int] = (0, 3),  # matches ShapeDataset's default
        shape_size_range: tuple[int, int] = (20, 90),
        shape_types: tuple[ShapeType, ...] = tuple(ShapeType),
        rotate_shapes: bool = False,
        max_overlap: float = 0.6,
        color_threshold: float = 50.0,
        device: torch.device | str = "cuda",
        seed: int | None = None,
        reseed_each_epoch: bool = False,
        with_masks: bool = False,
        with_instances: bool = False,
        fixed_set_size: int = 0,
        background: BackgroundType = BackgroundType.SOLID,
        shape_outline: ShapeOutline = ShapeOutline.FILL,
        outline_chance: float = 1.0,
        noise_std: float = 0.0,
        blur: float = 0.0,
        shape_color_range: ColorRange = ANY_COLOR,
        background_color_range: ColorRange = ANY_COLOR,
        max_color_distance: float = 0.0,
        center_x_range: tuple[float, float] = (0.0, 1.0),
        largest: float = 0.5,
        multicolor_chance: float = 0.0,
        unmarked_cups: tuple[int, int] = (0, 0),
        line_chance: float = 0.0,
        line_width: tuple[float, float] = (3.0, 3.0),
        color_tells_shape: float = 0.0,
        color_shift: int = 0,
        center_jitter: float = 0.0,
        center_shift: float = 0.0,
        wrong_names: float = 0.0,
        turned_ellipses: float = 0.0,
        odd_one_out: bool = False,
        boxes: bool = False,
    ):
        if num_shapes_range[0] < 0 or num_shapes_range[1] < num_shapes_range[0]:
            raise ValueError(f"bad num_shapes_range={num_shapes_range}")
        if reseed_each_epoch and seed is None:
            # A fixed val set needs a fixed seed; without one the reseed would
            # silently degrade to a different val set every epoch.
            raise ValueError("reseed_each_epoch=True requires a seed")
        if fixed_set_size and seed is None:
            raise ValueError("fixed_set_size needs a seed, so that the same set can be drawn again")
        validate_shape_size_range(image_size, shape_size_range, largest)
        self.batch_size = batch_size
        self.num_images = num_images
        self.image_size = image_size
        self.num_shapes_range = num_shapes_range
        self.shape_size_range = shape_size_range
        self.shape_types = shape_types
        self.rotate_shapes = rotate_shapes
        self.max_overlap = max_overlap
        self.color_threshold = color_threshold
        self.background = background
        self.shape_outline = shape_outline
        self.outline_chance = outline_chance
        self.noise_std = noise_std
        self.blur = blur
        self.shape_color_range = shape_color_range
        self.background_color_range = background_color_range
        self.max_color_distance = max_color_distance
        self.center_x_range = center_x_range
        self.largest = largest
        self.multicolor_chance = multicolor_chance
        self.unmarked_cups = unmarked_cups
        self.line_chance = line_chance
        self.line_width = line_width
        self.color_tells_shape = color_tells_shape
        self.color_shift = color_shift
        self.center_jitter = center_jitter
        self.center_shift = center_shift
        self.wrong_names = wrong_names
        self.turned_ellipses = turned_ellipses
        self.odd_one_out = odd_one_out
        self.boxes = boxes
        self.with_masks = with_masks
        self.with_instances = with_instances
        self.device = torch.device(device)
        # Keep the seed so a val loader can re-derive the SAME dataset every
        # epoch. Training loaders leave reseed_each_epoch=False so they keep
        # drawing fresh data per epoch (the intended "infinite data" behavior).
        self._seed = seed
        self.reseed_each_epoch = reseed_each_epoch
        self._rng = random.Random(seed)
        # 0 = every image is new. N = draw from the same N images throughout, in a new
        # order on every pass; images are redrawn from their own seed, not stored.
        self.fixed_set_size = fixed_set_size
        self._fixed_order = self._shuffled_forever()

    def __len__(self) -> int:
        # Round up so num_images < batch_size still yields one full batch.
        # The actual emitted image count per epoch is len(self) * batch_size,
        # which can slightly exceed num_images. That's fine for training and
        # the train script reports throughput off the actual counts.
        return max(1, math.ceil(self.num_images / self.batch_size))

    def _shuffled_forever(self) -> Iterator[str]:
        while True:
            for i in self._rng.sample(range(self.fixed_set_size), self.fixed_set_size):
                yield f"fixed-{self._seed}-{i}"

    def __iter__(self):
        # A fixed-seed val loader re-derives the same images every epoch so
        # the validation metric is computed on a stable dataset (otherwise the
        # val curve is a moving target — see the per-idx reseed on the CPU
        # ShapeDataset). Train loaders keep advancing the RNG for fresh data.
        if self.reseed_each_epoch:
            self._rng = random.Random(self._seed)
            self._fixed_order = self._shuffled_forever()
        for _ in range(len(self)):
            plan = plan_batch(
                batch_size=self.batch_size,
                image_size=self.image_size,
                num_shapes_range=self.num_shapes_range,
                shape_size_range=self.shape_size_range,
                shape_types=self.shape_types,
                rotate_shapes=self.rotate_shapes,
                rng=self._rng,
                max_overlap=self.max_overlap,
                color_threshold=self.color_threshold,
                image_seeds=list(islice(self._fixed_order, self.batch_size)) if self.fixed_set_size else None,
                background=self.background, shape_outline=self.shape_outline, outline_chance=self.outline_chance,
                shape_color_range=self.shape_color_range, background_color_range=self.background_color_range,
                max_color_distance=self.max_color_distance, center_x_range=self.center_x_range, largest=self.largest,
                multicolor_chance=self.multicolor_chance, unmarked_cups=self.unmarked_cups,
                line_chance=self.line_chance, line_width=self.line_width,
                color_tells_shape=self.color_tells_shape, color_shift=self.color_shift,
                center_jitter=self.center_jitter, center_shift=self.center_shift, wrong_names=self.wrong_names,
                turned_ellipses=self.turned_ellipses, odd_one_out=self.odd_one_out, boxes=self.boxes,
                with_noise=self.noise_std > 0,
            )
            images, masks = render_batch(
                plan, self.image_size, self.device,
                with_masks=self.with_masks, with_instances=self.with_instances,
                noise_std=self.noise_std, blur=self.blur,
            )
            if self.with_masks or self.with_instances:
                yield images, plan.annotations, masks
            else:
                yield images, plan.annotations
