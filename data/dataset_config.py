"""Declarative configuration for one synthetic-shape data distribution.

A study is "train on one distribution, measure on another." ``DatasetConfig``
captures every knob of a shape distribution (counts, sizes, rotation, colors,
background, outline, noise, overlap) so the train and val distributions can be
specified independently — in a YAML study config or in Python — instead of via
a growing pile of per-knob CLI flags. The same object builds either the CPU
``ShapeDataset`` or the GPU ``GpuShapeLoader``.

Inheritance: a val distribution usually differs from train in just one knob, so
``DatasetConfig.merged(overrides)`` returns a copy with only those fields
changed — that's how a study config's ``val:`` section inherits ``train:``.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

from data.annotations import ANY_COLOR, BackgroundType, ColorRange, ShapeOutline, ShapeType

_ALL_SHAPES: tuple[str, ...] = tuple(s.name for s in ShapeType)


def _coerce(d: dict[str, Any]) -> dict[str, Any]:
    """Validate keys and normalize incoming values (lists -> tuples, shape
    names -> upper-case) so a config loaded from YAML/JSON matches the
    dataclass field types."""
    valid = {f.name for f in fields(DatasetConfig)}
    unknown = set(d) - valid
    if unknown:
        raise ValueError(
            f"unknown DatasetConfig keys: {sorted(unknown)} (valid: {sorted(valid)})"
        )
    # A null/None value means "not provided" — keep the inherited/default value
    # rather than overriding the field with None.
    out = {k: v for k, v in d.items() if v is not None}
    for k in ("num_shapes_range", "shape_size_range", "center_x_range", "unmarked_cups", "line_width"):
        if k in out:
            out[k] = tuple(out[k])
    for k in ("shape_color_range", "background_color_range"):
        if k in out:
            out[k] = tuple((int(lo), int(hi)) for lo, hi in out[k])
            if len(out[k]) != 3 or not all(0 <= lo <= hi <= 255 for lo, hi in out[k]):
                raise ValueError(f"{k} needs [low, high] within 0..255 for each of R, G and B, got {out[k]}")
    if "shape_types" in out:
        names = tuple(str(s).upper() for s in out["shape_types"])
        bad = [n for n in names if n not in ShapeType.__members__]
        if bad:
            raise ValueError(f"unknown shape_types {bad}; valid: {list(ShapeType.__members__)}")
        out["shape_types"] = names
    if "background" in out and str(out["background"]).upper() not in BackgroundType.__members__:
        raise ValueError(
            f"unknown background {out['background']!r}; "
            f"valid: {[m.lower() for m in BackgroundType.__members__]}"
        )
    if "shape_outline" in out and str(out["shape_outline"]).upper() not in ShapeOutline.__members__:
        raise ValueError(
            f"unknown shape_outline {out['shape_outline']!r}; "
            f"valid: {[m.lower() for m in ShapeOutline.__members__]}"
        )
    return out


@dataclass
class DatasetConfig:
    """All knobs of one shape distribution. Strings (background/outline/shape
    names) keep the config human-readable and JSON/YAML-round-trippable; the
    ``*_enum`` views convert to the enums the datasets expect."""
    num_shapes_range: tuple[int, int] = (0, 3)
    shape_size_range: tuple[int, int] = (20, 90)
    shape_types: tuple[str, ...] = _ALL_SHAPES
    rotate_shapes: bool = False
    background: str = "solid"      # solid | texture | random
    shape_outline: str = "fill"    # fill | thin | thick | random
    outline_chance: float = 1.0    # chance that a shape is drawn as shape_outline says; otherwise filled
    add_noise: bool = False
    noise_std: float = 10.0        # strength of add_noise, in 0..255 color levels
    blur: float = 0.0              # Gaussian blur radius in px (0 = off)
    color_threshold: float = 50.0  # min RGB distance of a shape's color from the background
    max_color_distance: float = 0.0  # max RGB distance, for low-contrast images (0 = no limit)
    shape_color_range: ColorRange = ANY_COLOR  # allowed (low, high) for each of R, G and B
    background_color_range: ColorRange = ANY_COLOR  # the same, for solid backgrounds
    multicolor_chance: float = 0.0  # chance that a shape blends smoothly between four colors; GPU images only
    unmarked_cups: tuple[int, int] = (0, 0)  # cups per image that are in no label; GPU images only
    line_chance: float = 0.0  # chance of one curved line from top to bottom, behind the shapes; GPU images only
    line_width: tuple[float, float] = (3.0, 3.0)  # px
    # GPU images only. Chance that an ellipse is turned at random. rotate_shapes turns only rectangles and
    # triangles, so without this a network learns that a slanted shape is not a circle.
    turned_ellipses: float = 0.0
    # GPU images only. All shapes of an image have the same name except the first, which a network for one shape then
    # has to find. No single shape gives the answer away. Set num_shapes_range to at least 3 and max_overlap to 0.
    odd_one_out: bool = False
    # GPU images only. Label the box around each shape: its sides, and its middle as the center.
    boxes: bool = False
    # GPU images only, like the lines. Chance that a shape's color gives its name away: reddish rectangles,
    # greenish circles, bluish triangles. A color_shift of 1 gives each shape the next one's color.
    color_tells_shape: float = 0.0
    color_shift: int = 0
    # Wrong labels on right images, for training; set them back to 0 for val.
    center_jitter: float = 0.0  # random error of the labelled center, standard deviation in px
    center_shift: float = 0.0  # the same error in every image, px to the right
    wrong_names: float = 0.0  # chance that a shape is labelled as one of the other two
    max_overlap: float = 0.6
    # Where shapes are placed, from 0 (left) to 1 (right); GPU images only. Turning a
    # triangle moves its center a little, so it can end up slightly outside.
    center_x_range: tuple[float, float] = (0.0, 1.0)
    largest: float = 0.5  # no shape is wider or taller than this share of the image; GPU images only

    @classmethod
    def default_for_task(
        cls, task: str, num_shapes_range: tuple[int, int] | None = None
    ) -> "DatasetConfig":
        """The historical per-task training distribution, used when no study
        config is supplied. Single-object tasks (and classification) see one
        rotated shape spanning a wide size range; multi-object and segmentation
        tasks see a variable count, no rotation.
        """
        if task in ("single", "heatmap", "classification"):
            return cls(num_shapes_range=(1, 1), shape_size_range=(20, 128), rotate_shapes=True)
        return cls(
            num_shapes_range=num_shapes_range or (0, 3),
            shape_size_range=(20, 90),
            rotate_shapes=False,
        )

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "DatasetConfig":
        return cls(**_coerce(d or {}))

    def merged(self, overrides: dict[str, Any] | None) -> "DatasetConfig":
        """Copy of self with ``overrides`` applied — how ``val`` inherits ``train``."""
        if not overrides:
            return replace(self)
        return replace(self, **_coerce(overrides))

    def shape_type_enums(self) -> tuple[ShapeType, ...]:
        return tuple(ShapeType[s] for s in self.shape_types)

    def background_enum(self) -> BackgroundType:
        return BackgroundType[self.background.upper()]

    def outline_enum(self) -> ShapeOutline:
        return ShapeOutline[self.shape_outline.upper()]


def build_cpu_dataset(
    cfg: DatasetConfig,
    *,
    num_images: int,
    image_size: tuple[int, int],
    seed: int | None,
    transform: Any,
    reseed_each_epoch: bool = True,
    with_masks: bool = False,
    with_instances: bool = False,
) -> Any:
    """Build a CPU ``ShapeDataset`` from a DatasetConfig. Pass
    ``reseed_each_epoch=False`` for a train set, so a seed doesn't freeze it."""
    from data.synthetic_shapes_dataset import ShapeDataset

    if (cfg.center_x_range != (0.0, 1.0) or cfg.largest != 0.5 or cfg.multicolor_chance or cfg.unmarked_cups[1]
            or cfg.line_chance or cfg.color_tells_shape or cfg.center_jitter or cfg.center_shift or cfg.wrong_names
            or cfg.turned_ellipses or cfg.odd_one_out or cfg.boxes):
        raise ValueError("center_x_range, largest, multicolor_chance, unmarked_cups, lines, telling colors, wrong "
                         "labels, turned_ellipses, odd_one_out and boxes need gpu_data")
    return ShapeDataset(
        num_images=num_images,
        seed=seed,
        image_size=image_size,
        num_shapes_range=cfg.num_shapes_range,
        shape_size_range=cfg.shape_size_range,
        shape_types=cfg.shape_type_enums(),
        background=cfg.background_enum(),
        shape_outline=cfg.outline_enum(),
        rotate_shapes=cfg.rotate_shapes,
        max_overlap=cfg.max_overlap,
        add_noise=cfg.add_noise,
        blur=cfg.blur,
        color_threshold=cfg.color_threshold,
        outline_chance=cfg.outline_chance,
        noise_std=cfg.noise_std,
        shape_color_range=cfg.shape_color_range,
        background_color_range=cfg.background_color_range,
        max_color_distance=cfg.max_color_distance,
        transform=transform,
        reseed_each_epoch=reseed_each_epoch,
        with_masks=with_masks,
        with_instances=with_instances,
    )


def build_gpu_loader(
    cfg: DatasetConfig,
    *,
    batch_size: int,
    num_images: int,
    image_size: tuple[int, int],
    seed: int | None,
    device: Any,
    reseed_each_epoch: bool = False,
    with_masks: bool = False,
    with_instances: bool = False,
    fixed_set_size: int = 0,
) -> Any:
    """Build a GPU ``GpuShapeLoader`` from a DatasetConfig."""
    from data.gpu_shapes import GpuShapeLoader

    return GpuShapeLoader(
        batch_size=batch_size,
        num_images=num_images,
        image_size=image_size,
        seed=seed,
        num_shapes_range=cfg.num_shapes_range,
        shape_size_range=cfg.shape_size_range,
        shape_types=cfg.shape_type_enums(),
        rotate_shapes=cfg.rotate_shapes,
        max_overlap=cfg.max_overlap,
        color_threshold=cfg.color_threshold,
        background=cfg.background_enum(),
        shape_outline=cfg.outline_enum(),
        outline_chance=cfg.outline_chance,
        noise_std=cfg.noise_std if cfg.add_noise else 0.0,
        blur=cfg.blur,
        shape_color_range=cfg.shape_color_range,
        background_color_range=cfg.background_color_range,
        max_color_distance=cfg.max_color_distance,
        center_x_range=cfg.center_x_range,
        largest=cfg.largest,
        multicolor_chance=cfg.multicolor_chance,
        unmarked_cups=cfg.unmarked_cups,
        line_chance=cfg.line_chance,
        line_width=cfg.line_width,
        color_tells_shape=cfg.color_tells_shape,
        color_shift=cfg.color_shift,
        center_jitter=cfg.center_jitter,
        center_shift=cfg.center_shift,
        wrong_names=cfg.wrong_names,
        turned_ellipses=cfg.turned_ellipses,
        odd_one_out=cfg.odd_one_out,
        boxes=cfg.boxes,
        device=device,
        reseed_each_epoch=reseed_each_epoch,
        with_masks=with_masks,
        with_instances=with_instances,
        fixed_set_size=fixed_set_size,
    )
