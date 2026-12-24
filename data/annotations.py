import json
import random
import warnings
from dataclasses import dataclass
from enum import Enum, auto
from typing import NamedTuple, Tuple

from typing_extensions import Self


def validate_shape_size_range(
    image_size: tuple[int, int], shape_size_range: tuple[int, int], largest: float = 0.5,
) -> None:
    """Check a shape_size_range fits the canvas.

    Shapes are clamped to at most ``largest`` times the image's side. If the
    requested minimum exceeds that, no shape can be placed and the sampler
    would otherwise crash with a confusing ``randrange`` error — so raise a
    clear error. If only the maximum exceeds it, warn that the upper bound is
    silently capped (so a size-distribution sweep isn't quietly truncated).
    """
    w, h = image_size
    cap = int(min(w, h) * largest)
    lo, hi = shape_size_range
    if lo > cap:
        raise ValueError(
            f"shape_size_range minimum {lo} exceeds the limit of {cap} for "
            f"image_size={image_size}; no shape can fit. Lower the size or raise image_size."
        )
    if hi > cap:
        warnings.warn(
            f"shape_size_range maximum {hi} is capped to {cap} for "
            f"image_size={image_size}; sizes above {cap} will not appear.",
            stacklevel=2,
        )


ColorRange = tuple[tuple[int, int], ...]  # (low, high) for each of R, G and B
ANY_COLOR: ColorRange = ((0, 255),) * 3


def colors_near(allowed: ColorRange, color: tuple[int, int, int], max_distance: float) -> ColorRange:
    """The part of ``allowed`` within ``max_distance`` of ``color`` on every channel (0 = no limit)."""
    if not max_distance:
        return allowed
    reach = int(max_distance)
    return tuple((max(lo, c - reach), min(hi, c + reach)) for (lo, hi), c in zip(allowed, color))


class BoundingBox(NamedTuple):
    x_min: int
    y_min: int
    x_max: int
    y_max: int


class ShapeType(Enum):
    RECTANGLE = 0
    CIRCLE = 1
    TRIANGLE = 2


class ShapeOutline(Enum):
    THIN = 2
    THICK = 6
    FILL = auto()
    RANDOM = auto()


class AnnotationEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, Enum):
            # For enums, save both name and value for better readability
            return {"__enum__": True, "name": obj.name, "value": obj.value}
        elif isinstance(obj, tuple) and hasattr(obj, "_fields"):
            # Check for namedtuple by looking for _fields attribute
            return {"__namedtuple__": True, "type": type(obj).__name__,
                    "values": {field: getattr(obj, field)
                               for field in obj._fields}}
        elif isinstance(obj, tuple):
            # Regular tuples
            return list(obj)
        elif hasattr(obj, "__dict__"):
            # Regular classes
            return obj.__dict__
        return super().default(obj)


@dataclass
class Annotation:
    shape: ShapeType
    bbox: BoundingBox
    center: Tuple[float, float]      # (x, y)
    color: Tuple[int, int, int]      # (R, G, B)

    @classmethod
    def from_dict(cls, data_dict):
        """
        Create an Annotation object from a dictionary

        Args:
            data_dict: Dictionary containing annotation data

        Returns:
            Annotation: The deserialized Annotation object
        """
        # Handle ShapeType enum from the special format
        shape_data = data_dict.get('shape', {})
        shape = None
        if isinstance(shape_data, dict) and shape_data.get('__enum__') is True:
            enum_name = shape_data.get('name')
            if isinstance(enum_name, str) and enum_name in ShapeType.__members__:
                shape = ShapeType[enum_name]

        # Handle BoundingBox, which appears to be a list
        # [x_min, y_min, x_max, y_max]
        bbox_data = data_dict.get('bbox', [])
        if isinstance(bbox_data, list) and len(bbox_data) == 4:
            bbox = BoundingBox(
                x_min=bbox_data[0],
                y_min=bbox_data[1],
                x_max=bbox_data[2],
                y_max=bbox_data[3]
            )
        else:
            bbox = None

        # Handle center and color
        center = tuple(data_dict.get('center', (0, 0)))
        color = tuple(data_dict.get('color', (0, 0, 0)))

        assert shape is not None
        assert bbox is not None
        return cls(shape=shape, bbox=bbox, center=center, color=color)


class BackgroundType(Enum):
    SOLID = auto()
    TEXTURE = auto()
    RANDOM = auto()

    @classmethod
    def get_random_background(cls) -> Self:
        # Return a random background type from all except RANDOM.
        valid_backgrounds = [member for member in cls if member != cls.RANDOM]
        return random.choice(valid_backgrounds)
