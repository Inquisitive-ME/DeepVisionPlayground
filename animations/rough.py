"""Noise and textures, made the same way in the export and in the animation: they do not compress, so only the clean
pictures are saved. The recipe is that of ``data/gpu_shapes.py``."""
from __future__ import annotations

import numpy as np

GRAY = 127  # the background of the pictures that get a texture


def with_noise(picture: np.ndarray, which: int, strength: float) -> np.ndarray:
    """A picture with its own grain. ``strength`` is the standard deviation, in color levels from 0 to 255."""
    grain = np.random.default_rng([7, which]).standard_normal(picture.shape, np.float32)
    return np.clip(picture + grain * strength, 0, 255).astype(np.uint8)


def with_texture(picture: np.ndarray, which: int) -> np.ndarray:
    """A picture whose gray background is replaced by a random color for every pixel."""
    colors = np.random.default_rng([8, which]).integers(0, 256, picture.shape, np.uint8)
    return np.where((picture == GRAY).all(axis=-1, keepdims=True), colors, picture)
