"""A mug seen from the side: something in an image that is none of the three shapes.

Both functions take coordinates in which the whole cup fits into the unit square around 0.
"""
from __future__ import annotations

import torch

CUP_BODY = (-0.95, 0.35, -0.75, 0.75)  # left, right, top, bottom


def cup_body(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    left, right, top, bottom = CUP_BODY
    return (x >= left) & (x <= right) & (y >= top) & (y <= bottom)


def cup(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A body, and half a ring as its handle."""
    from_handle = torch.hypot(x - CUP_BODY[1], y)
    handle = (from_handle <= 0.55) & (from_handle >= 0.3) & (x >= CUP_BODY[1])
    return cup_body(x, y) | handle
