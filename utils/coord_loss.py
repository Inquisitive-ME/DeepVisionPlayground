"""Error functions for coordinates: how much being off by a given distance costs.

All but ``mse`` measure the distance in cells of 4 px, as the heatmap model does for its
fine-tuning. What sets them apart is how hard they still push when the answer is close:

- ``mse``: squared, with positions from 0 to 1. A 2.5 px miss costs 0.0001.
- ``mse_cells``: squared. Being twice as close means half the push.
- ``l1``: plain distance along x and along y. The push is the same at any distance.
- ``distance``: plain straight-line distance to the center.
- ``huber``: squared within one cell, plain beyond it.
- ``sqrt``, ``log``: the push grows as the answer gets closer.

Join names with ``+`` to add them up, as in ``mse_cells+l1``.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

CELL_PX = 4.0
CLOSE = 0.025  # in cells, 0.1 px: where sqrt and log stop getting steeper

COORD_LOSSES: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {  # of the miss (B, 2) in cells
    "mse_cells": lambda miss: (miss ** 2).mean(),
    "l1": lambda miss: miss.abs().mean(),
    "distance": lambda miss: (miss.pow(2).sum(dim=1) + 1e-12).sqrt().mean(),
    "huber": lambda miss: torch.nn.functional.smooth_l1_loss(miss, torch.zeros_like(miss)),
    "sqrt": lambda miss: ((miss.abs() + CLOSE).sqrt() - CLOSE ** 0.5).mean(),
    "log": lambda miss: torch.log1p(miss.abs() / CLOSE).mean(),
}


def check_coord_loss(name: str) -> None:
    unknown = set(name.split("+")) - {"mse", *COORD_LOSSES}
    if unknown:
        raise ValueError(f"unknown coord_loss {sorted(unknown)}; valid: {['mse', *COORD_LOSSES]}, joined with +")


def coord_loss(name: str, predicted: torch.Tensor, target: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
    """``predicted`` and ``target`` are (x, y) from 0 to 1, shape (B, 2)."""
    miss = predicted - target
    in_cells = miss * miss.new_tensor(image_size) / CELL_PX
    return torch.stack([(miss ** 2).mean() if part == "mse" else COORD_LOSSES[part](in_cells)
                        for part in name.split("+")]).sum()
