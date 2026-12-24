"""What a single-shape network answers on the same few images, time and again as it trains, for pictures and videos."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from models.simple_center_net import SimpleCenterNet, box_sides

if TYPE_CHECKING:
    from pathlib import Path


def moments_of(epochs: int, count: int) -> list[int]:
    """After which epochs to look: before the training, then more and more rarely, because most happens early."""
    return sorted({0, *np.geomspace(1, epochs, max(count - 1, 1)).round().astype(int).tolist(), epochs})


class SavedAnswers:
    def __init__(self, images: torch.Tensor, annotations: list[list[dict[str, Any]]], epochs: int, count: int) -> None:
        self.images, self.annotations = images, annotations
        self.moments = moments_of(epochs, count)
        self.seen: list[dict[str, np.ndarray]] = []

    @torch.no_grad()
    def look(self, model: torch.nn.Module, epoch: int) -> None:
        """Does nothing unless ``epoch`` is one of the moments."""
        if epoch not in self.moments:
            return
        assert isinstance(model, SimpleCenterNet)
        training = model.training
        model.eval()
        answer, box = model.with_box(self.images) if model.box is not None else (model(self.images), None)
        now = {"answers": answer} if box is None else {"answers": answer, "boxes": box_sides(answer, box)}
        self.seen.append({name: values.float().cpu().numpy() for name, values in now.items()})
        model.train(training)

    def save(self, path: Path) -> None:
        """``answers`` (moments, images, x y and one score per shape) and, with a box, ``boxes`` (moments, images, left
        top right bottom), both from 0 to 1 of the image, next to the images and what would have been right."""
        first = [a[0] for a in self.annotations]
        right = {"true_centers": np.array([a["center"] for a in first], np.float32),
                 "true_shapes": np.array([a["shape"] for a in first])}
        if "box" in first[0]:
            right["true_boxes"] = np.array([a["box"] for a in first], np.float32)
        saved: dict[str, Any] = {
            "images": (self.images * 255).round().byte().cpu().numpy(), "epochs": np.array(self.moments), **right,
            **{name: np.stack([s[name] for s in self.seen]) for name in self.seen[0]}}
        np.savez_compressed(path, **saved)
