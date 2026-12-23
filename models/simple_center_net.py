import torch
import torch.nn as nn

from models.encoders import EncodeType, encoder
from models.types import ModelType


class AveragePosition(nn.Module):
    """Coordinates as a weighted average of positions (a "soft-argmax").

    A 1x1 conv scores every cell of the last grid, and a softmax turns the scores into
    weights that sum to 1. The answer is the average cell position under those weights, so
    every cell keeps its place in the image and nothing has to be learned about where
    each one is. The name is read from the features averaged with the same weights.
    """

    def __init__(self, channels: int, grid: int, num_classes: int) -> None:
        super().__init__()
        self.score = nn.Conv2d(channels, 1, 1)
        self.name = nn.Linear(channels, num_classes)
        self.grid = grid
        self.register_buffer("place", (torch.arange(grid) + 0.5) / grid, persistent=False)

    def forward(self, flat: torch.Tensor) -> torch.Tensor:
        features = flat.unflatten(1, (-1, self.grid, self.grid))
        weights = self.score(features).flatten(1).softmax(dim=1).view(-1, 1, self.grid, self.grid)
        x = (weights.sum(dim=2) * self.place).sum(dim=2)
        y = (weights.sum(dim=3) * self.place).sum(dim=2)
        return torch.cat([x, y, self.name((features * weights).sum(dim=(2, 3)))], dim=1)


class SimpleCenterNet(nn.Module):
    """Single-object center predictor: outputs (cx, cy) and optionally class logits.

    Centers are produced as raw regression outputs — no sigmoid. With targets
    in [0, 1], an earlier version sigmoided the output thinking it was tidier,
    but that strangles the gradient at init (sigmoid output near 0.5 gives
    very small gradient on MSE for a target distribution centered near 0.5),
    and on this synthetic-shapes task it turned a model that converged in a
    few epochs into one that crawled to Pearson ~0.4 over 100 epochs. Raw
    regression matches the original working config.

    ``head_norm`` normalizes the hidden layer before its ReLU. Without it, most of
    the layer's units output zero for every image and never recover.

    ``coord_head="average"`` replaces the dense layers with ``AveragePosition``.
    """

    def __init__(self,
                 num_classes: int,
                 encoder_type: EncodeType,
                 model_type: ModelType,
                 head_norm: bool = False,
                 coord_head: str = "dense") -> None:
        super().__init__()
        self.model_type = model_type
        self.features, features_out_size = encoder(encoder_type)

        if model_type is ModelType.center_localization:
            output_size = 2
        elif model_type is ModelType.center_localization_and_class_id:
            output_size = 2 + num_classes
        else:
            raise ValueError(f"unknown model type: {model_type}")

        self.head: nn.Module
        if coord_head == "average":
            if encoder_type not in (EncodeType.simple, EncodeType.simple_gn):
                raise ValueError("coord_head 'average' needs encoder simple or simple_gn, which keep a 16x16 grid")
            self.head = AveragePosition(features_out_size // 16 ** 2, 16, output_size - 2)
        else:
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(features_out_size, 256),
                *([nn.LayerNorm(256)] if head_norm else []),
                nn.ReLU(),
                nn.Linear(256, output_size),
            )
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.head(x)
