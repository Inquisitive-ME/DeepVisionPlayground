import torch
import torch.nn as nn
import torch.nn.functional as F

from models.encoders import EncodeType, encoder
from models.types import ModelType


def seen_from_further_away(images: torch.Tensor) -> torch.Tensor:
    """Each image at half its size, in the middle of a canvas of the old size. The canvas gets
    the usual color of the image's border, which is the background of a plain image."""
    border = torch.cat([images[:, :, 0], images[:, :, -1], images[:, :, :, 0], images[:, :, :, -1]], dim=2)
    canvas = border.median(dim=2).values[:, :, None, None].expand_as(images).clone()
    h, w = images.shape[-2:]
    canvas[:, :, h // 4:h // 4 + h // 2, w // 4:w // 4 + w // 2] = F.interpolate(images, scale_factor=0.5, mode="area")
    return canvas


class AveragePosition(nn.Module):
    """Coordinates as a weighted average of positions (a "soft-argmax").

    A 1x1 conv scores every cell of the last grid, and a softmax turns the scores into
    weights that sum to 1. The answer is the average cell position under those weights, so
    every cell keeps its place in the image and nothing has to be learned about where
    each one is. The name is read from the features averaged with the same weights.

    With ``look_around``, the cells first look at each other in one self-attention layer, so
    that a cell's score can depend on what is elsewhere in the image.
    """

    def __init__(self, channels: int, grid: int, num_classes: int, look_around: bool = False) -> None:
        super().__init__()
        self.look_around = nn.MultiheadAttention(channels, 4, batch_first=True) if look_around else None
        if look_around:
            self.place_code = nn.Parameter(0.02 * torch.randn(grid * grid, channels))
            self.norm = nn.LayerNorm(channels)
        self.score = nn.Conv2d(channels, 1, 1)
        self.name = nn.Linear(channels, num_classes)
        self.grid = grid
        self.register_buffer("place", (torch.arange(grid) + 0.5) / grid, persistent=False)

    def forward(self, flat: torch.Tensor) -> torch.Tensor:
        return self.look(flat)[0]

    def look(self, flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(the answer, the average features of what it was found on)."""
        features = flat.unflatten(1, (-1, self.grid, self.grid))
        if self.look_around is not None:
            cells = features.flatten(2).transpose(1, 2)
            placed = cells + self.place_code
            cells = self.norm(cells + self.look_around(placed, placed, cells, need_weights=False)[0])
            features = cells.transpose(1, 2).unflatten(2, (self.grid, self.grid))
        weights = self.score(features).flatten(1).softmax(dim=1).view(-1, 1, self.grid, self.grid)
        x = (weights.sum(dim=2) * self.place).sum(dim=2)
        y = (weights.sum(dim=3) * self.place).sum(dim=2)
        seen = (features * weights).sum(dim=(2, 3))
        return torch.cat([x, y, self.name(seen)], dim=1), seen


class BoxSides(nn.Module):
    """Left, top, right and bottom of a box. Each side has its own vote over the last grid, like the center in
    ``AveragePosition``, plus a small correction read from the cells it voted for."""

    def __init__(self, channels: int, grid: int) -> None:
        super().__init__()
        self.score = nn.Conv2d(channels, 4, 1)
        self.correct = nn.Linear(channels, 4)
        self.grid = grid
        steps = (torch.arange(grid) + 0.5) / grid
        x, y = steps.repeat(grid), steps.repeat_interleave(grid)
        self.register_buffer("place", torch.stack([x, y, x, y]), persistent=False)  # (4, cells)

    def forward(self, flat: torch.Tensor) -> torch.Tensor:
        cells = flat.unflatten(1, (-1, self.grid ** 2))  # (B, channels, cells)
        shares = self.score(flat.unflatten(1, (-1, self.grid, self.grid))).flatten(2).softmax(dim=2)  # (B, 4, cells)
        seen = shares @ cells.transpose(1, 2)  # (B, 4, channels)
        return (shares * self.place).sum(dim=2) + (seen * self.correct.weight).sum(dim=2) + self.correct.bias


def box_sides(answer: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
    """(left, top, right, bottom) from what ``SimpleCenterNet.with_box`` returns: around the center if ``box`` holds
    a width and a height, or as it is if it holds the sides."""
    if box.shape[1] == 4:
        return box
    return torch.cat([answer[:, :2] - box / 2, answer[:, :2] + box / 2], dim=1)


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

    With ``second_look``, the same network also looks at the image from further away, where a
    very large shape has an ordinary size, and one small layer learns how far to trust each look.

    ``box`` adds one layer for the box around the shape, which leaves the other outputs as they are: "size" reads two
    more numbers, width and height, from what the name is read from; "sides" is ``BoxSides``. See ``with_box``.
    """

    def __init__(self,
                 num_classes: int,
                 encoder_type: EncodeType,
                 model_type: ModelType,
                 head_norm: bool = False,
                 coord_head: str = "dense",
                 second_look: bool = False,
                 box: str = "") -> None:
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
        average = coord_head != "dense"
        if average:
            if encoder_type not in (EncodeType.simple, EncodeType.simple_gn, EncodeType.simple_pn,
                                    EncodeType.simple_vit, EncodeType.simple_vit_conv, EncodeType.simple_vit_patch8):
                raise ValueError("coord_head 'average' needs encoder simple, simple_gn, simple_pn or one of "
                                 "simple_vit*, which keep a 16x16 grid")
            self.head = AveragePosition(
                features_out_size // 16 ** 2, 16, output_size - 2, look_around=coord_head == "average_attention")
        else:
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(features_out_size, 256),
                *([nn.LayerNorm(256)] if head_norm else []),
                nn.ReLU(),
                nn.Linear(256, output_size),
            )
        self.num_classes = num_classes
        self.trust = None
        if second_look:
            self.trust = nn.Linear(features_out_size // 16 ** 2 if average else 256, 1)

        self.box: nn.Module | None = None
        if box:
            if second_look or box not in ("size", "sides") or (box == "sides" and not average):
                raise ValueError(f"box={box!r}: use 'size', or 'sides' with an averaging head, and no second_look")
            channels = features_out_size // 16 ** 2 if average else 256
            self.box = nn.Linear(channels, 2) if box == "size" else BoxSides(channels, 16)

    def with_box(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(the usual answer, width and height (B, 2) or the four sides (B, 4), from 0 to 1)."""
        assert self.box is not None
        answer, seen = self._look(x)
        return answer, self.box(self.features(x) if isinstance(self.box, BoxSides) else seen)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.trust is None:
            return self.head(self.features(x))
        trust, near, far = self.both_looks(x)
        return trust[:, :1] * near + trust[:, 1:] * far

    def both_looks(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(how far each look is trusted (B, 2), the answer up close, the answer from further away)."""
        assert self.trust is not None
        near, seen_near = self._look(x)
        far, seen_far = self._look(seen_from_further_away(x))
        # Back to places in the full image. A pixel of the small copy stands for two, half a pixel further on.
        side = far.new_tensor([x.shape[-1], x.shape[-2]])
        far = torch.cat([(far[:, :2] - 0.25) * 2 + 0.5 / side, far[:, 2:]], dim=1)
        return torch.cat([self.trust(seen_near), self.trust(seen_far)], dim=1).softmax(dim=1), near, far

    def _look(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(the answer, the numbers it was read from)."""
        if isinstance(self.head, AveragePosition):
            return self.head.look(self.features(x))
        assert isinstance(self.head, nn.Sequential)
        hidden = self.head[:-1](self.features(x))
        return self.head[-1](hidden), hidden
