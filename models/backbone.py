"""The strided-conv encoder + transposed-conv decoder shared by the heatmap and
segmentation models, sized by two knobs:

- ``width``: channels of the first conv. The encoder is ``[w, 2w, 4w, 4w, ...]``
  and the decoder ``[2w, w, w, ...]``, so parameters grow with ``width ** 2``.
- ``depth``: number of stride-2 encoder convs. It sets how much of the image one
  output pixel can see, about ``2 ** (depth + 2)`` px across (depth 4: ~64 px,
  depth 6: ~256 px). A shape much larger than that looks like flat colour from
  its own center.

The defaults (32, 4) are the original ~400K-param network.

Several small backbones can also be **combined** into one: each branch reads the
image on its own, their feature maps are stacked, and a small joining layer mixes
them. Branches can be trained together, or separately and then joined (see
``load_branch``).

With ``skip``, each decoder step also gets the encoder's features at the same
resolution, so fine detail does not have to survive the trip through the deepest,
smallest layers (as in a U-Net, but added rather than stacked).

With ``separable``, every layer but the first is split in two, as in MobileNet: one
filter per channel looks at the image, then a 1x1 conv mixes the channels. That takes far
fewer parameters than letting every filter look at every channel.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_WIDTH = 32
DEFAULT_DEPTH = 4
JOIN_WIDTH = 16  # channels of the layer that joins combined branches

BranchSizes = Sequence[tuple[int, int]]  # (width, depth) of each branch


def group_norm(c: int) -> nn.GroupNorm:
    """8-group GroupNorm (fewer when there are under 8 channels) — train/eval-safe
    replacement for BN on this task.

    BN running stats drifted on fresh-data-every-epoch training and made
    eval predictions diverge from train; GroupNorm is per-image so the
    two phases behave identically.
    """
    return nn.GroupNorm(min(8, c), c)


class PositionNorm(nn.GroupNorm):
    """Normalizes every position by itself, over its channels only. ``GroupNorm`` averages over the whole image,
    so with it each position learns a little about places far outside its window; with this one it cannot."""

    def __init__(self, channels: int) -> None:
        super().__init__(1, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.layer_norm(x.movedim(1, -1), (self.num_channels,), self.weight, self.bias, self.eps)
        return x.movedim(-1, 1)


NORMS: dict[str, Callable[[int], nn.Module]] = {
    "group": group_norm, "position": PositionNorm, "none": lambda channels: nn.Identity(),
}


def conv_steps(channels: int, out: int, conv: type[nn.Module], kernel: int, separable: bool,
               norm: str = "group") -> list[nn.Module]:
    """One step down (Conv2d) or up (ConvTranspose2d) by a factor of 2."""
    look_at = channels if separable else out
    layers = [
        conv(channels, look_at, kernel, stride=2, padding=1, groups=channels if separable else 1,
             bias=norm == "none"),
        NORMS[norm](look_at), nn.ReLU(inplace=True),
    ]
    if separable:
        layers += [nn.Conv2d(channels, out, 1, bias=False), NORMS[norm](out), nn.ReLU(inplace=True)]
    return layers


class Branches(nn.Module):
    """Independent backbones side by side; returns their feature maps stacked."""

    def __init__(self, stride: int, sizes: BranchSizes) -> None:
        super().__init__()
        self.branches = nn.ModuleList()
        self.channels: list[int] = []
        for width, depth in sizes:
            encoder, decoder, channels = build_backbone(stride, width, depth)
            self.branches.append(nn.Sequential(OrderedDict(encoder=encoder, decoder=decoder)))
            self.channels.append(channels)
        self.out_channels = sum(self.channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([branch(x) for branch in self.branches], dim=1)

    def load_branch(self, index: int, state: dict[str, torch.Tensor], freeze: bool) -> None:
        """Start branch ``index`` from a trained single model, leaving out its output heads."""
        branch = self.branches[index]
        branch.load_state_dict({k: v for k, v in state.items() if k.startswith(("encoder.", "decoder."))})
        branch.requires_grad_(not freeze)


class SkipBackbone(nn.Module):
    """The plain encoder and decoder, plus a 1x1 conv from each encoder step to the
    decoder step at the same resolution."""

    def __init__(self, stride: int, width: int, depth: int) -> None:
        super().__init__()
        if stride < 2:
            raise ValueError("skip connections need an output stride of at least 2")
        encoder, decoder, self.out_channels = build_backbone(stride, width, depth)
        assert isinstance(encoder, nn.Sequential) and isinstance(decoder, nn.Sequential)
        self.down = nn.ModuleList(encoder[i:i + 3] for i in range(0, len(encoder), 3))  # conv, norm, relu
        self.up = nn.ModuleList(decoder[i:i + 3] for i in range(0, len(decoder), 3))
        # Up step j ends at the resolution that down step depth - 2 - j produced.
        out = [m.out_channels for m in encoder if isinstance(m, nn.Conv2d)]
        wanted = [m.out_channels for m in decoder if isinstance(m, nn.ConvTranspose2d)]
        self.skips = nn.ModuleList(
            nn.Conv2d(out[depth - 2 - j], channels, 1, bias=False) for j, channels in enumerate(wanted)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seen = []
        for down in self.down:
            x = down(x)
            seen.append(x)
        for up, skip, detail in zip(self.up, self.skips, reversed(seen[:-1])):
            x = up(x) + skip(detail)
        return x


def build_backbone(
    stride: int, width: int = DEFAULT_WIDTH, depth: int = DEFAULT_DEPTH, branches: BranchSizes = (),
    skip: bool = False, separable: bool = False, norm: str = "group",
) -> tuple[nn.Module, nn.Module, int]:
    """``(encoder, decoder, out_channels)``; the decoder output is at ``stride``.

    With ``branches``, the "encoder" is the set of branches and the "decoder" is the
    layer that joins them; ``width`` and ``depth`` are then unused."""
    if separable and (branches or skip):
        raise ValueError("separable cannot be combined with branches or skip yet")
    if norm != "group" and (branches or skip):
        raise ValueError("another norm cannot be combined with branches or skip yet")
    if branches:
        parts = Branches(stride, branches)
        join = nn.Sequential(
            nn.Conv2d(parts.out_channels, JOIN_WIDTH, 1, bias=False), group_norm(JOIN_WIDTH), nn.ReLU(inplace=True),
        )
        return parts, join, JOIN_WIDTH
    if skip:
        whole = SkipBackbone(stride, width, depth)
        return whole, nn.Identity(), whole.out_channels
    if depth < 1 or width < 1:
        raise ValueError(f"width and depth must be positive, got width={width}, depth={depth}")
    if stride not in [2 ** i for i in range(depth + 1)]:
        raise ValueError(f"stride must be a power of two in 1..{2 ** depth}, got {stride}")
    encoder: list[nn.Module] = []
    channels = 3
    for i in range(depth):
        out = width * min(2 ** i, 4)
        encoder += conv_steps(channels, out, nn.Conv2d, 3, separable and i > 0, norm)
        channels = out
    decoder: list[nn.Module] = []
    cur_stride = 2 ** depth
    while cur_stride > stride:
        out = width if decoder else 2 * width
        decoder += conv_steps(channels, out, nn.ConvTranspose2d, 4, separable, norm)
        channels = out
        cur_stride //= 2
    return nn.Sequential(*encoder), nn.Sequential(*decoder) if decoder else nn.Identity(), channels
