"""The strided-conv encoder + transposed-conv decoder shared by the heatmap and
segmentation models, sized by two knobs:

- ``width``: channels of the first conv. The encoder is ``[w, 2w, 4w, 4w, ...]``
  and the decoder ``[2w, w, w, ...]``, so parameters grow with ``width ** 2``.
- ``depth``: number of stride-2 encoder convs. It sets how much of the image one
  output pixel can see, about ``2 ** (depth + 2)`` px across (depth 4: ~64 px,
  depth 6: ~256 px). A shape much larger than that looks like flat colour from
  its own center.

The defaults (32, 4) are the original ~400K-param network.
"""
from __future__ import annotations

import torch.nn as nn

DEFAULT_WIDTH = 32
DEFAULT_DEPTH = 4


def group_norm(c: int) -> nn.GroupNorm:
    """8-group GroupNorm (fewer when there are under 8 channels) — train/eval-safe
    replacement for BN on this task.

    BN running stats drifted on fresh-data-every-epoch training and made
    eval predictions diverge from train; GroupNorm is per-image so the
    two phases behave identically.
    """
    return nn.GroupNorm(min(8, c), c)


def build_backbone(
    stride: int, width: int = DEFAULT_WIDTH, depth: int = DEFAULT_DEPTH,
) -> tuple[nn.Sequential, nn.Module, int]:
    """``(encoder, decoder, out_channels)``; the decoder output is at ``stride``."""
    if depth < 1 or width < 1:
        raise ValueError(f"width and depth must be positive, got width={width}, depth={depth}")
    if stride not in [2 ** i for i in range(depth + 1)]:
        raise ValueError(f"stride must be a power of two in 1..{2 ** depth}, got {stride}")
    encoder: list[nn.Module] = []
    channels = 3
    for i in range(depth):
        out = width * min(2 ** i, 4)
        encoder += [
            nn.Conv2d(channels, out, 3, stride=2, padding=1, bias=False),
            group_norm(out), nn.ReLU(inplace=True),
        ]
        channels = out
    decoder: list[nn.Module] = []
    cur_stride = 2 ** depth
    while cur_stride > stride:
        out = width if decoder else 2 * width
        decoder += [
            nn.ConvTranspose2d(channels, out, 4, stride=2, padding=1, bias=False),
            group_norm(out), nn.ReLU(inplace=True),
        ]
        channels = out
        cur_stride //= 2
    return nn.Sequential(*encoder), nn.Sequential(*decoder) if decoder else nn.Identity(), channels
