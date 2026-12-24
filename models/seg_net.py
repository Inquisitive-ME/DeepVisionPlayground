"""Semantic segmentation network for the synthetic shapes.

Same strided GroupNorm encoder + transposed-conv decoder as
``CenterHeatmapNet``, but the head is a per-pixel ``(num_classes + 1)`` logit
map — the ``+1`` is the background class (index ``num_classes``), matching the
label convention the data path emits.

Output stride is configurable; ``stride=1`` is full resolution, the target for
"fully solve it" (mIoU -> 1.0). Larger strides are cheaper and upsampled by the
loss/metric via nearest-neighbour, trading boundary precision for speed.

    logits = net(images)              # (B, num_classes + 1, H/stride, W/stride)
    pred_labels = net.decode(logits)  # (B, H/stride, W/stride) argmax classes
"""
from __future__ import annotations

import torch
import torch.nn as nn

from models.backbone import DEFAULT_DEPTH, DEFAULT_WIDTH, BranchSizes, build_backbone


class ShapeSegNet(nn.Module):
    def __init__(self, num_classes: int, stride: int = 1,
                 width: int = DEFAULT_WIDTH, depth: int = DEFAULT_DEPTH,
                 branches: BranchSizes = (), skip: bool = False, separable: bool = False) -> None:
        super().__init__()
        self.encoder, self.decoder, channels = build_backbone(stride, width, depth, branches, skip, separable)
        # +1 channel for the background class (index == num_classes).
        self.seg_head = nn.Conv2d(channels, num_classes + 1, 1)
        self.num_classes = num_classes
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)
        feat = self.decoder(feat)
        return self.seg_head(feat)  # (B, num_classes + 1, H/stride, W/stride)

    @torch.no_grad()
    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        """Per-pixel argmax -> (B, H, W) long class map."""
        return logits.argmax(dim=1)
