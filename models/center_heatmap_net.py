"""CenterNet-style heatmap predictor for single-object center + class.

Why this model exists: a regression-only head can't localize finer than
one feature cell (16 px on our 16x16 backbone, 256x256 input), and
empirically sits at ~16 px median error no matter how long we train.
The heatmap formulation breaks past that floor:

- Predict a (256/stride)x(256/stride) heatmap whose argmax is the
  center cell, trained to peak at the GT location with a Gaussian target.
- Predict a (2,) sub-pixel offset *at* the heatmap peak, trained on the
  fractional part of the GT center.
- Predict per-pixel class logits at the heatmap peak.

Stride is configurable: stride=4 is fast (64x64 heatmap on a 256-px
input) and converges to a few-pixel median error; stride=2 (128x128)
gives sub-pixel error at ~2x the decoder cost; stride=1 (256x256) is
exact but expensive.

This is a faithful single-object simplification of CenterNet (Zhou et al.
2019). Multi-object would need NMS on the heatmap; we skip that here.

Inference:
    cell_idx = heatmap.argmax over (H, W)
    pred_pixel = (cell_idx + offset_at_cell - 0.5) * stride
    pred_class = class_logits_at_cell.argmax
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from models.backbone import DEFAULT_DEPTH, DEFAULT_WIDTH, Branches, BranchSizes, build_backbone
from models.simple_center_net import seen_from_further_away


@dataclass
class HeatmapOutput:
    """Bundle of per-image predictions from CenterHeatmapNet.

    Stored on whatever device the model is on.
    """
    heatmap: torch.Tensor       # (B, 1, H, W) raw logits (use sigmoid for prob)
    offset: torch.Tensor        # (B, 2, H, W) (dx, dy) in [0, 1] of stride
    class_logits: torch.Tensor  # (B, num_classes, H, W)
    stride: int
    # With a second look: how far each look is trusted, (B, 2). The maps above then hold
    # 2B entries, first every image up close, then every image from further away.
    trust: torch.Tensor | None = None


class CenterHeatmapNet(nn.Module):
    """Strided encoder + transposed-conv decoder + (heatmap, offset, class) heads.

    For a 256x256 input the output heatmap is (256/stride) on each side.
    stride=4 (default) → 64x64; stride=2 → 128x128; stride=1 → 256x256.

    With ``split_jobs``, the first of two ``branches`` only names the shape and the second
    only finds it, instead of both feeding a layer that mixes them.

    With ``second_look``, the same network also looks at the image from further away, and one
    small layer learns how far to trust each look. The answer is that of the more trusted one.
    """

    def __init__(self, num_classes: int, stride: int = 4,
                 width: int = DEFAULT_WIDTH, depth: int = DEFAULT_DEPTH,
                 branches: BranchSizes = (), skip: bool = False, separable: bool = False,
                 split_jobs: bool = False, second_look: bool = False, norm: str = "group") -> None:
        super().__init__()
        self.encoder, self.decoder, channels = build_backbone(
            stride, width, depth, branches, skip, separable, norm)
        self.split_jobs = split_jobs
        what = where = channels
        if split_jobs:
            if len(branches) != 2:
                raise ValueError("split_jobs needs two branches: one to name the shape, one to find it")
            assert isinstance(self.encoder, Branches)
            what, where = self.encoder.channels
            self.decoder = nn.Identity()  # nothing to mix
        self.heatmap_head = nn.Conv2d(where, 1, 1)
        self.offset_head = nn.Conv2d(where, 2, 1)
        self.class_head = nn.Conv2d(what, num_classes, 1)
        # Bias the heatmap toward "no object" at init so the focal loss
        # doesn't explode the first few steps.
        if self.heatmap_head.bias is not None:
            nn.init.constant_(self.heatmap_head.bias, -2.19)  # ≈ logit(0.1)
        self.trust = nn.Linear(where, 1) if second_look else None
        self.num_classes = num_classes
        self.stride = stride

    def forward(self, x: torch.Tensor) -> HeatmapOutput:
        if self.trust is not None:
            x = torch.cat([x, seen_from_further_away(x)])
        feat = self.encoder(x)
        feat = self.decoder(feat)
        what = where = feat
        if self.split_jobs:
            what, where = feat.split((self.class_head.in_channels, self.heatmap_head.in_channels), dim=1)
        # Sub-pixel offset is in [0, 1] of one cell — sigmoid keeps it bounded
        # so a wandering raw output can't decode the predicted center to off-canvas.
        heatmap = self.heatmap_head(where)
        trust = None
        if self.trust is not None:
            # Judge a look by the features where its map is bright.
            seen = (where * heatmap.flatten(1).softmax(dim=1).view_as(heatmap)).sum(dim=(2, 3))
            trust = torch.cat(self.trust(seen).chunk(2), dim=1).softmax(dim=1)
        return HeatmapOutput(
            heatmap=heatmap,
            offset=torch.sigmoid(self.offset_head(where)),
            class_logits=self.class_head(what),
            stride=self.stride,
            trust=trust,
        )

    @torch.no_grad()
    def decode(self, out: HeatmapOutput) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode an output bundle into (centers_px, class_ids).

        Returns:
            centers_px: (B, 2) float tensor with sub-pixel center positions
                in image-pixel coordinates.
            class_ids: (B,) long tensor of predicted class.
        """
        B, _, H, W = out.heatmap.shape
        flat = out.heatmap.view(B, -1)
        peak_idx = flat.argmax(dim=1)  # (B,)
        py = peak_idx // W
        px = peak_idx % W
        batch_idx = torch.arange(B, device=out.heatmap.device)
        peak_offset = out.offset[batch_idx, :, py, px]  # (B, 2)
        peak_class_logits = out.class_logits[batch_idx, :, py, px]
        class_ids = peak_class_logits.argmax(dim=-1)
        # Reverse the +0.5 shift the loss applies to the offset target.
        cx_px = (px.float() + peak_offset[:, 0] - 0.5) * out.stride
        cy_px = (py.float() + peak_offset[:, 1] - 0.5) * out.stride
        centers_px = torch.stack([cx_px, cy_px], dim=-1)
        if out.trust is not None:
            near, far = centers_px.chunk(2)
            far = (far - far.new_tensor([W, H]) * out.stride / 4) * 2 + 0.5
            take_far = out.trust[:, 1] > 0.5
            near_ids, far_ids = class_ids.chunk(2)
            return torch.where(take_far[:, None], far, near), torch.where(take_far, far_ids, near_ids)
        return centers_px, class_ids
