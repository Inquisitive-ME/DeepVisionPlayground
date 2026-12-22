"""Known-answer tests for the by-size scorer: both kinds of model must be read in pixels."""
from __future__ import annotations

import pytest
import torch

from models.center_heatmap_net import CenterHeatmapNet, HeatmapOutput
from scripts.eval_by_size import predict

IMAGES = torch.zeros(1, 3, 64, 64)


def test_coordinate_model_output_is_scaled_to_pixels():
    centers, classes = predict(lambda x: torch.tensor([[0.25, 0.5, 0.0, 9.0, 0.0]]), "single", IMAGES)
    assert centers.tolist() == [[16.0, 32.0]]
    assert classes.tolist() == [1]


def test_heatmap_model_is_decoded_at_its_peak():
    net = CenterHeatmapNet(num_classes=3, stride=4)
    heatmap = torch.full((1, 1, 16, 16), -9.0)
    heatmap[0, 0, 8, 4] = 9.0  # cell (x=4, y=8) -> pixel (16, 32)
    class_logits = torch.zeros(1, 3, 16, 16)
    class_logits[0, 2, 8, 4] = 9.0
    out = HeatmapOutput(heatmap, torch.full((1, 2, 16, 16), 0.5), class_logits, stride=4)
    net.forward = lambda x: out  # type: ignore[method-assign]
    centers, classes = predict(net, "heatmap", IMAGES)
    assert centers[0].tolist() == pytest.approx([16.0, 32.0])
    assert classes.tolist() == [2]
