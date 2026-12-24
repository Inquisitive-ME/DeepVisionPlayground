"""Known-answer tests for the by-size scorer: both kinds of model must be read in pixels."""
from __future__ import annotations

from typing import Any

import pytest
import torch

from data.dataset_config import DatasetConfig, build_gpu_loader
from models.center_heatmap_net import CenterHeatmapNet, HeatmapOutput
from scripts.eval_by_size import predict, score_memorization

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


def test_memorization_compares_the_training_images_with_new_ones():
    """A lookup table of its training images is perfect on them and lost on anything else."""
    config: dict[str, Any] = {"task": "single", "seed": 3, "train_set_size": 8,
                              "train": {"num_shapes_range": [1, 1], "shape_size_range": [10, 20]}}
    loader = build_gpu_loader(
        DatasetConfig.from_dict(config["train"]), batch_size=8, num_images=8, image_size=(64, 64), seed=3,
        device="cpu", fixed_set_size=8,
    )
    images, anns = next(iter(loader))
    table = {img.numpy().tobytes(): a[0] for img, a in zip(images, anns)}

    def lookup(batch: torch.Tensor) -> torch.Tensor:
        out = torch.full((len(batch), 5), -1.0)
        for row, img in zip(out, batch):
            if known := table.get(img.numpy().tobytes()):
                row[:2] = torch.tensor(known["center"])
                row[2 + known["shape"]] = 1.0
        return out

    scores = score_memorization(lookup, config, (64, 64), 100, 99, torch.device("cpu"))
    assert scores["trained_on"] == {"median_px": 0.0, "mean_px": 0.0, "accuracy": 1.0}
    assert scores["new"]["median_px"] > 50

    unlimited = score_memorization(lookup, config | {"train_set_size": 0}, (64, 64), 100, 99, torch.device("cpu"))
    assert unlimited == {"new": scores["new"]}
