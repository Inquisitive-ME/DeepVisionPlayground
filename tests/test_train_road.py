from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch

from data.road_images import CLASSES, list_comma10k, write_list
from scripts.train_road import RoadNet, main

if TYPE_CHECKING:
    from pathlib import Path


def test_answers_are_as_large_as_the_masks_whatever_the_size():
    for stride in (1, 4):
        model = RoadNet(width=4, depth=5, stride=stride, skip=False, enlarge=2)
        assert model(torch.rand(2, 3, 437, 582)).shape == (2, len(CLASSES), 874, 1164)


def test_a_run_learns_and_says_which_data_it_used(tmp_path: Path):
    for folder in ("imgs", "masks"):
        (tmp_path / folder).mkdir()
    for i in range(8):  # the left part is road and dark, the right part undrivable and light
        name = f"{i:04d}_car{i}_2020-01-01--00-00-00_0_{i + 2}.png"
        edge = 20 + 5 * i
        mask, image = np.full((64, 96, 3), (0x60, 0x80, 0x80), np.uint8), np.full((64, 96, 3), 200, np.uint8)
        mask[:, :edge], image[:, :edge] = (0x20, 0x20, 0x40), 40
        cv2.imwrite(str(tmp_path / "masks" / name), mask)
        cv2.imwrite(str(tmp_path / "imgs" / name), image)
    images = [replace(image, split=split) for image, split in
              zip(list_comma10k(tmp_path), ["tune", "test_cars", *["train"] * 5, "test"], strict=True)]
    write_list(tmp_path / "v1.tsv", images)
    main([str(tmp_path / "v1.tsv"), "--root", str(tmp_path), "--run-dir", str(tmp_path / "run"), "--epochs", "25",
          "--batch-size", "4", "--width", "4", "--depth", "3", "--lr", "0.01", "--test", "--watch", "1"])
    results = json.loads((tmp_path / "run" / "results.json").read_text())
    assert [results[split]["images"] for split in ("tune", "test", "test_cars")] == [1, 1, 1]
    assert results["test"]["iou"]["road"] > 0.8
    history = json.loads((tmp_path / "run" / "history.json").read_text())
    assert [h["epoch"] for h in history] == list(range(1, 26))
    assert np.load(tmp_path / "run" / "watch_025.npz")["answers"].shape == (1, 64, 96)
    config = json.loads((tmp_path / "run" / "config.json").read_text())
    assert (config["train_images"], len(config["list_sha256"])) == (5, 64)
