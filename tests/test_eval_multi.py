"""The several-shape scorer, checked on models whose mistakes are known in advance."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch

from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts.eval_multi import match, score_images


def test_each_shape_is_claimed_once_by_the_best_detection():
    truth = torch.tensor([[50.0, 50.0], [60.0, 50.0]])
    detections = torch.tensor([[51.0, 50.0], [52.0, 50.0], [53.0, 50.0], [200.0, 200.0]])
    # The second one takes the other shape, because the first is already claimed.
    assert match(detections, truth) == [0, 1, -1, -1]
    assert match(detections, torch.empty(0, 2)) == [-1] * 4
    assert match(torch.empty(0, 2), truth) == []


class KnownModel:
    """Answers from the labels themselves, with ``repeats`` detections per shape."""

    def __init__(self, anns: list[Any], repeats: int = 1, wrong_name: bool = False) -> None:
        self.anns, self.repeats, self.wrong_name = anns, repeats, wrong_name

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        return images

    def decode(self, images: torch.Tensor, max_objects: int) -> SimpleNamespace:
        n = len(images)
        centers, scores = torch.zeros(n, max_objects, 2), torch.zeros(n, max_objects)
        classes = torch.zeros(n, max_objects, dtype=torch.long)
        for b, ann in enumerate(self.anns):
            rows = [(copy, a) for copy in range(self.repeats) for a in ann]
            for k, (copy, a) in enumerate(rows):
                centers[b, k] = torch.tensor(a["center"]) * images.shape[-1]
                scores[b, k] = 0.9 if copy == 0 else 0.35
                classes[b, k] = (int(a["shape"]) + self.wrong_name) % 3
        return SimpleNamespace(centers_px=centers, scores=scores, class_ids=classes)


def images(max_overlap: float = 0.6) -> list[Any]:
    config = DatasetConfig.default_for_task("multi_heatmap", num_shapes_range=(1, 3))
    return list(build_gpu_loader(
        config.merged({"max_overlap": max_overlap}), batch_size=40, num_images=40, image_size=(256, 256),
        seed=5, device="cpu", with_instances=True,
    ))


def score(batches: list[Any] | None = None, **mistakes: Any) -> dict[str, Any]:
    batches = batches or images()
    return score_images(KnownModel(batches[0][1], **mistakes), batches, max_objects=10)


def test_a_perfect_model_scores_perfectly():
    s = score()
    assert s["median_px"] == 0.0
    for c in s["by_cutoff"].values():
        assert set(c.values()) == {1.0}
    assert set(s["found_by_gap"].values()) == {1.0}
    assert s["extras_on_background"] == 0


def test_counting_every_shape_twice_shows_as_extras_until_the_cutoff_removes_them():
    s = score(repeats=2)
    low, high = s["by_cutoff"]["0.3"], s["by_cutoff"]["0.4"]
    assert low["found"] == high["found"] == 1.0
    assert low["real"] < 0.6
    assert low["right_count"] == low["all_right"] == 0.0
    assert high["real"] == high["all_right"] == 1.0


def test_wrong_names_do_not_count_as_right():
    c = score(wrong_name=True)["by_cutoff"]["0.3"]
    assert (c["found"], c["right_count"], c["named"], c["all_right"]) == (1.0, 1.0, 0.0, 0.0)


def test_hidden_shapes_count_neither_as_found_nor_as_missed():
    batches = images(max_overlap=1.0)
    drawn = sum(len(ann) for ann in batches[0][1])
    perfect = score(batches)
    assert perfect["shapes"] < drawn  # some really are covered
    assert set(perfect["by_cutoff"]["0.3"].values()) == {1.0}

    blind = score(batches, repeats=0)
    assert blind["shapes"] == perfect["shapes"]
    assert blind["by_cutoff"]["0.3"]["found"] == 0.0
