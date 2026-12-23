"""Known-answer tests for how established models are compared: the labels, then the score."""
from __future__ import annotations

import pytest
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from benchmarks import shapes
from benchmarks.score import score_group
from benchmarks.shapes import TEST_SEED
from benchmarks.train_torchvision import flip_half
from data.annotations import ShapeType
from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts.eval_by_size import SIZES

TRIANGLE = ShapeType.TRIANGLE.value


@pytest.fixture(autouse=True)
def small_test_set(monkeypatch):
    monkeypatch.setattr(shapes, "TEST_IMAGES", 40)


def first_test_batch() -> shapes.Batch:
    return next(shapes.test_batches("cpu", batch_size=40))[1]


def as_detections(boxes: torch.Tensor, classes: torch.Tensor, score: float = 0.9) -> torch.Tensor:
    """(N, 1, 6): one detection per image."""
    return torch.column_stack([boxes, torch.full((len(boxes),), score), classes])[:, None]


def test_boxes_are_tight_around_the_drawn_pixels():
    drawn = torch.zeros(1, 8, 10, dtype=torch.bool)
    drawn[0, 2:5, 3:9] = True
    assert shapes.tight_boxes(drawn).tolist() == [[3, 2, 9, 5]]


def test_test_images_are_the_ones_our_models_are_scored_on():
    (lo, hi), batch = SIZES[0], first_test_batch()
    loader = build_gpu_loader(
        DatasetConfig.default_for_task("heatmap").merged({"shape_size_range": (lo, hi)}),
        batch_size=100, num_images=40, image_size=(256, 256), seed=TEST_SEED, device="cpu",
        reseed_each_epoch=True,
    )
    images, anns = next(iter(loader))
    assert torch.equal(images[:40], batch.images)
    assert batch.classes.tolist() == [a[0]["shape"] for a in anns[:40]]


def test_box_center_and_centroid_agree_except_for_triangles():
    batches = [b for _, b in shapes.test_batches("cpu", batch_size=40)]
    boxes, centroids, classes = (torch.cat([getattr(b, f) for b in batches]) for f in ("boxes", "centroids", "classes"))
    gap = ((boxes[:, :2] + boxes[:, 2:]) / 2 - centroids).norm(dim=1)
    assert gap[classes != TRIANGLE].max() < 1
    assert gap[classes == TRIANGLE].median() > 3


def test_training_images_refuse_the_test_set():
    with pytest.raises(ValueError, match="reserved"):
        next(shapes.training_batches(TEST_SEED, 10, "cpu"))


def test_training_images_refuse_a_repeat_of_a_test_image(monkeypatch):
    # Give the test set the training sizes, and generate both from one seed.
    monkeypatch.setattr(shapes, "SIZES", ((20, 128),))
    generate = shapes._generate
    monkeypatch.setattr(shapes, "_generate", lambda seed, *rest: generate(7, *rest))
    with pytest.raises(ValueError, match="also in the test set"):
        next(shapes.training_batches(1, 10, "cpu"))


def test_a_smaller_budget_is_the_start_of_a_larger_one():
    small = torch.cat([b.images for b in shapes.training_batches(1, 5, "cpu", batch_size=2)])
    large = torch.cat([b.images for b in shapes.training_batches(1, 12, "cpu", batch_size=12)])
    assert len(small) == 5
    assert torch.equal(small, large[:5])


def test_folder_holds_the_same_images_and_boxes(tmp_path):
    shapes.write_folder(tmp_path / "data", num_images=10, seed=1, device="cpu")
    batch = next(shapes.training_batches(1, 10, "cpu", batch_size=10))
    pngs = sorted((tmp_path / "data").glob("*/images/*.png"), key=lambda p: p.name)
    assert [p.parts[-3] for p in pngs] == ["train"] * 8 + ["valid"] * 2
    for i, png in enumerate(pngs):
        assert torch.equal(pil_to_tensor(Image.open(png)).float() / 255, batch.images[i])
        name, *numbers = (png.parents[1] / "labels" / f"{png.stem}.txt").read_text().split()
        x, y, w, h = (float(v) * 256 for v in numbers)
        assert int(name) == batch.classes[i]
        assert [x - w / 2, y - h / 2, x + w / 2, y + h / 2] == pytest.approx(batch.boxes[i].tolist(), abs=1e-3)


def test_perfect_predictions_score_perfectly():
    b = first_test_batch()
    from_boxes = score_group(as_detections(b.boxes, b.classes), *b[1:], target="box")
    points = torch.cat([b.centroids, b.centroids], dim=1)
    from_points = score_group(as_detections(points, b.classes), *b[1:], target="centroid")
    for result in (from_boxes, from_points):
        assert (result["median_px"], result["mean_px"], result["accuracy"], result["missed"]) == (0, 0, 1, 0)
        assert result["no_triangles_px"] < 0.5


def test_a_known_offset_is_measured_in_pixels():
    b = first_test_batch()
    shifted = b.boxes + torch.tensor([3.0, 4.0, 3.0, 4.0])
    result = score_group(as_detections(shifted, b.classes), *b[1:], target="box")
    assert result["median_px"] == pytest.approx(5) and result["mean_px"] == pytest.approx(5)


def test_only_the_best_scoring_detection_counts():
    b = first_test_batch()
    right = as_detections(b.boxes, b.classes, score=0.4)
    wrong = as_detections(torch.zeros_like(b.boxes), (b.classes + 1) % 3, score=0.6)
    assert score_group(torch.cat([right, wrong], dim=1), *b[1:], target="box")["accuracy"] == 0
    wrong[..., 4] = 0.2
    result = score_group(torch.cat([wrong, right], dim=1), *b[1:], target="box")
    assert (result["accuracy"], result["mean_px"]) == (1, 0)


def test_a_missed_image_is_worse_than_any_guess():
    b = first_test_batch()
    nothing = torch.full((len(b.classes), 5, 6), torch.nan)
    missed = score_group(nothing, *b[1:], target="box")
    assert missed["missed"] == len(b.classes) and missed["accuracy"] == 0
    for x, y in ((0, 0), (256, 0), (0, 256), (256, 256), (128, 128)):
        corner = torch.tensor([x, y, x, y]).float().expand(len(b.classes), 4)
        guess = score_group(as_detections(corner, b.classes), *b[1:], target="box")
        assert missed["mean_px"] > guess["mean_px"] and missed["median_px"] >= guess["median_px"]


def test_a_box_of_nan_counts_as_a_miss_not_as_perfect():
    b = first_test_batch()
    result = score_group(as_detections(b.boxes * torch.nan, b.classes), *b[1:], target="box")
    assert result["median_px"] > 128


def test_a_classifier_gets_no_center_error():
    b = first_test_batch()
    result = score_group(as_detections(b.boxes * torch.nan, b.classes), *b[1:], target="class")
    assert result == {"accuracy": 1.0, "missed": 0}


def test_scoring_part_of_the_test_set_is_refused():
    b = first_test_batch()
    with pytest.raises(ValueError, match="40 to score"):
        score_group(as_detections(b.boxes, b.classes)[:39], *b[1:], target="box")


def test_flipping_moves_the_box_with_the_pixels():
    b = first_test_batch()
    flipped = flip_half(b)
    background = flipped.images[:, :, :1, :1]
    moved = shapes.tight_boxes((flipped.images != background).any(dim=1))
    unclear = (b.boxes[:, 0] == 0) | (b.boxes[:, 1] == 0) | (b.boxes[:, 2] == 256)  # may cover the corner pixel
    assert torch.equal(moved[~unclear], flipped.boxes[~unclear])
    assert not torch.equal(flipped.boxes, b.boxes)
