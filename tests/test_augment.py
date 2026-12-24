"""Tests for the augmentations: which images change, and that labels follow the shape."""
from __future__ import annotations

import pytest
import torch

from data.augment import AUGMENTATIONS, MOVES, PIXELS, augment
from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts.run_training import RunConfig, check_augment


def _batch(n: int = 40, **settings):
    dc = DatasetConfig(num_shapes_range=(1, 1), shape_size_range=(10, 30), rotate_shapes=True, **settings)
    loader = build_gpu_loader(dc, batch_size=n, num_images=n, image_size=(64, 64), seed=0, device="cpu")
    return next(iter(loader))


def _changed(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a != b).flatten(1).any(dim=1)


@pytest.mark.parametrize("name", AUGMENTATIONS)
def test_changes_about_half_the_images_and_stays_in_range(name):
    images, anns = _batch()
    out, _ = augment(images, anns, (name,))
    assert out.shape == images.shape
    assert 0 <= out.min() and out.max() <= 1
    assert 8 <= _changed(images, out).sum() <= 32


def test_no_augmentation_changes_nothing_and_draws_no_random_numbers():
    images, anns = _batch()
    state = torch.get_rng_state()
    out, new = augment(images, anns, ())
    assert out is images and new is anns
    assert torch.equal(state, torch.get_rng_state())


@pytest.mark.parametrize("name", PIXELS)
def test_changes_to_pixels_keep_the_labels(name):
    images, anns = _batch()
    assert augment(images, anns, (name,))[1] is anns


@pytest.mark.parametrize("name", MOVES)
@pytest.mark.parametrize("shapes", [1, 3])
def test_labels_follow_the_shapes(name, shapes):
    """The center of mass of the shape's pixels is its center (rectangles and ellipses),
    and its box holds all of them. With three shapes, all of them stay in view."""
    dc = DatasetConfig(num_shapes_range=(shapes, shapes), shape_size_range=(10, 20), max_overlap=0.0,
                       shape_types=("RECTANGLE", "CIRCLE"), shape_color_range=((255, 255),) * 3,
                       background_color_range=((0, 0),) * 3)
    images, anns = next(iter(build_gpu_loader(
        dc, batch_size=40, num_images=40, image_size=(64, 64), seed=1, device="cpu")))
    out, new = augment(images, anns, (name,))
    ys, xs = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
    for i in range(40):
        mass = out[i, 0]
        # Shapes differ in area, so weigh the labelled centers by how much each covers.
        area = torch.stack([images[i, 0, a["bbox"][1]:a["bbox"][3] + 1, a["bbox"][0]:a["bbox"][2] + 1].sum()
                            for a in anns[i]])
        centers = torch.tensor([a["center"] for a in new[i]]) * 64
        expected = (centers * area[:, None]).sum(dim=0) / area.sum()
        actual = torch.stack([(mass * xs).sum(), (mass * ys).sum()]) / mass.sum()
        assert (expected - actual).abs().max() < 0.8
        outside = mass.clone()
        for a in new[i]:
            x0, y0, x1, y1 = a["bbox"]
            outside[max(0, y0 - 1):y1 + 3, max(0, x0 - 1):x1 + 3] = 0
        assert outside.max() < 0.05


def test_edges_make_an_outline_of_a_filled_shape():
    dc = DatasetConfig(num_shapes_range=(1, 1), shape_size_range=(24, 32), shape_types=("RECTANGLE", "CIRCLE"))
    images, anns = next(iter(build_gpu_loader(
        dc, batch_size=40, num_images=40, image_size=(64, 64), seed=0, device="cpu")))
    out, _ = augment(images, anns, ("edges",))
    changed = _changed(images, out).nonzero()[:, 0].tolist()
    assert changed
    for i in changed:
        x0, y0, x1, y1 = anns[i][0]["bbox"]
        middle = out[i, :, (y0 + y1) // 2, (x0 + x1) // 2]
        ground = out[i, :, (y0 + 32) % 64, (x0 + 48) % 64]  # half the image away, so outside the shape
        assert torch.allclose(middle, ground, atol=1e-3)
        assert not torch.allclose(out[i, :, (y0 + y1) // 2, x0], ground, atol=1e-3)


def test_unknown_and_unusable_augmentations_are_rejected():
    check_augment(RunConfig(task="heatmap", augment=("zoom", "invert")))
    check_augment(RunConfig(task="segmentation", augment=("invert",)))
    with pytest.raises(ValueError, match="unknown augment"):
        check_augment(RunConfig(augment=("flip",)))
    with pytest.raises(ValueError, match="masks"):
        check_augment(RunConfig(task="segmentation", augment=("zoom",)))
