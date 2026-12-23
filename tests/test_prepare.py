"""Tests for the changes that need no training: they undo what they claim to, and centers
found in the changed picture are carried back to the right place."""
from __future__ import annotations

import random

import pytest
import torch

from data.dataset_config import DatasetConfig, build_gpu_loader
from data.new_shapes import NEW_SHAPES, draw_new_shapes
from data.prepare import PREPARE, SHAPE, background, clean, familiar_pose, object_mask, rule


def _batch(n: int = 24, **settings):
    dc = DatasetConfig.default_for_task("heatmap").merged({"shape_size_range": (30, 60), **settings})
    images, anns = next(iter(build_gpu_loader(
        dc, batch_size=n, num_images=n, image_size=(128, 128), seed=2, device="cpu")))
    return images, torch.tensor([a[0]["center"] for a in anns]) * 128, torch.tensor([a[0]["shape"] for a in anns])


@pytest.mark.parametrize("change", ["outline", "faint", "recolored"])
def test_clean_redraws_the_plain_picture(change):
    images, _, _ = _batch()
    plain = clean(images)
    ink = ((plain[:, 0] - SHAPE[0]).abs() < 1e-3).float().mean()
    assert 0.02 < ink < 0.3
    if change == "outline":
        images = _batch(shape_outline="thin")[0]
    elif change == "faint":
        images = background(images) + (images - background(images)) * 0.05
    else:
        images = 1 - images.flip(1)
    assert (clean(images) != plain).any(dim=1).float().mean() < 0.002


def test_clean_removes_texture_and_noise():
    plain, _, _ = _batch(background="texture")
    mask = object_mask(clean(plain))
    assert (mask.flatten(1).sum(dim=1) < 0.35 * 128 ** 2).all()


@pytest.mark.parametrize("name", PREPARE)
def test_centers_are_carried_back(name):
    """The center of mass of the prepared picture, carried back, is the shape's center."""
    images, truth, _ = _batch()
    shown, carry_back = PREPARE[name](images)
    assert shown.shape == images.shape
    if name == "nothing":
        assert shown is images
    assert (carry_back(rule(shown)[0]) - truth).norm(dim=1).max() < 1.5


def test_familiar_pose_turns_shapes_upright_and_to_one_size():
    images, _, _ = _batch(shape_types=["RECTANGLE"])
    mask = object_mask(familiar_pose(clean(images), turn=True)[0])
    wide, high = mask.any(dim=1).sum(dim=1), mask.any(dim=2).sum(dim=1)
    assert ((torch.maximum(wide, high) - 64).abs() <= 4).all()
    assert (mask.flatten(1).sum(dim=1) / (wide * high) > 0.9).all()  # fills its box, so it stands straight


def test_rule_finds_and_names_plain_shapes():
    images, truth, shape = _batch(60)
    centers, names = rule(images)
    assert (centers - truth).norm(dim=1).max() < 1.0
    assert (names == shape).float().mean() > 0.95


@pytest.mark.parametrize("name", NEW_SHAPES)
def test_new_shapes_stay_in_the_picture(name):
    images, centers = draw_new_shapes([name] * 8, random.Random(0), 128, torch.device("cpu"), sizes=(30, 60))
    mask = object_mask(images)
    assert not (mask[:, 0].any() or mask[:, -1].any() or mask[:, :, 0].any() or mask[:, :, -1].any())
    assert (rule(images)[0] - centers).norm(dim=1).max() < (3.0 if name in ("ring", "cup") else 0.1)
