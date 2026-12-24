"""Tests for the blur, noise, outline-chance and color data knobs, on both renderers."""
from __future__ import annotations

import pytest
import torch
from torchvision import transforms

from data.annotations import ShapeOutline, ShapeType
from data.dataset_config import DatasetConfig, build_cpu_dataset, build_gpu_loader
from data.synthetic_shapes_dataset import ShapeDataset, color_distance, select_shape_color


def _ds(**kw):
    base = dict(
        num_images=1, seed=0, image_size=(64, 64),
        num_shapes_range=(2, 2), shape_size_range=(18, 28),
        shape_types=(ShapeType.RECTANGLE,), shape_outline=ShapeOutline.FILL,
        rotate_shapes=False, transform=transforms.ToTensor(),
    )
    base.update(kw)
    return ShapeDataset(**base)


class TestBlur:
    def test_blur_changes_image(self):
        sharp, _ = _ds(blur=0.0)[0]
        blurred, _ = _ds(blur=2.0)[0]
        assert not torch.allclose(sharp, blurred)

    def test_blur_keeps_mask_crisp(self):
        ds = _ds(blur=2.0, with_masks=True)
        _, _, mask = ds[0]
        # The label is integral (not blurred): only valid class ids appear.
        assert set(mask.unique().tolist()) <= set(range(len(ShapeType) + 1))


def _draw(renderer: str, n: int = 60, **settings):
    """``n`` one-shape images as (images, annotation dicts), from either renderer."""
    dc = DatasetConfig(num_shapes_range=(1, 1), shape_size_range=(20, 30)).merged(settings)
    if renderer == "gpu":
        images, anns = next(iter(build_gpu_loader(
            dc, batch_size=n, num_images=n, image_size=(64, 64), seed=0, device="cpu")))
        return images, [a[0] for a in anns]
    ds = build_cpu_dataset(dc, num_images=n, image_size=(64, 64), seed=0, transform=transforms.ToTensor())
    images, annotations = ShapeDataset.collate_function([ds[i] for i in range(n)])
    return images, [a[0] for a in annotations]


@pytest.mark.parametrize("renderer", ["cpu", "gpu"])
class TestBothRenderers:
    def test_color_ranges_are_respected(self, renderer):
        warm, cool = ((150, 255), (0, 140), (0, 90)), ((0, 90), (0, 140), (150, 255))
        images, anns = _draw(renderer, shape_color_range=warm, background_color_range=cool)
        for img, ann in zip(images, anns):
            colors = {tuple(c) for c in (img.flatten(1).T * 255).round().int().tolist()}
            assert colors - {tuple(ann["color"])}  # the background
            for color in colors:
                allowed = warm if color == tuple(ann["color"]) else cool
                assert all(lo <= v <= hi for v, (lo, hi) in zip(color, allowed))

    def test_max_color_distance_gives_low_contrast(self, renderer):
        images, anns = _draw(renderer, color_threshold=10, max_color_distance=20)
        distances = torch.stack([
            (img.flatten(1).T * 255 - torch.tensor(ann["color"])).norm(dim=1).max()
            for img, ann in zip(images, anns)])
        assert (distances <= 20.01).float().mean() > 0.95 and (distances > 9.99).float().mean() > 0.95

    def test_outline_chance_mixes_filled_and_outlined(self, renderer):
        def filled(**settings) -> int:
            images, anns = _draw(renderer, shape_types=["RECTANGLE"], shape_outline="thin", **settings)
            return sum(
                torch.allclose(img[:, int(a["center"][1] * 64), int(a["center"][0] * 64)] * 255,
                               torch.tensor(a["color"]).float(), atol=0.6)
                for img, a in zip(images, anns))
        assert filled() == 0
        assert filled(outline_chance=0.0) == 60
        assert 15 <= filled(outline_chance=0.5) <= 45

    def test_noise_strength(self, renderer):
        gray = ((128, 128),) * 3
        images, _ = _draw(renderer, add_noise=True, noise_std=20, background_color_range=gray)
        corner = images[:, :, :8, :8] * 255  # mostly background
        assert 17 < (corner - corner.median()).abs().median() / 0.6745 < 23


def test_color_ranges_are_validated():
    for bad in ([[0, 255]] * 2, [[0, 256]] * 3, [[9, 3]] * 3):
        with pytest.raises(ValueError, match="shape_color_range"):
            DatasetConfig.from_dict({"shape_color_range": bad})


class TestColorThreshold:
    def test_select_shape_color_respects_threshold(self):
        import random
        bg = (128, 128, 128)
        rng = random.Random(0)
        # 10 tries per call, so with threshold 100 almost every sample clears it.
        far = sum(
            color_distance(select_shape_color(bg, threshold=100, rng=rng), bg) > 100
            for _ in range(50)
        )
        assert far >= 45

    def test_color_threshold_propagates(self):
        ds = _ds(color_threshold=200.0)
        assert ds.color_threshold == 200.0

    def test_dataset_config_round_trips_new_knobs(self):
        dc = DatasetConfig.from_dict({"blur": 1.5, "color_threshold": 90.0})
        assert dc.blur == 1.5 and dc.color_threshold == 90.0
