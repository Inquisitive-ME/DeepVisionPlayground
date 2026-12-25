import numpy as np
import pytest
import torch

from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts.classical_finder import FINDERS, answers, name_of, peel_colors, without_dents
from scripts.eval_by_size import score_images


def _score(finder, **changes):
    config = DatasetConfig.default_for_task("single").merged({"shape_size_range": (40, 100), **changes})
    loader = build_gpu_loader(config, batch_size=20, num_images=60, image_size=(256, 256), seed=1, device="cpu")
    return score_images(lambda images: answers(FINDERS[finder], images), "single", loader, torch.device("cpu"))


@pytest.mark.parametrize("finder", FINDERS)
def test_plain_shapes_are_found_and_named(finder):
    found = _score(finder)
    assert found["median_px"] < 0.05 and found["mean_px"] < 0.5
    assert found["accuracy"] >= 0.95


def test_only_the_one_that_smooths_survives_noise():
    noise = {"add_noise": True, "noise_std": 25.0}
    assert _score("smooth_and_split", **noise)["median_px"] < 0.5
    assert _score("same_color", **noise)["median_px"] > 20


def test_only_the_one_that_sums_over_areas_finds_faint_shapes_in_noise():
    faint = {"add_noise": True, "noise_std": 50.0, "color_threshold": 15, "max_color_distance": 30,
             "shape_size_range": (24, 40)}
    assert _score("sum_over_areas", **faint)["median_px"] < 3
    assert _score("smooth_and_split", **faint)["median_px"] > 5


def test_small_shapes_with_ragged_outlines_are_still_named():
    clear = {"add_noise": True, "noise_std": 50.0, "color_threshold": 60, "max_color_distance": 120,
             "shape_size_range": (20, 40)}
    assert _score("sum_over_areas", **clear)["accuracy"] >= 0.97  # 0.87 by how much of its box a shape fills


@pytest.mark.parametrize("noise", (0.0, 25.0))
def test_peeling_finds_a_shape_behind_another(noise):
    image = np.full((200, 200, 3), 30, np.float32)
    image[40:120, 40:120] = (200, 60, 60)
    image[90:150, 90:150] = (60, 60, 220)  # covers a corner of the first
    image += np.random.default_rng(1).normal(0, 1, image.shape) * noise
    red, blue = sorted(peel_colors(image.clip(0, 255).astype(np.uint8), noise), key=lambda m: m.nonzero()[0].mean())
    assert np.allclose([blue.nonzero()[i].mean() for i in (0, 1)], 119.5, atol=0.7)
    assert red.nonzero()[0].mean() < 78  # only what is visible counts, so it is pulled away from the true 79.5
    assert name_of(without_dents(blue)).name == "RECTANGLE"


@pytest.mark.parametrize("finder", FINDERS)
def test_an_empty_image_gets_the_middle(finder):
    assert answers(FINDERS[finder], torch.full((1, 3, 64, 64), 0.5))[0].tolist() == [0.5, 0.5, 0, 0, 0]
