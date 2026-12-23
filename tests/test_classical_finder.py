import pytest
import torch

from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts.classical_finder import FINDERS, answers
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


@pytest.mark.parametrize("finder", FINDERS)
def test_an_empty_image_gets_the_middle(finder):
    assert answers(FINDERS[finder], torch.full((1, 3, 64, 64), 0.5))[0].tolist() == [0.5, 0.5, 0, 0, 0]
