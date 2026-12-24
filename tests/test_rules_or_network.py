"""The comparison itself: same images for everyone, a fair cutoff, and hidden shapes measured against the whole."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from types import SimpleNamespace

import torch

from scripts import classical_finder as rules
from scripts import rules_or_network as compare


def test_each_setting_is_scored_with_its_own_value(monkeypatch):
    monkeypatch.setattr(rules, "BLUR", rules.BLUR)  # put back afterwards
    settings = [("smooth_and_split", 1.0), ("smooth_and_split", 8.0)]
    scores = compare.score_faint((8, 15), (64, 96), settings, 20, seed=1)
    assert scores[settings[1]]["mean_px"] < 10 < scores[settings[0]]["mean_px"]


def test_the_cutoff_lets_few_empty_images_through(monkeypatch):
    monkeypatch.setattr(compare, "LEVELS", ((60, 120),) * 4)
    monkeypatch.setattr(compare, "SIZES", ((40, 64),))
    with ThreadPoolExecutor(1) as pool:
        result = compare.empty(pool, "sum_over_areas", num_images=20, num_empty=40, seed=1)
    assert result["fooled"] <= 0.1
    assert result["found"] == {"60-120": {"40-64": 1.0}}


def test_a_partly_hidden_shape_is_measured_from_the_center_of_the_whole():
    instances = torch.zeros(1, 100, 100, dtype=torch.long)
    instances[0, 20:60, 20:40] = 1  # the right half of a 40 px square is covered
    instances[0, 20:60, 40:80] = 2
    anns = [[{"center": (0.4, 0.4)}, {"center": (0.6, 0.4)}]]

    def decode(_: torch.Tensor, max_objects: int) -> SimpleNamespace:
        return SimpleNamespace(centers_px=torch.tensor([[[37.0, 40.0], [60.0, 40.0]]]), scores=torch.ones(1, 2))

    model = type("Model", (), {"decode": staticmethod(decode), "__call__": lambda self, images: images})()
    out = compare.partly_hidden(model, [(torch.zeros(1, 3, 100, 100), anns, instances)], 2)
    assert out["shapes"] == out["found"] == 1
    assert out["miss_mean_px"] == 3.0
    assert round(out["center_of_visible_part_mean_px"], 1) == 10.5


def test_the_peeling_rule_answers_like_a_network():
    score = partial(compare.score_set, "peel_colors", "scattered", 0.0, 20)
    assert score(seed=1)["found"] > 0.9
