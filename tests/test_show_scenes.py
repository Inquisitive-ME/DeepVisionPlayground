"""When does an image with several shapes count as completely correct?"""
from __future__ import annotations

import torch

from scripts.show_scenes import Answer, is_right

TWO, EXTRA = [[50.0, 50.0], [150.0, 100.0]], [200.0, 200.0]
CENTERS, NAMES = torch.tensor(TWO), [0, 2]


def answer(centers: list[list[float]], sure: list[float], names: list[int]) -> Answer:
    return torch.tensor(centers), torch.tensor(sure), torch.tensor(names)


def test_every_shape_found_is_right():
    assert is_right(answer([[152.0, 101.0], [47.0, 50.0]], [0.9, 0.8], [2, 0]), CENTERS, NAMES, 0.5)


def test_unsure_extra_answers_do_not_count():
    assert is_right(answer([*TWO, EXTRA], [0.9, 0.9, 0.1], [0, 2, 1]), CENTERS, NAMES, 0.5)


def test_a_missed_shape_an_extra_one_a_wrong_name_and_a_far_center_are_wrong():
    assert not is_right(answer([[50.0, 50.0]], [0.9], [0]), CENTERS, NAMES, 0.5)
    assert not is_right(answer([*TWO, EXTRA], [0.9, 0.9, 0.9], [0, 2, 1]), CENTERS, NAMES, 0.5)
    assert not is_right(answer(TWO, [0.9, 0.9], [0, 1]), CENTERS, NAMES, 0.5)
    assert not is_right(answer([[50.0, 50.0], [150.0, 109.0]], [0.9, 0.9], [0, 2]), CENTERS, NAMES, 0.5)
