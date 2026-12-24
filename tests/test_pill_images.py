"""Pill images: the labels say what a person would, and only the hidden part knows more."""
from typing import Any

import numpy as np
import pytest

from data.pill_images import PillConfig, draw

SMALL = PillConfig(num_pills=(20, 40))
CHANCES = ("mixed", "wrong_pill", "broken", "cap", "canister", "lids", "dents")


@pytest.mark.parametrize("seed", range(4))
def test_labels_hold_nothing_but_boxes_and_types(seed: int) -> None:
    image, labels, hidden = draw(seed, SMALL)
    assert image.shape == (512, 512, 3) and image.dtype == np.uint8
    assert len(labels) == len(hidden["pills"]) <= 40
    assert all(set(label) == {"box", "center", "type"} for label in labels)
    left, top, right, bottom = hidden["tray"]
    for label in labels:
        x0, y0, x1, y1 = label["box"]
        assert left - 1 <= x0 < x1 <= right + 1 and top - 1 <= y0 < y1 <= bottom + 1
    assert max(pill["covered"] for pill in hidden["pills"]) <= 1 - SMALL.min_visible


def test_same_seed_same_image() -> None:
    (a, labels, hidden), (b, *again), (c, *_) = draw(3, SMALL), draw(3, SMALL), draw(4, SMALL)
    assert (a == b).all() and [labels, hidden] == again and (a != c).any()


def test_chances_are_kept() -> None:
    def config(p: float) -> PillConfig:
        chances: dict[str, Any] = {f"{name}_chance": p for name in CHANCES}
        return PillConfig(num_pills=(20, 20), crumbs_chance=(p, p), **chances)

    never, always = config(0.0), config(1.0)
    for seed in range(3):
        _, labels, hidden = draw(seed, never)
        assert not hidden["not_pills"] and not hidden["pieces"] and not any(pill["wrong"] for pill in hidden["pills"])
        assert len({label["type"] for label in labels}) == 1
        _, labels, hidden = draw(seed, always)
        assert {thing["what"] for thing in hidden["not_pills"]} == {"cap", "canister", "lid", "dent", "crumb"}
        assert sum(bool(pill["wrong"]) for pill in hidden["pills"]) == 1


def test_pieces_are_hidden_and_add_up() -> None:
    config = PillConfig(num_pills=(20, 20), broken_chance=1, both_halves_chance=1)
    for seed in range(3):
        _, labels, hidden = draw(seed, config)
        assert len(labels) == len(hidden["pills"]) <= 20 and hidden["pieces"]
        for pill in {piece["pill"] for piece in hidden["pieces"]}:
            shares = [piece["share"] for piece in hidden["pieces"] if piece["pill"] == pill]
            assert len(shares) < 2 or sum(shares) == pytest.approx(1, abs=0.06)


def test_a_low_light_puts_more_in_shadow() -> None:
    low, high = (PillConfig(num_pills=(40, 40), light_elevation=(e, e)) for e in (15.0, 80.0))
    shade = [np.mean([p["in_shadow"] for s in range(3) for p in draw(s, c)[2]["pills"]]) for c in (low, high)]
    assert shade[0] > 3 * shade[1]
