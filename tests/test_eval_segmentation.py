from __future__ import annotations

import torch

from data.gpu_shapes import LINE_CLASS
from scripts.eval_segmentation import score_masks

BACKGROUND = LINE_CLASS - 1


class Fixed(torch.nn.Module):
    """Answers with the class map it was given, whatever the image."""

    def __init__(self, answer: torch.Tensor):
        super().__init__()
        self.answer = answer

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.answer

    def decode(self, answer: torch.Tensor) -> torch.Tensor:
        return answer


def with_line_at(*columns: int | None) -> torch.Tensor:
    """One 32 px image per column, with a line 1 px wide there."""
    masks = torch.full((len(columns), 32, 32), BACKGROUND)
    for mask, column in zip(masks, columns):
        if column is not None:
            mask[:, column] = LINE_CLASS
    return masks


def score(answer: torch.Tensor, truth: torch.Tensor) -> dict:
    return score_masks(Fixed(answer), [(torch.zeros(len(truth), 3, 32, 32), None, truth)])


def test_a_line_one_pixel_off_has_no_iou_but_is_found_with_tolerance():
    r = score(with_line_at(11), with_line_at(10))
    assert r["iou"]["line"] == 0
    assert r["found"] == {"0": 0, "1": 1, "2": 1, "5": 1} == r["real"]
    assert r["line_share"] == round(1 / 32, 5)


def test_a_line_drawn_too_wide_is_found_but_not_all_real():
    wide = with_line_at(10)
    wide[:, :, 6:15] = LINE_CLASS  # four px too far to each side
    r = score(wide, with_line_at(10))
    assert r["found"]["0"] == 1
    assert r["real"]["1"] == round(3 / 9, 4)


def test_lines_drawn_on_images_without_one_are_counted():
    r = score(with_line_at(10, 5, None), with_line_at(10, None, None))
    assert (r["images_without_line"], r["line_drawn_anyway"]) == (2, 0.5)


def test_a_coarser_answer_is_enlarged_before_it_is_scored():
    truth = with_line_at(10)
    truth[:, :, 11] = LINE_CLASS  # 2 px wide, so half the size loses nothing
    assert score(truth[:, ::2, ::2], truth)["iou"]["line"] == 1


def test_pixels_without_a_class_count_for_nothing():
    truth = with_line_at(10)
    truth[:, :16] = 255
    answer = with_line_at(10)
    answer[:, :16] = LINE_CLASS  # wrong everywhere, but only where nobody knows better
    assert score(answer, truth)["iou"]["line"] == score(answer, truth)["real"]["0"] == 1
