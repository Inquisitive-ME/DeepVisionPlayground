import pytest
import torch

from scripts.confidence import UNKNOWN, answer, doubt_of, normal, report, told_apart, unknown


def test_doubt_stays_exact_where_the_confidence_rounds_to_one():
    doubt = doubt_of(torch.tensor([[0.0, 0.0, 0.0], [60.0, 0.0, 0.0], [70.0, 0.0, 0.0]]))
    assert doubt[0].item() == pytest.approx(2 / 3)
    assert 0 < doubt[2] < doubt[1] < 1e-20


def test_told_apart_is_a_half_for_the_same_values_and_one_for_higher_ones():
    values = torch.tensor([1.0, 2.0, 3.0])
    assert told_apart(values, values) == pytest.approx(0.5)
    assert told_apart(values, values + 10) == 1
    assert told_apart(values, values - 10) == 0


@pytest.mark.parametrize("kind", UNKNOWN)
def test_unknown_images(kind):
    batches = list(unknown(kind, 16, seed=1))
    images = torch.cat(batches)
    assert images.shape == (16, 3, 256, 256) and 0 <= images.min() and images.max() <= 1
    assert torch.equal(images, torch.cat(list(unknown(kind, 16, seed=1))))
    assert (images == images[:, :, :1, :1]).all() == (kind == "empty")


def test_as_many_images_as_asked_for():
    assert sum(len(names) for _, names in normal((20, 40), 0, 130, seed=1)) == 130
    assert sum(len(images) for images in unknown("outline", 16, seed=1)) == 16


def test_a_model_that_always_says_the_same_is_as_sure_of_anything():
    """90% sure of "rectangle" whatever it sees, so it is right for the rectangles only, and no threshold helps."""
    def model(images):
        return torch.tensor([[0.0, 0.0, 0.9, 0.05, 0.05]]).log().repeat(len(images), 1)

    known = {0: {"20-40": answer(model, "single", normal((20, 40), 0, 30, seed=1))}}
    out = report(known, {"empty": answer(model, "single", unknown("empty", 20, seed=1))})
    group = out["normal"]["0"]["20-40"]
    truth = torch.cat([t for _, t in normal((20, 40), 0, 30, seed=1)])
    assert group["confidence"] == pytest.approx(0.9)
    assert group["right"] == pytest.approx((truth == 0).float().mean().item(), abs=1e-4)
    assert sum(n for n, _, _ in group["bins"]) == 30
    assert out["unknown"]["empty"]["passes_confidence"] == 1
    assert out["unknown"]["empty"]["told_apart_by_confidence"] == pytest.approx(0.5)
    assert out["unknown"]["empty"]["called"] == [20, 0, 0]
