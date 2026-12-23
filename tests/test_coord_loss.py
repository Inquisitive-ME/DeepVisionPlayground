import pytest
import torch

from utils.coord_loss import COORD_LOSSES, check_coord_loss, coord_loss

SIZE = (256, 256)


def _push(name, miss_px):
    """How hard the loss pulls on x when it is ``miss_px`` too large, per px."""
    x = torch.tensor([[128.0 + miss_px, 128.0]], requires_grad=True)
    coord_loss(name, x / 256, torch.tensor([[0.5, 0.5]]), SIZE).backward()
    assert x.grad is not None
    return x.grad[0, 0].item()


def test_values_of_a_known_miss():
    predicted, target = torch.tensor([[0.5, 0.5]]), torch.tensor([[0.5 + 12 / 256, 0.5 - 16 / 256]])  # 3 and 4 cells
    value = {name: coord_loss(name, predicted, target, SIZE).item() for name in ("mse", *COORD_LOSSES)}
    assert value["mse"] == pytest.approx((12 ** 2 + 16 ** 2) / 2 / 256 ** 2)
    assert value["mse_cells"] == pytest.approx(12.5)
    assert value["l1"] == pytest.approx(3.5)
    assert value["distance"] == pytest.approx(5)
    assert value["huber"] == pytest.approx(3)
    both = coord_loss("mse_cells+l1", predicted, target, SIZE).item()
    assert both == pytest.approx(value["mse_cells"] + value["l1"])


def test_a_perfect_answer_costs_nothing():
    exact = torch.tensor([[0.3, 0.7]])
    for name in ("mse", *COORD_LOSSES):
        assert coord_loss(name, exact, exact, SIZE).item() == pytest.approx(0, abs=1e-5)


def test_push_near_the_answer():
    assert _push("mse_cells", 1) == pytest.approx(_push("mse_cells", 10) / 10)  # fades
    assert _push("l1", 1) == pytest.approx(_push("l1", 10))  # stays
    assert _push("log", 1) > 5 * _push("log", 10)  # grows
    assert _push("mse", 1) < _push("l1", 1) / 1000


def test_unknown_names_are_rejected():
    check_coord_loss("mse_cells+log")
    with pytest.raises(ValueError, match="cosine"):
        check_coord_loss("l1+cosine")
