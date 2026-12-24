import math

import pytest
import torch

from data.cup import cup_body
from scripts.unseen_shapes import SHAPES, draw

CPU = torch.device("cpu")


def _area(shape):
    steps = torch.linspace(-1.5, 1.5, 601)
    y, x = torch.meshgrid(steps, steps, indexing="ij")
    return shape(x, y).float().mean().item() * 9


def test_shapes_have_the_area_they_should():
    assert _area(SHAPES["hexagon"]) == pytest.approx(1.5 * math.sqrt(3), rel=0.01)
    assert _area(cup_body) == pytest.approx(1.3 * 1.5, rel=0.01)
    assert _area(SHAPES["cup"]) == pytest.approx(1.95 + math.pi * (0.55 ** 2 - 0.3 ** 2) / 2, rel=0.01)


@pytest.mark.parametrize("shape", SHAPES)
def test_drawn_center_is_the_center_of_mass_and_the_shape_is_whole(shape):
    images, mass, body = draw(shape, 30, (40, 60), 128, seed=1, device=CPU)
    assert images.shape == (30, 3, 128, 128)
    for image, center in zip(images, mass):
        on = (image != image[:, :1, :1]).any(dim=0)
        assert not on[0].any() and not on[-1].any() and not on[:, 0].any() and not on[:, -1].any()
        ys, xs = on.nonzero(as_tuple=True)
        assert torch.allclose(center, torch.stack([xs.float().mean(), ys.float().mean()]))
    apart = (mass - body).norm(dim=1)
    assert (apart > 2).all() if shape == "cup" else (apart == 0).all()  # the handle pulls the center along


def test_same_seed_same_images():
    assert torch.equal(draw("cup", 3, (40, 60), 128, 1, CPU)[0], draw("cup", 3, (40, 60), 128, 1, CPU)[0])
    assert not torch.equal(draw("cup", 3, (40, 60), 128, 1, CPU)[0], draw("cup", 3, (40, 60), 128, 2, CPU)[0])
