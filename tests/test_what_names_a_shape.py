import math

import pytest
import torch

from data.annotations import ShapeType
from scripts.classical_finder import name_of
from scripts.what_names_a_shape import ROUGH, TESTS, TURNS, bumpy_square, draw, flip, rough_circle


def _areas_and_names(test, step, side=60):
    _, masks = draw(test, step / 100, side, 5, seed=1)
    return masks.flatten(1).sum(dim=1).float() / side ** 2, [name_of(m.numpy().astype("uint8")) for m in masks]


@pytest.mark.parametrize("test, first, last", [
    ("rounded", ShapeType.RECTANGLE, ShapeType.CIRCLE), ("widened", ShapeType.TRIANGLE, ShapeType.RECTANGLE)])
def test_from_one_shape_to_another_at_the_same_area(test, first, last):
    for step in TESTS[test][0]:
        areas, names = _areas_and_names(test, step)
        assert areas.tolist() == pytest.approx([1] * 5, abs=0.02)
        if step in (0, 100):
            assert names == [first if step == 0 else last] * 5


@pytest.mark.parametrize("test", ["hole_square", "hole_circle", "hole_triangle"])
def test_a_hole_takes_the_square_of_its_width(test):
    for step in (0, 30, 60, 90):
        assert _areas_and_names(test, step)[0].tolist() == pytest.approx([1 - (step / 100) ** 2] * 5, abs=0.02)


def test_corners_and_edges_cost_the_same_so_the_rule_cannot_tell_them_apart():
    for step in TESTS["erased_corners"][0]:
        corners, edges = _areas_and_names("erased_corners", step, 80), _areas_and_names("erased_edges", step, 80)
        assert corners[0].tolist() == pytest.approx([1 - (step / 100) ** 2] * 5, abs=0.02)
        assert corners[0].tolist() == pytest.approx(edges[0].tolist(), abs=0.02)
        assert corners[1] == edges[1]


def test_every_step_shows_the_same_places_and_colors():
    a, on_a = draw("rounded", 0, 40, 4, seed=1)
    b, on_b = draw("hole_circle", 0.5, 40, 4, seed=1)
    both = on_a & on_b
    assert both.flatten(1).any(dim=1).all()
    assert torch.equal(a.movedim(1, -1)[both], b.movedim(1, -1)[both])
    assert torch.equal(a[:, :, 0, 0], b[:, :, 0, 0])


def test_an_ellipse_is_turned_and_keeps_its_area_and_the_rule_calls_it_a_circle():
    for step in TURNS:
        areas, names = _areas_and_names("turned_ellipse_3", step)
        assert areas.tolist() == pytest.approx([1] * 5, abs=0.02)
        assert names == [ShapeType.CIRCLE] * 5
        _, masks = draw("turned_ellipse_3", step / 100, 60, 5, seed=1)
        for mask in masks:
            y, x = (c.float() - c.float().mean() for c in mask.nonzero(as_tuple=True))
            turned = math.degrees(0.5 * math.atan2(2 * (x * y).mean(), (x * x - y * y).mean()))
            assert min(abs(turned) % 90, 90 - abs(turned) % 90) == pytest.approx(step, abs=1.5)


def _fine(test, height):
    """The form on a fine grid, 1,000 points to the side of a square with the same area."""
    y, x = torch.meshgrid(*[torch.linspace(-1, 1, 2001)] * 2, indexing="ij")
    return x, y, TESTS[test][1](x, y, height)


@pytest.mark.parametrize("test", ["circle_steps", "circle_cogs", "circle_teeth", "circle_bumps",
                                  "square_bumps", "square_bumps_corners"])
def test_a_rough_edge_keeps_the_area_and_the_form(test):
    for step in ROUGH:
        x, y, on = _fine(test, step / 100)
        assert on.float().mean().item() * 4 == pytest.approx(1, abs=0.005)
        smooth = _fine("rounded", 1.0 if test.startswith("circle") else 0.0)[2]
        # Nothing strays further from the smooth form than the edge is high. Corners stick out diagonally.
        rough = torch.maximum(x.abs(), y.abs())[on != smooth] if "square" in test else torch.hypot(x, y)[on != smooth]
        middle = 0.5 if "square" in test else 1 / math.sqrt(math.pi)
        assert step == 0 or (rough - middle).abs().max() <= 1.1 * step / 100


def test_cogs_teeth_and_bumps_are_as_many_and_cogs_and_teeth_stray_as_much():
    turn = torch.linspace(-3.14, 3.14, 5001)[:, None]
    far = torch.linspace(0.3, 0.9, 1201)
    edges = {edge: (far * rough_circle(far * turn.cos(), far * turn.sin(), 0.1, edge)).amax(dim=1)
             for edge in ("cogs", "teeth", "bumps")}
    assert edges["cogs"].std() == pytest.approx(edges["teeth"].std().item(), rel=0.02)
    for edge in edges.values():
        out = edge > edge.min() + 0.02
        assert int((out[1:] & ~out[:-1]).sum()) == 18


def test_only_the_ends_of_the_edges_differ_between_the_two_bumpy_squares():
    y, x = torch.meshgrid(*[torch.linspace(-1, 1, 1001)] * 2, indexing="ij")
    differs = bumpy_square(x, y, 0.08, corners=False) != bumpy_square(x, y, 0.08, corners=True)
    assert differs.any() and torch.minimum(x.abs(), y.abs())[differs].min() >= 0.3


def test_flip_is_read_off_a_straight_line_between_the_steps():
    assert flip((0, 10, 20), (1.0, 0.75, 0.25)) == pytest.approx(15)
    assert flip((0, 10, 20), (0.0, 0.0, 1.0), level=0.1) == pytest.approx(11)
    assert flip((0, 10, 20), (1.0, 1.0, 0.9)) is None
