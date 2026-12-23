"""Report 1: two ways to say where something is, as two coordinates or as a map.

Every image, feature map, number and output here is real, written by ``export_coordinates_vs_map.py``.
See ``animations/README.md`` for how to render this.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
from manim import (
    AnimationGroup,
    FadeIn,
    FadeOut,
    LaggedStart,
    ValueTracker,
    always_redraw,
    linear,
)

from animations.plates import (
    INK,
    MUTED,
    UNKNOWN,
    Drawn,
    Explainer,
    Laid,
    Layer,
    Panel,
    Picture,
    View,
    cross,
    facing,
    heat,
    marker,
    plate_size,
    put,
    spread,
    text,
)

D = np.load(Path(__file__).parents[1] / "docs/reports/data/01_activations.npz")
SHAPE = "circle"  # what is in D["image"]
# the last three mean the same as in report 2's animation: the simple map network, the deeper one, and feature maps
COORDS, MAP, DEEPER, MAPS = "#d95fb5", "#f47230", "#00b894", "#5aa9e6"
LEFT_PANEL, RIGHT_PANEL = (-3.5, 0.5, 5.8), (3.5, 0.5, 5.8)  # (x, y, side)
WIDE = 13.2  # width of the unrolled list on screen
TURN, TILT = 38.0, 17.0  # steeper than in report 2, to fill the frame with a shorter network
GRID, STRIP = (-3.6, 1.1, 4.6), -1.75  # where the 16x16 map sits before it is unrolled, and the height of its list
TILE = (-3.8, 0.6, 5.2)  # where one unit's weights are shown
ZOOM = 3.0  # how far the landscape is zoomed in around its peak
ADDS, SUBTRACTS, DARKEST = "#ffd84d", "#9b7bff", (12, 15, 19)  # positive weights, negative weights, gaps between tiles
COVERED = D["cells"] > 0.5  # cells of the 16x16 grid that mostly look at the circle
CIRCLE = tuple(int(v) for v in D["image"][int(D["center"][1]), int(D["center"][0])])
BACK = tuple(int(v) for v in D["image"][0, 0])
CIRCLE_HEX = "#{:02x}{:02x}{:02x}".format(*CIRCLE)
SIZES = ("20-40", "40-64", "64-96", "96-128")
# layer sizes of each network, and which of the exported channels goes in front of its stack
NETS = {
    "coordinates": ((256, 128, 64, 32, 16), (0, 0, 0, 0, 5)),
    "map": ((256, 128, 64, 32, 16, 8, 4, 8, 16, 32, 64, 64), (0,) * 12),
}


def build(view: View, net: str) -> list[Layer]:
    sizes, fronts = NETS[net]
    maps = [[D["image"]]]
    for i, front in list(enumerate(fronts))[1:5 if net == "coordinates" else 11]:
        layer = [heat(m, MAPS, m[1:-1, 1:-1].max()) for m in D[f"{net}_layer{i}"]]
        maps.append(layer[:front] + layer[front + 1:] + [layer[front]])
    names = [f"{n}×{n}" for n in sizes]
    if net == "map":
        maps.append([heat(D["map_heatmap"], MAP)])
        names[-1] = "output"
    return [Layer(view, *args) for args in zip(maps, spread(sizes, TURN), map(plate_size, sizes), names)]


class TwoWays(Explainer):
    """The task, and the two kinds of answer."""

    def construct(self) -> None:
        image = Panel(D["image"], (0, *LEFT_PANEL[1:2]), LEFT_PANEL[2])
        x, y = D["center"]
        truth = cross(image, (x, y))
        self.add(image, *truth)
        self.show(image, run_time=0.5)
        self.say("Where is the center of this shape?")
        self.hold(1.5)
        self.show(truth, run_time=0.4)
        self.hold(1.1)

        self.say("One way to answer is two numbers.", parts={"two numbers": COORDS})
        reach = ValueTracker(0)

        def rulers(m: Drawn) -> None:
            t = reach.get_value()
            m.set_segments(image.spot([0, x], [y, 0]), image.spot([x * t, x], [y, y * t]))
        lines = Drawn(rulers, COORDS, 5, z=10, shown=1)
        self.play(image.pose.animate.to(plain=LEFT_PANEL), run_time=0.8)
        self.add(lines)
        numbers = [text(f"{n} = {v:.0f}", 80, COORDS).move_to([3.5, h, 0])
                   for n, v, h in (("x", x, 1.3), ("y", y, -0.3))]
        self.play(reach.animate.set_value(1), LaggedStart(*map(FadeIn, numbers), lag_ratio=0.5), run_time=1)
        self.hold(1.4)

        self.say("Another is a small picture that is brightest there.", parts={"a small picture": MAP})
        target = Panel(heat(D["target"], MAP), RIGHT_PANEL[:2], RIGHT_PANEL[2])
        rim = target.frame()
        self.add(target, rim)
        self.play(*map(FadeOut, numbers), *self.fade(0, lines), run_time=0.4)
        self.show(target, rim, run_time=0.6)
        self.hold(1.7)
        self.hide(target, rim, truth, run_time=0.4)


class Shrink(Explainer):
    """The coordinate network's layers, ending face to face with one 16x16 map."""

    def construct(self) -> None:
        view = View(0, 0, (0, 0, 0), 1)
        view.pose.to(**facing(*LEFT_PANEL))
        net = build(view, "coordinates")
        for layer in net:
            self.add(*layer.parts)
        net[0].front.shown.set_value(1)
        net[0].front.filled.set_value(1)
        self.say("A network that answers in numbers first shrinks the image.", parts={"in numbers": COORDS})
        end = net[-1].x.get_value()
        self.play(view.pose.animate.to(plain=(TURN, TILT, 0), center=(end * 0.47, 0.5, 0), width=14.6), run_time=1.3)
        self.play(*self.fade(1, net[0]), run_time=0.2)
        self.play(self.flow(net[1:], 1.9))
        self.hold(0.3)
        self.play(*self.fade(0, net[:-1], net[-1].label, net[-1].rims, net[-1].plates[:-1], run_time=0.8),
                  view.pose.animate(run_time=1.1).to(**facing(*GRID, plate_size(16))))


def signed(values: np.ndarray, top: float | None = None) -> np.ndarray:
    """Weights as colors: yellow where they add, violet where they subtract, dark at zero."""
    top = top or float(abs(values).max())
    return np.where(values[..., None] > 0, heat(values, ADDS, top), heat(-values, SUBTRACTS, top)).astype(np.uint8)


def signs(s: str) -> str:
    """A real minus sign instead of a hyphen."""
    return s.replace("-", "\u2212")


def painted() -> np.ndarray:
    """The 16x16 grid, each cell in the color of what it mostly looks at."""
    return np.where(COVERED[..., None], CIRCLE, BACK).astype(np.uint8)


def stripes() -> np.ndarray:
    """The whole list as 128 lines, one per map: bright where the number is high, in the circle's color or not."""
    numbers = D["list"].astype(float)
    level = np.clip(numbers / np.maximum(np.percentile(numbers, 99, axis=1, keepdims=True), 1e-6), 0, 1)[..., None]
    circle = np.array(CIRCLE) * (0.35 + 0.65 * level)
    return np.where(COVERED.ravel()[None, :, None], circle, np.array(BACK) * (0.35 + 0.65 * level)).astype(np.uint8)


class Unroll(Explainer):
    """One map becomes a list, row by row, and the circle in it falls apart."""

    def construct(self) -> None:
        x, y, side = GRID
        front = D["list"][D["shown_map"]].reshape(16, 16)
        values = Panel(heat(front, MAPS), (x, y), side, shown=1)
        # cell c of the grid is centered on pixel 16c, so the picture starts half a cell before the image does
        image = Panel(D["image"], (-x, y), side, (120, 120), 256)

        def cell_lines(m: Drawn) -> None:
            at = np.arange(-8, 249, 16)
            m.set_segments(np.concatenate([image.spot(at, -8), image.spot(-8, at)]),
                           np.concatenate([image.spot(at, 248), image.spot(248, at)]))
        over_image = Drawn(cell_lines, "#ffffff", 0.8, z=2)
        cell = side / 16
        colors = painted()
        ghost = Panel((colors * 0.45 + np.array(UNKNOWN) * 0.55).astype(np.uint8), (x, y), side, z=1)
        whole_grid = Panel(colors, (x, y), side, z=2)
        lines = values.grid(color="#3a4552", width=1)
        lines.set_z_index(3)
        notes = [text(s, 26, MUTED).move_to([at, y + side / 2 + 0.28, 0])
                 for s, at in (("one of the 128 maps, 16×16 numbers", x), ("the image", -x))]
        self.add(values, image, over_image, ghost, whole_grid, lines)
        self.play(*self.fade(1, lines, image), *map(FadeIn, notes), run_time=0.4)
        self.say("One of the 128 maps. It lights up where the circle is.")
        self.hold(3)
        self.say("Color each cell by what it looks at: circle or background.", parts={"circle": CIRCLE_HEX})
        self.play(*self.fade(1, over_image), run_time=0.5)
        self.play(*self.fade(1, whole_grid), run_time=0.8)
        self.hold(2.2)

        rows = [Picture(colors[r:r + 1], (x, y + (7.5 - r) * cell), (side, cell), shown=1, z=4) for r in range(16)]
        ghost.shown.set_value(1)
        self.add(*rows)
        self.remove(whole_grid, values)
        self.say("Now lay the rows end to end, as one long list.")

        def home(r: int, zoom: float = 1, middle: float = 8) -> tuple[tuple[float, float], tuple[float, float]]:
            """Where row r goes in the list, which can be zoomed in around one place."""
            wide = WIDE / 16 * zoom
            return ((r + 0.5 - middle) * wide, STRIP), (wide, 0.42)
        busy = [r for r in range(16) if COVERED[r].any()]
        self.play(LaggedStart(*(rows[r].go(*home(r)) for r in range(busy[0])), lag_ratio=0.5, run_time=1.8))
        for r in busy:  # slowly where the circle is
            self.play(rows[r].go(*home(r)), run_time=0.75)
            self.hold(0.15)
        self.play(LaggedStart(*(rows[r].go(*home(r)) for r in range(busy[-1] + 1, 16)), lag_ratio=0.5, run_time=1.2))

        def around(r: int, first: int, last: int, zoom: float = 1, middle: float = 8) -> np.ndarray:
            """Corners of some cells of row r, in the list."""
            (left, height), (wide, tall) = home(r, zoom, middle)
            a, b = (left - wide / 2 + c * wide / 16 for c in (first, last + 1))
            return np.array([[a, height + tall / 2 + 0.05, 0], [b, height + tall / 2 + 0.05, 0],
                             [b, height - tall / 2 - 0.05, 0], [a, height - tall / 2 - 0.05, 0]])
        dashes = []
        for r in busy:
            cols = np.flatnonzero(COVERED[r])
            dashes.append(Drawn(lambda m, r=r, a=cols[0], b=cols[-1]: m.set_loop(around(r, a, b)), INK, 3, z=6))
        self.add(*dashes)
        count = {4: "four", 5: "five", 6: "six"}[len(busy)]
        self.say(f"The round circle is now {count} separate dashes.", parts={"circle": CIRCLE_HEX})
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, d)) for d in dashes), lag_ratio=0.3, run_time=1))
        self.hold(2.6)

        # two cells that touch in the grid, and where they are in the list
        r, c = busy[2], int(np.flatnonzero(COVERED[busy[2]])[2])
        zoom, middle = 3.6, r + 1.0
        self.say("Two cells that touched are now 16 places apart.")
        self.play(*self.fade(0, dashes, run_time=0.2), *(row.go(*home(i, zoom, middle)) for i, row in enumerate(rows)),
                  run_time=1)
        both = (r, "#ff5a5f"), (r + 1, "#ffd84d")
        pair = [Drawn(lambda m, r=q: m.set_loop(ghost.corners((r, r), (c, c))), color, 3, fill=1, z=6)
                for q, color in both]
        apart = [Drawn(lambda m, r=q: m.set_loop(around(r, c, c, zoom, middle)), color, 0, fill=1, z=6)
                 for q, color in both]
        a, b = (around(q, c, c, zoom, middle)[2:].mean(axis=0) + [0, -0.13, 0] for q, _ in both)
        ruler = Drawn(lambda m: m.set_segments(np.array([a, a - [0, 0.09, 0], b - [0, 0.09, 0]]),
                                               np.array([b, a + [0, 0.09, 0], b + [0, 0.09, 0]])), INK, 3, z=6)
        distance = put(text("16 places apart", 30, INK), (a[0] + b[0]) / 2, a[1] - 0.45)
        self.add(*pair, *apart, ruler)
        self.play(*self.fade(1, pair), run_time=0.4)
        self.hold(0.8)
        self.play(*self.fade(1, apart), run_time=0.4)
        self.play(*self.fade(1, ruler), FadeIn(distance), run_time=0.4)
        self.hold(2.6)
        self.play(FadeOut(distance), run_time=0.2)
        self.play(*self.fade(0, pair, apart, ruler, over_image, image, ghost, lines, run_time=0.4),
                  *(FadeOut(n, run_time=0.4) for n in notes),
                  *(row.go(*home(i)) for i, row in enumerate(rows)), run_time=0.9)


class Stripes(Explainer):
    """All 128 maps, unrolled."""

    def construct(self) -> None:
        middle, high, line = 0.5, 5.6, int(D["shown_map"])
        strip = Picture(painted().reshape(1, 256, 3), (0, STRIP), (WIDE, 0.42), shown=1, z=3)
        full = Picture(stripes(), (0, middle), (WIDE, high), z=2)
        self.add(full, strip)
        self.say("The other 127 maps are unrolled in the same way.")
        self.play(strip.go((0, middle + high / 2 - (line + 0.5) * high / 128), (WIDE, high / 128)), run_time=1)
        self.show(full, run_time=1)
        self.hide(strip, run_time=0.2)
        self.hold(1.4)
        self.say("Together: one list of 32,768 numbers, drawn here as 128 lines.")
        self.hold(3.2)
        self.say("The circle is now stripes. Nothing says which cells touched.", parts={"circle": CIRCLE_HEX})
        self.hold(3.6)
        self.play(full.go((0, 3.2), (WIDE, 1.1)), run_time=0.8)


class OneUnit(Explainer):
    """What one unit of a dense layer does: a weight for every number, and one sum."""

    def construct(self) -> None:
        full = Picture(stripes(), (0, 3.2), (WIDE, 1.1), shown=1, z=2)
        node = np.array([0, -0.4, 0])
        turn = np.linspace(0, 2 * np.pi, 49)
        ring = np.stack([np.cos(turn), np.sin(turn), 0 * turn], axis=1)
        fan = Drawn(lambda m: m.set_loop(np.array([[-WIDE / 2, 2.6, 0], [WIDE / 2, 2.6, 0], node])), INK, 1, fill=0.12)
        unit = Drawn(lambda m: m.set_points_as_corners(node + 0.75 * ring), INK, 4, fill=0.0, z=3)
        inside = Drawn(lambda m: m.set_points_as_corners(node + 0.75 * ring), "#2b343e", 0, fill=1, z=2)
        name = text("one unit", 27).move_to(node).set_z_index(4)
        self.add(full, fan, inside, unit)
        self.say("Next comes a dense layer. Each of its units reads the whole list.", parts={"dense layer": ADDS})
        self.play(*self.fade(1, fan, inside, unit), FadeIn(name), run_time=0.7)
        self.hold(3)

        # five of its pairs, from the middle of the circle in the map that was unrolled
        line, u = int(D["shown_map"]), D["unit_weights"].astype(float)
        r = [q for q in range(16) if COVERED[q].any()][2]
        cols = np.flatnonzero(COVERED[r])[:5]
        numbers = D["list"][line].reshape(16, 16)[r, cols].astype(float)
        weights = u[line, r, cols]
        xs = np.linspace(-3.5, 2.9, len(cols))
        height = 3.75 - (line + 0.5) * 1.1 / 128  # of this map's line in the list
        spots = np.array([[(16 * r + c + 0.5) / 256 * WIDE - WIDE / 2, height, 0] for c in cols])
        below = np.array([[q, 2.15, 0] for q in xs])
        leads = Drawn(lambda m: m.set_segments(spots, below), CIRCLE_HEX, 1.5, z=5)

        table: list[list[Any]] = []
        for y, title, size, words in (
                (1.6, "number", 36, [(f"{v:.1f}", CIRCLE_HEX) for v in numbers]),
                (0.85, "× its weight", 32, [(f"{w:+.3f}", ADDS if w > 0 else SUBTRACTS) for w in weights]),
                (0.05, "= product", 32, [(f"{v * w:+.2f}", INK) for v, w in zip(numbers, weights)])):
            table.append([put(text(title, 28, MUTED), -5.7, y),
                          *(put(text(signs(word), size, color), x, y) for (word, color), x in zip(words, xs))])
        rest = [put(text("…", 40, MUTED), 4.2, 0.9), put(text("and 32,763", 26, MUTED), 5.6, 1.05),
                put(text("more", 26, MUTED), 5.6, 0.65)]
        self.say("It has its own weight for each of the 32,768 numbers.")
        self.add(leads)
        self.play(*self.fade(0, fan, unit, inside), FadeOut(name), run_time=0.4)
        self.play(*self.fade(1, leads), *map(FadeIn, table[0]), run_time=0.6)
        self.hold(0.5)
        self.play(*map(FadeIn, [*table[1], *rest]), run_time=0.6)
        self.hold(2.2)
        self.say("Multiply every pair, and add everything up.")
        self.play(LaggedStart(*map(FadeIn, table[2]), lag_ratio=0.2, run_time=1))
        plus, less, bias = D["unit_sum"]
        scale, left = 8.2 / plus, -3.0
        grown = [ValueTracker(0), ValueTracker(0)]

        def bar(m: Drawn, start: float, size: float, y: float, k: int) -> None:
            a, b = left + start * scale, left + (start + size * max(grown[k].get_value(), 0.001)) * scale
            m.set_loop(np.array([[a, y + 0.2, 0], [b, y + 0.2, 0], [b, y - 0.2, 0], [a, y - 0.2, 0]]))
        up = Drawn(lambda m: bar(m, 0, plus, -0.8, 0), ADDS, 0, fill=1, shown=1)
        down = Drawn(lambda m: bar(m, plus, less, -1.4, 1), SUBTRACTS, 0, fill=1, shown=1)
        sums = [put(text(f"all that adds: +{plus:.0f}", 25, ADDS), -5.0, -0.88),
                put(text(signs(f"all that subtracts: {less:.0f}"), 25, SUBTRACTS), -5.0, -1.48)]
        self.add(up, down)
        self.play(FadeIn(sums[0]), grown[0].animate.set_value(1), run_time=0.9)
        self.play(FadeIn(sums[1]), grown[1].animate.set_value(1), run_time=0.9)
        self.hold(0.6)
        total = plus + less + bias
        end = left + total * scale
        drop = Drawn(lambda m: m.set_segments(np.array([[end, -1.2, 0]]), np.array([[end, -1.95, 0]])), INK, 2)
        number = float(D["numbers"][D["unit"]])
        result = put(text(f"{total:.0f}", 44, INK), end, -2.4)
        after = [put(text("rescaled with the others:", 26, MUTED), end + 2.6, -2.36),
                 put(text(f"{number:.1f}", 44, INK), end + 5.0, -2.4)]
        self.add(drop)
        self.say("What is left is one new number.")
        self.play(*self.fade(1, drop), FadeIn(result), run_time=0.4)
        self.play(*map(FadeIn, after), run_time=0.4)
        self.hold(2.6)


class WhatItLooksFor(Explainer):
    """The unit's weights as a picture, and its answer as the circle moves."""

    def construct(self) -> None:
        unit = int(D["unit"])
        tile = Panel(signed(D["folded"][unit]), TILE[:2], TILE[2])
        title = text("its weights, added up over the 128 maps", 24, MUTED).move_to([TILE[0], 3.5, 0])
        legend = [put(text("adds", 28, ADDS), TILE[0] - 1.2, -2.5),
                  put(text("subtracts", 28, SUBTRACTS), TILE[0] + 1.0, -2.5)]
        edge = tile.frame()
        # the same circle at other places, and what the unit makes of it
        lefts, middles, answers = D["slide_left"], D["slide_center"], D["slide_numbers"]
        mask = np.abs(D["image"].astype(int) - BACK).sum(axis=2) > 30
        rows, cols = np.nonzero(mask)
        top, first = rows.min(), cols.min()
        shape = mask[top:rows.max() + 1, first:cols.max() + 1]
        at = ValueTracker(first)
        x, y, side = 2.9, 1.75, 3.7
        image = Panel(D["image"], (x, y), side)

        def place(_: Any) -> None:
            left = int(round(at.get_value()))
            cells = np.empty_like(D["image"])
            cells[:] = BACK
            cells[top:top + shape.shape[0], left:left + shape.shape[1]][shape] = CIRCLE
            image.cells = cells
        low, high, most = -2.45, -0.85, 1.8

        def spot(center: Any, number: Any) -> np.ndarray:
            center, number = np.broadcast_arrays(np.asarray(center, float), np.asarray(number, float))
            up = low + number / most * (high - low)
            return np.stack([x - side / 2 + center / 256 * side, up, 0 * center], axis=-1)

        def middle() -> float:
            return float(np.interp(at.get_value(), lefts, middles))

        def now() -> float:
            return float(np.interp(at.get_value(), lefts, answers))
        seen = [at.get_value(), at.get_value()]  # how far to the left and right the circle has been

        def trace(m: Drawn) -> None:
            seen[0], seen[1] = min(seen[0], at.get_value()), max(seen[1], at.get_value())
            past = np.unique([seen[0], *lefts[(lefts > seen[0]) & (lefts < seen[1])], seen[1]])
            if len(past) < 2:
                m.clear_points()
                return
            m.set_points_as_corners(spot(np.interp(past, lefts, middles), np.interp(past, lefts, answers)))
        axis = Drawn(lambda m: m.set_segments(spot(0, 0)[None], spot(256, 0)[None]), MUTED, 2)
        curve = Drawn(trace, ADDS, 5, z=5, shown=1)
        stem = Drawn(lambda m: m.set_segments(image.spot(middle(), 256)[None], spot(middle(), now())[None]),
                     "#5d6875", 2, z=4)
        turn = np.linspace(0, 2 * np.pi, 33)
        small = 0.1 * np.stack([np.cos(turn), np.sin(turn), 0 * turn], axis=1)
        dot = Drawn(lambda m: m.set_points_as_corners(spot(middle(), now()) + small), ADDS, 0, fill=1, z=6)
        label = put(text("its number", 26, MUTED), 5.9, 2.2)
        reading = always_redraw(lambda: put(text(f"{now():.1f}", 54, ADDS), 5.9, 1.4))
        around = np.stack([np.cos(turn), np.sin(turn)]) * [[shape.shape[1] / 2], [shape.shape[0] / 2]]

        def outline(m: Drawn) -> None:
            """Where the circle is on the grid of weights: cell c is centered on pixel 16c."""
            px = at.get_value() + shape.shape[1] / 2 + around[0], top + shape.shape[0] / 2 + around[1]
            m.set_points_as_corners(tile.spot(px[0] / 16 + 0.5, px[1] / 16 + 0.5))
        ring = Drawn(outline, CIRCLE_HEX, 6, z=6)
        self.add(tile, edge, image, ring)
        self.say("Folded back into the grid, its weights show what it looks for.")
        self.play(*self.fade(1, tile, edge, image), FadeIn(title), run_time=0.6)
        self.hold(2.8)
        self.say("This unit adds what is on the left, and subtracts on the right.",
                 parts={"adds": ADDS, "subtracts": SUBTRACTS})
        self.play(*map(FadeIn, legend), run_time=0.4)
        self.hold(1.2)
        self.play(*self.fade(1, ring), run_time=0.4)
        self.hold(1.8)
        self.say("Move the circle, and the same unit gives another number.")
        self.add(axis, stem, dot)
        self.play(*self.fade(1, axis, stem, dot), FadeIn(label), FadeIn(reading), run_time=0.5)
        at.add_updater(place)
        self.add(at, curve)
        self.play(at.animate.set_value(0), run_time=1.2)
        self.play(at.animate(rate_func=linear).set_value(lefts[-1]), run_time=5)
        at.clear_updaters()
        self.say("A circle on the left: it answers. On the right: silence.")
        self.hold(3.2)


class AllUnits(Explainer):
    """The weights of all 256 units."""

    def construct(self) -> None:
        folded, unit = D["folded"].astype(float), int(D["unit"])
        wall = np.full((16 * 17 + 1, 16 * 17 + 1, 3), DARKEST, np.uint8)
        for i, weights in enumerate(folded):
            r, c = i // 16 * 17 + 1, i % 16 * 17 + 1
            wall[r:r + 16, c:c + 16] = signed(weights)
        row, col = unit // 16 * 17 + 9, unit % 16 * 17 + 9
        panel = Panel(wall, TILE[:2], TILE[2], (col, row), 16, shown=1)
        mark = Drawn(lambda m: m.set_loop(panel.corners((row - 8, row + 7), (col - 8, col + 7))), INK, 4, z=5, shown=1)
        self.add(panel, mark)
        self.say("The layer has 256 units like this one, each with its own weights.")
        n = len(wall)
        self.play(panel.pose.animate.to(plain=(-3.35, 0.5, 6.7), center=(n / 2, n / 2, 0), width=n), run_time=1.8)
        lines = [put(text(s, size, color), 3.75, y) for s, size, color, y in (
            ("256 units", 44, INK, 2.3), ("× 32,768 weights each", 34, INK, 1.4),
            (f"= {folded.shape[0] * 32768:,}", 50, ADDS, 0.2),
            (f"{100 * folded.shape[0] * 32768 / D['parameters'][1, 0]:.0f}% of the whole network", 30, MUTED, -0.6))]
        self.play(LaggedStart(*map(FadeIn, lines), lag_ratio=0.5, run_time=1.8))
        self.hold(1.6)
        self.say("Few are as easy to read as the one we picked.")
        self.hold(3.2)
        self.say("Out come 256 new numbers, one from each unit.")
        self.hold(3)


class RunningTotal(Explainer):
    """x as a running total of 256 pushes, the largest first."""

    def construct(self) -> None:
        x, y, side = -4.15, 0.55, 5.5
        image = Panel(D["image"], (x, y), side, shown=1)
        start, pushes = D["start"].astype(float), D["pushes"].astype(float)
        order = np.argsort(-abs(pushes[0]))
        now = [ValueTracker(start[0]), ValueTracker(start[1])]

        def ruler(m: Drawn, axis: int) -> None:
            v = now[axis].get_value()
            a, b = image.spot([v, v], [0, 256]) if axis == 0 else image.spot([0, 256], [v, v])
            m.set_segments(a[None], b[None])
        lines = [Drawn(lambda m, axis=axis: ruler(m, axis), COORDS, 5, z=6) for axis in (0, 1)]
        self.add(image, *lines)
        heads = [put(text(s, 24, MUTED), at, 3.55) for s, at in (("its push, px", 3.35), ("x is now", 5.75))]
        top, step = 3.0, 0.62
        first = [put(text("start: the network's average answer", 24, MUTED), 1.85, top),
                 put(text(f"{start[0]:.1f}", 34, COORDS), 5.75, top)]
        note = put(text("each push is measured against that unit's own average", 21, MUTED), x, -2.6)
        self.say("x is a running total. It starts in the middle of the image.", parts={"[0:1]": COORDS})
        self.play(*self.fade(1, lines[0]), *map(FadeIn, [*heads, *first]), run_time=0.6)
        self.hold(2.8)

        self.say("Each unit pushes it left or right. The largest push first.")
        self.play(FadeIn(note), run_time=0.2)
        total = start[0]
        shown = 5
        jump = [0.0, 0.0]  # where the latest push started and ended

        def arrow(m: Drawn) -> None:
            a, b = image.spot(jump[0], 40), image.spot(now[0].get_value(), 40)
            if abs(b[0] - a[0]) < 0.02:
                m.clear_points()
                return
            tip = min(0.14, abs(b[0] - a[0])) * np.sign(b[0] - a[0])
            m.set_segments(np.array([a, b, b]), np.array([b, b + [-tip, 0.12, 0], b + [-tip, -0.12, 0]]))
        push_line = Drawn(arrow, "#ffffff", 5, z=8, shown=1)
        self.add(push_line)
        for k, u in enumerate(order[:shown]):
            push, height = pushes[0, u], top - step * (k + 1)
            tile = Panel(signed(D["folded"][u]), (-0.55, height + 0.13), 0.52)
            words = [put(text(f"unit {u}", 28, INK), 0.95, height),
                     put(text(signs(f"{push:+.1f}"), 34, INK), 3.35, height)]
            self.add(tile)
            self.play(*self.fade(1, tile), *map(FadeIn, words), run_time=0.25)
            jump[0], total = total, total + push
            self.play(now[0].animate.set_value(total), run_time=0.6 if k < 3 else 0.4)
            self.play(FadeIn(put(text(f"{total:.1f}", 34, COORDS), 5.75, height)), run_time=0.15)
            self.hold(0.65 if k < 3 else 0.25)
        self.play(*self.fade(0, push_line), run_time=0.2)

        self.say("Then the 251 smaller ones.")
        height = top - step * (shown + 1)
        rest = order[shown:]
        path = total + np.concatenate([[0], np.cumsum(pushes[0, rest])])
        done = ValueTracker(0)

        def follow(_: Any) -> None:
            now[0].set_value(path[int(done.get_value() + 1e-6)])
        done.add_updater(follow)
        many = always_redraw(lambda: put(text(f"{int(done.get_value() + 1e-6)} more units", 28, INK), 0.95, height))
        so_far = always_redraw(lambda: put(text(signs(f"{now[0].get_value() - total:+.1f}"), 34, INK), 3.35, height))
        value = always_redraw(lambda: put(text(f"{now[0].get_value():.1f}", 34, COORDS), 5.75, height))
        self.add(done, many, so_far, value)
        self.play(done.animate(rate_func=linear).set_value(len(rest)), run_time=3)
        for m in (done, many, so_far, value):
            m.clear_updaters()
        guess, center = D["coordinates_guess"], D["center"]
        assert np.allclose(now[0].get_value(), guess[0], atol=0.01)
        ends = np.array([[[-0.8, height - 0.3, 0]], [[6.5, height - 0.3, 0]]])
        rule = Drawn(lambda m: m.set_segments(*ends), MUTED, 2)
        self.add(rule)
        answers = [put(text(f"x = {guess[0]:.0f}", 60, COORDS), 1.3, height - 1.25),
                   put(text(f"y = {guess[1]:.0f}", 60, COORDS), 4.9, height - 1.25)]
        self.say("Nothing was searched or picked. x is simply where the sum ends up.")
        self.play(*self.fade(1, rule), FadeIn(answers[0]), run_time=0.5)
        self.hold(3.2)

        self.say("y is a sum of the same 256 numbers, with other weights.", parts={"[0:1]": COORDS})
        order_y = np.argsort(-abs(pushes[1]))
        path_y = start[1] + np.concatenate([[0], np.cumsum(pushes[1, order_y])])
        done_y = ValueTracker(0)
        done_y.add_updater(lambda _: now[1].set_value(path_y[int(done_y.get_value() + 1e-6)]))
        self.play(*self.fade(1, lines[1]), run_time=0.3)
        self.add(done_y)
        self.play(done_y.animate(rate_func=lambda t: t ** 2).set_value(256), run_time=2.4)
        done_y.clear_updaters()
        assert np.allclose(now[1].get_value(), guess[1], atol=0.01)
        self.play(FadeIn(answers[1]), run_time=0.3)
        self.hold(0.6)
        dot, truth = marker(image, guess, COORDS, 0.08), cross(image, center, 0.12, width=4)
        self.add(*dot, *truth)
        off = np.linalg.norm(guess - center)
        self.say(f"The answer lands {off:.0f} px from the true center.", COORDS)
        self.play(*self.fade(1, dot, truth), *self.fade(0, lines), run_time=0.4)
        self.play(image.pose.animate.to(center=(*((center + guess) / 2), 0), width=90), run_time=1.2)
        self.hold(2.2)


class TheMap(Explainer):
    """The map network: shrink, grow back, and end up with a picture."""

    def construct(self) -> None:
        view = View(0, 0, (0, 0, 0), 1)
        view.pose.to(**facing(*LEFT_PANEL))
        net = build(view, "map")
        for layer in net:
            self.add(*layer.parts)
        net[0].front.filled.set_value(1)
        self.play(*self.fade(1, net[0].front), run_time=0.4)
        self.say("A network that answers with a map shrinks the image too,", parts={"with a map": MAP})
        end = net[-1].x.get_value()
        self.play(view.pose.animate.to(plain=(TURN, TILT, 0), center=(end * 0.47, 0.2, 0),
                                       width=end * np.cos(np.radians(TURN)) + 3.6), run_time=1.3)
        self.play(*self.fade(1, net[0]), run_time=0.2)
        self.play(self.flow(net[1:5], 1.9))
        self.say("then scales it back up into a picture.", MAP)
        self.play(self.flow(net[5:], 1.6))
        self.hold(0.8)
        self.play(*self.fade(0, net[:-1], net[-1].label, net[-1].rims, run_time=0.4),
                  view.pose.animate(run_time=1.2).to(**facing(*RIGHT_PANEL, plate_size(64))))


class Peak(Explainer):
    """The map laid out as a landscape over the image: one tall peak, and nothing elsewhere."""

    def construct(self) -> None:
        output = D["map_heatmap"].astype(float)
        row, col = np.unravel_index(output.argmax(), output.shape)
        middle = np.array([col, row]) * 4.0  # output cell c is centered on pixel 4c
        laid, zoom = ValueTracker(0), ValueTracker(1)  # from flat on the screen to lying down; closer to the peak
        grown = ValueTracker(0)

        def screen(px: Any, py: Any, up: Any = 0) -> np.ndarray:
            """Where a place in the image is on screen, ``up`` units above it."""
            px, py, up = np.broadcast_arrays(*(np.asarray(v, float) for v in (px, py, up)))
            t, k = laid.get_value(), zoom.get_value()
            wide = (5.8 + 2.6 * t) / 256 * k
            deep, lean = 5.8 / 256 * k * (1 - 0.58 * t), 1.5 / 256 * k * t
            z = (k - 1) / (ZOOM - 1)
            focus = np.array([128, 128]) * (1 - z) + middle * z
            dx, dy = px - focus[0], py - focus[1]
            return np.stack([dx * wide - dy * lean, 0.5 - 1.45 * t - dy * deep + up, 0 * dx], axis=-1)
        ground = Laid(D["image"], lambda: screen([0, 256, 0, 256], [0, 0, 256, 256]))
        self.add(ground)
        self.show(ground, run_time=0.4)
        self.say("The map network gives one number for every place in the image.", parts={"map network": MAP})
        self.hold(1)
        self.play(laid.animate.set_value(1), run_time=1.4)
        self.hold(0.5)
        tall = 3.3
        cells = [(r, c) for r, c in np.argwhere(output > 0.02)]

        def pillar(m: Drawn, r: int, c: int, face: int) -> None:
            """One face of the pillar over a cell: 0 the front, 1 the side, 2 the top."""
            h = output[r, c] * tall * grown.get_value()
            a, b, near, far = 4 * c - 1.9, 4 * c + 1.9, 4 * r + 1.9, 4 * r - 1.9
            corners = {0: ([a, b, b, a], [near] * 4, [0, 0, h, h]),
                       1: ([b, b, b, b], [near, far, far, near], [0, 0, h, h]),
                       2: ([a, b, b, a], [near, near, far, far], [h] * 4)}[face]
            m.set_loop(screen(*corners))
        faces = [Drawn(lambda m, r=r, c=c, f=f: pillar(m, r, c, f), color, 0, fill=1, z=5 + r + 0.1 * f, shown=1)
                 for r, c in cells for f, color in ((0, MAP), (1, "#a94c1c"), (2, "#ffb48c"))]
        self.add(*faces)
        self.say("Drawn as heights, almost everything is flat. There is one peak.")
        self.play(grown.animate.set_value(1), run_time=1.2)
        self.hold(2.2)
        self.say("Its answer is the highest one.", MAP)
        self.play(zoom.animate.set_value(ZOOM), run_time=1.5)
        labels = []
        for r, c in sorted(cells, key=lambda q: -output[tuple(q)])[:2]:
            best = (r, c) == (row, col)
            top = screen(4 * c, 4 * r, output[r, c] * tall)
            word = text(f"{output[r, c]:.2f}", 48 if best else 30, INK)
            labels.append(put(word, top[0] - (0 if best else 0.35), top[1] + 0.25).set_z_index(100))
        self.play(LaggedStart(*map(FadeIn, labels), lag_ratio=0.3, run_time=0.9))
        self.play(FadeIn(put(text("the highest", 32, MAP), labels[0].get_right()[0] + 1.45, labels[0].get_bottom()[1])
                         .set_z_index(100)), run_time=0.3)
        self.hold(3)


class AddOrFind(Explainer):
    """The two ways next to each other, and where they end up."""

    def construct(self) -> None:
        center, side = D["center"], 4.3
        shown: list[Any] = []
        for x, title, how, guess, color in (
                (-3.5, "ADDS UP", "x and y are sums of 256 pushes", D["coordinates_guess"], COORDS),
                (3.5, "LOOKS FOR THE PEAK", "the answer is the highest place on a map", D["map_prediction"], MAP)):
            panel = Panel(D["image"], (x, -0.05), side, center.tolist(), 90)
            off = np.linalg.norm(guess - center)
            words = [put(text(title, 44, color), x, 3.25), put(text(how, 25, MUTED), x, 2.6),
                     put(text(f"{off:.1f} px off", 34, INK), x, -2.75)]
            marks = [*marker(panel, guess, color, 0.08), *cross(panel, center, 0.12, width=4)]
            self.add(panel, *marks)
            shown.append(([panel, marks], words))
        self.say("One network adds up. The other looks for the peak.",
                 parts={"adds up": COORDS, "looks for the peak": MAP})
        for things, words in shown:
            self.play(*self.fade(1, things), *map(FadeIn, words), run_time=0.7)
            self.hold(0.8)
        self.hold(2.6)


class Typical(Explainer):
    """Two typical test images from each size group with both answers, all zoomed in to the same scale."""

    across = 80  # px of the image shown in each panel

    def construct(self) -> None:
        panels, marks = [], []
        for i in range(8):
            center = D["example_centers"][i]
            panel = Panel(D["example_pictures"][i], ((i % 4 - 1.5) * 3.3, 0.57 + (0.5 - i // 4) * 3.2), 3.05)
            panels.append(panel)
            marks.append([*marker(panel, D["example_coordinate_guesses"][i], COORDS, 0.1),
                          *marker(panel, D["example_map_guesses"][i], MAP, 0.1, z=22),
                          *cross(panel, center, 0.07, z=30, width=3)])
        self.add(*panels, *(m for group in marks for m in group))
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, p)) for p in panels), lag_ratio=0.1, run_time=0.8))
        self.say("Typical answers, zoomed in: coordinates, map, and the true center.",
                 parts={"coordinates": COORDS, "map": MAP}, size=32)
        half = self.across / 2
        self.play(*(p.pose.animate.to(center=(*np.clip(c, half, 256 - half), 0), width=self.across)
                    for p, c in zip(panels, D["example_centers"])), run_time=1)
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, m)) for m in marks), lag_ratio=0.15, run_time=1))
        self.hold(2.7)


class Misses(Explainer):
    """The misses of three networks of each kind on the report's test images, around the true center."""

    def construct(self) -> None:
        side, y, xs = 5.2, 0.05, (-4.05, 4.05)
        reach = ValueTracker(44)  # px from the middle of a target to its edge
        # the median miss of each network, averaged over the three of its kind, as in the report's table
        typical = D["medians"].mean(axis=2)  # setup, kind, size
        misses = D["misses"].astype(float)  # setup, kind, seed, size, image, (x, y)
        n = round(side * 135)
        targets = [Panel(np.zeros((n, n, 3), np.uint8), (x, y), side) for x in xs]
        self.add(*targets)

        def draw(setup: int, size: Any, colors: Sequence[str]) -> None:
            for k, target in enumerate(targets):
                target.cells = cloud(misses[setup, k][:, size], colors[k], n, reach.get_value())
                target.redraw()  # hold() shows a still frame, which does not run updaters

        def rings(target: Panel, distances: Sequence[int]) -> list[Any]:
            """Circles this many px from the middle; each shows while it is of a useful size."""
            turn, out = np.linspace(0, 2 * np.pi, 97), []
            for px in distances:
                def radius(px: int = px) -> float:
                    r = px / reach.get_value()
                    return r * side / 2 if 0.2 < r < 1 else 0

                def circle(m: Drawn, radius: Any = radius, at: Any = target.pose.points[0, :2]) -> None:
                    if not radius():
                        m.clear_points()
                        return
                    r = radius()
                    m.set_points_as_corners(np.stack([at[0] + r * np.cos(turn), at[1] + r * np.sin(turn), 0 * turn], 1))
                label = text(f"{px} px", 21, MUTED).set_z_index(4)
                label.shown = ValueTracker(0)

                def place(m: Any, radius: Any = radius, at: Any = target.pose.points[0, :2]) -> None:
                    m.move_to([at[0], at[1] - radius() + 0.17, 0]).set_opacity(m.shown.get_value() * bool(radius()))
                label.add_updater(place)
                place(label)
                out += [Drawn(circle, "#5d6875", 1.5, z=3), label]
            return out
        extras = [*rings(targets[0], (5, 20, 40)), *rings(targets[1], (2, 5, 20, 40)), *(t.frame() for t in targets)]
        middles = [m for target in targets for m in cross(target, (n / 2, n / 2), 0.1)]
        draw(0, 0, (COORDS, MAP))
        self.add(*extras, *middles)
        self.play(*self.fade(1, targets, extras, middles), run_time=0.5)
        self.say("Each dot is one answer, placed by how far off it was.")
        shown: list[Any] = []

        def label(setup: int, titles: Sequence[str], colors: Sequence[str], rest: list[Any]) -> None:
            nonlocal shown
            self.remove(*shown)
            shown = [*(text(title, 30, c).move_to([x, 3.35, 0]) for title, c, x in zip(titles, colors, xs)),
                     *(text(f"{count:,} parameters", 22, MUTED).move_to([x, 2.88, 0])
                       for count, x in zip(D["parameters"][setup], xs)), *rest]
            self.add(*shown)

        for s, size in enumerate(SIZES):
            draw(0, s, (COORDS, MAP))
            label(0, [f"{name}: typically {t[s]:.1f} px" for name, t in zip(("coordinates", "map"), typical[0])],
                  (COORDS, MAP),
                  [Panel(D["example_pictures"][2 * s], (0, y + 0.45), 2.3, shown=1),
                   text("shapes of", 24, MUTED).move_to([0, y - 1.05, 0]),
                   text(f"{size.replace('-', ' to ')} px", 28, INK).move_to([0, y - 1.45, 0])])
            if s < 3:
                self.hold(2.8)
        assert typical[0, 1, 3] < typical[0, 0, 3] < 1.5 * typical[0, 1, 3]
        self.say("On the largest shapes, the map keeps only a small lead.")
        self.hold(3.4)

        ranges = [f"{t.min():.1f} to {t.max():.1f}" for t in typical[1]]
        best = COORDS, DEEPER
        self.say("Now both at their best: trained longer, and with a deeper map.", parts={"deeper map": DEEPER})
        self.remove(*middles)  # they would cover the deeper map's cloud
        draw(1, slice(None), best)
        corners = [((s % 2 - 0.5) * 1.2, y + 0.45 + (0.5 - s // 2) * 1.2) for s in range(4)]
        label(1, [f"{name}: {r} px" for name, r in zip(("coordinates", "deeper map"), ranges)], best,
              [*(Panel(D["example_pictures"][2 * s], corner, 1.1, shown=1) for s, corner in enumerate(corners)),
               text("all sizes", 28, INK).move_to([0, y - 1.1, 0])])
        self.hold(3)
        zoom = ValueTracker(0)

        def closer(_: Any) -> None:
            reach.set_value(44 * (9 / 44) ** zoom.get_value())
            draw(1, slice(None), best)
        zoom.add_updater(closer)
        self.add(zoom)
        self.play(zoom.animate.set_value(1), run_time=1.2)
        zoom.clear_updaters()
        low, high = (f"{typical[1, 0].min():.0f} to {typical[1, 0].max():.0f}", ranges[1])
        self.say(f"Zoomed in: {low} px off, against {high}.")
        self.hold(3)


def cloud(points: np.ndarray, color: str, n: int, reach: float) -> np.ndarray:
    """An n x n picture of misses as small see-through dots, reaching ``reach`` px from its middle."""
    at = np.round((points.reshape(-1, 2) / reach + 1) / 2 * n).astype(int)
    at = at[((at > 3) & (at < n - 4)).all(axis=1)]
    count = np.zeros((n, n))
    np.add.at(count, (at[:, 1], at[:, 0]), 1)
    spread = np.zeros_like(count)
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            if dx * dx + dy * dy <= 10:
                spread += np.roll(count, (dy, dx), axis=(0, 1))
    cover = (1 - 0.72 ** spread)[..., None]
    low, high = np.array(UNKNOWN), np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)])
    return (low + (high - low) * cover).round().astype(np.uint8)


class Next(Explainer):
    """Large shapes are where the simple map slips and the deeper one does not: the subject of report 2."""

    def construct(self) -> None:
        y, side, xs = 0.2, 4.4, (-4.7, 0, 4.7)
        maps = heat(D["large_simple_heatmap"], MAP), heat(D["large_best_heatmap"], DEEPER)
        # the same part of each; output cell c is centered on pixel 4c
        panels = [Panel(D["large"], (xs[0], y), side, (88, 112), 176),
                  *(Panel(m, (x, y), side, (22.5, 28.5), 44) for m, x in zip(maps, xs[1:]))]
        rims = [p.frame() for p in panels]
        truth = cross(panels[0], D["large_center"])
        names = [text(name, 28, c).move_to([x, y + side / 2 + 0.35, 0])
                 for name, c, x in zip(("the image", "simple map", "deeper map"), (MUTED, MAP, DEEPER), xs)]
        self.add(*panels, *rims, *truth)
        self.play(*self.fade(1, panels[0], truth), FadeIn(names[0]), run_time=0.5)
        self.say("On large shapes, the simple map draws a block, not a point.", parts={"simple map": MAP})
        self.play(*self.fade(1, panels[1], rims[1]), FadeIn(names[1]), run_time=0.5)
        self.hold(2.6)
        self.say("The deeper one does not. Why does depth matter?", DEEPER)
        self.play(*self.fade(1, panels[2], rims[2]), FadeIn(names[2]), run_time=0.5)
        self.hold(3.8)


PARTS = (TwoWays, Shrink, Unroll, Stripes, OneUnit, WhatItLooksFor, AllUnits, RunningTotal, TheMap, Peak, AddOrFind,
         Typical, Misses, Next)  # in playing order
