"""Report 1, second video: color in the shape, and take the average.

Every image, score, share and answer here is real, written by ``export_keep_the_grid.py`` and
``export_coordinates_vs_map.py``, except in ``Ruler``, ``RowOfBoxes``, ``Unusual`` and ``HalfAndHalf``, which use a few
made-up numbers. See ``animations/README.md`` for how to render this.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from manim import LEFT, AnimationGroup, FadeIn, FadeOut, LaggedStart, Text, ValueTracker, VGroup, always_redraw, linear

from animations import coordinates_vs_map, two_numbers
from animations.plates import (
    BG,
    INK,
    MUTED,
    UNKNOWN,
    Drawn,
    Explainer,
    Layer,
    Panel,
    Picture,
    View,
    cross,
    diagnosis,
    heat,
    marker,
    plate_size,
    put,
    scoreboard,
    small_network,
    spread,
    text,
)
from animations.two_numbers import (
    ADDS,
    BACK,
    CIRCLE,
    CIRCLE_HEX,
    COORDS,
    COVERED,
    FILTER,
    GRID,
    MAP,
    MAPS,
    STRIP,
    SUBTRACTS,
    TILT,
    TURN,
    WIDE,
    D,
    boxes,
    lines_added_up,
    painted,
    short,
    signed,
    signs,
)

DATA = Path(__file__).parents[1] / "docs/reports/data"
G = np.load(DATA / "01_average.npz")
PLACES = G["places"]  # px that each column, and each row, counts for
VIEW = 31  # px that one cell sees, up to 15 on each side of pixel 16c
INSIDE, OUTSIDE = (8, 4), (2, 12)  # (row, column) of a cell on the circle, and of one in the background
QUIET = "#8d98a5"


def rgb(color: str) -> np.ndarray:
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], np.uint8)


def tint(weights: np.ndarray, panel: Panel, color: str = ADDS, z: float = 2) -> Panel:
    """The weights as see-through color over a picture. Cell c speaks for pixels 16c to 16c + 16."""
    n = len(weights)
    cells = np.broadcast_to(np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], np.uint8), (n, n, 3))
    (x, y, side), _, _ = panel.pose.points
    over = Panel(cells, (x, y), side, z=z)
    over.opacity = weights.astype(float) / weights.max() * 0.85
    over.solid.set_value(0)
    return over


def rulers(panel: Panel) -> tuple[list[Drawn], list[Any]]:
    """A ruler along the top of a picture and one down its left side, with a tick for each of the 16 cells."""
    (x, y, side), _, _ = panel.pose.points
    k, gap = side / 256, 0.14
    left, top = x - side / 2, y + side / 2
    at = left + PLACES * k, top - PLACES * k
    across = Drawn(lambda m: m.set_segments(
        np.concatenate([[[left, top + gap, 0]], [[q, top + gap, 0] for q in at[0]]]),
        np.concatenate([[[left + side, top + gap, 0]], [[q, top + gap + 0.1, 0] for q in at[0]]])), ADDS, 2.5, z=4)
    down = Drawn(lambda m: m.set_segments(
        np.concatenate([[[left - gap, top, 0]], [[left - gap, q, 0] for q in at[1]]]),
        np.concatenate([[[left - gap, top - side, 0]], [[left - gap - 0.1, q, 0] for q in at[1]]])), ADDS, 2.5, z=4)
    labels = [put(text(f"{v:.0f}", 19, ADDS), q, top + gap + 0.17) for v, q in list(zip(PLACES, at[0]))[::2]]
    labels += [text(f"{v:.0f}", 19, ADDS).move_to([left - gap - 0.36, q, 0]) for v, q in list(zip(PLACES, at[1]))[::2]]
    return [across, down], labels


def window(panel: Panel, col: int, row: int, color: str = INK) -> Drawn:
    """What one cell sees of the picture."""
    r = VIEW // 2
    return Drawn(lambda m: m.set_loop(
        panel.corners((16 * row - r, 16 * row + r), (16 * col - r, 16 * col + r))), color, 4, z=8)


def changes(values: np.ndarray, panel: Panel, top: float) -> Panel:
    """Scores that are raised (yellow) and lowered (violet), as see-through color over a picture."""
    over = tint(np.ones((16, 16)), panel)
    over.cells = np.where(values[..., None] > 0, rgb(ADDS), rgb(SUBTRACTS)).astype(np.uint8)
    over.opacity = np.clip(abs(values.astype(float)) / top, 0, 1) ** 0.5 * 0.8
    return over


def square_of(panel: Panel, row: int, col: int, color: str = INK, width: float = 4) -> Drawn:
    """The outline of one of the 16x16 cells."""
    k = panel.cells.shape[0] // 16
    return Drawn(lambda m: m.set_loop(
        panel.corners((k * row, k * row + k - 1), (k * col, k * col + k - 1))), color, width, z=8)


def numbers(panel: Panel, words: Sequence[str], colors: np.ndarray, size: float) -> list[Any]:
    """One word per cell of a 16x16 panel, as 16 rows; dark on bright cells."""
    rows = []
    for r in range(16):
        rows.append(VGroup(*(
            text(words[16 * r + c], size, BG if colors[r, c].mean() > 120 else INK)
            .move_to(panel.spot(c + 0.5, r + 0.5)) for c in range(16))).set_z_index(9))
    return rows


def missed(panel: Panel, answer: np.ndarray, center: np.ndarray, size: float = 0.13) -> list[Drawn]:
    """An answer, the true center, and the line between them."""
    line = Drawn(lambda m: m.set_segments(panel.spot(*center)[None], panel.spot(*answer)[None]), COORDS, 5, z=15)
    return [line, *marker(panel, answer, COORDS, size), *cross(panel, center.tolist(), size * 0.9, z=30, width=4)]


class TheRing(Explainer):
    """A network with eight million weights misses the middle of a ring. On filled shapes, it does not."""

    def construct(self) -> None:
        ring, center, answer = G["hollow_pictures"][1], G["hollow_center"], G["ring_dense"][1]
        off = float(np.linalg.norm(answer - center))
        side = 5.6
        panel = Panel(ring, (-2.3, 0.6), side, shown=1)
        shown = missed(panel, answer, center)
        self.add(panel, *shown)
        self.say("This network has eight million learned numbers. It misses the middle of this ring.")
        self.play(panel.pose.animate.to(center=(*center, 0), width=140), *self.fade(1, shown), run_time=1.4)
        self.play(FadeIn(put(text(f"{off:.1f} px off", 60, COORDS), 3.8, 0.4)), run_time=0.4)
        self.hold(2.6)


class OnFilledShapes(Explainer):
    """The world of these videos: generated shapes, with known centers."""

    def construct(self) -> None:
        side = 2.6
        places = [((i % 4 - 1.5) * 3.2, 2.1 - (i // 4) * 3.0) for i in range(8)]
        panels = [Panel(p, at, side) for p, at in zip(G["filled_pictures"], places)]
        truths = [c for p, at in zip(panels, G["filled_centers"]) for c in cross(p, at, 0.13, width=4)]
        dots = [d for p, at in zip(panels, G["filled_dense"]) for d in marker(p, at, COORDS, 0.08)]
        self.add(*panels, *truths, *dots)
        self.say("We generate these shapes ourselves, so we always know the exact right answer.")
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, p)) for p in panels), lag_ratio=0.1, run_time=0.8))
        self.play(*self.fade(1, truths), run_time=0.4)
        self.hold(3)
        self.say("On filled shapes, this network does well. It has never seen a hollow one.")
        self.play(*self.fade(1, dots), run_time=0.4)
        self.hold(3.8)


class OneLongLine(Explainer):
    """What the network has to work with: a small grid, laid out as one long line."""

    def construct(self) -> None:
        x, y, side = -GRID[0], *GRID[1:]
        image = Panel(D["image"], (-x, y), side, (120, 120), 256)
        colors = painted()
        grid = Panel(colors, (x, y), side, z=2)
        lines = grid.grid(color="#3a4552", width=1)
        lines.set_z_index(6)
        notes = [put(text(s, 26, MUTED), at, y + side / 2 + 0.18)
                 for s, at in (("a grid of 16×16 cells", x), ("the picture", -x))]
        self.add(image, grid, lines)
        self.say("This is what it has to work with. First, the picture becomes a small grid.")
        self.play(*self.fade(1, image), FadeIn(notes[1]), run_time=0.5)
        self.play(*self.fade(1, grid, lines), FadeIn(notes[0]), run_time=0.6)
        self.hold(3)
        self.say("Then the grid is laid out as one long line.")
        cell, wide = side / 16, WIDE / 16
        rows = [Picture(colors[r:r + 1], (x, y + (7.5 - r) * cell), (side, cell), shown=1, z=4) for r in range(16)]
        self.add(*rows)
        self.remove(grid)
        self.play(LaggedStart(*(row.go(((r - 7.5) * wide, STRIP), (wide, 0.42)) for r, row in enumerate(rows)),
                              lag_ratio=0.35, run_time=3.4))
        self.hold(0.6)
        dashes = []
        for r in np.flatnonzero(COVERED.any(axis=1)):
            cols = np.flatnonzero(COVERED[r])
            a, b = ((r - 8 + c / 16) * wide for c in (cols[0], cols[-1] + 1))
            corners = np.array([[a, STRIP + 0.27, 0], [b, STRIP + 0.27, 0], [b, STRIP - 0.27, 0], [a, STRIP - 0.27, 0]])
            dashes.append(Drawn(lambda m, c=corners: m.set_loop(c), INK, 3, z=6))
        assert len(dashes) == 5
        self.add(*dashes)
        self.say("The round circle? Five separate dashes.", parts={"circle": CIRCLE_HEX})
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, d)) for d in dashes), lag_ratio=0.3, run_time=1))
        self.hold(2.8)


class EightMillion(Explainer):
    """What it takes to get back from the line to a place, and the question of the video."""

    def construct(self) -> None:
        strip = Picture(painted().reshape(1, 256, 3), (0, 2.9), (WIDE, 0.42), shown=1, z=3)
        spots = np.stack([(np.arange(256) + 0.5) / 256 * WIDE - WIDE / 2, np.full(256, 2.66), np.zeros(256)], axis=1)
        units = np.array([[(i - 7.5) * 0.8, -0.2, 0] for i in range(16)])
        first = Drawn(lambda m: m.set_segments(spots, np.broadcast_to(units[7], spots.shape)), ADDS, 0.9, z=1)
        others = Drawn(lambda m: m.set_segments(np.repeat(spots[::4], 16, axis=0), np.tile(units, (64, 1))), ADDS, 0.35)
        dots = [unit(at, 0.09) for at in units]
        self.add(strip, first, others, *dots)
        self.say("To get back to a place, it has to learn what every spot in that line stands for.")
        name = put(text("a dense layer: a line from every spot to every unit", 28, ADDS), 0, -0.85)
        self.play(*self.fade(1, first, dots[7]), FadeIn(name), run_time=0.6)
        self.hold(3.4)
        weights, grown = 256 * 128 * 256, ValueTracker(0)
        count = always_redraw(lambda: put(text(f"{int(weights * grown.get_value()):,}", 64, ADDS), 0, -1.8))
        self.add(count)
        self.say("That is what the eight million learned numbers are for.")
        note = put(text("one for every line: 256 spots × 128 numbers in each cell × 256 units", 26, MUTED), 0, -2.45)
        self.play(*self.fade(0.5, others), *self.fade(1, dots), FadeIn(note), grown.animate.set_value(1), run_time=1.8)
        self.hold(2.6)
        count.clear_updaters()
        grid = Panel(painted(), (0, 1.5), 3.7, z=2)
        lines = grid.grid(color="#3a4552", width=1)
        self.add(grid, lines)
        self.play(*self.fade(0, first, others, dots), *map(FadeOut, (count, name, note)), *self.fade(0.5, grid, lines),
                  *self.fade(0.5, strip), strip.go((0, -2.1), (WIDE, 0.42)), run_time=0.9)
        self.question("Why throw the picture away, just to ask where something is?", -1.2)
        self.hold(3.6)
        self.pause()


class Ruler(two_numbers.Ruler):
    """How a sum can be a position. The scene of ``two_numbers.py``."""


class ColoredByHand(Explainer):
    """The idea, without any network."""

    def construct(self) -> None:
        image = Panel(D["image"], (0, 0.45), 5.4)
        lines = image.grid(every=16, color="#ffffff", width=0.7)
        over, full, done = tint(G["by_hand"], image), G["by_hand"] * 0.85, ValueTracker(0)

        def color_in(_: Any) -> None:
            over.opacity = np.where(np.arange(256).reshape(16, 16) < done.get_value(), full, 0)
        color_in(None)
        self.add(image, lines, over)
        self.show(image, run_time=0.5)
        self.say("But we do know where every cell is. So let us keep the picture.")
        self.hold(3.2)
        self.say("Suppose someone colors in the shape for you, cell by cell.", parts={"colors in": ADDS})
        self.play(*self.fade(1, lines), run_time=0.4)
        over.shown.set_value(1)
        done.add_updater(color_in)
        self.add(done)
        self.play(done.animate(rate_func=linear).set_value(256), run_time=2.6)
        done.clear_updaters()
        self.hold(1)
        self.say("Then the middle is easy to find: it is the average place.", parts={"average place": COORDS})
        self.hold(3.2)


class RowOfBoxes(Explainer):
    """A made-up row: the average of the places of the colored boxes."""

    def construct(self) -> None:
        xs = np.array([(i - 3.5) * 1.55 for i in range(8)])
        frames, fills = boxes(xs, 1.75, 1.35, CIRCLE_HEX)
        places = [put(text(str(i + 1), 60, ADDS), x, 0.15) for i, x in enumerate(xs)]
        at = ValueTracker(3)

        def arrow(m: Drawn) -> None:
            x = xs[0] + (at.get_value() - 1) * 1.55
            m.set_segments(np.array([[x, 3.35, 0], [x, 2.6, 0], [x, 2.6, 0]]),
                           np.array([[x, 2.6, 0], [x - 0.16, 2.82, 0], [x + 0.16, 2.82, 0]]))
        pointer = Drawn(arrow, COORDS, 6, z=8)
        self.add(*frames, *fills, pointer)
        self.say("Take a single row of boxes. Three of them are colored.")
        self.play(*self.fade(1, frames), run_time=0.4)
        self.play(*self.fade(1, fills[1:4]), run_time=0.5)
        self.hold(2.5)
        self.say("Every box has a place.", parts={"place": ADDS})
        self.play(LaggedStart(*map(FadeIn, places), lag_ratio=0.15, run_time=1))
        self.hold(2.1)
        self.say("Average the places of the colored ones.")
        first = put(text("(2 + 3 + 4) / 3 = 3", 60, INK, {"= 3": COORDS}), 0, -1.6)
        self.play(FadeIn(first), run_time=0.5)
        self.play(*self.fade(1, pointer), run_time=0.4)
        self.hold(2.6)
        self.say("One more box, and the middle lands between two boxes.")
        second = put(text("(2 + 3 + 4 + 5) / 4 = 3.5", 60, INK, {"= 3.5": COORDS}), 0, -1.6)
        self.play(*self.fade(1, fills[4]), FadeOut(first), run_time=0.4)
        self.play(FadeIn(second), at.animate.set_value(3.5), run_time=0.7)
        self.hold(2.9)


class OneQuestion(Explainer):
    """The same on the image, and what that leaves for a network to learn."""

    def construct(self) -> None:
        by_hand, center = G["by_hand"], D["center"]
        image = Panel(D["image"], (0, 0.45), 5.4, shown=1)
        over = tint(by_hand, image)
        over.shown.set_value(1)
        lines = image.grid(every=16, color="#ffffff", width=0.7)
        lines.shown.set_value(1)
        share = by_hand / by_hand.sum()
        answer = (share.sum(axis=0) * PLACES).sum(), (share.sum(axis=1) * PLACES).sum()

        def straight(axis: int) -> Drawn:
            def draw_line(m: Drawn) -> None:
                v = answer[axis]
                a, b = image.spot([v, v], [-10, 266]) if axis == 0 else image.spot([-10, 266], [v, v])
                m.set_segments(a[None], b[None])
            return Drawn(draw_line, COORDS, 5, z=7)
        both, truth = [straight(0), straight(1)], cross(image, center)
        self.add(image, over, lines, *both, *truth)
        self.say("The average column of the colored cells, and the average row.")
        self.play(*self.fade(1, both[0]), run_time=0.5)
        self.hold(0.8)
        self.play(*self.fade(1, both[1]), run_time=0.5)
        self.hold(1.8)
        self.say("They cross in the middle of the shape.")
        self.play(*self.fade(1, truth), run_time=0.4)
        self.hold(2.6)
        self.say("So a network does not have to learn where things are.")
        self.play(*self.fade(0, both, truth), run_time=0.4)
        self.hold(2.8)
        self.say("Every cell only has to answer one question: am I on the shape?", parts={"am I on the shape?": ADDS})
        cells = [(7, 4), (3, 3), (10, 5), (12, 11)]
        marks = [square_of(image, r, c) for r, c in cells]
        words = []
        for i, (r, c) in enumerate(cells):
            assert (by_hand[r, c] > 0.5) == (i % 2 == 0)
            spot = image.spot(16 * c + 8, 16 * r + 8)
            x = (-3.6, spot[0] + 0.62, 3.6, spot[0] + 0.62)[i]  # the answers "yes" stand beside the image
            words.append(text(("yes", "no")[i % 2], 40, (ADDS, INK)[i % 2]).move_to([x, spot[1], 0]).set_z_index(12))

        def link(word: Any, r: int, c: int) -> Drawn:
            end = image.spot(16 * c + 8, 16 * r + 8)
            sign = np.sign(end[0] - word.get_x())
            return Drawn(lambda m: m.set_segments(np.array([[word.get_x() + sign * 0.45, end[1], 0]]),
                                                  np.array([[end[0] - sign * 0.17, end[1], 0]])), ADDS, 3, z=9)
        links = [link(words[i], *cells[i]) for i in (0, 2)]
        self.add(*marks, *links)
        for i in range(4):
            self.play(*self.fade(1, marks[i]), FadeIn(words[i]), *(self.fade(1, links[i // 2]) if i % 2 == 0 else []),
                      run_time=0.35)
            self.hold(0.25)
        self.hold(2.4)
        self.pause()


def network(view: View) -> list[Layer]:
    """The shrinking steps of the network that this video is about."""
    sizes = [256, 128, 64, 32, 16]
    maps = [[D["image"]]]
    for i in range(1, 5):
        maps.append([heat(m, MAPS, m[1:-1, 1:-1].max()) for m in G[f"average_layer{i}"].astype(float)])
    names = [f"{n}×{n}" for n in sizes]
    return [Layer(view, *args) for args in zip(maps, spread(sizes, TURN), map(plate_size, sizes), names)]


FIXED = "#8d98a5"  # what is not learned


def frame(left: float, right: float, low: float, high: float, color: str, width: float, fill: float = 0,
          z: float = 0) -> Drawn:
    """A rectangle."""
    corners = np.array([[left, high, 0], [right, high, 0], [right, low, 0], [left, low, 0]])
    return Drawn(lambda m: m.set_loop(corners), color, width, fill=fill, z=z)


def padlock(x: float, y: float, size: float, color: str = INK) -> tuple[list[Drawn], ValueTracker]:
    """A lock with its body centered on (x, y), and how far it is open: 0 is locked."""
    is_open = ValueTracker(0)
    w, h = size / 2, size * 0.38

    def shackle(m: Drawn) -> None:
        up = 0.45 * size * is_open.get_value()
        turn = np.linspace(np.pi, 0, 17)
        r, top = 0.32 * size, y + h + 0.22 * size + up
        arc = np.stack([x + r * np.cos(turn), top + r * np.sin(turn), 0 * turn], axis=1)
        left, right = np.array([[x - r, y + h, 0]]), np.array([[x + r, y + h + up, 0]])
        m.set_points_as_corners(np.concatenate([left, arc, right]))
    return [Drawn(shackle, color, 40 * size / 3, z=9), frame(x - w, x + w, y - h, y + h, color, 0, 1, 10)], is_open


class Machine:
    """The whole network as one drawing: green is learned, gray is fixed. The parts of the lower row are in order."""

    low = -1.25

    def __init__(self) -> None:
        self.view = View(TURN, TILT, (0, 0, 0), 28)
        self.net = network(self.view)
        end = self.net[-1].x.get_value()
        self.view.pose.to(center=(end * 0.47 + 5.2, -2.6, 0))
        scores, shares = G["circle_scores"].astype(float), G["circle_weights"].astype(float)
        y = self.low
        self.scoring = self.box(-5.75, 2.2, FILTER, "scoring layer", "129 numbers")
        self.scores = self.sheet(-3.35, heat(np.maximum(scores + 12, 0), ADDS), "256 scores")
        self.softmax = self.box(-1.2, 1.7, FIXED, "softmax", "adds up to 1")
        self.shares = self.sheet(0.85, heat(shares, ADDS), "256 shares")
        self.locked = self.fan(y)
        answer = G["circle_answer"]
        self.answer = [[], [put(text(f"{n} = {v:.1f}", 32, COORDS), 5.7, y + d)
                            for n, v, d in zip("xy", answer, (0.42, -0.72))]]
        self.steps = [self.scoring, self.scores, self.softmax, self.shares, self.locked, self.answer]
        edges = [(-4.65, -4.05), (-2.65, -2.05), (-0.35, 0.15)]
        self.arrows = [self.arrow([(a + 0.05, y), (b - 0.05, y)]) for a, b in edges]
        last = self.middle(self.net[-1])
        self.turns = [(last[0], last[1] - 0.95), (last[0], 0.2), (-5.75, 0.2), (-5.75, y + 0.72)]
        self.down = self.arrow(self.turns)
        self.brace = [put(text("four shrinking layers", 30, FILTER), 3.9, 2.2),
                      put(text(f"{int(G['sizes'][0]):,} numbers", 26, INK), 3.9, 1.65)]

    def middle(self, layer: Layer) -> np.ndarray:
        """Where the center of a layer is on screen."""
        return self.view.screen(np.array([[layer.x.get_value(), 0, 0]]))[0]

    @staticmethod
    def fan(y: float) -> list[Any]:
        """A line from every share to x, and one to y."""
        cells = np.array([[0.15 + 1.4 * (c + 0.5) / 16, y + 0.7 - 1.4 * (r + 0.5) / 16, 0]
                          for r in range(16) for c in range(16)])
        dots = np.array([[4.3, y + 0.5, 0], [4.3, y - 0.5, 0]])
        lines = Drawn(lambda m: m.set_segments(np.concatenate([cells, cells]), np.repeat(dots, 256, axis=0)), "#56616d",
                      0.5, z=1)
        turn = np.linspace(0, 2 * np.pi, 25)
        ring = 0.09 * np.stack([np.cos(turn), np.sin(turn), 0 * turn], axis=1)
        ends = [Drawn(lambda m, d=d: m.set_points_as_corners(d + ring), INK, 0, fill=1, z=8) for d in dots]
        return [[lines, *ends, *padlock(2.75, y + 0.95, 0.34)[0]],
                [put(text("dense layer", 25, FIXED), 2.9, y - 1.02),
                 put(text("with locked weights", 20, INK), 2.9, y - 1.38)]]

    def box(self, x: float, width: float, color: str, name: str, note: str) -> list[Any]:
        w, y, h = width / 2, self.low, 0.65
        rim = Drawn(lambda m: m.set_loop(np.array([[x - w, y + h, 0], [x + w, y + h, 0], [x + w, y - h, 0],
                                                   [x - w, y - h, 0]])), color, 5, fill=0, z=3)
        return [[rim], [put(text(name, 25, color), x, y + 0.08), put(text(note, 20, INK), x, y - 0.36)]]

    def sheet(self, x: float, cells: np.ndarray, name: str) -> list[Any]:
        return [[Panel(cells, (x, self.low), 1.4, z=2)], [put(text(name, 20, MUTED), x, self.low - 1.05)]]

    @staticmethod
    def arrow(points: Sequence[tuple[float, float]], color: str = MUTED, width: float = 3, z: float = 4) -> Drawn:
        at = np.array([[x, y, 0] for x, y in points], float)
        way = (at[-1] - at[-2]) / np.linalg.norm(at[-1] - at[-2])
        side = np.array([-way[1], way[0], 0])
        head = [at[-1] - 0.14 * way + 0.09 * side, at[-1] - 0.14 * way - 0.09 * side]
        return Drawn(lambda m: m.set_segments(np.array([*at[:-1], at[-1], at[-1]]), np.array([*at[1:], *head])), color,
                     width, z=z)

    def everything(self) -> list[Any]:
        """All that can be faded with ``shown``, but not the words."""
        return [*[q for layer in self.net for q in layer.parts], *self.arrows, self.down,
                *[d for step in self.steps for d in step[0]]]

    def lower_words(self) -> list[Any]:
        return [w for step in self.steps for w in step[1]]


class WholeNetwork(Explainer):
    """Everything the network is made of, before anything is explained in detail."""

    def construct(self) -> None:
        m = Machine()
        self.add(*m.everything())
        m.net[0].front.filled.set_value(1)
        self.say("This is the whole network. First, four layers shrink the image.", parts={"four layers": FILTER})
        self.play(*self.fade(1, m.net[0]), run_time=0.4)
        self.play(self.flow(m.net[1:], 1.8), *map(FadeIn, m.brace), run_time=1.8)
        self.hold(2.2)

        def reveal(k: int, arrow: Drawn) -> None:
            self.play(*self.fade(1, arrow), run_time=0.25)
            self.play(*self.fade(1, m.steps[k][0]), *map(FadeIn, m.steps[k][1]), run_time=0.45)
        self.say("Then a scoring layer gives each of the 256 cells one score.", parts={"scoring layer": FILTER})
        reveal(0, m.down)
        reveal(1, m.arrows[0])
        self.hold(2.6)
        self.say("Softmax turns the scores into shares. They add up to 1.")
        reveal(2, m.arrows[1])
        reveal(3, m.arrows[2])
        self.hold(2.3)
        self.say("The last step is a dense layer, with weights that are locked.", parts={"locked": INK})
        self.play(*self.fade(1, m.locked[0]), *map(FadeIn, [*m.locked[1], *m.answer[1]]), run_time=0.8)
        self.hold(3)
        self.say("Green is learned. Gray is fixed. We will look at each of them.",
                 parts={"Green": FILTER, "Gray": FIXED})
        self.hold(3.4)
        self.say("Nothing runs after the network. All of this is the network.")
        self.hold(3.6)
        self.say("(A small layer beside it names the shape. We leave it out here.)", color=MUTED)
        self.hold(3.2)


class SoftmaxStep(Explainer):
    """Softmax, worked out for four real scores."""

    def construct(self) -> None:
        scores, shares = G["circle_scores"].astype(float), G["circle_weights"].astype(float)
        cells = [INSIDE, (11, 5), (6, 6), OUTSIDE]
        total = np.exp(scores).sum()
        image = Panel(D["image"], (-5.05, 0.45), 3.8)
        lines = image.grid(every=16, color="#ffffff", width=0.5)

        def tile(m: Drawn, r: int, c: int) -> None:
            m.set_loop(image.corners((16 * r - 3, 16 * r + 18), (16 * c - 3, 16 * c + 18)))
        marks = [Drawn(lambda m, r=r, c=c: tile(m, r, c), BG, 0, fill=1, z=8) for r, c in cells]
        self.add(image, lines, *marks)
        self.say("What does softmax do? Take four real scores of the trained network.")
        ys = [1.75, 0.65, -0.45, -1.55]
        xs = -1.5, 1.55, 5.0
        letters = [text(c, 24, INK).move_to(image.spot(16 * col + 8, 16 * row + 8)).set_z_index(9)
                   for c, (row, col) in zip("abcd", cells)]
        heads = [put(text("score", 28, MUTED), xs[0], 2.8), put(text("2.7 to that power", 28, MUTED), xs[1], 2.8),
                 put(text("share of the total", 28, MUTED), xs[2], 2.8)]
        first = [w for c, cell, y in zip("abcd", cells, ys)
                 for w in (put(text(c, 28, MUTED), xs[0] - 1.05, y),
                           put(text(signs(f"{scores[cell]:.1f}"), 44, INK), xs[0], y))]
        self.play(*self.fade(1, image, lines, marks), *map(FadeIn, [heads[0], *letters, *first]), run_time=0.6)
        self.hold(3.4)
        self.say("Step one: take 2.7 to the power of the score. Now all are positive.")
        powers = [np.exp(scores[cell]) for cell in cells]
        second = [put(text(f"{v:.{1 if v > 1 else 2 if v > 0.1 else 3 if v > 0.001 else 6}f}", 40, INK), xs[1], y)
                  for v, y in zip(powers, ys)]
        self.play(FadeIn(heads[1]), LaggedStart(*map(FadeIn, second), lag_ratio=0.3), run_time=1.2)
        self.hold(3)
        self.say(f"Step two: divide by the total of all 256 cells, here {total:.0f}.")
        digits = [1 if shares[cell] > 1e-3 else 2 if shares[cell] > 1e-5 else 5 for cell in cells]
        third = [put(text(f"{100 * shares[cell]:.{d}f}%", 44, ADDS), xs[2], y) for cell, d, y in zip(cells, digits, ys)]
        self.play(FadeIn(heads[2]), LaggedStart(*map(FadeIn, third), lag_ratio=0.3), run_time=1.2)
        self.hold(3)
        times = round(shares[INSIDE] / shares[OUTSIDE], -4)
        self.say(f"A higher score gets a larger share: a gets {times:,.0f} times as much as d.",
                 parts={"larger share": ADDS})
        self.hold(3.8)
        self.say("All 256 shares add up to 1. Softmax itself has no weights.")
        self.hold(3.6)


def shares_plate(view: View, shares: np.ndarray) -> tuple[Layer, np.ndarray]:
    """The 256 shares as a tilted plate, as the first video draws the grid in front of its dense layer, and where each
    of the cells is on screen."""
    layer = Layer(view, [heat(shares, ADDS)], 0, plate_size(16), "")
    k = 3.9 / plate_size(16)
    view.pose.to(center=(4.6 / (k * np.cos(np.radians(TURN))), 0, 0), width=14.222 / k)
    rows, cols = np.mgrid[0:16, 0:16] + 0.5
    for t in layer.shown:
        t.set_value(1)
    layer.front.filled.set_value(1)
    return layer, view.screen(layer.front.world(cols.ravel(), rows.ravel()))


XY = np.array([[4.6, 2.3, 0], [4.6, -0.7, 0]])  # the two units of the locked layer


def unit(at: np.ndarray, radius: float = 0.11) -> Drawn:
    turn = np.linspace(0, 2 * np.pi, 25)
    ring = radius * np.stack([np.cos(turn), np.sin(turn), 0 * turn], axis=1)
    return Drawn(lambda m: m.set_points_as_corners(at + ring), INK, 0, fill=1, z=20)


def shade(v: float, color: str = ADDS) -> str:
    """The color of a line with this weight: brighter for larger ones."""
    t = 0.3 + 0.7 * v / 248
    return "#" + "".join(f"{round(a * (1 - t) + b * t):02x}" for a, b in zip((33, 41, 51), rgb(color)))


def bundles(cells: np.ndarray, end: np.ndarray, by_column: bool, colors: Sequence[str], grown: ValueTracker,
            width: float = 1.6) -> list[Drawn]:
    """The 256 lines into one unit, in 16 groups that have the same weight."""
    out = []
    for k, color in enumerate(colors):
        start = cells.reshape(16, 16, 3)[:, k] if by_column else cells.reshape(16, 16, 3)[k]
        out.append(Drawn(lambda m, start=start: m.set_segments(start, start + (end - start) * grown.get_value()), color,
                         width, z=12))
    return out


class LockedLayer(Explainer):
    """The last step is a dense layer. Its weights are written in by hand, and locked."""

    def construct(self) -> None:
        shares = G["circle_weights"].astype(float)
        view = View(TURN, TILT, (0, 0, 0), 14.6)
        layer, cells = shares_plate(view, shares)
        self.add(*layer.parts)
        self.say("The last step turns the 256 shares into x and y.", parts={"x and y": COORDS})
        dots = [unit(at) for at in XY]
        names = [put(text(n, 44, COORDS), XY[i][0] + 0.5, XY[i][1] - 0.13) for i, n in enumerate("xy")]
        self.add(*dots)
        self.play(*self.fade(1, dots), *map(FadeIn, names), run_time=0.5)
        self.hold(2.6)
        self.say("It is a dense layer: every share has a line to x, and one to y.", parts={"dense layer": ADDS})
        plain = [ValueTracker(0), ValueTracker(0)]
        gray = [bundles(cells, XY[i], i == 0, ["#56616d"] * 16, plain[i], 1.2) for i in (0, 1)]
        for q in (*gray[0], *gray[1]):
            q.shown.set_value(0.8)
        self.add(*gray[0], *gray[1])
        self.play(plain[0].animate.set_value(1), run_time=1.2)
        self.play(plain[1].animate.set_value(1), run_time=1.2)
        self.hold(1.6)
        self.say("Each line needs a weight. We know where every cell is, so we write them in.",
                 parts={"write them in": ADDS})
        self.play(*self.fade(0, gray[1]), run_time=0.4)
        full = ValueTracker(1)
        mine = bundles(cells, XY[0], True, [shade(v) for v in PLACES], full)
        self.add(*mine)
        at = cells.reshape(16, 16, 3)
        tags: dict[int, list[Any]] = {}
        for k, row in ((0, 14), (1, 11), (2, 8), (3, 5), (15, 1)):  # these columns get a number on one line
            start, spot = at[row, k], at[row, k] + (XY[0] - at[row, k]) * (0.42 if k < 15 else 0.3)
            wire = Drawn(lambda m, start=start: m.set_segments(start[None], XY[:1]), INK, 2.5, z=22)
            w = 0.3 if k < 15 else 0.38
            chip = frame(spot[0] - w, spot[0] + w, spot[1] - 0.2, spot[1] + 0.2, BG, 0, 1, 24)
            begin = unit(start, 0.07)
            tags[k] = [wire, chip, begin, text(f"{PLACES[k]:.0f}", 30, ADDS).move_to(spot).set_z_index(30)]
            self.add(wire, chip, begin)
        for k in range(16):
            word = [*self.fade(1, tags[k][:3]), FadeIn(tags[k][3])] if k in tags else []
            self.play(*self.fade(1, mine[k]), *self.fade(0, gray[0][k]), *word, run_time=0.6 if k in tags else 0.1)
        self.hold(1.4)
        self.say("Into x: 8 from the first column, 24 from the second, up to 248.")
        self.hold(3.6)
        self.say("Into y, the same for the rows.")
        self.play(*self.fade(0, [t[:3] for t in tags.values()]), *(FadeOut(t[3]) for t in tags.values()), run_time=0.3)
        theirs = bundles(cells, XY[1], False, [shade(v) for v in PLACES], full)
        self.add(*theirs)
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, q)) for q in theirs), lag_ratio=0.1, run_time=1.4))
        self.hold(2.2)
        self.say("Then we lock them. Training never changes these weights.", parts={"lock them": INK})
        lock, is_open = padlock(2.0, 0.75, 1.0)
        is_open.set_value(1)
        back = frame(1.2, 2.8, 0.15, 1.95, BG, 0, 0.8, 21)
        for q in lock:
            q.set_z_index(q.z_index + 20)
        self.add(back, *lock)
        self.play(*self.fade(1, back, lock), run_time=0.4)
        self.play(is_open.animate.set_value(0), run_time=0.5)
        self.hold(2.8)
        self.say("That is all it is: a dense layer with locked weights.",
                 parts={"a dense layer with locked weights": ADDS})
        self.hold(3.4)


class TheirWeights(Explainer):
    """All 512 weights of the locked layer."""

    def construct(self) -> None:
        xs, y, side = (-3.6, 3.6), 0.2, 5.9
        grids = np.broadcast_to(PLACES, (16, 16)), np.broadcast_to(PLACES[:, None], (16, 16))
        self.say("Here are all its weights, laid out like the grid.")
        for i, (grid, x) in enumerate(zip(grids, xs)):
            colors = heat(grid, ADDS, 330)
            sheet = Panel(colors, (x, y), side)
            mesh = sheet.grid(color="#2b343e", width=1)
            words = numbers(sheet, [f"{v:.0f}" for v in grid.flatten()], colors, 14)
            title = put(text(f"256 weights into {'xy'[i]}", 30, COORDS), x, y + side / 2 + 0.18)
            self.add(sheet, mesh)
            if i:
                self.say("Into y, the same ruler down every column.", parts={"ruler": ADDS})
            self.play(*self.fade(1, sheet, mesh), *map(FadeIn, [title, *words]), run_time=0.7)
            if not i:
                self.hold(2.8)
                self.say("Into x, every row is the same ruler: 8, 24, 40, and so on.", parts={"ruler": ADDS})
            self.hold(3.2)


class TwoDenseLayers(Explainer):
    """The learned dense layer of the first video, next to the locked one."""

    def construct(self) -> None:
        self.say("The first video had a dense layer for this job, too.", parts={"dense layer": ADDS})
        _, cells = shares_plate(View(TURN, TILT, (0, 0, 0), 14.6), G["circle_weights"])
        area = (-6.2, 6.3, -2.1, 3.85)
        spots = np.array([[4.75 + 0.2 * c, 3.5 - 0.177 * r, 0] for r in range(32) for c in range(8)])
        haze = lines_added_up(cells, spots, D["shown_weights"].astype(float).reshape(256, 256), area, [256])[0]
        scale, at = 0.52, (np.array([-3.65, 0.35, 0]), np.array([3.75, 0.35, 0]))
        cloud = Picture(haze, at[0] + scale * np.array([(area[0] + area[1]) / 2, (area[2] + area[3]) / 2, 0]),
                        (scale * (area[1] - area[0]), scale * (area[3] - area[2])), z=1)
        spots = spots * scale + at[0]
        corners = cells[[0, 15, 255, 240]] * scale
        rims = [Drawn(lambda m, q=q: m.set_loop(corners + q), "#6d7885", 1.5, fill=0, z=2) for q in at]
        turn = np.linspace(0, 2 * np.pi, 9)
        ring = 0.045 * np.stack([np.cos(turn), np.sin(turn), 0 * turn], axis=1)

        def many(m: Drawn) -> None:
            m.clear_points()
            for at in spots:
                m.start_new_path(at + ring[0])
                m.add_points_as_corners(at + ring[1:])
        lights = Drawn(many, INK, 0, fill=1, z=20)
        left = [put(text("8,388,608 weights", 38, ADDS), -3.65, -1.8),
                put(text("learned from examples", 27, INK), -3.65, -2.35)]
        self.add(cloud, lights, *rims)
        self.play(*self.fade(1, cloud, lights, rims[0]), *map(FadeIn, left), run_time=0.7)
        self.hold(2.8)
        self.say("All of it was learned, and it had to discover the ruler by itself.",
                 parts={"discover the ruler": ADDS})
        self.hold(3.6)
        self.say("Only 5 of its 256 units came close to one.", parts={"5 of its 256": ADDS})
        self.hold(3.4)
        ends = XY * scale + at[1]
        full = ValueTracker(1)
        shades = [shade(v) for v in PLACES]
        lines = [q for i in (0, 1) for q in bundles(cells * scale + at[1], ends[i], i == 0, shades, full, 1)]
        dots = [unit(end, 0.09) for end in ends]
        lock, _ = padlock(4.75, 0.75, 0.5)
        for q in lock:
            q.set_z_index(q.z_index + 20)
        names = [put(text(n, 34, COORDS), ends[i][0] + 0.4, ends[i][1] - 0.1) for i, n in enumerate("xy")]
        right = [put(text("512 weights", 38, ADDS), 3.75, -1.8),
                 put(text("written in and locked", 27, INK), 3.75, -2.35)]
        self.add(*lines, *dots, *lock)
        self.say("This one has the ruler from the start.", parts={"the ruler": ADDS})
        self.play(*self.fade(1, lines, dots, lock, rims[1]), *map(FadeIn, [*names, *right]), run_time=0.8)
        self.hold(3.4)


def code(line: str, x: float, y: float, color: str = INK, size: float = 27) -> Any:
    word = Text(line, font="Fira Mono", font_size=size, color=color)
    return word.move_to([x, y, 0], aligned_edge=LEFT)


class TheCode(Explainer):
    """The same three steps as they are written in the network, shortened."""

    def construct(self) -> None:
        m = Machine()
        lower = [d for step in m.steps for d in step[0]] + m.arrows
        for d in lower:
            d.shown.set_value(1)
        self.add(*lower, *m.lower_words())
        self.say("In the code of the network, it is three lines.")
        rows = (("score  = nn.Conv2d(128, 1, 1)", "learned: 128 weights + 1", FILTER),
                ("shares = softmax(score(features))", "no weights at all", FIXED),
                ("x      = (shares * places).sum()", "dense layer, locked", FIXED))
        lines = [code(line, -6.5, 2.75 - 0.85 * i) for i, (line, _, _) in enumerate(rows)]
        self.play(*map(FadeIn, lines), run_time=0.5)
        self.hold(2.6)
        says: Sequence[tuple[str, dict[str, str]]] = (
            ("A layer with 128 weights and one extra number, used on every cell.", {"A layer": FILTER}),
            ("Softmax, as we just saw. It has nothing to learn.", {}),
            ("Multiply by the weights and add up: a dense layer with locked weights.",
             {"a dense layer with locked weights": ADDS}))
        rects = [(-5.75, -3.35, 2.2, 1.4), (-1.2, 0.85, 1.7, 1.4), (2.9, 5.7, 2.4, 2.0)]
        for i, ((_, note, color), (caption, parts), (a, b, wa, wb)) in enumerate(zip(rows, says, rects)):
            left, right, y = a - wa / 2 - 0.12, b + wb / 2 + 0.12, m.low
            glow = Drawn(lambda d, left=left, right=right: d.set_loop(np.array([
                [left, y + 1.35, 0], [right, y + 1.35, 0], [right, y - 1.5, 0], [left, y - 1.5, 0]])), ADDS, 4, z=6)
            self.add(glow)
            self.say(caption, parts=parts)
            word = code("# " + note, 1.9, 2.75 - 0.85 * i, color, 22)
            self.play(*self.fade(1, glow), FadeIn(word), run_time=0.4)
            self.hold(3)
            self.play(*self.fade(0, glow), run_time=0.2)
        self.pause()


def strip(values: np.ndarray, x: float, colors: np.ndarray, width: float = 0.75, tall: float = 5.0) -> Picture:
    """128 numbers as a column of colors."""
    return Picture(colors.reshape(len(values), 1, 3), (x, 0.15), (width, tall), z=2)


def toned(values: np.ndarray, most: float) -> np.ndarray:
    """Like ``signed``, but small values stay visible and large ones keep their color."""
    return signed(np.sign(values) * np.sqrt(abs(values) / most), 1 / 0.69)


class OneScore(Explainer):
    """Inside the trained scoring layer: 128 numbers times 128 weights, added up. For two cells, the same weights."""

    def construct(self) -> None:
        features, weights, plus = G["features"].astype(float), G["filter"].astype(float), float(G["filter_plus"][0])
        image = Panel(D["image"], (-4.75, 0.15), 4.3, shown=1)
        lines = image.grid(every=16, color="#ffffff", width=0.6)
        lines.shown.set_value(1)
        self.add(image, lines)
        xs = -0.75, 1.45, 3.65
        cells = [features[:, r, c] for r, c in (INSIDE, OUTSIDE)]
        columns = [strip(v, xs[0], heat(v, MAPS, 6)) for v in cells]
        middle = strip(weights, xs[1], toned(weights, abs(weights).max()))
        most = max(abs(v * weights).max() for v in cells)
        products = [strip(v, xs[2], toned(v * weights, most)) for v in cells]
        marks = [square_of(image, *cell) for cell in (INSIDE, OUTSIDE)]
        titles = [put(text(s, 25, c), x, 2.95) for s, c, x in
                  (("its numbers", MAPS, xs[0]), ("the weights", FILTER, xs[1]), ("multiplied", INK, xs[2]))]
        between = [text(s, 50, MUTED).move_to([x, 0.15, 0]) for s, x in (("×", 0.35), ("=", 2.55))]
        self.add(*columns, middle, *products, *marks)
        self.say("Let us look inside the scoring layer of the trained network.", parts={"scoring layer": FILTER})
        self.hold(3.2)
        self.say("Pick one cell. 128 numbers hold what the four shrinking layers found out about it.",
                 parts={"128 numbers": MAPS})
        self.play(*self.fade(1, marks[0]), run_time=0.4)
        self.play(*self.fade(1, columns[0]), FadeIn(titles[0]), run_time=0.6)
        self.hold(2.8)
        self.say("The scoring layer has 128 weights, one for each of them.", parts={"scoring layer": FILTER})
        rim = Drawn(lambda m: m.set_loop(np.array([[xs[1] - 0.42, 2.7, 0], [xs[1] + 0.42, 2.7, 0],
                                                   [xs[1] + 0.42, -2.4, 0], [xs[1] - 0.42, -2.4, 0]])), FILTER, 5, z=5)
        self.add(rim)
        self.play(*self.fade(1, middle, rim), FadeIn(titles[1]), FadeIn(between[0]), run_time=0.6)
        self.hold(2.8)
        self.say("Multiply them one by one. Some add points, some take points away.",
                 parts={"add points": ADDS, "take points away": SUBTRACTS})
        self.play(*self.fade(1, products[0]), FadeIn(titles[2]), FadeIn(between[1]), run_time=0.6)
        self.hold(3)

        def ledger(cell: tuple[int, int], color: str) -> list[Any]:
            p = np.append(features[:, cell[0], cell[1]] * weights, plus)
            assert np.isclose(p.sum(), G["circle_scores"][cell], atol=1e-3)
            up, down = p[p > 0].sum(), p[p < 0].sum()
            rows = (f"+{up:.1f}", 34, ADDS, 1.35), (signs(f"{down:.1f}"), 34, SUBTRACTS, 0.65)
            total = f"{p.sum():.1f}"
            assert np.isclose(round(up, 1) + round(down, 1), float(total))
            return [*(put(text(s, q, c), 5.75, y) for s, q, c, y in rows),
                    put(text("score", 26, MUTED), 5.75, -0.35), put(text(signs(total), 62, color), 5.75, -1.2)]
        sums = [ledger(INSIDE, ADDS), ledger(OUTSIDE, INK)]
        self.say("Add it all up, and the cell has its score.", parts={"score": ADDS})
        self.play(LaggedStart(*map(FadeIn, sums[0]), lag_ratio=0.4, run_time=1.3))
        self.hold(2.6)
        self.say("Another cell, with the same weights. This one is in the background.", parts={"same weights": FILTER})
        self.play(*self.fade(0, marks[0], columns[0], products[0]), *map(FadeOut, sums[0]), run_time=0.4)
        self.play(*self.fade(1, marks[1], columns[1]), run_time=0.5)
        self.hold(0.9)
        self.play(*self.fade(1, products[1]), run_time=0.5)
        self.hold(1.4)
        self.say("Now they take away a lot: a very low score.")
        self.play(LaggedStart(*map(FadeIn, sums[1]), lag_ratio=0.4, run_time=1.3))
        self.hold(2.8)


class EveryCell(Explainer):
    """The same scoring layer at all 256 cells of the image."""

    def construct(self) -> None:
        scores = G["circle_scores"].astype(float)
        image = Panel(D["image"], (-3.6, 0.35), 6.1, shown=1)
        lines = image.grid(every=16, color="#ffffff", width=0.7)
        lines.shown.set_value(1)
        colors = heat(np.maximum(scores + 12, 0), ADDS)
        sheet = Panel(np.full((16, 16, 3), UNKNOWN, np.uint8), (3.6, 0.35), 6.1, shown=1)
        mesh = sheet.grid(color="#2b343e", width=1)
        mesh.shown.set_value(1)
        rows = numbers(sheet, [signs(f"{v:.0f}").replace("−0", "0") for v in scores.flatten()], colors, 15)
        at = ValueTracker(0)

        def fill(_: Any) -> None:
            done = np.arange(256).reshape(16, 16) < at.get_value()
            sheet.cells = np.where(done[..., None], colors, np.array(UNKNOWN)).astype(np.uint8)

        def box(panel: Panel, k: int) -> Drawn:
            def draw_box(m: Drawn) -> None:
                i = int(np.clip(at.get_value(), 0, 255))
                r, c = i // 16, i % 16
                m.set_loop(panel.corners((k * r, k * r + k - 1), (k * c, k * c + k - 1)))
            return Drawn(draw_box, FILTER, 5, z=10)
        both = [box(image, 16), box(sheet, 1)]
        self.add(image, lines, sheet, mesh, *both)
        self.say("The same scoring layer visits every cell of the image.", parts={"same scoring layer": FILTER})
        self.play(*self.fade(1, both), run_time=0.3)
        at.add_updater(fill)
        self.add(at)
        for r in range(16):
            self.play(at.animate(rate_func=linear).set_value(16 * (r + 1)), FadeIn(rows[r]),
                      run_time=1.8 if r == 0 else 0.33)
        at.clear_updaters()
        self.play(*self.fade(0, both), run_time=0.3)
        self.hold(0.5)
        self.say("256 scores: about 1 on the shape, about −12 everywhere else.", parts={"about 1 on the shape": ADDS})
        self.hold(4)


class AddUpToOne(Explainer):
    """All 256 shares."""

    def construct(self) -> None:
        shares = G["circle_weights"].astype(float)
        image = Panel(D["image"], (-3.6, 0.35), 6.1, shown=1)
        over, colors = tint(shares, image), heat(shares, ADDS)
        sheet = Panel(colors, (3.6, 0.35), 6.1)
        mesh = sheet.grid(color="#2b343e", width=1)
        rows = numbers(sheet, [f"{100 * v:.1f}" if v > 0.0005 else "0" for v in shares.flatten()], colors, 13)
        self.add(image, over, sheet, mesh)
        self.say("Here are all 256 shares, in percent. Together they make 100.", parts={"shares": ADDS})
        self.play(*self.fade(1, sheet, mesh), *map(FadeIn, rows), run_time=0.7)
        self.hold(3)
        self.say("The network has colored in the shape.", parts={"colored in the shape": ADDS})
        self.play(*self.fade(1, over), run_time=0.7)
        self.hold(2.8)


class AddItUp(Explainer):
    """The locked layer adds up, as the dense layer does in the first video."""

    def construct(self) -> None:
        weights, answer, center = G["circle_weights"].astype(float), G["circle_answer"], D["center"]
        image = Panel(D["image"], (-3.95, 0.1), 4.6, shown=1)
        over = tint(weights, image)
        over.shown.set_value(1)
        ticks, labels = rulers(image)
        self.add(image, over, *ticks)
        self.say("Now the locked layer adds up. Here are five of its 256 shares.", parts={"locked layer": ADDS})
        row, few = 8, np.arange(1, 6)
        xs = np.linspace(0.75, 5.0, 5)
        frames, fills = boxes(xs, 2.35, 0.8, ADDS)
        v = weights[row, few]
        table = [put(text(t, 25, MUTED), -0.55, y) for t, y in (("share", 2.23), ("× weight", 1.2), ("= product", 0.4))]
        words = [[put(text(f"{a:.3f}", 21, BG if a > 0.02 else INK), x, 2.27).set_z_index(6) for a, x in zip(v, xs)],
                 [put(text(f"{PLACES[c]:.0f}", 32, ADDS), x, 1.2) for c, x in zip(few, xs)],
                 [put(text(f"{a * PLACES[c]:.2f}", 28, INK), x, 0.4) for a, c, x in zip(v, few, xs)]]
        rest = [put(text("and 251", 25, MUTED), 6.35, 1.35), put(text("more", 25, MUTED), 6.35, 0.95)]
        across = 16 * few[0], 16 * few[-1] + 15
        picked = Drawn(lambda m: m.set_loop(image.corners((16 * row, 16 * row + 15), across)), INK, 3, z=6)
        self.add(*frames, *fills, picked)
        self.play(*self.fade(1, ticks), *map(FadeIn, labels), run_time=0.4)
        self.play(*self.fade(1, frames, picked),
                  *(a for f, q in zip(fills, v / weights.max()) for a in self.fade(float(q), f)),
                  *map(FadeIn, [table[0], *words[0], *rest]), run_time=0.6)
        self.hold(2.2)
        self.say("Multiply each share by its locked weight, and add everything up.")
        self.play(*map(FadeIn, [table[1], *words[1]]), run_time=0.4)
        self.hold(0.8)
        self.play(*map(FadeIn, [table[2], *words[2]]), run_time=0.4)
        self.hold(2.4)
        self.say("All cells of a column have the same weight. So add them up by column.")
        self.play(*self.fade(0, frames, fills, picked),
                  *map(FadeOut, [*table, *rest, *(w for r in words for w in r)]), run_time=0.4)
        self.hold(2.6)
        share = weights.sum(axis=0)
        used = np.flatnonzero(share > 0.005)
        xs = np.linspace(1.05, 6.35, len(used))
        frames, fills = boxes(xs, 2.35, 0.92, ADDS)
        names = [put(text(s, 25, MUTED), -0.35, y)
                 for s, y in (("its share", 2.23), ("× weight", 1.15), ("= product", 0.35))]
        shares = [put(text(f"{100 * share[c]:.1f}%", 23, BG if share[c] > 0.12 else INK), x, 2.25).set_z_index(6)
                  for c, x in zip(used, xs)]
        places = [put(text(f"{PLACES[c]:.0f}", 34, ADDS), x, 1.15) for c, x in zip(used, xs)]
        products = [put(text(f"{share[c] * PLACES[c]:.2f}", 28, INK), x, 0.35) for c, x in zip(used, xs)]
        mark = ValueTracker(used[0])  # which column is being added up

        def column(m: Drawn) -> None:
            c = int(np.clip(mark.get_value(), used[0], used[-1]))
            m.set_loop(image.corners((0, 255), (16 * c, 16 * c + 15)))
        beam = Drawn(column, INK, 3, z=6)
        self.add(*frames, *fills, beam)
        self.say("How large a share does each column hold?")
        self.play(*self.fade(1, frames, beam), FadeIn(names[0]), run_time=0.4)
        for i, c in enumerate(used):
            mark.set_value(c)
            self.play(*self.fade(float(share[c] / share.max()), fills[i]), FadeIn(shares[i]), run_time=0.35)
            self.hold(0.15)
        self.hold(0.6)
        self.say("Times the locked weight of the column, and add everything up.")
        self.play(*self.fade(0, beam), FadeIn(names[1]), LaggedStart(*map(FadeIn, places), lag_ratio=0.2), run_time=0.9)
        self.hold(0.6)
        self.play(FadeIn(names[2]), LaggedStart(*map(FadeIn, products), lag_ratio=0.2), run_time=0.9)
        assert np.isclose((share * PLACES).sum(), answer[0], atol=0.01)
        self.play(FadeIn(put(text(f"add them all up: {answer[0]:.1f}", 42, INK), 3.4, -0.75)), run_time=0.4)
        self.hold(1.4)

        def straight(axis: int) -> Drawn:
            def draw_line(m: Drawn) -> None:
                v = answer[axis]
                a, b = image.spot([v, v], [-12, 256]) if axis == 0 else image.spot([-12, 256], [v, v])
                m.set_segments(a[None], b[None])
            return Drawn(draw_line, COORDS, 5, z=7)
        lines = [straight(0), straight(1)]
        self.add(*lines)
        self.say("Out comes x: the average place of everything colored in.", parts={"x": COORDS})
        results = [put(text(f"{name} = {v:.1f}", 54, COORDS), x, -2.1) for name, v, x in zip("xy", answer, (1.6, 5.0))]
        self.play(*self.fade(1, lines[0]), FadeIn(results[0]), run_time=0.5)
        self.hold(2.7)
        self.say("With the weights of the rows, out comes y.", parts={"y.": COORDS})
        self.play(*self.fade(1, lines[1]), FadeIn(results[1]), run_time=0.5)
        self.hold(1.6)
        truth = cross(image, center, 0.17)
        self.add(*truth)
        self.play(*self.fade(1, truth), run_time=0.3)
        self.hold(1.8)


class NoDenseLayer(Explainer):
    """What is left of the 8 million parameters, to scale."""

    def construct(self) -> None:
        steps, dense = (int(n) for n in D["sizes"])
        scoring = int(G["sizes"][1])
        assert steps == G["sizes"][0]
        big, bottom, x = 6.1, -2.55, 3.3
        size = ValueTracker(big)

        def square(m: Drawn, x: float, side: float) -> None:
            m.set_loop(np.array([[x - side / 2, bottom + side, 0], [x + side / 2, bottom + side, 0],
                                 [x + side / 2, bottom, 0], [x - side / 2, bottom, 0]]))
        left = Drawn(lambda m: square(m, -4.4, big * np.sqrt(steps / dense)), FILTER, 0, fill=1)
        right = Drawn(lambda m: square(m, x, size.get_value()), ADDS, 0, fill=1)
        ghost = Drawn(lambda m: square(m, x, big), "#5d6875", 2)
        words = [put(text("all the shrinking steps", 32, FILTER), -4.4, -0.55),
                 put(text(f"{steps:,} parameters", 28, INK), -4.4, -1.15)]
        old = [put(text(s, q, BG), x, y).set_z_index(5)
               for s, q, y in (("the dense layer", 40, 0.8), (f"{dense:,}", 48, -0.1), ("parameters", 32, -0.7))]
        self.add(ghost, left, right)
        self.say("The other network had to learn all of this, to give a position.")
        self.play(*self.fade(1, left, right), *map(FadeIn, [*words, *old]), run_time=0.6)
        self.hold(2.7)
        self.say(f"Here, the scoring layer learns {scoring} numbers instead.", parts={f"{scoring} numbers": ADDS})
        ghost.shown.set_value(1)
        self.play(*map(FadeOut, old), run_time=0.3)
        self.play(size.animate.set_value(big * np.sqrt(scoring / dense)), run_time=1.6)
        new = [put(text("the scoring layer", 36, ADDS), x, 0.5), put(text(f"{scoring}", 54, ADDS), x, -0.5),
               put(text("parameters", 30, INK), x, -1.0)]
        point = Drawn(lambda m: m.set_segments(np.array([[x, -1.4, 0], [x, -2.4, 0], [x, -2.4, 0]]),
                                               np.array([[x, -2.4, 0], [x - 0.12, -2.22, 0], [x + 0.12, -2.22, 0]])),
                      INK, 3)
        self.add(point)
        self.play(*self.fade(1, point), *map(FadeIn, new), run_time=0.5)
        self.hold(3)


class BeforeTraining(Explainer):
    """How it learns: before the first step."""

    def construct(self) -> None:
        shares, answer, center = G["stage_weights"][0, 0].astype(float), G["stage_answer"][0, 0], D["center"]
        assert G["stages"][0] == 0
        image = Panel(D["image"], (-2.7, 0.45), 5.8, shown=1)
        over = tint(shares, image)
        dot, truth = marker(image, answer, COORDS, 0.14), cross(image, center)
        self.add(image, over, *dot, *truth)
        self.say("How does the scoring layer learn to color in the shape?",
                 parts={"scoring layer": FILTER, "color in": ADDS})
        self.hold(3)
        self.say("At first, its 129 numbers are random. Every cell gets a little of the vote.")
        note = [put(text("largest share", 28, MUTED), 3.8, 2.1),
                put(text(f"{100 * shares.max():.1f}%", 60, ADDS), 3.8, 1.2)]
        self.play(*self.fade(1, over), *map(FadeIn, note), run_time=0.6)
        self.hold(2.9)
        self.say("So the answer lands near the middle of the image.", parts={"the answer": COORDS})
        off = np.linalg.norm(answer - center)
        away = [put(text("its answer is", 28, MUTED), 3.8, -0.4),
                put(text(f"{off:.0f} px off", 60, COORDS), 3.8, -1.3)]
        self.play(*self.fade(1, dot), run_time=0.4)
        self.play(*self.fade(1, truth), *map(FadeIn, away), run_time=0.4)
        self.hold(2.8)


CHANGE = 1.6  # step size in the example rows


class ExampleRow:
    """Eight made-up boxes before training. All scores are 0.2, so all shares are equal and the answer is 4.5. The
    change of a score follows from the real rule: step x share x (place - answer), toward the true center."""

    places = np.arange(1, 9.0)
    before = 0.2
    answer = 4.5

    def __init__(self, center: int) -> None:
        self.center = center
        self.on = abs(self.places - center) <= 1
        shares = np.full(8, 1 / 8)
        assert (shares * self.places).sum() == self.answer
        self.change = CHANGE * shares * (self.places - self.answer) * np.sign(center - self.answer)
        after = np.exp(self.before + self.change)
        self.after = float((after * self.places).sum() / after.sum())

    @property
    def raised(self) -> np.ndarray:
        return self.change > 0


def pointer(at: Any, y: float, color: str, x0: float, gap: float) -> Drawn:
    """An arrow that points down at a place in a row of boxes."""
    def draw_it(m: Drawn) -> None:
        x = x0 + (at() - 1) * gap
        m.set_segments(np.array([[x, y + 0.5, 0], [x, y, 0], [x, y, 0]]),
                       np.array([[x, y, 0], [x - 0.13, y + 0.18, 0], [x + 0.13, y + 0.18, 0]]))
    return Drawn(draw_it, color, 5, z=8)


def sign_of(raised: bool, size: float) -> Any:
    return text("+" if raised else "−", size, ADDS if raised else SUBTRACTS)


class WhichBoxes(Explainer):
    """An example row: which scores have to change so that the answer moves to the right?"""

    def construct(self) -> None:
        row, gap = ExampleRow(6), 1.45
        xs = (row.places - 4.5) * gap + 0.75
        frames, fills = boxes(xs, 1.75, 1.15, CIRCLE_HEX)
        places = [put(text(f"{p:.0f}", 34, MUTED), x, 0.72) for p, x in zip(row.places, xs)]
        now = ValueTracker(row.answer)
        mine = pointer(now.get_value, 2.45, COORDS, xs[0], gap)
        true = pointer(lambda: row.center, 2.45, INK, xs[0], gap)
        self.add(*frames, *fills, mine, true)
        self.say("What has to change? First an example, with a single row of boxes.")
        self.play(*self.fade(1, frames, [f for f, on in zip(fills, row.on) if on]), *map(FadeIn, places), run_time=0.5)
        self.hold(3)
        self.say("Before training, all scores are the same, here 0.2.")
        label = put(text("score", 28, MUTED), -5.95, -0.2)
        scores = [put(text(f"{row.before}", 34, INK), x, -0.2) for x in xs]
        self.play(FadeIn(label), *map(FadeIn, scores), run_time=0.4)
        self.hold(2.8)
        self.say("So all shares are equal, and the answer is the middle, 4.5.", parts={"the answer": COORDS})
        here = always_redraw(lambda: put(text(f"answer {now.get_value():.1f}", 28, COORDS),
                                         xs[0] + (now.get_value() - 1) * gap - 0.95, 3.0))
        there = put(text("true center 6", 28, INK), xs[5] + 1.2, 3.0)
        self.add(here)
        self.play(*self.fade(1, mine), run_time=0.4)
        self.hold(2.4)
        self.play(*self.fade(1, true), FadeIn(there), run_time=0.4)
        self.say("It should be 6. Which boxes should count more, to move it to the right?")
        self.hold(4)
        self.say("Every box to the right of the answer. Its score is raised.", parts={"raised": ADDS})
        signs_ = [sign_of(bool(u), 64).move_to([x, -1.05, 0]) for u, x in zip(row.raised, xs)]
        self.play(LaggedStart(*(FadeIn(q) for q, u in zip(signs_, row.raised) if u), lag_ratio=0.2, run_time=0.9))
        self.hold(2.8)
        self.say("Every box to the left of it: its score is lowered.", parts={"lowered": SUBTRACTS})
        self.play(LaggedStart(*(FadeIn(q) for q, u in zip(signs_, row.raised) if not u), lag_ratio=0.2, run_time=0.9))
        self.hold(2.8)
        self.say("The further away a box is, the more its score changes.")
        new = [put(text(signs(f"{row.before + d:.1f}"), 38, ADDS if d > 0 else SUBTRACTS), x, -2.1)
               for d, x in zip(row.change, xs)]
        self.play(FadeIn(put(text("new score", 28, MUTED), -5.95, -2.1)), *map(FadeIn, new), run_time=0.5)
        self.hold(3.2)
        self.say(f"Now the right side counts more, and the answer moves from 4.5 to {row.after:.1f}.",
                 parts={"the answer": COORDS})
        self.play(now.animate.set_value(row.after), run_time=1.4)
        self.hold(3)
        self.say("All three boxes of the shape got a plus. So did box 8, by luck.", parts={"a plus": ADDS})
        glow = [frame(x - 0.42, x + 0.42, -1.48, -0.62, c, 3, z=7)
                for x, c in ((xs[4], CIRCLE_HEX), (xs[5], CIRCLE_HEX), (xs[6], CIRCLE_HEX), (xs[7], MUTED))]
        self.add(*glow)
        self.play(*self.fade(1, glow), run_time=0.4)
        self.hold(4)


def draw_row(row: ExampleRow, xs: np.ndarray, y: float, side: float, size: float) -> tuple[list[Drawn], list[Any]]:
    """One example image as a row of boxes with a plus or a minus in each."""
    frames, fills = boxes(xs, y, side, CIRCLE_HEX)
    words = [sign_of(bool(u), size).move_to([x, y, 0]).set_z_index(9) for u, x in zip(row.raised, xs)]
    for word, on, u in zip(words, row.on, row.raised):
        if on:
            word.set_color("#7a5a00" if u else "#4b2bb0")  # dark enough to read on the shape
    return [*frames, *(f for f, on in zip(fills, row.on) if on)], words


class TheOtherSide(Explainer):
    """A second example, with the shape on the other side, and the count over both."""

    def construct(self) -> None:
        rows, gap = [ExampleRow(6), ExampleRow(3)], 1.2
        xs = (rows[0].places - 4.5) * gap - 0.35
        ys = 2.1, 0.25
        self.say("The next image has its shape on the left. Now the left side is raised.", parts={"raised": ADDS})
        names = [put(text(f"image {i + 1}", 28, MUTED), -6.1, y - 0.12) for i, y in enumerate(ys)]
        drawn = [draw_row(r, xs, y, 1.0, 56) for r, y in zip(rows, ys)]
        for things, _ in drawn:
            self.add(*things)
        self.play(*self.fade(1, drawn[0][0]), *map(FadeIn, [*drawn[0][1], names[0]]), run_time=0.5)
        self.hold(0.8)
        self.play(*self.fade(1, drawn[1][0]), FadeIn(names[1]), run_time=0.5)
        mark = pointer(lambda: rows[1].answer, ys[1] + 0.62, COORDS, xs[0], gap)
        self.add(mark)
        self.play(*self.fade(1, mark), run_time=0.3)
        self.play(LaggedStart(*map(FadeIn, drawn[1][1]), lag_ratio=0.1, run_time=0.9))
        self.hold(2.8)
        self.say("Again, all boxes of the shape get a plus. They are where the answer has to go.",
                 parts={"a plus": ADDS})
        self.hold(4)
        self.say("But box 8 had a plus before, and gets a minus now.", parts={"a plus": ADDS, "a minus": SUBTRACTS})
        rim = frame(xs[7] - 0.6, xs[7] + 0.6, -0.4, 2.75, INK, 4, z=11)
        self.add(rim)
        self.play(*self.fade(1, rim), run_time=0.4)
        self.hold(3.6)
        shape = sum(int((r.raised & r.on).sum()) for r in rows), sum(int(r.on.sum()) for r in rows)
        other = sum(int((r.raised & ~r.on).sum()) for r in rows), sum(int((~r.on).sum()) for r in rows)
        self.say("Count the plus signs in both images:")
        self.play(*self.fade(0, rim), run_time=0.2)
        counts = [put(text(f"{name}: {k} of {n} raised", 36, c), -0.35, y) for name, (k, n), c, y in (
            ("shape boxes", shape, CIRCLE_HEX, -1.35), ("background boxes", other, INK, -2.2))]
        self.play(FadeIn(counts[0]), run_time=0.4)
        self.hold(1.2)
        self.play(FadeIn(counts[1]), run_time=0.4)
        self.hold(3)


class TenExamples(Explainer):
    """Ten example images under each other."""

    centers = 6, 3, 7, 2, 5, 6, 2, 7, 4, 3

    def construct(self) -> None:
        rows, gap, side = [ExampleRow(c) for c in self.centers], 0.62, 0.5
        xs = (rows[0].places - 4.5) * gap - 3.6
        self.say("Ten example images, each with its shape somewhere else.")
        drawn = [draw_row(r, xs, 3.1 - 0.6 * i, side, 34) for i, r in enumerate(rows)]
        for things, _ in drawn:
            self.add(*things)
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, a), *map(FadeIn, b)) for a, b in drawn), lag_ratio=0.35,
                              run_time=3.2))
        self.hold(1.4)
        shape = sum(int((r.raised & r.on).sum()) for r in rows), sum(int(r.on.sum()) for r in rows)
        other = sum(int((r.raised & ~r.on).sum()) for r in rows), sum(int((~r.on).sum()) for r in rows)
        x = 3.0
        self.say("The shape is always around the place the answer has to move to.", parts={"The shape": CIRCLE_HEX})
        self.play(FadeIn(put(text("shape boxes", 32, CIRCLE_HEX), x, 2.3)),
                  FadeIn(put(text(f"{shape[0]} of {shape[1]} raised", 48, ADDS), x, 1.45)), run_time=0.5)
        self.hold(4)
        self.say("A background box is raised in one image and lowered in the next.",
                 parts={"raised": ADDS, "lowered": SUBTRACTS})
        self.play(FadeIn(put(text("background boxes", 32, INK), x, -0.1)),
                  FadeIn(put(text(f"{other[0]} of {other[1]} raised", 48, SUBTRACTS), x, -0.95)), run_time=0.5)
        rim = frame(xs[7] - 0.31, xs[7] + 0.31, -2.62, 3.42, INK, 4, z=11)
        self.add(rim)
        self.play(*self.fade(1, rim), run_time=0.4)
        self.hold(4)


class ErrorOnTheLines(Explainer):
    """The error travels back along the locked lines, and tells the cells what they should have done."""

    def construct(self) -> None:
        shares, answer, center = G["stage_weights"][0, 0].astype(float), G["stage_answer"][0, 0], D["center"]
        view = View(TURN, TILT, (0, 0, 0), 14.6)
        layer, cells = shares_plate(view, shares)
        dot, lock = unit(XY[0]), padlock(3.4, 0.3, 0.8)[0]
        for q in lock:
            q.set_z_index(q.z_index + 20)
        grown, back = ValueTracker(1), ValueTracker(0)
        lines = bundles(cells, XY[0], True, ["#56616d"] * 16, grown)
        for q in (*lines, dot, *lock):
            q.shown.set_value(1)
        self.add(*layer.parts, *lines, dot, *lock)
        assert answer[0] > center[0]
        words = [put(text(f"x = {answer[0]:.0f}", 44, COORDS), 5.55, 2.9),
                 put(text(f"should be {center[0]:.0f}", 30, INK), 5.6, 1.6)]
        self.say("How do the cells hear about it? The error travels back through the locked layer.",
                 parts={"The error": COORDS})
        self.play(*map(FadeIn, words), run_time=0.4)
        self.hold(3.6)
        self.say("x came out too large. So the message goes back along every line:")
        start = cells.reshape(16, 16, 3)
        colors = [ADDS if v < answer[0] else SUBTRACTS for v in PLACES]

        def message(m: Drawn, k: int) -> None:
            m.set_segments(np.broadcast_to(XY[0], (16, 3)), XY[0] + (start[:, k] - XY[0]) * back.get_value())
        told = [Drawn(lambda m, k=k: message(m, k), c, 2, z=14, shown=1) for k, c in enumerate(colors)]
        self.add(*told)
        self.play(back.animate.set_value(1), run_time=1.8)
        self.hold(1.4)
        smaller = put(text("score lowered", 34, SUBTRACTS), -2.0, -2.4)
        larger = put(text("score raised", 34, ADDS), -5.5, -2.4)
        self.say("Cells to the right of the answer hear: a smaller share, please.", parts={"smaller": SUBTRACTS})
        self.play(FadeIn(smaller), *self.fade(0.12, [q for q, c in zip(told, colors) if c == ADDS]), run_time=0.4)
        self.hold(3.4)
        self.say("Cells to the left of it hear: a larger share, please.", parts={"larger": ADDS})
        self.play(FadeIn(larger), *self.fade(1, [q for q, c in zip(told, colors) if c == ADDS]),
                  *self.fade(0.12, [q for q, c in zip(told, colors) if c != ADDS]), run_time=0.4)
        self.hold(3.4)
        self.say("ReLU and softmax have no weights to learn, either. The error passes through.")
        self.play(*self.fade(1, told), run_time=0.4)
        self.hold(3.8)


class RaisedInTheImage(Explainer):
    """The same rule for one real image, in both directions."""

    def construct(self) -> None:
        answer, center = G["stage_answer"][0, 0], D["center"]
        image = Panel(D["image"], (-2.7, 0.45), 5.8, shown=1)
        change = G["push_circle"].astype(float)
        over = changes(change, image, abs(change).max())
        dot, truth = marker(image, answer, COORDS, 0.14), cross(image, center)
        for d in (*dot, *truth):
            d.shown.set_value(1)
        a, b = image.spot(*answer), image.spot(*center)
        way = (b - a) / np.linalg.norm(b - a)
        side = np.array([-way[1], way[0], 0])
        arrow = Drawn(lambda m: m.set_segments(
            np.array([a + way * 0.2, b - way * 0.28, b - way * 0.28]),
            np.array([b - way * 0.28, b - way * 0.46 + side * 0.14, b - way * 0.46 - side * 0.14])), INK, 5, z=19)
        up = [VGroup(*(text("+" if change[r, c] > 0 else "−", 20, INK).move_to(image.spot(16 * c + 8, 16 * r + 8))
                       for r in range(16) for c in range(16) if (change[r, c] > 0) == plus)).set_z_index(12)
              for plus in (True, False)]
        self.add(image, over, *dot, *truth, arrow)
        self.say("Back to the real image: 256 cells, and the answer should move this way.")
        self.play(*self.fade(1, arrow), run_time=0.4)
        self.hold(3.4)
        self.say("The same rule. On the side it should move to, every score is raised.", parts={"raised": ADDS})
        key = [put(text("+  score raised", 34, ADDS), 3.8, 1.3), put(text("−  score lowered", 34, SUBTRACTS), 3.8, 0.4)]
        self.play(*self.fade(1, over), FadeIn(up[0]), FadeIn(key[0]), run_time=0.6)
        self.hold(3.2)
        self.say("On the other side, every score is lowered.", parts={"lowered": SUBTRACTS})
        self.play(FadeIn(up[1]), FadeIn(key[1]), run_time=0.4)
        self.hold(3)
        self.say("The whole shape gets a plus. But so does a lot of background, by luck.", parts={"plus": ADDS})
        self.hold(3.8)


class ManyImages(Explainer):
    """The same on ten real images: only the scores on the shape are raised nearly every time."""

    def construct(self) -> None:
        side = 2.42
        panels = [Panel(p, ((i % 5 - 2) * 2.62, 1.85 - (i // 5) * 2.62), side)
                  for i, p in enumerate(G["push_pictures"])]
        overs = [changes(v, p, abs(v).max()) for v, p in zip(G["push_first"].astype(float), panels)]
        plain = []  # the same pictures in two grays, or the two colors would get lost
        for p, c in zip(panels, G["push_centers"].astype(int)):
            shape = (p.cells == p.cells[c[1], c[0]]).all(axis=-1)
            plain.append(Panel(np.where(shape[..., None], 175, 45).repeat(3, axis=-1).astype(np.uint8),
                               p.pose.points[0, :2], side, z=1))
        self.add(*panels, *plain, *overs)
        self.say("Ten real images. Yellow: score raised. Violet: score lowered.")
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, p)) for p in panels), lag_ratio=0.1, run_time=1))
        self.hold(1)
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, q, o)) for q, o in zip(plain, overs)),
                              lag_ratio=0.3, run_time=3))
        self.hold(1.5)
        self.say("The background is raised in one image, and lowered in the next.",
                 parts={"raised": ADDS, "lowered": SUBTRACTS})
        self.hold(4)
        self.say("The scores on the shape are raised nearly every time.", parts={"raised": ADDS})
        rims = []
        for p, c in zip(panels, G["push_centers"]):
            at = p.spot(*c)
            turn = np.linspace(0, 2 * np.pi, 49)
            ring = 0.62 * np.stack([np.cos(turn), np.sin(turn), 0 * turn], axis=1)
            rims.append(Drawn(lambda m, at=at, ring=ring: m.set_points_as_corners(at + ring), INK, 3, z=9))
        self.add(*rims)
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, r)) for r in rims), lag_ratio=0.15, run_time=1.4))
        self.hold(3.2)


class RaisedCount(Explainer):
    """The count over 400 real images."""

    def construct(self) -> None:
        shares = [round(100 * float(v)) for v in G["pushed_up"]]
        self.say("Counted on 400 real images, before the first step of training:")
        cells = []
        for x, share, name in zip((-3.5, 3.5), shares, ("a cell on the shape", "a cell in the background")):
            colors = np.where(np.arange(100).reshape(10, 10, 1) < share, rgb(ADDS), rgb(SUBTRACTS)).astype(np.uint8)
            block = Panel(colors, (x, 0.75), 3.7)
            mesh = block.grid(color=BG, width=6)
            words = [put(text(name, 34, INK), x, 2.9), put(text(f"raised in {share} of 100 cases", 38, ADDS), x, -1.95)]
            cells.append((block, mesh, words))
        for block, mesh, words in cells:
            self.add(block, mesh)
        for i, (block, mesh, words) in enumerate(cells):
            self.play(*self.fade(1, block, mesh), FadeIn(words[0]), run_time=0.6)
            self.play(FadeIn(words[1]), run_time=0.4)
            self.hold(2.4)
            if i == 0:
                self.say("On the shape nearly always, in the background less than half of the time.",
                         parts={"nearly always": ADDS})
        self.hold(3)
        self.say("In the background, it mostly cancels out. On the shape, it adds up.", parts={"it adds up": ADDS})
        self.hold(4)


class OneLayerForAll(Explainer):
    """Why this teaches the network about shapes, and not about places."""

    def construct(self) -> None:
        pictures, change, centers = G["push_pictures"], G["push_first"].astype(float), G["push_centers"].astype(int)
        shape = np.array([(p == p[c[1], c[0]]).all(axis=-1) for p, c in zip(pictures, centers)])
        cover = shape.reshape(-1, 16, 16, 16, 16).mean(axis=(2, 4))
        # one place that is background in all of the first five images, and in each a cell that sees some of the edge
        free = np.argwhere((cover[:5] == 0).all(axis=0) & (np.sign(change[:5]).std(axis=0) > 0.9))
        row, col = next((r, c) for r, c in free if 2 <= r <= 13 and 2 <= c <= 13)

        def seen(i: int, r: int, c: int) -> float:
            """How much of what this cell sees is shape."""
            return float(shape[i][max(0, 16 * r - 15):16 * r + 16, max(0, 16 * c - 15):16 * c + 16].mean())

        def nearest(i: int) -> tuple[int, int]:
            """The cell nearest to the center of the shape that sees some of its edge."""
            found = [(int(r), int(c)) for r, c in np.argwhere(cover[i] > 0.5) if 0.5 < seen(i, r, c) < 0.9]
            return min(found, key=lambda q: np.hypot(16 * q[1] + 8 - centers[i][0], 16 * q[0] + 8 - centers[i][1]))
        on = [nearest(i) for i in range(5)]
        self.say("What can the network learn from that? It has one scoring layer for all cells.",
                 parts={"one scoring layer": FILTER})
        box = [frame(-2.2, 2.2, -0.4, 1.0, FILTER, 5, z=3)]
        words = [put(text("scoring layer", 40, FILTER), 0, 0.35), put(text("the same 129 numbers", 26, INK), 0, -0.12)]
        self.add(*box)
        self.play(*self.fade(1, box), *map(FadeIn, words), run_time=0.5)
        self.hold(3.4)

        def views(cells: Sequence[tuple[int, int]], y: float) -> tuple[list[Any], list[Any]]:
            things: list[Any] = []
            marks = []
            for i, (r, c) in enumerate(cells):
                x = (i - 2) * 2.0 + 1.0
                panel = Panel(pictures[i], (x, y), 1.15, (16 * c + 0.5, 16 * r + 0.5), VIEW)
                things += [panel, panel.frame(MUTED, 2)]
                marks.append(sign_of(change[i][r, c] > 0, 50).move_to([x + 0.85, y, 0]))
            return things, marks
        self.say("It cannot remember a place. Here is the same place in five images.")
        below, below_marks = views([(row, col)] * 5, -1.75)
        self.add(*below)
        self.play(*self.fade(1, below), FadeIn(put(text("same place", 26, MUTED), -5.6, -1.85)), run_time=0.5)
        self.play(LaggedStart(*map(FadeIn, below_marks), lag_ratio=0.2, run_time=1))
        self.hold(3.4)
        self.say("It only gets what a cell looks like. Cells on the shape, in the same five images:")
        above, above_marks = views(on, 2.35)
        self.add(*above)
        self.play(*self.fade(1, above), FadeIn(put(text("on the shape", 26, MUTED), -5.6, 2.25)), run_time=0.5)
        self.play(LaggedStart(*map(FadeIn, above_marks), lag_ratio=0.2, run_time=1))
        self.hold(3.4)
        self.say("So it learns to give a high score to what looks like shape.", parts={"a high score": ADDS})
        self.hold(4)


class ErrorTravelsBack(Explainer):
    """One step of training changes every learned layer at once."""

    def construct(self) -> None:
        m = Machine()
        for d in m.everything():
            d.shown.set_value(1)
        for layer in m.net:
            for q in layer.parts:
                if hasattr(q, "filled"):
                    q.filled.set_value(1)
        self.add(*m.everything(), *m.lower_words(), *m.brace)
        for word in m.lower_words():
            word.set_z_index(13)  # above the line that follows
        self.say("How far back does this go? The error starts at the answer.", parts={"The error": COORDS})
        spot = ValueTracker(0)  # how far back the error has come
        y = m.low
        corner = [np.array(p) for p in m.turns]
        path = np.array([[4.3, y], [2.1, y], [-2.05, y], [-5.75, y], corner[2], corner[1],
                         *(m.middle(layer)[:2] for layer in reversed(m.net[1:]))])
        length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])

        def trail(d: Drawn) -> None:
            t = spot.get_value() * length[-1]
            ts = np.append(length[length < t], t)
            points = np.stack([np.interp(ts, length, path[:, 0]), np.interp(ts, length, path[:, 1]), 0 * ts], axis=1)
            d.set_points_as_corners(points if len(points) > 1 else np.repeat(points, 2, axis=0))
        line = Drawn(trail, COORDS, 7, z=12, shown=1)
        self.add(line)
        self.hold(3.2)
        self.say("It travels back through the locked layer and softmax, to the scoring layer,",
                 parts={"scoring layer": FILTER})
        self.play(spot.animate(rate_func=linear).set_value(length[3] / length[-1]), run_time=2.4)
        self.hold(1.4)
        self.say("and on through all four shrinking layers.", parts={"four shrinking layers": FILTER})
        self.play(spot.animate(rate_func=linear).set_value(1), run_time=2.4)
        self.hold(1.2)
        self.say("So in every step of training, all learned layers change together.",
                 parts={"all learned layers": FILTER})
        self.hold(3.8)


class Stages(Explainer):
    """The coloring appears: the real network after more and more steps of training."""

    def construct(self) -> None:
        stages, side = G["stages"], 3.3
        pictures = [D["image"], *G["large_pictures"]]
        panels = [Panel(p, ((i - 1.5) * 3.5, 0.95), side, shown=1) for i, p in enumerate(pictures)]
        overs = [tint(G["stage_weights"][0, i], p) for i, p in enumerate(panels)]
        now = ValueTracker(0)  # which stage is shown
        places = G["stage_answer"].astype(float)

        def answer(i: int) -> list[Any]:
            return [np.interp(now.get_value(), range(len(stages)), places[:, i, k]) for k in (0, 1)]
        dots = [d for i, p in enumerate(panels) for d in marker(p, lambda i=i: answer(i), COORDS, 0.1)]
        self.add(*panels, *overs, *dots)

        def label(i: int) -> list[Any]:
            step = int(stages[i])
            name = "before training" if step == 0 else f"after {step:,} step" + ("s" if step > 1 else "")
            share, miss = 100 * float(G["stage_on_shape"][i]), float(G["stage_miss"][i])
            share_, miss_ = f"{share:.{int(share > 99.5)}f}%", f"{miss:.{0 if miss > 10 else 1 if miss > 1 else 2}f} px"
            return [put(text(name, 44, INK), 0, -1.55),
                    put(text(f"{share_} of the vote on the shape", 36, ADDS), -3.2, -2.4),
                    put(text(f"typically {miss_} off", 36, COORDS), 3.8, -2.4)]
        words = label(0)
        self.say("Watch the coloring appear, on four images.", parts={"coloring": ADDS})
        self.play(*self.fade(1, overs, dots), *map(FadeIn, words), run_time=0.6)
        self.hold(2.5)
        for i in range(1, len(stages)):
            new = label(i)
            if i == 1:
                self.say("One single step, and most of the vote is on the shape.")
            if i == 4:
                self.say("Nobody ever told it which cells belong to the shape.")
            if stages[i] == 100:
                self.say("The rest of training makes the coloring even, and the answer exact.")
            for j, over in enumerate(overs):
                shares = G["stage_weights"][i, j].astype(float)
                over.opacity = shares / shares.max() * 0.85
                over.redraw()
            self.play(*map(FadeOut, words), run_time=0.1)
            self.play(*map(FadeIn, new), now.animate.set_value(i), run_time=0.4)
            words = new
            self.hold(3 if i == 1 else 1.3)
        self.hold(2.4)
        self.pause()


class TheRingAgain(Explainer):
    """The picture this video opened with, and what both networks say about it."""

    def construct(self) -> None:
        ring, center = G["hollow_pictures"][1], G["hollow_center"]
        xs, side = (-3.6, 3.6), 4.7
        found = G["ring_dense"][1], G["hollow_answer"]
        panels = [Panel(ring, (x, 0.75), side, tuple(center), 120) for x in xs]
        over = tint(G["hollow_weights"], panels[1])
        over.pose.to(center=(*center / 16, 0), width=120 / 16)
        over.redraw()
        shown = [missed(p, a, center) for p, a in zip(panels, found)]
        self.add(*panels, over, *shown[0], *shown[1])
        names = [put(text(s, 28, c), x, 3.3) for s, c, x in zip(
            ("dense layers", "average"), (ADDS, COORDS), xs)]
        note = put(text("both trained on filled shapes only: neither ever saw a ring", 24, MUTED), 0, -2.85)
        self.say("And the ring? Neither of the two networks has ever seen one.")
        self.play(*self.fade(1, panels, shown[0]), *map(FadeIn, [*names, note]), run_time=0.5)
        off = [float(np.linalg.norm(a - center)) for a in found]
        self.play(FadeIn(put(text(f"{off[0]:.1f} px off", 40, INK), xs[0], -2.25)), run_time=0.3)
        self.hold(2.8)
        self.say("This one colors in what looks like shape, and takes the average place.", parts={"colors in": ADDS})
        self.play(*self.fade(1, over), run_time=0.6)
        self.play(*self.fade(1, shown[1]), FadeIn(put(text(f"{off[1]:.1f} px off", 40, COORDS), xs[1], -2.25)),
                  run_time=0.4)
        self.hold(4)


class MoreExact(Explainer):
    """Both networks in numbers, over three trainings each."""

    def construct(self) -> None:
        xs = 0.6, 4.7
        self.say("The whole network has 86 times fewer learned numbers than the other one.")
        heads = [put(text(s, 34, c), x, 2.55) for s, c, x in zip(("dense layers", "average"), (ADDS, COORDS), xs)]
        old, new = 8_488_581, int(G["sizes"][2])
        assert round(old / new) == 86 and new == 98_436
        rows = [("learned numbers", f"{old:,}", f"{new:,}", 1.3),
                ("typical miss", "0.14 to 0.34 px", "0.04 to 0.12 px", -0.1)]
        self.play(*map(FadeIn, [*heads, *(put(text(w, 36, c), x, 1.3) for w, c, x in (
            (rows[0][0], MUTED, -4.0), (rows[0][1], INK, xs[0]), (rows[0][2], INK, xs[1])))]), run_time=0.5)
        self.hold(3.4)
        self.say("And it is closer: typically around a tenth of a pixel, or less.")
        self.play(*map(FadeIn, [put(text(w, 36, c), x, -0.1) for w, c, x in (
            (rows[1][0], MUTED, -4.0), (rows[1][1], INK, xs[0]), (rows[1][2], COORDS, xs[1]))]), run_time=0.5)
        note = "on clean, filled shapes of four sizes, three trainings each. Typical: half of all images do better"
        self.play(FadeIn(put(text(note, 23, MUTED), 0, -1.5)), run_time=0.3)
        self.hold(3.8)
        self.say("The idea is not new. It is known as a soft-argmax.")
        self.hold(3.4)


class TheBoard(Explainer):
    """The scoreboard of the series, with its first test filled in."""

    def construct(self) -> None:
        rims, columns = scoreboard({"clean shapes": ("0.14", "0.04", "0.20")})
        self.add(*rims)
        notes = [put(text("typical miss, in px", 24, MUTED), -5.35, 2.45),
                 put(text("all three trained on clean, filled shapes of 20 to 128 px, tested at 64 to 96 px, "
                          "three trainings each", 22, MUTED), 0, -2.45)]
        self.say("A third kind of network draws a map and points at its brightest spot.", parts={"map": MAP})
        self.play(*self.fade(1, rims), *map(FadeIn, [*notes, *(w for c in columns.values() for w in c)]), run_time=0.6)
        self.hold(3.6)
        self.say("On clean shapes, the average wins. But that is the easiest test.", parts={"the average": COORDS})
        self.hold(4)


class Diagnosis(Explainer):
    """What to take away, and the question the next video opens with."""

    def construct(self) -> None:
        rim, lines = diagnosis("A huge layer, for a simple question.", "Is it learning something you already know?",
                               "Write it in, and lock it.")
        self.add(rim)
        self.say("Do not make a network learn what you already know.")
        self.play(*self.fade(1, rim), FadeIn(lines[0]), run_time=0.5)
        self.hold(1.6)
        self.play(FadeIn(lines[1]), run_time=0.5)
        self.hold(1.6)
        self.play(FadeIn(lines[2]), run_time=0.5)
        self.hold(2.6)
        self.say("But how can a cell know it is on the shape, if all it sees is one color?")
        self.hold(4)


class HowCouldItKnow(Explainer):
    """The problem: the same view, inside a shape and in the background."""

    ask = True

    def parts(self) -> tuple[Any, ...]:
        xs, y, side = (-3.6, 3.6), 1.05, 4.7
        pictures = G["swap_pictures"]
        panels = [Panel(p, (x, y), side) for p, x in zip(pictures, xs)]
        col, row = G["large_centers"][1].astype(int)
        ink = pictures[0][row, col]
        flat = [np.array([[(p[max(0, 16 * r - 15):16 * r + 16, max(0, 16 * c - 15):16 * c + 16] == ink).all()
                           and 1 <= r <= 14 and 1 <= c <= 14 for c in range(16)] for r in range(16)]) for p in pictures]
        found = np.argwhere(flat[0])
        inside = found[len(found) // 2]
        outside = min(np.argwhere(flat[1]).tolist(), key=lambda q: abs(q[0] - inside[0]) + abs(q[1] - 3))
        cells = [(int(r), int(c)) for r, c in (inside, outside)]
        looks = [window(p, c, r) for p, (r, c) in zip(panels, cells)]
        views = [Panel(p, (x - 0.9, -2.05), 1.1, (16 * c + 0.5, 16 * r + 0.5), VIEW)
                 for p, x, (r, c) in zip(pictures, xs, cells)]
        rims = [v.frame(INK, 3) for v in views]
        sees = [put(text("it sees", 26, MUTED), x - 2.15, -2.15) for x in xs]
        titles = [put(text(s, 28, INK), x, 3.55) for s, x in zip(("inside the shape", "in the background"), xs)]
        return xs, panels, cells, looks, views, rims, sees, titles

    def construct(self) -> None:
        xs, panels, _, looks, views, rims, sees, titles = self.parts()
        self.add(*panels, *looks, *views, *rims)
        moving = [(q.pose, q.pose.points[0].copy()) for q in (panels[0], views[0])]
        for pose, home in moving:
            pose.to(home - [xs[0], 0, 0])
        for word in (titles[0], sees[0]):
            word.shift([-xs[0], 0, 0])
        self.say("But there is a problem. One cell sees only 31 px of the image.", parts={"31 px": INK})
        self.play(*self.fade(1, panels[0], looks[0], views[0], rims[0]), FadeIn(titles[0]), FadeIn(sees[0]),
                  run_time=0.6)
        self.hold(3.2)
        self.say("Deep inside a large shape, that is one flat color.")
        self.hold(3)
        self.say("Swap the colors: now a background cell sees the very same.")
        self.play(*(pose.animate.to(home) for pose, home in moving),
                  *(word.animate.shift([xs[0], 0, 0]) for word in (titles[0], sees[0])), run_time=0.8)
        self.play(*self.fade(1, panels[1], looks[1], views[1], rims[1]), FadeIn(titles[1]), FadeIn(sees[1]),
                  run_time=0.6)
        self.hold(3)
        self.say("How could a cell know which of the two it is?")
        self.play(*(FadeIn(put(text("?", 84, ADDS), x + 1.1, -2.4)) for x in xs), run_time=0.4)
        self.hold(3)


class OnlyTheOutline(Explainer):
    """The network trained without normalization: what it does when a cell cannot know."""

    def construct(self) -> None:
        xs, y, side = (-4.7, 0, 4.7), 0.85, 4.45
        panels = [Panel(p, (x, y), side) for p, x in zip(G["large_pictures"], xs)]
        overs = [tint(w, p) for w, p in zip(G["large_without_weights"], panels)]
        looks = []
        for p, w in zip(panels, G["large_without_weights"]):
            r, c = np.unravel_index(w.argmax(), w.shape)
            looks.append(window(p, int(c), int(r)))
        self.add(*panels, *overs, *looks)
        self.say("If it cannot know, only cells that see the edge of the shape can help.")
        self.play(*self.fade(1, panels), run_time=0.5)
        self.play(*self.fade(1, looks), run_time=0.4)
        self.hold(3.2)
        self.say("We trained the same network with one ingredient taken out.")
        self.hold(3)
        self.say("It learned to draw the outline. The inside stays dark.", parts={"outline": ADDS})
        self.play(*self.fade(0, looks), run_time=0.3)
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, o)) for o in overs), lag_ratio=0.5, run_time=1.6))
        self.hold(3.2)
        self.say("The average of an outline is only roughly the center.")
        marks = [m for p, a, c in zip(panels, G["large_without_answer"], G["large_centers"])
                 for m in (*marker(p, a, COORDS, 0.13), *cross(p, c, 0.1, z=30, width=3))]
        self.add(*marks)
        note = put(text(f"typically {G['large_miss'][1]:.1f} px off on shapes this large", 34, COORDS), 0, -2.3)
        self.play(*self.fade(1, marks), FadeIn(note), run_time=0.5)
        self.hold(3.4)
        self.say("The missing ingredient is called normalization.", parts={"normalization": FILTER})
        self.hold(3.2)


class Unusual(Explainer):
    """Normalization, worked out on ten made-up numbers."""

    shape, back = 6, 1
    colors = CIRCLE_HEX, "#2b2bb8"

    def row(self, y: float, on: Sequence[int], shape: int, back: int, colors: tuple[str, str]) -> tuple[list[Any], Any]:
        """Ten patches with their number on one map."""
        xs = np.array([(i - 4.5) * 1.12 + 1.15 for i in range(10)])
        values = np.array([shape if i in on else back for i in range(10)], float)
        frames, fills = boxes(xs, y, 1.0, colors[0])
        others = boxes(xs, y, 1.0, colors[1])[1]
        painted = [fills[i] if i in on else others[i] for i in range(10)]
        ink = [BG if (i in on) == (colors[0] == CIRCLE_HEX) else INK for i in range(10)]
        raw = [put(text(f"{v:.0f}", 46, c), x, y - 0.2).set_z_index(6) for v, x, c in zip(values, xs, ink)]
        return [frames, painted, raw, xs], values

    def construct(self) -> None:
        on = (2, 3)
        (frames, painted, raw, xs), values = self.row(2.45, on, self.shape, self.back, self.colors)
        self.add(*frames, *painted)
        self.say("Take one map, and ten patches of the picture. (Made-up numbers.)")
        name = put(text("the map", 26, MUTED), -5.95, 2.3)
        self.play(*self.fade(1, frames, painted), *map(FadeIn, [name, *raw]), run_time=0.6)
        self.hold(3.4)

        def step(y: float, title: str, numbers: np.ndarray, color: Any) -> list[Any]:
            return [put(text(title, 26, MUTED), -5.95, y), *(
                put(text(signs(short(v)), 48 if color(i) == ADDS else 36, color(i)), x, y - 0.05)
                for i, (x, v) in enumerate(zip(xs, numbers)))]
        mean, spread_ = values.mean(), values.std()
        plain, bright = (lambda i: INK), (lambda i: ADDS if i in on else QUIET)
        self.say(f"Subtract the average of the whole picture. Here it is {mean:.0f}.", parts={"whole picture": FILTER})
        first = step(1.05, f"minus {mean:.0f}", values - mean, plain)
        self.play(LaggedStart(*map(FadeIn, first), lag_ratio=0.08, run_time=0.9))
        self.hold(2.9)
        self.say("Divide by the spread: how far the numbers typically are from the average.")
        second = step(0.05, f"divided by {spread_:.0f}", (values - mean) / spread_, bright)
        assert spread_ == 2 and mean == 2
        self.play(LaggedStart(*map(FadeIn, second), lag_ratio=0.08, run_time=0.9))
        self.hold(3.4)
        self.say("Now each number says: how unusual is this patch in this picture?", parts={"how unusual": ADDS})
        self.hold(4)
        self.say("Swap the two colors.")
        (frames2, painted2, raw2, _), values2 = self.row(-1.25, on, self.back, self.shape, self.colors[::-1])
        third = step(-2.55, "how unusual", (values2 - values2.mean()) / values2.std(), bright)
        self.add(*frames2, *painted2)
        self.play(*self.fade(1, frames2, painted2), *map(FadeIn, raw2), run_time=0.6)
        self.hold(2.3)
        self.say("Again, the shape is far from zero, and the background is close to it.", parts={"far from zero": ADDS})
        self.play(LaggedStart(*map(FadeIn, third), lag_ratio=0.08, run_time=0.9))
        self.hold(3.6)
        self.say("So a cell on the shape can know it, even if all it sees is one color.")
        self.hold(3.8)


class ColoredIn(Explainer):
    """With and without normalization, on the same shapes."""

    def construct(self) -> None:
        side, xs, ys = 2.75, (-1.35, 1.7, 4.75), (2.05, -0.95)
        rows = []
        for y, name in zip(ys, ("without", "with")):
            panels = [Panel(p, (x, y), side, shown=1) for p, x in zip(G["large_pictures"], xs)]
            overs = [tint(w, p) for w, p in zip(G[f"large_{name}_weights"], panels)]
            rows.append((panels, overs))
            self.add(*panels, *overs)
        words = [[put(text(f"{name} normalization", 27, c), -4.95, y + 0.2),
                  put(text(f"typically {v:.{d}f} px off", 27, COORDS), -4.95, y - 0.45)]
                 for name, c, y, v, d in (("without", INK, ys[0], G["large_miss"][1], 1),
                                          ("with", FILTER, ys[1], G["large_miss"][0], 2))]
        for o in rows[0][1]:
            o.shown.set_value(1)
        self.add(*words[0])
        self.say("Our network normalizes after every shrinking step.", parts={"normalizes": FILTER})
        self.hold(3)
        self.say("Now every cell on the shape can know it, and the whole shape fills in.", parts={"fills in": ADDS})
        self.play(FadeIn(words[1][0]), LaggedStart(*(AnimationGroup(*self.fade(1, o)) for o in rows[1][1]),
                                                   lag_ratio=0.4), run_time=1.5)
        self.play(FadeIn(words[1][1]), run_time=0.4)
        self.hold(3.8)


class SameColorTwoScores(HowCouldItKnow):
    """The evidence: the same flat color, and the scores that both networks give it."""

    def construct(self) -> None:
        xs, panels, cells, looks, views, rims, sees, titles = self.parts()
        self.add(*panels, *looks, *views, *rims)
        self.say("Back to the two cells that see the very same color.")
        self.play(*self.fade(1, panels, looks, views, rims), *map(FadeIn, [*titles, *sees]), run_time=0.6)
        self.hold(2.8)

        def scores(key: str, y: float, name: str, color: str) -> list[Any]:
            values = [float(G[key][i][cell]) for i, cell in enumerate(cells)]
            return [w for v, x in zip(values, xs) for w in (
                put(text(name, 24, color), x + 0.6, y),
                put(text(signs(f"{v:.1f}"), 40, ADDS if v > 0 else QUIET), x + 1.85, y))]
        self.say("Without normalization, they always get the very same score.")
        first = scores("swap_without", -1.95, "without", INK)
        self.play(*map(FadeIn, first), run_time=0.5)
        self.hold(3)
        self.say("With it, the shape scores high and the background very low.", parts={"scores high": ADDS})
        second = scores("swap_with", -2.6, "with", FILTER)
        self.play(*map(FadeIn, second), run_time=0.5)
        self.hold(3.6)


class HalfAndHalf(Unusual):
    """The limit, on the same made-up numbers."""

    def construct(self) -> None:
        self.say("What if the shape is very large? Let it cover half of the picture.")
        done: list[Any] = []
        for on, y in ((range(2, 7), 2.2), (range(1, 9), -0.9)):
            (frames, painted, raw, xs), values = self.row(y, on, self.shape, self.back, self.colors)
            self.add(*frames, *painted)
            if done:
                self.say("And if it covers more than half?")
            self.play(*self.fade(1, frames, painted), *map(FadeIn, raw), run_time=0.6)
            self.hold(3)
            z = (values - values.mean()) / values.std()
            top = abs(z).max()
            words = [put(text("how unusual", 26, MUTED), -5.95, y - 1.35), *(
                put(text(signs(short(v)), *((48, ADDS) if abs(v) > top - 0.01 else (36, QUIET))), x, y - 1.4)
                for x, v in zip(xs, z))]
            if done:
                self.say("Then the background is the unusual part.", parts={"the background": ADDS})
            else:
                self.say("Both are equally unusual. Nothing says which one is the shape.",
                         parts={"equally unusual": ADDS})
            self.play(LaggedStart(*map(FadeIn, words), lag_ratio=0.08, run_time=0.9))
            self.hold(3.2)
            done += words


class LessThanHalf(Explainer):
    """The real network, on a square that grows past half of the picture."""

    def construct(self) -> None:
        sides, weights = G["half_sides"], G["half_weights"].astype(float)
        now = ValueTracker(0)

        def step() -> int:
            return int(np.clip(round(now.get_value()), 0, len(sides) - 1))

        def picture(i: int) -> np.ndarray:
            cells = np.empty((256, 256, 3), np.uint8)
            cells[:] = BACK
            start = (256 - sides[i]) // 2
            cells[start:start + sides[i], start:start + sides[i]] = CIRCLE
            return cells
        image = Panel(picture(0), (-2.6, 0.5), 5.9)
        over = tint(weights[0], image)

        def change(_: Any) -> None:
            image.cells = picture(step())
            over.opacity = weights[step()] / weights[step()].max() * 0.85
        share = always_redraw(lambda: put(text(f"{100 * sides[step()] ** 2 / 65536:.0f}%", 90, CIRCLE_HEX), 3.7, 1.0))
        note = put(text("of the picture is square", 28, MUTED), 3.7, 0.35)
        limit = put(text("it was trained on shapes up to 25%", 25, MUTED), 3.7, -1.6)
        self.add(image, over)
        self.say("The real network, on a square that keeps growing.")
        self.play(*self.fade(1, image, over), FadeIn(share), FadeIn(note), run_time=0.6)
        self.hold(1)
        now.add_updater(change)
        self.add(now)
        last = int(np.flatnonzero(sides ** 2 < 0.48 * 65536)[-1])
        self.play(now.animate(rate_func=linear).set_value(last), run_time=3.4)
        self.say("Past about half, it takes the background for the shape.")
        self.play(now.animate(rate_func=linear).set_value(len(sides) - 1), run_time=3)
        now.clear_updaters()
        self.play(FadeIn(limit), run_time=0.4)
        self.hold(2.4)


class FurtherAway(Explainer):
    """A shape that is far too large, and the same shape seen from further away."""

    def construct(self) -> None:
        near, away, center = G["huge_picture"], G["huge_away"], G["huge_center"]
        weights, answers, typical = G["huge_weights"], G["huge_answers"], G["huge_miss"]
        on = [100 * (p == p[127, 127]).all(axis=-1).mean() for p in (near, away)]
        at, side = (-2.6, 0.5), 5.9
        first, second = Panel(near, at, side), Panel(away, at, side, width=128)  # at first, both fill the frame
        overs = [tint(w, Panel(near, at, side)) for w in weights]
        dots = [marker(first, answers[0], COORDS, 0.14), marker(second, answers[1], COORDS, 0.14)]
        truths = [cross(first, center), cross(second, center / 2 + 63.75, 0.1, z=30, width=3)]

        def share(v: float) -> list[Any]:
            return [put(text(f"{v:.0f}%", 72, INK), 3.8, 2.2),
                    put(text("of the picture is shape", 28, MUTED), 3.8, 1.6)]

        def off(i: int) -> Any:
            miss = np.linalg.norm(answers[i] - (center, center / 2 + 63.75)[i]) * (1, 2)[i]
            return put(text(f"{miss:.{i}f} px off", 60, COORDS), 3.8, -0.2)
        words = [share(v) for v in on]
        self.add(first, second, *overs, *dots[0], *truths[0], *dots[1], *truths[1])
        self.say("Such a large shape is missed. What helps?")
        self.play(*self.fade(1, first, overs[0]), *map(FadeIn, words[0]), run_time=0.5)
        miss = off(0)
        self.play(*self.fade(1, dots[0], truths[0]), FadeIn(miss), run_time=0.4)
        self.hold(2.8)
        self.say("We can look at it from further away.", parts={"from further away": FILTER})
        self.play(*self.fade(0, overs[0], dots[0], truths[0]), FadeOut(miss), *map(FadeOut, words[0]), run_time=0.4)
        second.shown.set_value(1)
        first.shown.set_value(0)
        self.play(second.pose.animate.to(width=256), run_time=1.4)
        self.play(*map(FadeIn, words[1]), run_time=0.3)
        self.hold(1)
        self.say("Now it is a normal shape again, for the very same network.", parts={"very same network": FILTER})
        self.play(*self.fade(1, overs[1]), run_time=0.5)
        self.play(*self.fade(1, dots[1], truths[1]), FadeIn(off(1)), run_time=0.4)
        self.hold(2.6)
        note = put(text("on 2,000 shapes of 200 to 240 px", 25, MUTED), 3.8, -2.0)
        self.say(f"Typically {typical[0]:.1f} px off before, and {typical[1]:.1f} px from further away.",
                 parts={f"{typical[1]:.1f} px": COORDS})
        self.play(FadeIn(note), run_time=0.3)
        self.hold(3.4)


class TwoLooks(Explainer):
    """The image and a smaller copy of it go through the same network."""

    def construct(self) -> None:
        pictures, center = (G["huge_picture"], G["huge_away"]), G["huge_center"]
        weights, answers = G["decide_weights"][0], G["decide_answers"][0]
        ys, side = (2.0, -0.8), 2.35
        spots = [answers[0], answers[1] / 2 + 63.75]  # the second answer, back on the smaller copy
        truths = [center, center / 2 + 63.75]
        ins = [Panel(p, (-5.6, y), side) for p, y in zip(pictures, ys)]
        outs = [Panel(p, (3.35, y), side) for p, y in zip(pictures, ys)]
        overs = [tint(w, p) for w, p in zip(weights, outs)]
        marks = [[*marker(p, a, COORDS, 0.09), *cross(p, c, 0.09, z=30, width=2.5)]
                 for p, a, c in zip(outs, spots, truths)]
        maps = []
        for i in range(1, 5):
            both = G[f"look_layer{i}"].astype(float)
            inner = both[:, :, 1:-1, 1:-1]
            clear = inner.std(axis=(2, 3)).mean(axis=0) / (inner.max(axis=(0, 2, 3)) + 1e-6)
            maps.append(both[:, np.argsort(clear)])  # the map on which the shape is easiest to see is in front
        colored = [[[heat(c, MAPS, c[1:-1, 1:-1].max()) for c in m[k]] for m in maps] for k in (0, 1)]
        nets = [small_network(c, -3.65, y, 25, TURN, TILT) for c, y in zip(colored, ys)]
        words = [put(text(t, 23, MUTED), -5.6, y - side / 2 - 0.3)
                 for t, y in zip(("up close", "from further away"), ys)]
        self.add(*ins, *outs, *overs, *(q for m in marks for q in m))
        self.add(*(q for net in nets for x in net for q in x.parts))
        self.say("But when should it look from further away? Let the network decide.", parts={"decide": FILTER})
        self.play(*self.fade(1, ins[0], nets[0]), FadeIn(words[0]), run_time=0.5)
        self.hold(3)
        self.say("This one was trained on larger shapes, too, and it always looks twice.", parts={"twice": FILTER})
        self.play(*self.fade(1, ins[1], nets[1]), FadeIn(words[1]), run_time=0.5)
        self.hold(3)
        self.say("Both pictures go through the very same network.", parts={"very same network": FILTER})
        self.play(*(self.flow(net, 2) for net in nets), run_time=2)
        self.play(FadeIn(put(text("the same weights", 25, FILTER), -0.9, (ys[0] + ys[1]) / 2 - 0.1)), run_time=0.3)
        self.hold(1.2)
        self.say("Each time, it colors in what it takes for the shape.", parts={"colors in": ADDS})
        self.play(*self.fade(1, outs), run_time=0.4)
        self.play(*self.fade(1, overs), run_time=0.5)
        self.hold(2.6)
        self.say("So there are two answers. Which one should it believe?", parts={"two answers": COORDS})
        misses_ = [float(np.linalg.norm(a - center)) for a in answers]
        off = [put(text(f"{m:.{0 if m > 10 else 2}f} px off", 32, COORDS), 5.8, y - 0.1)
               for m, y in zip(misses_, ys)]
        self.play(*self.fade(1, marks), *map(FadeIn, off), run_time=0.5)
        self.hold(3.8)


class TrustLayer(Explainer):
    """The layer that decides: 128 weights and one more, applied to what each look saw. Then softmax, and a sum."""

    def construct(self) -> None:
        pictures = G["huge_picture"], G["huge_away"]
        seen, layer = G["decide_seen"][0].astype(float), G["decide_layer"].astype(float)
        scores, trust, answers = G["decide_scores"][0], G["decide_trust"][0].astype(float), G["decide_answers"][0]
        ys, side, tall = (2.15, -0.35), 1.9, 2.0
        middle = sum(ys) / 2
        looks, gathered, strips, layers_, numbers_, names = [], [], [], [], [], []
        colors = [ADDS if w > 0 else SUBTRACTS for w in layer]
        for k, y in enumerate(ys):
            panel, weights = Panel(pictures[k], (-5.7, y), side), G["decide_weights"][0, k]
            looks += [panel, tint(weights, panel)]
            strips.append(Picture(heat(seen[k], MAPS, seen.max() * 0.6).reshape(128, 1, 3), (-3.6, y), (0.5, tall),
                                  z=2))
            rows, cols = np.nonzero(weights > 0.1 * weights.max())
            cells = np.array([panel.spot(16 * c + 8, 16 * r + 8) for r, c in zip(rows, cols)])
            into = np.broadcast_to(np.array([-3.87, y, 0]), cells.shape)
            gathered.append(Drawn(lambda m, a=cells, b=into: m.set_segments(a, b), ADDS, 0.8, z=5))
            starts = np.array([[-3.3, y + tall / 2 - tall * (i + 0.5) / 128, 0] for i in range(128)])
            end = np.array([-0.7, y, 0])
            for color in (ADDS, SUBTRACTS):
                some = starts[[c == color for c in colors]]
                layers_.append(Drawn(lambda m, a=some, e=end: m.set_segments(a, np.broadcast_to(e, a.shape)),
                                     color, 0.9, z=3))
            layers_ += [unit(end), frame(-3.95, 0.95, y - 1.08, y + 1.08, FILTER, 3, z=1)]
            numbers_.append(put(text(signs(f"{scores[k]:.1f}"), 38, INK), 0.18, y - 0.13))
            names.append(put(text(("up close", "from further away")[k], 22, MUTED), -5.7, y - side / 2 - 0.27))
        soft = [frame(1.55, 3.05, middle - 0.45, middle + 0.45, FIXED, 4, z=3),
                *(Machine.arrow([(1.0, y), (2.3, y), (2.3, middle + np.sign(y - middle) * 0.5)]) for y in ys),
                *(Machine.arrow([(3.1, middle), (3.5, middle), (3.5, y), (4.0, y)]) for y in ys)]
        dim = 0.2
        self.add(*looks, *gathered, *strips, *layers_, *soft)
        self.say("One more small layer decides. From each look it gets 128 numbers:",
                 parts={"One more small layer": FILTER})
        self.play(*self.fade(1, looks, strips), *self.fade(dim, layers_, soft), *map(FadeIn, names), run_time=0.6)
        self.hold(3)
        self.say("the numbers of all cells, averaged with their shares.", parts={"their shares": ADDS})
        self.play(*self.fade(0.6, gathered), run_time=0.6)
        self.hold(2.8)
        self.say("It is a dense layer: 128 weights and one more number, all learned.", parts={"dense layer": FILTER})
        self.play(*self.fade(0, gathered), *self.fade(1, layers_), run_time=0.6)
        self.hold(3.2)
        self.say("The same layer for both looks. Out comes one number for each.", parts={"same layer": FILTER})
        self.play(*map(FadeIn, numbers_), run_time=0.4)
        self.hold(3)
        self.say("Softmax makes two shares of them: how far each look is trusted.", parts={"trusted": ADDS})
        shares = [put(text(f"{100 * t:.0f}%", 50, ADDS), 5.1, y - 0.18) for t, y in zip(trust, ys)]
        self.play(*self.fade(1, soft), FadeIn(put(text("softmax", 27, FIXED), 2.3, middle - 0.1)), run_time=0.5)
        self.play(*map(FadeIn, shares), run_time=0.5)
        self.hold(3.2)
        total = float((trust * answers[:, 0]).sum())
        self.say("The answer adds up both looks, each times its share.", parts={"The answer": COORDS})
        words = f"x = {trust[0]:.2f} × {answers[0, 0]:.1f} + {trust[1]:.2f} × {answers[1, 0]:.1f} = {total:.1f}"
        self.play(FadeIn(put(text(words, 42, COORDS), 0, -2.45)), run_time=0.5)
        self.hold(4.2)


class TrustMoves(Explainer):
    """A square that grows from small to very large, and how far the network trusts each look."""

    def construct(self) -> None:
        sides, trust, weights = G["grow_sides"], G["grow_trust"].astype(float), G["grow_weights"].astype(float)
        now = ValueTracker(0)

        def at() -> int:
            return int(np.clip(round(now.get_value()), 0, len(sides) - 1))

        def pair(i: int) -> list[np.ndarray]:
            out = []
            for size in (int(sides[i]), int(sides[i]) // 2):
                cells = np.empty((256, 256, 3), np.uint8)
                cells[:] = BACK
                start = (256 - size) // 2
                cells[start:start + size, start:start + size] = CIRCLE
                out.append(cells)
            return out
        xs, y, side = (-5.05, -1.35), 0.75, 3.4
        panels = [Panel(p, (x, y), side) for p, x in zip(pair(0), xs)]
        overs = [tint(w, p) for w, p in zip(weights[0], panels)]

        def change(_: Any) -> None:
            for panel, over, picture, w in zip(panels, overs, pair(at()), weights[at()]):
                panel.cells = picture
                over.opacity = w / w.max() * 0.85
        titles = [put(text(t, 25, MUTED), x, y + side / 2 + 0.15)
                  for t, x in zip(("up close", "from further away"), xs)]
        base, high = -1.0, 3.2
        places = 2.9, 5.2

        def bar(m: Drawn, k: int) -> None:
            t = float(np.interp(now.get_value(), range(len(sides)), trust[:, k]))
            a, b, top = places[k] - 0.6, places[k] + 0.6, base + max(0.02, high * t)
            m.set_loop(np.array([[a, top, 0], [b, top, 0], [b, base, 0], [a, base, 0]]))
        bars = [Drawn(lambda m, k=k: bar(m, k), ADDS, 0, fill=1, z=3) for k in (0, 1)]
        rims = [frame(x - 0.6, x + 0.6, base, base + high, "#5d6875", 2, z=4) for x in places]
        values = [always_redraw(lambda k=k: put(text(f"{100 * trust[at(), k]:.0f}%", 34, INK), places[k],
                                                base + high + 0.15)) for k in (0, 1)]
        names = [put(text(t, 25, INK), x, base - 0.42) for t, x in zip(("close look", "far look"), places)]
        size = always_redraw(lambda: put(text(f"{sides[at()]} px", 44, CIRCLE_HEX), -3.2, -1.95))
        self.add(*panels, *overs, *bars, *rims)
        self.say("Now let a square grow, and watch how the trust moves.", parts={"trust": ADDS})
        self.play(*self.fade(1, panels, overs, bars, rims), *map(FadeIn, [*titles, *names]), run_time=0.6)
        self.add(*values, size)
        self.hold(2.8)
        self.say("A small shape: it believes the close look.")
        now.add_updater(change)
        self.add(now)
        first, last = int(np.argmin(abs(sides - 72))), int(np.argmin(abs(sides - 124)))
        self.play(now.animate(rate_func=linear).set_value(first), run_time=3)
        self.hold(0.8)
        self.say("In between, it uses both.")
        self.play(now.animate(rate_func=linear).set_value(last), run_time=3.2)
        self.hold(0.6)
        self.say("A very large one: only the look from further away.")
        self.play(now.animate(rate_func=linear).set_value(len(sides) - 1), run_time=3.6)
        now.clear_updaters()
        self.hold(2.2)
        self.say("Nobody told it what large means. It learned which look to trust.")
        self.hold(4)


class ThreeSolutions(Explainer):
    """Typical misses on normal and on very large shapes."""

    def construct(self) -> None:
        table = G["huge_table"]
        xs = 1.5, 5.0
        self.say("All solutions next to each other: typical misses, in px.")
        heads = [put(text(s, 28, MUTED), x, 2.7) for s, x in zip(("64 to 96 px", "200 to 240 px"), xs)]
        rows = (("as it was", None),
                ("always look from further away",
                 "From further away, large shapes are found, but normal ones less exactly."),
                ("train on larger shapes, too", "Training on larger shapes helps, but it costs exactness as well."),
                ("both, and let it decide", "Both, and its own choice: exact on normal and on very large shapes."))
        names = [put(text(name, 32, FILTER if i == 3 else INK), -3.6, 1.75 - i) for i, (name, _) in enumerate(rows)]
        self.play(*map(FadeIn, [*heads, *names]), run_time=0.4)
        best = table.argmin(axis=1)
        for i, (_, caption) in enumerate(rows):
            if caption:
                self.say(caption)
            words = []
            for k, x in enumerate(xs):
                v = float(table[k, i])
                good = i == best[k] or f"{v:.2f}" == f"{table[k, best[k]]:.2f}"
                size, color = (46, COORDS) if good else (38, INK)
                words.append(put(text(f"{v:.2f}" if v < 10 else f"{v:.1f}", size, color), x, 1.75 - i))
            self.play(*map(FadeIn, words), run_time=0.5)
            self.hold(3.2)
        self.play(FadeIn(put(text("one training each, 2,000 images per size", 22, MUTED), 0, -2.2)), run_time=0.3)
        self.say("The price: two looks are twice the work, and 129 more numbers to learn.")
        self.hold(4)


class TheMap(coordinates_vs_map.TheMap):
    """The map network, layer by layer."""

    opening = "There is another way to keep the grid: answer with a map."
    back_up = "Shrink the image, then scale it back up into a picture."


class Peak(coordinates_vs_map.Peak):
    """The map as a landscape, and its highest point."""


def sheet_of(values: np.ndarray, x: float, side: float = 6.1, y: float = 0.35) -> tuple[Panel, Drawn, list[Any]]:
    """All 256 scores as whole numbers."""
    colors = heat(np.maximum(values + 12, 0), ADDS)
    sheet = Panel(colors, (x, y), side)
    words = [signs(f"{v:.0f}").replace("−0", "0") for v in values.flatten()]
    return sheet, sheet.grid(color="#2b343e", width=1), numbers(sheet, words, colors, 15)


class NoisyScores(Explainer):
    """What heavy noise does to the scores of one image."""

    def construct(self) -> None:
        pictures, scores = G["noise_pictures"], G["noise_scores"].astype(float)
        images = [Panel(p, (-3.6, 0.35), 6.1) for p in pictures]
        sheets = [sheet_of(v, 3.6) for v in scores]
        clean, noise = (float(v) for v in G["noise_background_score"])
        for image, (sheet, mesh, _) in zip(images, sheets):
            self.add(image, sheet, mesh)
        self.say("How does it cope with noise? These are the scores without any.")
        self.play(*self.fade(1, images[0], *sheets[0][:2]), *map(FadeIn, sheets[0][2]), run_time=0.6)
        self.hold(3.2)
        self.say("Now the same image, with heavy noise. It never saw noise in training.")
        self.play(*map(FadeOut, sheets[0][2]), run_time=0.3)
        self.play(*self.fade(1, images[1], *sheets[1][:2]), *map(FadeIn, sheets[1][2]), run_time=0.7)
        self.hold(3.4)
        self.say("On the shape, the scores hardly change: still about 1.", parts={"On the shape": ADDS})
        self.hold(3.4)
        self.say(signs(f"But the background rises, typically from {clean:.0f} to {noise:.0f}."),
                 parts={"the background": SUBTRACTS})
        self.hold(4)


class ManySmallVotes(Explainer):
    """Weak votes from everywhere: harmless one by one, but not together. And a map, which only has a peak."""

    def construct(self) -> None:
        xs, y, side = (-3.6, 3.6), 0.45, 5.6
        off, off_small = (100 * float(G[f"{n}_votes_off"][1]) for n in ("noise", "noise_small"))
        weights, background = G["noise_weights"][1].astype(float), G["noise_background"]
        most, count = 100 * weights[background].max(), int(background.sum())
        self.say(f"This image has {count} background cells. "
                 f"None gets more than {np.ceil(most * 10) / 10:.1f}% of the vote.")
        left = Panel((G["noise_pictures"][1] * 0.4).astype(np.uint8), (xs[0], y), side)
        over = tint((weights / weights.max()) ** 0.35, left)
        note = put(text("picture dimmed, weak votes drawn brighter", 22, MUTED), xs[0], -2.72)
        self.add(left, over)
        self.play(*self.fade(1, left, over), FadeIn(note), run_time=0.6)
        self.hold(3.6)
        self.say(f"But together, such cells typically get {off:.0f}%, and most are far away.")
        lines = [put(text(f"{off:.0f}% of the vote", 44, ADDS), xs[1], 2.1),
                 put(text("is off the shape", 30, INK), xs[1], 1.45),
                 put(text(f"typically {G['noise_miss'][0]:.1f} px off", 44, COORDS), xs[1], -0.2),
                 put(text(f"{G['noise_clean_miss']:.2f} px without noise", 28, MUTED), xs[1], -0.9),
                 put(text("this network, 400 images", 24, MUTED), xs[1], -1.7)]
        self.play(*map(FadeIn, lines[:2]), run_time=0.4)
        self.hold(2)
        self.play(*map(FadeIn, lines[2:]), run_time=0.4)
        self.hold(2)
        self.say("A small shape has fewer cells to vote for it, so it suffers more.", parts={"A small shape": ADDS})
        small = Panel((G["noise_small_pictures"][1] * 0.4).astype(np.uint8), (xs[0], y), side, z=4)
        votes = G["noise_small_weights"][1].astype(float)
        over_small = tint((votes / votes.max()) ** 0.35, small, z=5)
        at, center = G["noise_small_answers"][1], G["noise_small_center"]
        marks = [*marker(small, at, COORDS, 0.14), *cross(small, center, 0.15)]
        self.add(small, over_small, *marks)
        self.play(*map(FadeOut, lines), *self.fade(1, small, over_small), run_time=0.5)
        more = [put(text(f"{off_small:.0f}% of the vote", 44, ADDS), xs[1], 2.1),
                put(text("is off the shape", 30, INK), xs[1], 1.45),
                put(text(f"typically {G['noise_small_miss'][0]:.0f} px off", 44, COORDS), xs[1], -0.2),
                put(text("this network, 400 images", 24, MUTED), xs[1], -1.7)]
        self.play(*map(FadeIn, more), *self.fade(1, marks), run_time=0.5)
        self.hold(3.8)
        self.say("A map does not count votes. It only looks at its highest point.",
                 parts={"A map": MAP, "highest point": MAP})
        output = G["noise_small_map"].astype(float)
        sheet = Panel(heat(output, MAP), (xs[1], y), side, (32.5, 32.5), 64)
        title = put(text("the map for this image", 28, MAP), xs[1], y + side / 2 + 0.2)
        self.add(sheet)
        self.play(*map(FadeOut, more), run_time=0.3)
        self.play(*self.fade(1, sheet), FadeIn(title), run_time=0.5)
        self.hold(3)
        away = float(G["noise_small_map_away"])
        self.say(f"Here it is {output.max():.2f}. Far from the shape, it typically stays around {away:.2f}.")
        end = put(text(f"typically {G['noise_small_miss'][1]:.1f} px off", 30, MAP), xs[1], -2.78)
        self.play(FadeIn(end), run_time=0.4)
        self.hold(4)


class HollowShape(Explainer):
    """A ring of votes around an empty middle."""

    def construct(self) -> None:
        pictures, scores = G["hollow_pictures"], G["hollow_scores"].astype(float)
        images = [Panel(p, (-3.6, 0.35), 6.1) for p in pictures]
        sheet, mesh, words = sheet_of(scores, 3.6)
        over = tint(G["hollow_weights"], images[1])
        marks = [*marker(images[1], G["hollow_answer"], COORDS, 0.13),
                 *cross(images[1], G["hollow_center"], 0.1, z=30, width=3)]
        self.add(*images, sheet, mesh, over, *marks)
        self.say("And a hollow shape? It only ever saw filled ones.")
        self.play(*self.fade(1, images[0]), run_time=0.4)
        self.hold(0.9)
        self.play(*self.fade(1, images[1]), run_time=0.6)
        self.hold(1.9)
        self.say("The outline scores high. The hole scores as low as the background.", parts={"The outline": ADDS})
        assert G["hollow_hole"] < -10
        self.play(*self.fade(1, sheet, mesh), *map(FadeIn, words), run_time=0.6)
        self.hold(4)
        on = 100 * float(G["hollow_votes_on"])
        self.say(f"So {on:.0f}% of the vote is on the ring, all the way around the center.",
                 parts={"on the ring": ADDS})
        self.play(*self.fade(1, over), run_time=0.6)
        self.hold(3.4)
        miss, _, _, even = (float(v) for v in G["hollow_miss"])
        self.say("The votes from all sides cancel out, and the average lands in the empty middle.")
        self.play(*self.fade(1, marks), run_time=0.4)
        self.hold(3.8)
        self.say(f"Typically {miss:.1f} px off. A perfectly even ring would give {even:.1f} px, too.",
                 parts={f"{miss:.1f} px off": COORDS})
        self.hold(4)


class HollowMap(Explainer):
    """The map on a large shape, filled and hollow."""

    def construct(self) -> None:
        xs, y, side = (-3.6, 3.6), 0.6, 5.2
        pictures, maps = G["hollow_pictures"], G["hollow_maps"].astype(float)
        panels = [Panel(p, (x, y), side) for p, x in zip(pictures, xs)]
        glows = []
        for x, m in zip(xs, maps):
            glow = Panel(np.broadcast_to(rgb(MAP), (64, 64, 3)), (x, y), side, (32.5, 32.5), 64, z=2)
            glow.opacity = np.clip(m, 0, 1)
            glow.solid.set_value(0)
            glows.append(glow)
        filled, hollow = (float(v) for v in G["hollow_there"])
        miss = [float(v) for v in G["hollow_miss"]]
        titles = [put(text(s, 30, INK), x, y + side / 2 + 0.2) for s, x in zip(("filled", "hollow"), xs)]
        self.add(*panels, *glows)
        self.say("A map has to light up at the center itself.", parts={"A map": MAP})
        self.play(*self.fade(1, panels[0], glows[0]), FadeIn(titles[0]), run_time=0.6)
        turn = np.linspace(0, 2 * np.pi, 49)
        ring = 0.32 * np.stack([np.cos(turn), np.sin(turn), 0 * turn], axis=1)
        rims = [Drawn(lambda m, p=p, c=c: m.set_points_as_corners(p.spot(*c) + ring), INK, 4, z=9)
                for p, c in zip(panels, (G["hollow_center"],) * 2)]
        self.add(*rims)
        words = [put(text(f"at the center: {v}", 34, MAP), x, -2.6)
                 for v, x in zip((f"{filled:.2f}", f"{hollow:.3f}"), xs)]
        self.play(*self.fade(1, rims[0]), FadeIn(words[0]), run_time=0.4)
        self.hold(2.6)
        self.say("In a large hollow shape, the center looks just like background.")
        self.play(*self.fade(1, panels[1], glows[1]), FadeIn(titles[1]), run_time=0.6)
        self.hold(2.8)
        self.say("Nothing lights up there. The map has no peak left to look at.", parts={"no peak left": MAP})
        self.play(*self.fade(1, rims[1]), FadeIn(words[1]), run_time=0.4)
        self.hold(3.6)
        self.say(f"Typical miss on large hollow shapes: map {miss[1]:.0f} px, average {miss[0]:.1f} px.",
                 parts={f"map {miss[1]:.0f} px": MAP, f"average {miss[0]:.1f} px": COORDS})
        self.hold(4)


class AllThree(Explainer):
    """Typical misses of the dense layers, the average and the map, on clean and on strange images."""

    def construct(self) -> None:
        rows = json.loads((DATA / "01_changed_images.json").read_text())

        def score(condition: str, start: str) -> float:
            found = [r["by_size"]["64-96"]["median_px"] for r in rows
                     if r["condition"] == condition and r["run"].startswith(start)]
            assert len(found) == 3
            return float(np.mean(found))
        kinds = (("plain", "clean"), ("noise10", "light noise"), ("blur", "blurred"), ("faint", "faint colors"),
                 ("outline", "hollow"), ("noise50", "heavy noise"), ("texture", "texture"))
        starts = ("coord_l1", "coord_avg_l1", "decay_w16d6")
        table = [(name, [score(key, start) for start in starts]) for key, name in kinds]
        for k, name in enumerate(("200 to 240 px", "from further away")):
            others = G["huge_others"][:, k]
            table.append((name, [float(others[1]), float(G["huge_miss"][k]), float(others[0])]))
        xs, colors = (0.2, 2.9, 5.6), (ADDS, COORDS, MAP)
        self.say("And the learned dense layers from the first video? Here are all three.",
                 parts={"learned dense layers": ADDS})
        heads = [put(text(s, 32, c), x, 3.05) for s, c, x in zip(("learned dense", "average", "map"), colors, xs)]
        self.play(*map(FadeIn, heads), run_time=0.4)
        lines = []
        # the tiny extra makes 0.195 round up, as in the report
        for i, (name, values) in enumerate(table):
            y = 2.4 - i * 0.605
            lines.append([put(text(name, 31, INK), -4.4, y), *(
                put(text(f"{v + 1e-9:.2f}" if v < 10 else f"{v:.0f}",
                         *((41, c) if v == min(values) else (33, QUIET))), x, y)
                for v, c, x in zip(values, colors, xs))])
        for line in lines[:1]:
            self.play(*map(FadeIn, line), run_time=0.35)
        self.hold(2.2)
        self.say("Typical misses in px. All were trained on clean, filled shapes only.")
        for line in lines[1:]:
            self.play(*map(FadeIn, line), run_time=0.3)
            self.hold(0.3)
        note = put(text("shapes of 64 to 96 px, three networks each; last two rows: one network each", 21, MUTED),
                   0, -2.85)
        self.play(FadeIn(note), run_time=0.3)
        self.hold(1)
        self.say("On clean images, learned dense layers even beat the map, but not the average.",
                 parts={"learned dense layers": ADDS, "the map": MAP, "the average": COORDS})
        self.hold(4)
        self.say("If it never saw noise or textures in training, trust the map on them.", parts={"the map": MAP})
        self.hold(4)
        self.say("Color in the shape, take the average: simple, and very exact.",
                 parts={"Color in": ADDS, "average": COORDS})
        self.hold(4.2)


# in playing order. HowCouldItKnow to ThreeSolutions, and TheMap to AllThree, are for the next two videos
PARTS = (TheRing, OnFilledShapes, OneLongLine, EightMillion, Ruler, ColoredByHand, OneQuestion, WholeNetwork, OneScore,
         SoftmaxStep, LockedLayer, TheCode, BeforeTraining, WhichBoxes, TheOtherSide, RaisedInTheImage, ManyImages,
         OneLayerForAll, Stages, NoDenseLayer, TheRingAgain, MoreExact, TheBoard, Diagnosis)
