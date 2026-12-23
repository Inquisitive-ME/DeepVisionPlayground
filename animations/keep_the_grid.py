"""Report 1, second video: color in the shape, and take the average.

Every image, score, share and answer here is real, written by ``export_keep_the_grid.py`` and
``export_coordinates_vs_map.py``, except in ``RowOfBoxes``, ``Unusual`` and ``HalfAndHalf``, which use a few
made-up numbers. See ``animations/README.md`` for how to render this.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from manim import LEFT, AnimationGroup, FadeIn, FadeOut, LaggedStart, Text, ValueTracker, VGroup, always_redraw, linear

from animations import coordinates_vs_map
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
    heat,
    marker,
    plate_size,
    put,
    spread,
    text,
)
from animations.two_numbers import (
    ADDS,
    BACK,
    CIRCLE,
    CIRCLE_HEX,
    COORDS,
    FILTER,
    MAP,
    MAPS,
    SUBTRACTS,
    TILT,
    TURN,
    D,
    boxes,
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


def pushes(values: np.ndarray, panel: Panel, top: float) -> Panel:
    """Scores that are pushed up (yellow) and down (violet), as see-through color over a picture."""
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
        self.say("Where is the middle of this shape?")
        self.hold(3)
        self.say("Suppose someone colors it in for you, cell by cell.", parts={"colors it in": ADDS})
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
        self.say("On an image, do it twice: the average column, and the average row.")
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


def network(view: View) -> list[Layer]:
    """The shrinking steps of the network that this video is about."""
    sizes = [256, 128, 64, 32, 16]
    maps = [[D["image"]]]
    for i in range(1, 5):
        maps.append([heat(m, MAPS, m[1:-1, 1:-1].max()) for m in G[f"average_layer{i}"].astype(float)])
    names = [f"{n}×{n}" for n in sizes]
    return [Layer(view, *args) for args in zip(maps, spread(sizes, TURN), map(plate_size, sizes), names)]


FIXED = "#8d98a5"  # what is not learned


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
        self.average = self.box(3.15, 2.1, FIXED, "average", "of the places")
        answer = G["circle_answer"]
        self.answer = [[], [put(text(f"{n} = {v:.1f}", 34, COORDS), 5.95, y + d)
                            for n, v, d in zip("xy", answer, (0.12, -0.45))]]
        self.steps = [self.scoring, self.scores, self.softmax, self.shares, self.average, self.answer]
        edges = [(-4.65, -4.05), (-2.65, -2.05), (-0.35, 0.15), (1.55, 2.1), (4.2, 4.95)]
        self.arrows = [self.arrow([(a + 0.05, y), (b - 0.05, y)]) for a, b in edges]
        last = self.middle(self.net[-1])
        self.turns = [(last[0], last[1] - 0.95), (last[0], 0.2), (-5.75, 0.2), (-5.75, y + 0.72)]
        self.down = self.arrow(self.turns)
        self.brace = [put(text("four shrinking layers", 30, FILTER), 3.9, 2.2),
                      put(text(f"{int(G['sizes'][0]):,} numbers", 26, INK), 3.9, 1.65)]

    def middle(self, layer: Layer) -> np.ndarray:
        """Where the center of a layer is on screen."""
        return self.view.screen(np.array([[layer.x.get_value(), 0, 0]]))[0]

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
        self.say("And the answer is the average place, weighted by the shares.")
        reveal(4, m.arrows[3])
        reveal(5, m.arrows[4])
        self.hold(2.6)
        self.say("Green is learned. Gray is fixed.", parts={"Green": FILTER, "Gray": FIXED})
        self.hold(3.4)
        self.say("Nothing runs after the network. All of this is the network.")
        self.hold(3.6)
        self.say("(A small layer beside it names the shape. We leave it out here.)", color=MUTED)
        self.hold(3.2)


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
                ("shares = softmax(score(features))", "fixed", FIXED),
                ("x      = (shares * places).sum()", "fixed: 8, 24, 40, ...", FIXED))
        lines = [code(line, -6.5, 2.75 - 0.85 * i) for i, (line, _, _) in enumerate(rows)]
        self.play(*map(FadeIn, lines), run_time=0.5)
        self.hold(2.6)
        says: Sequence[tuple[str, dict[str, str]]] = (
            ("A layer with 128 weights and one extra number, used on every cell.", {"A layer": FILTER}),
            ("Softmax has nothing to learn. It only turns scores into shares.", {}),
            ("The places are written down once, and never change.", {"places": ADDS}))
        rects = [(-5.75, -3.35, 2.2, 1.4), (-1.2, 0.85, 1.7, 1.4), (3.15, 5.95, 2.1, 1.6)]
        for i, ((_, note, color), (caption, parts), (a, b, wa, wb)) in enumerate(zip(rows, says, rects)):
            left, right, y = a - wa / 2 - 0.12, b + wb / 2 + 0.12, m.low
            glow = Drawn(lambda d, left=left, right=right: d.set_loop(np.array([
                [left, y + 0.85, 0], [right, y + 0.85, 0], [right, y - 1.2, 0], [left, y - 1.2, 0]])), ADDS, 4, z=6)
            self.add(glow)
            self.say(caption, parts=parts)
            word = code("# " + note, 1.9, 2.75 - 0.85 * i, color, 22)
            self.play(*self.fade(1, glow), FadeIn(word), run_time=0.4)
            self.hold(3)
            self.play(*self.fade(0, glow), run_time=0.2)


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
        self.say("After training, let us look inside the scoring layer.", parts={"scoring layer": FILTER})
        self.hold(3.2)
        self.say("Pick one cell. The shrinking layers left it 128 numbers about its patch.",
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


class Shares(Explainer):
    """From scores to shares that add up to 1."""

    def construct(self) -> None:
        self.say("Next, every score becomes a share of the vote.", parts={"share of the vote": ADDS})
        xs, base = [-4.6, -2.3, 0, 2.3, 4.6], -1.35
        ratio = np.exp(np.arange(5))
        grow = ValueTracker(0)

        def bar(m: Drawn, x: float, v: float) -> None:
            h = 4.0 * v / ratio[-1] * grow.get_value()
            left, right = x - 0.6, x + 0.6
            m.set_loop(np.array([[left, base + h, 0], [right, base + h, 0], [right, base, 0], [left, base, 0]]))
        bars = [Drawn(lambda m, x=x, v=v: bar(m, x, v), ADDS, 0, fill=1, z=3) for x, v in zip(xs, ratio)]
        names = [put(text(f"score {i}", 32, INK), x, base - 0.55) for i, x in enumerate(xs)]
        sizes = [put(text(f"{v:.0f}" if i != 1 else f"{v:.1f}", 34, ADDS), x, base + 4.0 * v / ratio[-1] + 0.15)
                 for i, (x, v) in enumerate(zip(xs, ratio))]
        self.add(*bars)
        self.play(*map(FadeIn, names), run_time=0.4)
        self.hold(2.5)
        self.say("Each extra point of score makes the share 2.7 times larger.", parts={"2.7 times": ADDS})
        for b in bars:
            b.shown.set_value(1)
        self.play(grow.animate.set_value(1), run_time=1.2)
        self.play(LaggedStart(*map(FadeIn, sizes), lag_ratio=0.2, run_time=0.8))
        self.hold(2.2)
        self.play(*self.fade(0, bars), *map(FadeOut, [*names, *sizes]), run_time=0.4)
        scores, shares = G["circle_scores"].astype(float), G["circle_weights"].astype(float)
        up, down = scores[INSIDE], scores[OUTSIDE]
        times = shares[INSIDE] / shares[OUTSIDE]
        self.say("Our two cells are almost 13 points apart.")
        lines = [w for name, color, v, y in (("on the shape", ADDS, up, 1.75), ("in the background", QUIET, down, 0.35))
                 for w in (put(text(name, 34, color), -4.2, y), put(text(signs(f"score {v:.1f}"), 48, INK), -0.2, y))]
        assert 12.5 < up - down < 13
        self.play(*map(FadeIn, lines), run_time=0.5)
        self.hold(2.7)
        self.say("So the background gets practically nothing.")
        ends = [put(text(f"{100 * shares[INSIDE]:.1f}%", 60, ADDS), 4.4, 1.75),
                put(text(f"{100 * shares[OUTSIDE]:.5f}%", 48, INK), 4.4, 0.35),
                put(text(f"about {round(times, -4):,.0f} times less", 44, INK), 0, -1.6)]
        self.play(LaggedStart(*map(FadeIn, ends), lag_ratio=0.5, run_time=1.2))
        self.hold(3)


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


class WrittenDown(Explainer):
    """The places are given, and the answer is the average place."""

    def construct(self) -> None:
        weights, answer, center = G["circle_weights"].astype(float), G["circle_answer"], D["center"]
        image = Panel(D["image"], (-3.95, 0.1), 4.6, shown=1)
        over = tint(weights, image)
        over.shown.set_value(1)
        ticks, labels = rulers(image)
        self.add(image, over, *ticks)
        self.say("Now the fixed places. We simply write them along the edges.", parts={"fixed places": ADDS})
        self.play(*self.fade(1, ticks), LaggedStart(*map(FadeIn, labels), lag_ratio=0.08, run_time=1.4))
        self.hold(1.9)
        self.say("They are not learned, and they never change.")
        self.hold(3)
        share = weights.sum(axis=0)
        used = np.flatnonzero(share > 0.005)
        xs = np.linspace(1.05, 6.35, len(used))
        frames, fills = boxes(xs, 2.35, 0.92, ADDS)
        names = [put(text(s, 25, MUTED), -0.35, y)
                 for s, y in (("its share", 2.23), ("× place", 1.15), ("= product", 0.35))]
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
        self.say("Multiply it by the place of the column, and add everything up.")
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
        self.say("That is the average place: x.", parts={"x.": COORDS})
        results = [put(text(f"{name} = {v:.1f}", 54, COORDS), x, -2.1) for name, v, x in zip("xy", answer, (1.6, 5.0))]
        self.play(*self.fade(1, lines[0]), FadeIn(results[0]), run_time=0.5)
        self.hold(2.7)
        self.say("The same with the rows gives y.", parts={"y.": COORDS})
        self.play(*self.fade(1, lines[1]), FadeIn(results[1]), run_time=0.5)
        self.hold(1.6)
        truth = cross(image, center, 0.17)
        self.add(*truth)
        self.play(*self.fade(1, truth), run_time=0.3)
        self.hold(1.8)


class NoDenseLayer(Explainer):
    """What is left of the 8 million parameters, to the same scale as in the first video."""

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
        self.say("Remember the dense layer?", parts={"dense layer": ADDS})
        self.play(*self.fade(1, left, right), *map(FadeIn, [*words, *old]), run_time=0.6)
        self.hold(2.7)
        self.say(f"The scoring layer has {scoring} parameters.", parts={f"{scoring} parameters": ADDS})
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


class PushTheScores(Explainer):
    """What the error does to the score of every cell, for one image."""

    def construct(self) -> None:
        answer, center = G["stage_answer"][0, 0], D["center"]
        image = Panel(D["image"], (-2.7, 0.45), 5.8, shown=1)
        push = G["push_circle"].astype(float)
        over = pushes(push, image, abs(push).max())
        dot, truth = marker(image, answer, COORDS, 0.14), cross(image, center)
        for d in (*dot, *truth):
            d.shown.set_value(1)
        a, b = image.spot(*answer), image.spot(*center)
        way = (b - a) / np.linalg.norm(b - a)
        side = np.array([-way[1], way[0], 0])
        arrow = Drawn(lambda m: m.set_segments(
            np.array([a + way * 0.2, b - way * 0.28, b - way * 0.28]),
            np.array([b - way * 0.28, b - way * 0.46 + side * 0.14, b - way * 0.46 - side * 0.14])), INK, 5, z=19)
        self.add(image, over, *dot, *truth, arrow)
        self.say("The answer should move this way.")
        self.play(*self.fade(1, arrow), run_time=0.4)
        self.hold(2.7)
        self.say("So training pushes up every score that would pull it there,", parts={"pushes up": ADDS})
        key = [put(text("pushed up", 34, ADDS), 3.8, 1.3), put(text("pushed down", 34, SUBTRACTS), 3.8, 0.4)]
        self.play(*self.fade(1, over), FadeIn(key[0]), run_time=0.6)
        self.hold(2.8)
        self.say("and pushes down every score that pulls the other way.", parts={"pushes down": SUBTRACTS})
        self.play(FadeIn(key[1]), run_time=0.3)
        self.hold(2.8)
        self.say("But that pushes up a lot of background, too.")
        self.hold(3.2)


class ManyImages(Explainer):
    """The same on many images: only the cells on the shape are pushed up nearly every time."""

    def construct(self) -> None:
        side = 2.42
        panels = [Panel(p, ((i % 5 - 2) * 2.62, 1.85 - (i // 5) * 2.62), side)
                  for i, p in enumerate(G["push_pictures"])]
        overs = [pushes(v, p, abs(v).max()) for v, p in zip(G["push_first"].astype(float), panels)]
        plain = []  # the same pictures in two grays, or the colors of the pushes would get lost
        for p, c in zip(panels, G["push_centers"].astype(int)):
            shape = (p.cells == p.cells[c[1], c[0]]).all(axis=-1)
            plain.append(Panel(np.where(shape[..., None], 175, 45).repeat(3, axis=-1).astype(np.uint8),
                               p.pose.points[0, :2], side, z=1))
        self.add(*panels, *plain, *overs)
        self.say("One image cannot tell the difference. Many images can.")
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, p)) for p in panels), lag_ratio=0.1, run_time=1))
        self.hold(1)
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, q, o)) for q, o in zip(plain, overs)),
                              lag_ratio=0.3, run_time=3))
        self.hold(1.5)
        self.say("The background is pushed up in one image, and down in the next.",
                 parts={"up": ADDS, "down": SUBTRACTS})
        self.hold(4)
        self.say("The cells on the shape are pushed up nearly every time.", parts={"pushed up": ADDS})
        rims = []
        for p, c in zip(panels, G["push_centers"]):
            at = p.spot(*c)
            turn = np.linspace(0, 2 * np.pi, 49)
            ring = 0.62 * np.stack([np.cos(turn), np.sin(turn), 0 * turn], axis=1)
            rims.append(Drawn(lambda m, at=at, ring=ring: m.set_points_as_corners(at + ring), INK, 3, z=9))
        self.add(*rims)
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, r)) for r in rims), lag_ratio=0.15, run_time=1.4))
        self.hold(3.2)


class PushedUp(Explainer):
    """The count, over 400 images."""

    def construct(self) -> None:
        shares = [round(100 * float(v)) for v in G["pushed_up"]]
        self.say("Counted on 400 images, before the first step of training:")
        cells = []
        for x, share, name in zip((-3.5, 3.5), shares, ("cells on the shape", "cells in the background")):
            colors = np.where(np.arange(100).reshape(10, 10, 1) < share, rgb(ADDS), rgb(SUBTRACTS)).astype(np.uint8)
            block = Panel(colors, (x, 0.75), 3.7)
            mesh = block.grid(color=BG, width=6)
            words = [put(text(name, 34, INK), x, 2.9), put(text(f"{share} of 100 pushed up", 40, ADDS), x, -1.95)]
            cells.append((block, mesh, words))
        for block, mesh, words in cells:
            self.add(block, mesh)
        for i, (block, mesh, words) in enumerate(cells):
            self.play(*self.fade(1, block, mesh), FadeIn(words[0]), run_time=0.6)
            self.play(FadeIn(words[1]), run_time=0.4)
            self.hold(2.2)
            if i == 0:
                self.say("Nearly all the cells on the shape. Less than half of the background.")
        self.hold(2)
        self.say("And there is only one scoring layer, for all cells of all images.",
                 parts={"one scoring layer": FILTER})
        self.hold(3.6)
        self.say("So it learns the one rule that nearly always helps:")
        self.hold(3)
        self.say("a high score on the shape, a low score elsewhere.", parts={"a high score on the shape": ADDS})
        self.hold(3.8)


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
        self.say("How far does the push reach? The error starts at the answer.", parts={"The error": COORDS})
        spot = ValueTracker(0)  # how far back the error has come
        y = m.low
        corner = [np.array(p) for p in m.turns]
        path = np.array([[5.0, y], [2.1, y], [-2.05, y], [-5.75, y], corner[2], corner[1],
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
        self.say("It travels back through the average and softmax, to the scoring layer,",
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
        self.say("One solution: look at it from further away.", parts={"from further away": FILTER})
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
        note = put(text("on 600 shapes of 200 to 240 px", 25, MUTED), 3.8, -2.0)
        self.say(f"Typically {typical[0]:.0f} px off before, and {typical[1]:.1f} px from further away.",
                 parts={f"{typical[1]:.1f} px": COORDS})
        self.play(FadeIn(note), run_time=0.3)
        self.hold(3.4)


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
                 put(text(f"{G['noise_clean_miss']:.2f} px without noise", 28, MUTED), xs[1], -0.9)]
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
                put(text(f"typically {G['noise_small_miss'][0]:.0f} px off", 44, COORDS), xs[1], -0.2)]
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
            return float(np.mean([r["by_size"]["64-96"]["median_px"] for r in rows
                                  if r["condition"] == condition and r["run"].startswith(start)]))
        kinds = (("plain", "clean"), ("noise10", "light noise"), ("blur", "blurred"), ("faint", "faint colors"),
                 ("outline", "hollow"), ("noise50", "heavy noise"), ("texture", "texture"))
        starts = ("coord_l1", "coord_avg_l1", "decay_w16d6")
        table = [(name, [score(key, start) for start in starts]) for key, name in kinds]
        for k, name in enumerate(("200 to 240 px", "from further away")):
            others = G["huge_others"][:, k]
            table.append((name, [float(others[1]), float(G["huge_miss"][k]), float(others[0])]))
        xs, colors = (0.2, 2.9, 5.6), (ADDS, COORDS, MAP)
        self.say("And the dense layers from the first video? Here are all three.", parts={"dense layers": ADDS})
        heads = [put(text(s, 32, c), x, 3.05) for s, c, x in zip(("dense layers", "average", "map"), colors, xs)]
        self.play(*map(FadeIn, heads), run_time=0.4)
        lines = []
        for i, (name, values) in enumerate(table):
            y = 2.4 - i * 0.605
            lines.append([put(text(name, 31, INK), -4.4, y), *(
                put(text(f"{v:.2f}" if v < 10 else f"{v:.0f}", *((41, c) if v == min(values) else (33, QUIET))), x, y)
                for v, c, x in zip(values, colors, xs))])
        for line in lines[:1]:
            self.play(*map(FadeIn, line), run_time=0.35)
        self.hold(2.2)
        self.say("Typical misses in px. All were trained on clean, filled shapes only.")
        for line in lines[1:]:
            self.play(*map(FadeIn, line), run_time=0.3)
            self.hold(0.3)
        note = put(text("shapes of 64 to 96 px, except in the last two rows", 21, MUTED), 0, -2.85)
        self.play(FadeIn(note), run_time=0.3)
        self.hold(1)
        self.say("On clean images, the dense layers even beat the map, but not the average.",
                 parts={"dense layers": ADDS, "the map": MAP, "the average": COORDS})
        self.hold(4)
        self.say("On heavy noise and textures, the map is the one to trust.", parts={"the map": MAP})
        self.hold(4)
        self.say("Color in the shape, take the average: simple, and very exact.",
                 parts={"Color in": ADDS, "average": COORDS})
        self.hold(4.2)


# in playing order; training on larger shapes, the second solution, is still to come after FurtherAway
PARTS = (ColoredByHand, RowOfBoxes, OneQuestion, WholeNetwork, TheCode, BeforeTraining, PushTheScores, ManyImages,
         PushedUp, ErrorTravelsBack, Stages, OneScore, EveryCell, Shares, AddUpToOne, WrittenDown, NoDenseLayer,
         HowCouldItKnow, OnlyTheOutline, Unusual, ColoredIn, SameColorTwoScores, HalfAndHalf, LessThanHalf, FurtherAway,
         TheMap, Peak, NoisyScores, ManySmallVotes, HollowShape, HollowMap, AllThree)
