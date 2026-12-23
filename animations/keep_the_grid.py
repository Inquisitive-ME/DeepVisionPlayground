"""Report 1, second video, in progress: keep the grid, and answer with an average or with a map.

Every image, score, weight and answer here is real, written by ``export_keep_the_grid.py`` and
``export_coordinates_vs_map.py``. See ``animations/README.md`` for how to render this.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from manim import AnimationGroup, FadeIn, FadeOut, LaggedStart, ValueTracker, always_redraw, linear

from animations import coordinates_vs_map
from animations.plates import (
    BG,
    INK,
    MUTED,
    Drawn,
    Explainer,
    Panel,
    cross,
    heat,
    marker,
    put,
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
    D,
    boxes,
    signs,
)

G = np.load(Path(__file__).parents[1] / "docs/reports/data/01_average.npz")
PLACES = G["places"]  # px that each column, and each row, counts for
VIEW = 31  # px that one cell sees, up to 15 on each side of pixel 16c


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


class GivenRuler(Explainer):
    """Picks up the last frame of the first video: the ruler, now given."""

    def construct(self) -> None:
        xs = np.array([(i - 3.5) * 1.55 for i in range(8)])
        frames, fills = boxes(xs, 1.25, 1.35, CIRCLE_HEX)
        numbers = [put(text(str(i + 1), 76, ADDS), x, -0.75) for i, x in enumerate(xs)]
        for d in (*frames, fills[2]):
            d.shown.set_value(1)
        self.add(*frames, *fills, *numbers)
        self.say("With the right weights, a sum finds a place.")
        self.hold(3)
        self.say("So do not make the network learn them. Give it the ruler.", parts={"ruler": ADDS})
        self.hold(3)
        image = Panel(D["image"], (0, 0.3), 5.3)
        lines = image.grid(every=16, color="#ffffff", width=0.7)
        ticks, labels = rulers(image)
        self.add(image, lines, *ticks)
        self.say("One along the top of the grid, and one down the side.")
        self.play(*self.fade(0, frames, fills[2]), *map(FadeOut, numbers), run_time=0.4)
        self.play(*self.fade(1, image, lines), run_time=0.5)
        self.play(*self.fade(1, ticks), LaggedStart(*map(FadeIn, labels), lag_ratio=0.1, run_time=1.6))
        self.hold(2.4)


class ScoreTheCells(Explainer):
    """One filter gives every cell a score; the scores become weights."""

    def construct(self) -> None:
        scores, weights = G["circle_scores"][0].astype(float), G["circle_weights"][0].astype(float)
        image = Panel(D["image"], (-4.05, 0.3), 5.3, shown=1)
        lines = image.grid(every=16, color="#ffffff", width=0.7)
        lines.shown.set_value(1)
        self.add(image, lines)
        top, first, rows, cols = 5, 0, 8, 9  # the cells around the circle, shown up close
        side, left, high = 0.68, 0.75, 3.3
        colors = heat(np.maximum(scores + 12, 0), ADDS)  # the background scores -11.9
        shares_colors = heat(weights, ADDS)
        near = Panel(colors[top:top + rows, first:first + cols], (left + cols * side / 2, high - cols * side / 2),
                     cols * side, (cols / 2, cols / 2), cols, z=1)
        mesh = near.grid(color=BG, width=3)
        frame = Drawn(lambda m: m.set_loop(
            image.corners((16 * top, 16 * (top + rows) - 1), (0, 16 * cols - 1))), INK, 3, z=6)

        def words(values: np.ndarray, colors: np.ndarray, show: Any) -> list[Any]:
            return [text(show(values[r, c]), 17, BG if colors[r, c].mean() > 120 else INK)
                    .move_to([left + (c - first + 0.5) * side, high - (r - top + 0.5) * side, 0]).set_z_index(9)
                    for r in range(top, top + rows) for c in range(first, first + cols)]
        points = words(scores, colors, lambda v: signs(f"{v:.1f}"))
        shares = words(weights, shares_colors, lambda v: f"{100 * v:.1f}%" if v > 0.0005 else "0")
        self.add(near, mesh, frame)
        self.say("The same shrinking steps. Then one small filter scores every cell.",
                 parts={"one small filter": FILTER})
        self.play(*self.fade(1, frame), run_time=0.4)
        self.play(*self.fade(1, near, mesh), LaggedStart(*map(FadeIn, points), lag_ratio=0.02, run_time=1.6))
        self.hold(2.2)
        self.say("High on the shape, very low everywhere else.", parts={"High on the shape": ADDS})
        self.hold(3)
        self.say("The scores are turned into weights that add up to 1.", parts={"weights": ADDS})
        total = put(text("all 256 cells together: 100%", 28, ADDS), left + cols * side / 2, -2.65).set_z_index(9)
        over = tint(weights, image)
        self.add(over)
        self.play(*map(FadeOut, points), run_time=0.4)
        near.cells = shares_colors[top:top + rows, first:first + cols]
        near.redraw()
        self.play(*map(FadeIn, shares), *self.fade(1, over), run_time=0.6)
        self.play(FadeIn(total), run_time=0.4)
        self.hold(2.8)


class AveragePlace(Explainer):
    """The toy's table again, now with the real weights."""

    def construct(self) -> None:
        weights, answer, center = G["circle_weights"][0].astype(float), G["circle_answer"][0], D["center"]
        image = Panel(D["image"], (-3.95, 0.1), 4.6, shown=1)
        over = tint(weights, image)
        over.shown.set_value(1)
        ticks, labels = rulers(image)
        for t in ticks:
            t.shown.set_value(1)
        self.add(image, over, *ticks, *labels)
        share = weights.sum(axis=0)
        used = np.flatnonzero(share > 0.005)
        xs = np.linspace(1.05, 6.35, len(used))
        frames, fills = boxes(xs, 2.35, 0.92, ADDS)
        levels = {"its weight": 2.23, "× place": 1.15, "= product": 0.35}
        names = [put(text(s, 25, MUTED), -0.35, y) for s, y in levels.items()]
        shares = [put(text(f"{100 * share[c]:.1f}%", 23, BG if share[c] > 0.12 else INK), x, 2.25).set_z_index(6)
                  for c, x in zip(used, xs)]
        places = [put(text(f"{PLACES[c]:.0f}", 34, ADDS), x, 1.15) for c, x in zip(used, xs)]
        products = [put(text(f"{share[c] * PLACES[c]:.2f}", 28, INK), x, 0.35) for c, x in zip(used, xs)]
        mark = ValueTracker(0)  # which column is being added up

        def column(m: Drawn) -> None:
            c = int(np.clip(mark.get_value(), used[0], used[-1]))
            m.set_loop(image.corners((0, 255), (16 * c, 16 * c + 15)))
        beam = Drawn(column, INK, 3, z=6)
        mark.set_value(used[0])
        self.add(*frames, *fills, beam)
        self.say("How much weight does each column hold?")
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
        total = put(text(f"add them all up: {answer[0]:.1f}", 42, INK), 3.4, -0.75)
        self.play(FadeIn(total), run_time=0.4)
        self.hold(1.4)

        def straight(axis: int) -> Drawn:
            def draw(m: Drawn) -> None:
                v = answer[axis]
                a, b = image.spot([v, v], [-12, 256]) if axis == 0 else image.spot([-12, 256], [v, v])
                m.set_segments(a[None], b[None])
            return Drawn(draw, COORDS, 5, z=7)
        lines = [straight(0), straight(1)]
        self.add(*lines)
        self.say("That is the average place: x.", parts={"x.": COORDS})
        results = [put(text(f"{name} = {v:.1f}", 54, COORDS), x, -2.1)
                   for name, v, x in zip("xy", answer, (1.6, 5.0))]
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
        self.say(f"The filter that scores the cells has {scoring} parameters.", parts={f"{scoring} parameters": ADDS})
        ghost.shown.set_value(1)
        self.play(*map(FadeOut, old), run_time=0.3)
        self.play(size.animate.set_value(big * np.sqrt(scoring / dense)), run_time=1.6)
        new = [put(text("the filter that scores", 36, ADDS), x, 0.5), put(text(f"{scoring}", 54, ADDS), x, -0.5),
               put(text("parameters", 30, INK), x, -1.0)]
        point = Drawn(lambda m: m.set_segments(np.array([[x, -1.4, 0], [x, -2.4, 0], [x, -2.4, 0]]),
                                               np.array([[x, -2.4, 0], [x - 0.12, -2.22, 0], [x + 0.12, -2.22, 0]])),
                      INK, 3)
        self.add(point)
        self.play(*self.fade(1, point), *map(FadeIn, new), run_time=0.5)
        self.hold(3)


class OnTheShape(Explainer):
    """Cells that see 31 px, on shapes three to four times as wide."""

    def construct(self) -> None:
        xs, y, side = (-4.7, 0, 4.7), 0.55, 4.45
        panels = [Panel(p, (x, y), side) for p, x in zip(G["large_pictures"], xs)]
        overs = [tint(w, p) for w, p in zip(G["large_weights"], panels)]
        looks = [window(p, round(c[0] / 16), round(c[1] / 16)) for p, c in zip(panels, G["large_centers"])]
        shown = ValueTracker(0)  # how much of the coloring is there, from left to right
        full = [np.asarray(o.opacity) for o in overs]

        def sweep(_: Any) -> None:
            for over, all_ in zip(overs, full):
                over.opacity = np.where(np.arange(16) < shown.get_value() * 16, all_, 0)
        sweep(None)
        self.add(*panels, *overs, *looks)
        self.play(*self.fade(1, panels), run_time=0.5)
        self.say("But one cell sees only 31 px of the image.")
        self.play(*self.fade(1, looks), run_time=0.4)
        self.hold(2.8)
        self.say("From the middle of a large shape, that is one plain color.")
        self.hold(3.2)
        self.say("It only has to answer: am I on the shape?", parts={"on the shape?": ADDS})
        for o in overs:
            o.shown.set_value(1)
        shown.add_updater(sweep)
        self.add(shown)
        self.play(*self.fade(0, looks, run_time=0.4), shown.animate(rate_func=linear).set_value(1), run_time=2.2)
        shown.clear_updaters()
        self.hold(2.2)
        self.say("The average place of everything on the shape is its center.")
        marks = [m for p, a, c in zip(panels, G["large_answer"], G["large_centers"])
                 for m in (*marker(p, a, COORDS, 0.13), *cross(p, c, 0.1, z=30, width=3))]
        self.add(*marks)
        self.play(*self.fade(1, marks), run_time=0.5)
        self.hold(3)


class SameColor(Explainer):
    """The same view, inside a shape and in the background, and two very different scores."""

    def construct(self) -> None:
        xs, y, side = (-3.6, 3.6), 1.05, 4.7
        panels = [Panel(p, (x, y), side) for p, x in zip(G["swap_pictures"], xs)]
        scores, pictures = G["swap_scores"], G["swap_pictures"]
        col, row = G["large_centers"][1].astype(int)
        ink = pictures[0][row, col]
        flat = [np.array([[(p[max(0, 16 * r - 15):16 * r + 16, max(0, 16 * c - 15):16 * c + 16] == ink).all()
                           and 1 <= r <= 14 and 1 <= c <= 14 for c in range(16)] for r in range(16)]) for p in pictures]
        inside = tuple(np.argwhere(flat[0])[len(np.argwhere(flat[0])) // 2])
        outside = min(np.argwhere(flat[1]).tolist(), key=lambda q: abs(q[0] - inside[0]) + abs(q[1] - 3))
        cells = [tuple(int(v) for v in inside), tuple(int(v) for v in outside)]
        looks = [window(p, c, r) for p, (r, c) in zip(panels, cells)]
        views = [Panel(p, (x - 0.9, -2.05), 1.1, (16 * c + 0.5, 16 * r + 0.5), VIEW)
                 for p, x, (r, c) in zip(pictures, xs, cells)]
        rims = [v.frame(INK, 3) for v in views]
        sees = [put(text("it sees", 26, MUTED), x - 2.15, -2.15) for x in xs]
        points = [put(text(signs(f"score {float(s[r, c]):.1f}"), 40, color), x + 1.2, -2.2)
                  for s, x, (r, c), color in zip(scores, xs, cells, (ADDS, "#8d98a5"))]
        titles = [put(text(s, 28, INK), x, 3.55) for s, x in zip(("inside the shape", "in the background"), xs)]
        self.add(*panels, *looks, *views, *rims)
        moving = [(panels[0].pose, panels[0].pose.points[0].copy()), (views[0].pose, views[0].pose.points[0].copy())]
        for pose, home in moving:
            pose.to(home - [xs[0], 0, 0])
        for word in (titles[0], sees[0]):
            word.shift([-xs[0], 0, 0])
        self.say("This cell is inside the shape. All it sees is one color.")
        self.play(*self.fade(1, panels[0], looks[0], views[0], rims[0]), FadeIn(titles[0]), FadeIn(sees[0]),
                  run_time=0.6)
        self.hold(2.9)
        self.say("Swap the colors: now a background cell sees the very same.")
        self.play(*(pose.animate.to(home) for pose, home in moving),
                  *(word.animate.shift([xs[0], 0, 0]) for word in (titles[0], sees[0])), run_time=0.8)
        self.play(*self.fade(1, panels[1], looks[1], views[1], rims[1]), FadeIn(titles[1]), FadeIn(sees[1]),
                  run_time=0.6)
        self.hold(3)
        self.say("Yet one scores high, and the other very low.")
        self.play(*map(FadeIn, points), run_time=0.5)
        self.hold(2.9)
        overs = [tint(w, p) for w, p in zip(G["swap_weights"], panels)]
        self.add(*overs)
        self.say("What it sees cannot tell it that. Something else must.")
        self.play(*self.fade(1, overs), run_time=0.6)
        self.hold(3)
        self.say("That is normalization: it looks at the whole picture.", parts={"normalization": FILTER})
        whole = [p.frame(FILTER, 7, z=9) for p in panels]
        self.add(*whole)
        self.play(*self.fade(1, whole), run_time=0.6)
        self.hold(3)
        self.say("After every step, each cell is measured against all the others.")
        self.hold(3.6)


class LessThanHalf(Explainer):
    """What the network goes by, and where that breaks."""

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
        self.say("It colors in whatever covers less than about half of the picture.", parts={"colors in": ADDS})
        self.play(*self.fade(1, image, over), FadeIn(share), FadeIn(note), run_time=0.6)
        self.hold(1)
        now.add_updater(change)
        self.add(now)
        last = int(np.flatnonzero(sides ** 2 < 0.48 * 65536)[-1])
        self.play(now.animate(rate_func=linear).set_value(last), run_time=3.4)
        self.say("Past half, it takes the background for the shape.")
        self.play(now.animate(rate_func=linear).set_value(len(sides) - 1), run_time=3)
        now.clear_updaters()
        self.play(FadeIn(limit), run_time=0.4)
        self.hold(2.4)


class CupHandle(Explainer):
    """A center that is not the center of mass."""

    def construct(self) -> None:
        image = Panel(G["cup_pictures"][0], (-2.6, 0.5), 5.9)
        over = tint(G["cup_weights"][0], image)
        answer, body = G["cup_answer"][0], G["cup_body"]
        dot, middle = marker(image, answer, COORDS, 0.14), cross(image, body, 0.2)
        away = np.linalg.norm(answer - body)
        words = [put(text("+", 56, INK), 1.65, 1.9), put(text("middle, without the handle", 28, INK), 4.4, 1.9),
                 put(text("●  its answer", 32, COORDS), 3.75, 0.1),
                 put(text(f"{away:.0f} px away", 44, INK), 3.75, -0.75),
                 put(text("it never saw a cup in training", 25, MUTED), 3.75, -2.0)]
        self.add(image, over, *dot, *middle)
        self.say("This works because our center is the center of mass.")
        self.play(*self.fade(1, image), FadeIn(words[4]), run_time=0.5)
        self.hold(1)
        self.play(*self.fade(1, over), run_time=0.5)
        self.hold(1.7)
        self.say("On a cup, the handle counts too, and pulls the answer along.", parts={"the answer": COORDS})
        self.play(*self.fade(1, middle), *map(FadeIn, words[:2]), run_time=0.4)
        self.hold(0.8)
        self.play(*self.fade(1, dot), *map(FadeIn, words[2:4]), run_time=0.4)
        self.hold(2.8)
        self.say("If center means something else, coloring in is not enough.")
        self.hold(3.4)


class TheMap(coordinates_vs_map.TheMap):
    """The map network, layer by layer."""

    opening = "There is another way to keep the grid: answer with a map."
    back_up = "Shrink the image, then scale it back up into a picture."


class Peak(coordinates_vs_map.Peak):
    """The map as a landscape, and its highest point."""


class TwoShapes(Explainer):
    """One average for two shapes, and a map with two peaks."""

    def construct(self) -> None:
        xs, y, side = (-3.6, 3.6), 0.45, 5.6
        picture, answer, peaks = G["two_pictures"][0], G["two_answer"][0], G["two_peaks"]
        left, right = (Panel(picture, (x, y), side) for x in xs)
        over = tint(G["two_weights"][0], left)
        titles = [put(text(s, 32, c), x, y + side / 2 + 0.2)
                  for s, c, x in (("average", COORDS, xs[0]), ("map", MAP, xs[1]))]
        note = put(text("this network was only ever trained on one shape", 22, MUTED), xs[0], -2.72)
        self.add(left, right, over)
        self.say("Now two shapes in one image.")
        self.play(*self.fade(1, left, right), *map(FadeIn, titles), run_time=0.5)
        self.hold(2.6)
        self.say("The average network colors in both,", parts={"average": COORDS})
        self.play(*self.fade(1, over), FadeIn(note), run_time=0.6)
        self.hold(2.6)
        dot = marker(left, answer, COORDS, 0.16)
        self.add(*dot)
        self.say("and answers in between, where there is nothing.")
        self.play(*self.fade(1, dot), run_time=0.4)
        self.hold(3)
        self.say("A map has room for two peaks.", parts={"map": MAP})
        output = G["two_map"].astype(float)
        # output cell c is centered on pixel 4c, so in cells the picture is half a cell further along than px / 4
        glow = Panel(np.broadcast_to(np.array([244, 114, 48], np.uint8), (64, 64, 3)), (xs[1], y), side,
                     (32.5, 32.5), 64, z=2)
        glow.opacity = np.clip(output / output.max() * 1.6, 0, 1)
        glow.solid.set_value(0)
        turn = np.linspace(0, 2 * np.pi, 49)
        ring = 0.3 * np.stack([np.cos(turn), np.sin(turn), 0 * turn], axis=1)
        rings = [Drawn(lambda m, p=p: m.set_points_as_corners(right.spot(*p) + ring), INK, 4, z=9) for p in peaks]
        self.add(glow, *rings)
        self.play(*self.fade(1, glow), run_time=0.5)
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, r)) for r in rings), lag_ratio=0.5, run_time=0.8))
        self.hold(2.4)
        self.say("One x and one y cannot point at two things. A map can.", parts={"A map": MAP})
        self.hold(3.8)


PARTS = (GivenRuler, ScoreTheCells, AveragePlace, NoDenseLayer, OnTheShape, SameColor, LessThanHalf, CupHandle, TheMap,
         Peak, TwoShapes)  # in playing order; the comparison with numbers is still to come
