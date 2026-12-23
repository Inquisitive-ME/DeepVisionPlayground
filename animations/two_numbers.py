"""Report 1, first video: how a network turns an image into two numbers.

Every image, feature map, weight and output here is real, written by ``export_coordinates_vs_map.py``, except in
``Ruler``, which is labeled as a made-up example. See ``animations/README.md`` for how to render this.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from manim import (
    AnimationGroup,
    FadeIn,
    FadeOut,
    LaggedStart,
    ManimColor,
    ValueTracker,
    always_redraw,
    config,
    linear,
)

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
    facing,
    heat,
    marker,
    plate_size,
    put,
    spread,
    text,
)

D = np.load(Path(__file__).parents[1] / "docs/reports/data/01_activations.npz")
COORDS, MAP, MAPS = "#d95fb5", "#f47230", "#5aa9e6"  # the two kinds of answer, and feature maps
LEFT_PANEL, RIGHT_PANEL = (-3.5, 0.5, 5.8), (3.5, 0.5, 5.8)  # (x, y, side)
WIDE = 13.2  # width of the unrolled list on screen
TURN, TILT = 38.0, 17.0  # steeper than in report 2, to fill the frame with a shorter network
GRID, STRIP = (-3.6, 1.1, 4.6), -1.75  # where the 16x16 map sits before it is unrolled, and the height of its list
TILE = (-3.8, 1.1, 4.4)  # where one unit's weights are shown
BARS = -2.25  # where the bars under them stand
FILTER = "#3ecf8e"  # the filters of the shrinking steps
ADDS, SUBTRACTS, DARKEST = "#ffd84d", "#9b7bff", (12, 15, 19)  # positive weights, negative weights, gaps between tiles
COVERED = D["cells"] > 0.5  # cells of the 16x16 grid that mostly look at the circle
CIRCLE = tuple(int(v) for v in D["image"][int(D["center"][1]), int(D["center"][0])])
BACK = tuple(int(v) for v in D["image"][0, 0])
CIRCLE_HEX = "#{:02x}{:02x}{:02x}".format(*CIRCLE)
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


class Question(Explainer):
    """The task, and the kind of answer this video is about."""

    def construct(self) -> None:
        image = Panel(D["image"], (0, *LEFT_PANEL[1:2]), LEFT_PANEL[2])
        x, y = D["center"]
        truth = cross(image, (x, y))
        self.add(image, *truth)
        self.show(image, run_time=0.5)
        self.say("Where is the center of this shape?")
        self.hold(1.7)
        self.show(truth, run_time=0.4)
        self.hold(1)
        self.say("This network answers with two numbers.", parts={"two numbers": COORDS})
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
        self.hold(1.7)
        self.play(*self.fade(0, lines, truth), *map(FadeOut, numbers), run_time=0.4)


class Shrink(Explainer):
    """The layers that shrink the image to a 16x16 grid."""

    def construct(self) -> None:
        view = View(0, 0, (0, 0, 0), 1)
        view.pose.to(**facing(*LEFT_PANEL))
        net = build(view, "coordinates")
        for layer in net:
            self.add(*layer.parts)
        net[0].front.shown.set_value(1)
        net[0].front.filled.set_value(1)
        self.say("First it shrinks the image, step by step.")
        end = net[-1].x.get_value()
        self.play(view.pose.animate.to(plain=(TURN, TILT, 0), center=(end * 0.47, 0.5, 0), width=14.6), run_time=1.3)
        self.play(*self.fade(1, net[0]), run_time=0.2)
        self.play(self.flow(net[1:], 2.1))
        self.hold(1)


class OneFilter(Explainer):
    """The last shrinking step: one small filter, used at every position."""

    def construct(self) -> None:
        y, side, xs = 0.35, 5.0, (-3.6, 3.6)
        before = D["coordinates_layer3"][0].astype(float)
        after = D["list"][D["shown_map"]].reshape(16, 16)
        source = Panel(heat(before, MAPS, before[1:-1, 1:-1].max()), (xs[0], y), side)
        colors, done = heat(after, MAPS), np.zeros((16, 16), bool)
        target = Panel(np.full_like(colors, UNKNOWN), (xs[1], y), side)
        grids = [source.grid(color="#2b343e", width=0.8), target.grid(color="#3a4552", width=1)]
        notes = [put(text(s, 26, MUTED), x, y + side / 2 + 0.2)
                 for s, x in (("one of 64 maps, 32×32", xs[0]), ("one of 128 maps, 16×16", xs[1]))]
        at = ValueTracker(0)

        def cell() -> tuple[int, int]:
            i = int(np.clip(at.get_value(), 0, 255))
            return i // 16, i % 16

        def window(m: Drawn) -> None:
            r, c = cell()  # cell c is computed from the 3 cells around 2c in the layer before
            m.set_loop(source.corners((2 * r - 1, 2 * r + 1), (2 * c - 1, 2 * c + 1)))

        def output(m: Drawn) -> None:
            r, c = cell()
            m.set_loop(target.corners((r, r), (c, c)))

        def rays(m: Drawn) -> None:
            r, c = cell()
            m.set_segments(source.corners((2 * r - 1, 2 * r + 1), (2 * c - 1, 2 * c + 1)),
                           target.corners((r, r), (c, c)))
        marks = [Drawn(window, FILTER, 5, fill=0.35, z=5), Drawn(output, FILTER, 4, z=5), Drawn(rays, FILTER, 1.5, z=4)]

        def fill(_: Any) -> None:
            r, c = cell()
            done.ravel()[:16 * r + c + 1] = True
            target.cells = np.where(done[..., None], colors, UNKNOWN).astype(np.uint8)
        self.add(source, target, *grids, *marks)
        self.play(*self.fade(1, source, target, grids, marks), *map(FadeIn, notes), run_time=0.5)
        self.say("Each step slides small filters over the whole picture.", parts={"small filters": FILTER})
        at.add_updater(fill)
        self.add(at)
        self.play(at.animate.set_value(110), run_time=3.2, rate_func=linear)
        self.say("One filter is 576 weights, and every position uses the same ones.", parts={"576 weights": FILTER})
        self.play(at.animate.set_value(255), run_time=2.9, rate_func=linear)
        at.clear_updaters()
        self.hold(0.5)


class DenseLayer(Explainer):
    """The dense layer, drawn: a line from every cell to every unit."""

    def construct(self) -> None:
        view = View(TURN, TILT, (0, 0, 0), 14.6)
        net = build(view, "coordinates")
        end = net[-1].x.get_value()
        view.pose.to(center=(end * 0.47, 0.5, 0))
        for layer in net:
            self.add(*layer.parts)
            for t in layer.shown:
                t.set_value(1)
            for plate in layer.plates:
                plate.filled.set_value(1)
        self.say("Then comes a dense layer.", parts={"dense layer": ADDS})
        size = 3.9  # of the grid on screen
        k = size / plate_size(16)
        place = {"center": (end + 4.6 / (k * np.cos(np.radians(TURN))), 0, 0), "width": 14.222 / k}
        self.play(view.pose.animate.to(**place), *self.fade(0, net[:-1], net[-1].label, run_time=0.8), run_time=1.7)
        self.hold(1.2)

        front = net[-1].front
        rows, cols = np.mgrid[0:16, 0:16] + 0.5
        cells = view.screen(front.world(cols.ravel(), rows.ravel()))  # where each cell of the front map is on screen
        weights = D["shown_weights"].astype(float)
        # the 256 units as 32 rows of 8 dots, the followed one first
        spots = np.array([[4.75 + 0.2 * c, 3.5 - 0.177 * r, 0] for r in range(32) for c in range(8)])
        first, second = 10 * 8, 21 * 8
        others = np.random.default_rng(0).permutation([i for i in range(256) if i not in (first, second)])
        order = [first, second, *others]  # which dot appears when
        units = [int(D["unit"]), *(u for u in range(256) if u != D["unit"])]  # and which unit it is
        count = ValueTracker(0)
        turn = np.linspace(0, 2 * np.pi, 13)
        ring = 0.07 * np.stack([np.cos(turn), np.sin(turn), 0 * turn], axis=1)

        def dots(m: Drawn) -> None:
            m.clear_points()
            for i in order[:int(count.get_value() + 1e-6)]:
                m.start_new_path(spots[i] + ring[0])
                m.add_points_as_corners(spots[i] + ring[1:])
        lights = Drawn(dots, INK, 0, fill=1, z=20, shown=1)
        self.add(lights)

        def wires(which: int, positive: bool) -> tuple[Drawn, ValueTracker]:
            """The lines from the front map to one unit that have a positive, or a negative, weight."""
            pick = (weights[units[which]].ravel() > 0) == positive
            grown = ValueTracker(0)
            start, stop = cells[pick], np.broadcast_to(spots[order[which]], (pick.sum(), 3))
            return Drawn(lambda m: m.set_segments(start, start + (stop - start) * grown.get_value()),
                         ADDS if positive else SUBTRACTS, 1.3, z=12, shown=0.75), grown
        self.say("One unit looks at every cell of the grid.")
        count.set_value(1)
        name = put(text("one unit", 28, INK), 5.5, spots[first][1] + 0.35)
        mine = [wires(0, True), wires(0, False)]
        self.add(*(w for w, _ in mine))
        self.play(FadeIn(name), run_time=0.4)
        self.play(*(g.animate.set_value(1) for _, g in mine), run_time=1.6)
        self.hold(1.2)
        self.say("Each line has a weight of its own: 32,768 for this one unit.", parts={"32,768": ADDS})

        def so_far() -> Any:
            n = int(count.get_value() + 1e-6) * 32768
            return put(text(f"{n:,} weights", 44, ADDS), 1.3, -2.6).set_z_index(30)
        tally = always_redraw(so_far)
        note = put(text("drawn for 1 of the 128 maps", 21, MUTED), -4.75, -2.55).set_z_index(30)
        self.play(FadeIn(tally), FadeIn(note), run_time=0.4)
        self.hold(2.7)
        self.say("The next unit has 32,768 others.")
        theirs = [wires(1, True), wires(1, False)]
        count.set_value(2)
        self.add(*(w for w, _ in theirs))
        self.play(FadeOut(name), *(g.animate.set_value(1) for _, g in theirs), run_time=1.2)
        self.hold(1.7)

        # all of them: too many lines to draw one by one, so they are added up in a picture
        left, right, low, high = -6.2, 6.3, -2.1, 3.85
        shots = [2, 3, 4, 6, 9, 14, 22, 34, 52, 80, 120, 180, 256]
        haze = lines_added_up(cells, spots[order], weights[units].reshape(256, 256), (left, right, low, high), shots)
        cloud = Picture(haze[0], ((left + right) / 2, (low + high) / 2), (right - left, high - low), z=1)

        def thicken(_: Any) -> None:
            n = float(np.clip(count.get_value(), 2, 256))
            i = int(np.clip(np.searchsorted(shots, n, side="right") - 1, 0, len(shots) - 2))
            t = (n - shots[i]) / (shots[i + 1] - shots[i])
            cloud.cells = (haze[i] * (1 - t) + haze[i + 1] * t).astype(np.uint8)
        self.add(cloud)
        self.say("And so on, for 256 units.")
        self.play(*self.fade(1, cloud), *self.fade(0, [w for w, _ in (*mine, *theirs)]), run_time=0.5)
        count.add_updater(thicken)
        self.add(count)
        self.play(count.animate(rate_func=lambda t: (128 ** t - 1) / 127).set_value(256), run_time=4)
        count.clear_updaters()
        self.hold(2.4)


def lines_added_up(starts: np.ndarray, ends: np.ndarray, weights: np.ndarray, area: tuple[float, float, float, float],
                   shots: list[int]) -> list[np.ndarray]:
    """Pictures of all lines from every start to the first 2, 3, ... ends, brighter where more of them cross.

    Positive and negative weights have their own colors, and larger weights count for more. The brightness is
    scaled down as lines are added, or the picture would be plain white long before the end.
    """
    left, right, low, high = area
    scale = config.pixel_height / config.frame_height
    w, h = round((right - left) * scale), round((high - low) * scale)
    x0, y0 = (starts[:, 0] - left) * scale, (high - starts[:, 1]) * scale
    columns = np.arange(w)
    total = np.zeros((2, h * w))
    out = []
    for i, end in enumerate(ends):
        x1, y1 = (end[0] - left) * scale, (high - end[1]) * scale
        t = (columns[None] - x0[:, None]) / (x1 - x0[:, None])
        rows = np.round(y0[:, None] + (y1 - y0[:, None]) * t).astype(int)
        inside = (t >= 0) & (t <= 1) & (rows >= 0) & (rows < h)
        strength = np.broadcast_to((abs(weights[i]) / abs(weights[i]).max())[:, None], t.shape)
        at = rows * w + columns
        for sign in (0, 1):
            pick = inside & ((weights[i] < 0) == bool(sign))[:, None]
            total[sign] += np.bincount(at[pick], strength[pick], h * w)
        if i + 1 in shots:
            glow = 1 - np.exp(-total * 1.1 / (i + 1) ** 0.62)
            colors = [np.array(ManimColor(c).to_int_rgb()) for c in (BG, ADDS, SUBTRACTS)]
            picture = colors[0] + sum(glow[s][:, None] * (colors[s + 1] - colors[0]) for s in (0, 1))
            out.append(np.clip(picture, 0, 255).reshape(h, w, 3).astype(np.uint8))
    return out


class ToScale(Explainer):
    """The parameters of all shrinking steps and of the dense layer, as areas, in the order the image meets them."""

    def construct(self) -> None:
        steps, dense = (int(n) for n in D["sizes"])
        big = 6.1
        small = big * np.sqrt(steps / dense)
        grown = ValueTracker(0)

        def square(m: Drawn, x: float, y: float, side: float) -> None:
            r = side / 2
            m.set_loop(np.array([[x - r, y + r, 0], [x + r, y + r, 0], [x + r, y - r, 0], [x - r, y - r, 0]]))
        bottom = -2.55
        steps_square = Drawn(lambda m: square(m, -4.4, bottom + small / 2, small), FILTER, 0, fill=1)
        dense_square = Drawn(lambda m: square(m, 3.3, bottom + big / 2 * grown.get_value(),
                                              max(big * grown.get_value(), 0.01)), ADDS, 0, fill=1, shown=1)
        words = [put(text("all the shrinking steps", 32, FILTER), -4.4, -0.55),
                 put(text(f"{steps:,} parameters", 28, INK), -4.4, -1.15)]
        self.say("All the shrinking steps together are this large.", parts={"shrinking steps": FILTER})
        self.add(steps_square)
        self.play(*self.fade(1, steps_square), *map(FadeIn, words), run_time=0.6)
        self.hold(2.5)
        labels = [put(text(words, size, BG), 3.3, y) for words, size, y in (
            ("the dense layer", 40, 0.8), (f"{dense:,}", 48, -0.1), ("parameters", 32, -0.7))]
        self.add(dense_square)
        self.say(f"The dense layer is {dense / steps:.0f} times as large.", parts={"dense layer": ADDS})
        self.play(grown.animate.set_value(1), run_time=1.4)
        self.play(*map(FadeIn, [label.set_z_index(5) for label in labels]), run_time=0.4)
        self.hold(2.2)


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
        self.play(LaggedStart(*(rows[r].go(*home(r)) for r in range(busy[0])), lag_ratio=0.5, run_time=1.4))
        for r in busy:  # slowly where the circle is
            self.play(rows[r].go(*home(r)), run_time=0.6)
            self.hold(0.12)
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
        self.hold(2.1)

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
        self.hold(2.2)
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
        self.say("The other 127 maps join it: one list of 32,768 numbers.")
        self.play(strip.go((0, middle + high / 2 - (line + 0.5) * high / 128), (WIDE, high / 128)), run_time=0.9)
        self.show(full, run_time=0.8)
        self.play(*self.fade(0, strip), FadeIn(put(text("drawn as 128 lines, one per map", 23, MUTED), 0, 3.5)),
                  run_time=0.3)
        self.hold(2)
        self.say("The circle is now stripes. Nothing says which cells touched.", parts={"circle": CIRCLE_HEX})
        self.hold(3.6)


def boxes(xs: Any, y: Any, side: float, color: str) -> tuple[list[Drawn], list[Drawn]]:
    """A row of cells: their outlines, and what lights them up, each with its own ``shown``. ``y`` can be a
    function, for a row that moves."""
    def square(m: Drawn, x: float) -> None:
        r, h = side / 2, y() if callable(y) else y
        m.set_loop(np.array([[x - r, h + r, 0], [x + r, h + r, 0], [x + r, h - r, 0], [x - r, h - r, 0]]))
    return ([Drawn(lambda m, x=x: square(m, x), "#6d7885", 2.5, fill=0, z=4) for x in xs],
            [Drawn(lambda m, x=x: square(m, x), color, 0, fill=1, z=3) for x in xs])


def short(v: float) -> str:
    """A number without decimals it does not need."""
    return f"{v:.1f}".removesuffix(".0")


class Ruler(Explainer):
    """A made-up example: with the right weights, a sum is a position."""

    def construct(self) -> None:
        xs = np.array([(i - 3.5) * 1.42 + 0.55 for i in range(8)])
        lit = [ValueTracker(0) for _ in xs]
        drop = ValueTracker(1.9)  # how far the rows are below their place at the top, to start in the middle
        frames, fills = boxes(xs, lambda: 2.35 - drop.get_value(), 1.15, CIRCLE_HEX)
        for fill, t in zip(fills, lit):
            fill.shown = t
        chip = text("a made-up example", 26, BG).move_to([-5.2, 3.55, 0]).set_z_index(9)
        tag = Drawn(lambda m: m.set_loop(chip.get_center() + np.array([[-1.7, 0.25, 0], [1.7, 0.25, 0], [1.7, -0.25, 0],
                                                                      [-1.7, -0.25, 0]])), INK, 0, fill=1, z=8)
        levels = {"cell": 2.2, "× weight": 1.05, "= product": 0.25}

        def level(name: str) -> float:
            return levels[name] - drop.get_value()
        first = always_redraw(lambda: put(text("cell", 28, MUTED), -6.05, level("cell")))
        third = put(text("= product", 28, MUTED), -6.05, levels["= product"])
        weights = np.arange(1, 9)

        def inside(i: int) -> Any:
            v = lit[i].get_value()
            return put(text(short(v), 36, BG if v > 0.4 else MUTED), xs[i], level("cell")).set_z_index(6)

        def product(i: int) -> Any:
            v = lit[i].get_value() * weights[i]
            return put(text(short(v), 36, INK if v > 0.02 else "#5d6875"), xs[i], levels["= product"])

        def total() -> float:
            return float(sum(t.get_value() * w for t, w in zip(lit, weights)))
        lights = [always_redraw(lambda i=i: inside(i)) for i in range(8)]
        marks = [put(text(str(w), 44, ADDS), x, levels["× weight"]) for w, x in zip(weights, xs)]
        # the same weights as a ruler, with a pointer at the sum
        low = -1.95
        tenth = np.arange(1, 8.01, 0.5)

        def at(v: Any) -> Any:
            return (np.asarray(v, float) - 4.5) * 1.42 + 0.55
        ruler = Drawn(lambda m: m.set_segments(
            np.concatenate([[[at(0.6), low, 0]], [[at(v), low, 0] for v in tenth]]),
            np.concatenate([[[at(8.4), low, 0]], [[at(v), low + (0.2 if v % 1 == 0 else 0.1), 0] for v in tenth]])),
            ADDS, 3)
        places = [put(text(str(w), 26, ADDS), x, low - 0.42) for w, x in zip(weights, xs)]
        pointer = Drawn(lambda m: m.set_loop(np.array([[at(total()), low + 0.24, 0], [at(total()) - 0.17, low + 0.6, 0],
                                                       [at(total()) + 0.17, low + 0.6, 0]])), INK, 0, fill=1, z=7)
        self.add(tag, *frames, *fills)
        self.say("How can adding up numbers find a position? A small example.")
        self.play(*self.fade(1, tag, frames), FadeIn(chip), FadeIn(first), *map(FadeIn, lights), run_time=0.6)
        self.hold(2.6)
        self.say("Eight cells in a row. One is lit.")
        self.play(lit[2].animate.set_value(1), run_time=0.5)
        self.hold(2.5)
        self.say("Give every cell a weight: its own place in the row.", parts={"weight": ADDS})
        self.play(drop.animate.set_value(0), run_time=0.7)
        second = always_redraw(lambda: put(text("× weight", 28, MUTED), -6.05, level("× weight")))
        self.play(FadeIn(second), LaggedStart(*map(FadeIn, marks), lag_ratio=0.3, run_time=1.3))
        self.hold(1.2)
        self.say("Multiply, and add up. The dark cells count for nothing.")
        products = [always_redraw(lambda i=i: product(i)) for i in range(8)]
        answer = always_redraw(lambda: put(text(f"add them all up: {short(total())}", 44, INK), 0.55, -0.85))
        self.play(FadeIn(third), LaggedStart(*map(FadeIn, products), lag_ratio=0.2, run_time=1.2))
        self.play(FadeIn(answer), run_time=0.4)
        self.hold(2)
        self.say("So the sum is the place of the lit cell.")
        self.add(ruler, pointer)
        self.play(*self.fade(1, ruler, pointer), *map(FadeIn, places), run_time=0.5)
        self.hold(2.5)
        self.say("Light another cell, and the sum moves with it.")
        for old, new in ((2, 5), (5, 7), (7, 0)):
            self.play(lit[old].animate.set_value(0), lit[new].animate.set_value(1), run_time=0.7)
            self.hold(0.7)
        self.say("Half of cell 3 and half of cell 4: the sum lands in between.")
        self.play(lit[0].animate.set_value(0), lit[2].animate.set_value(0.5),
                  lit[3].animate.set_value(0.5), run_time=0.8)
        self.hold(3)
        self.say("But nobody tells the dense layer these weights.", parts={"dense layer": ADDS})
        for m in (answer, *products):
            m.clear_updaters()
        self.play(*map(FadeOut, [*marks, answer, *products, *places, third]), *self.fade(0, ruler, pointer),
                  run_time=0.4)
        self.play(drop.animate.set_value(1.7), run_time=0.6)
        unknown = [put(text("?", 52, ADDS), x, level("× weight") - 0.1) for x in xs]
        self.play(*map(FadeIn, unknown), run_time=0.4)
        self.hold(1.9)
        self.say("It has to find all 8,388,608 of them, from examples.", parts={"8,388,608": ADDS})
        self.hold(3)


class OneUnit(Explainer):
    """The same sum in the real network, for one unit."""

    def construct(self) -> None:
        full = Picture(stripes(), (0, 3.4), (WIDE, 0.8), shown=1, z=2)
        self.add(full)
        line, u = int(D["shown_map"]), D["unit_weights"].astype(float)
        r = [q for q in range(16) if COVERED[q].any()][2]
        cols = np.flatnonzero(COVERED[r])[:5]
        values = D["list"][line].reshape(16, 16).astype(float)
        numbers, weights = values[r, cols], u[line, r, cols]
        xs = np.linspace(-3.4, 2.6, len(cols))
        height = 3.8 - (line + 0.5) * 0.8 / 128  # of this map's line in the list
        spots = np.array([[(16 * r + c + 0.5) / 256 * WIDE - WIDE / 2, height, 0] for c in cols])
        frames, fills = boxes(xs, 1.95, 0.95, CIRCLE_HEX)
        leads = Drawn(lambda m: m.set_segments(spots, np.array([[x, 2.43, 0] for x in xs])), CIRCLE_HEX, 1.5, z=5)
        table: list[list[Any]] = []
        for y, title, size, words in (
                (1.82, "number", 34, [(f"{v:.1f}", BG) for v in numbers]),
                (0.85, "× weight", 32, [(f"{w:+.3f}", ADDS if w > 0 else SUBTRACTS) for w in weights]),
                (0.1, "= product", 32, [(f"{v * w:+.2f}", INK) for v, w in zip(numbers, weights)])):
            row = [put(text(signs(word), size, color), x, y).set_z_index(6) for (word, color), x in zip(words, xs)]
            table.append([put(text(title, 28, MUTED), -5.75, y), *row])
        rest = [put(text("…", 40, MUTED), 3.9, 1.0), put(text("and 32,763", 26, MUTED), 5.5, 1.15),
                put(text("more", 26, MUTED), 5.5, 0.75)]
        self.add(*frames, *fills, leads)
        self.say("Now for real: one unit, and five of its 32,768 numbers.")
        self.play(*self.fade(1, frames, fills, leads), *map(FadeIn, [*table[0], *rest]), run_time=0.7)
        self.hold(2.4)
        self.say("The same steps: multiply each by its weight, and add everything up.")
        self.play(*map(FadeIn, table[1]), run_time=0.5)
        self.hold(0.6)
        self.play(LaggedStart(*map(FadeIn, table[2]), lag_ratio=0.2, run_time=0.9))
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
        self.hold(0.8)
        total = plus + less + bias
        end = left + total * scale
        drop = Drawn(lambda m: m.set_segments(np.array([[end, -1.2, 0]]), np.array([[end, -1.95, 0]])), INK, 2)
        result = put(text(f"{total:.0f}", 44, INK), end, -2.4)
        after = [put(text("rescaled with the others:", 25, MUTED), end + 2.5, -2.36),
                 put(text(f"{float(D['numbers'][D['unit']]):.1f}", 44, INK), end + 5.1, -2.4)]
        self.add(drop)
        self.say("What is left is one number.")
        self.play(*self.fade(1, drop), FadeIn(result), run_time=0.4)
        self.play(*map(FadeIn, after), run_time=0.4)
        self.hold(2.5)


class WhatItLooksFor(Explainer):
    """The unit's weights as a picture, and its answer as the circle moves."""

    def construct(self) -> None:
        unit = int(D["unit"])
        tile = Panel(signed(D["folded"][unit]), TILE[:2], TILE[2])
        title = text("its weights, added up over the 128 maps", 22, MUTED).move_to([TILE[0], 3.5, 0])
        legend = [put(text("adds", 28, ADDS), TILE[0] - 1.2, -1.55),
                  put(text("subtracts", 28, SUBTRACTS), TILE[0] + 1.0, -1.55)]
        edge = tile.frame()
        # the average of every column, as a bar: up where it adds, down where it subtracts
        columns, grown = D["folded"][unit].astype(float).mean(axis=0), ValueTracker(0)

        def bars(m: Drawn, sign: int) -> None:
            m.clear_points()
            for c in np.flatnonzero(columns * sign > 0):
                a, b = (tile.spot(c + e, 0)[0] for e in (0.1, 0.9))
                h = columns[c] / columns.max() * 0.85 * grown.get_value()
                m.start_new_path(np.array([a, BARS, 0]))
                m.add_points_as_corners(np.array([[b, BARS, 0], [b, BARS + h, 0], [a, BARS + h, 0], [a, BARS, 0]]))
        ruler = [Drawn(lambda m: bars(m, 1), ADDS, 0, fill=1, z=4, shown=1),
                 Drawn(lambda m: bars(m, -1), SUBTRACTS, 0, fill=1, z=4, shown=1),
                 Drawn(lambda m: m.set_segments(np.array([[TILE[0] - TILE[2] / 2, BARS, 0]]),
                                                np.array([[TILE[0] + TILE[2] / 2, BARS, 0]])), MUTED, 1.5, z=5)]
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
        self.hold(2.8)
        self.say("Column by column: a rough ruler that it found by itself.", parts={"ruler": ADDS})
        self.add(*ruler)
        self.play(*(FadeOut(m) for m in legend), *self.fade(1, ruler[2]), run_time=0.3)
        self.play(grown.animate.set_value(1), run_time=1.2)
        self.hold(2.4)
        self.say("Move the circle, and the same unit gives another number.")
        self.play(*self.fade(1, ring), run_time=0.3)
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
        self.say("The other 255 units found weights of their own.")
        n = len(wall)
        self.play(panel.pose.animate.to(plain=(-3.35, 0.5, 6.7), center=(n / 2, n / 2, 0), width=n), run_time=1.8)
        # the units that will push x the most, up close
        largest = np.argsort(-abs(D["pushes"][0]))[:4]
        near = [Panel(signed(folded[u]), (2.35 + 3.0 * (i % 2), 2.35 - 3.15 * (i // 2)), 2.5)
                for i, u in enumerate(largest)]
        names = [put(text(f"unit {u}", 24, MUTED), p.pose.points[0, 0], p.pose.points[0, 1] - 1.55)
                 for u, p in zip(largest, near)]
        self.add(*near)
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, p), FadeIn(w)) for p, w in zip(near, names)),
                              lag_ratio=0.4, run_time=1.4))
        self.hold(0.5)
        self.say("Few are as easy to read as that one.")
        self.hold(3)
        self.say("Out come 256 numbers, one from each unit.")
        self.hold(2.9)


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
        note = put(text("pushes: compared with each unit's average", 20, MUTED), x, -2.6)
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
        self.play(done.animate(rate_func=linear).set_value(len(rest)), run_time=2.8)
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
        self.play(done_y.animate(rate_func=lambda t: t ** 2).set_value(256), run_time=1.8)
        done_y.clear_updaters()
        assert np.allclose(now[1].get_value(), guess[1], atol=0.01)
        self.play(FadeIn(answers[1]), run_time=0.3)
        self.hold(0.6)
        dot, truth = marker(image, guess, COORDS, 0.08), cross(image, center, 0.12, width=4)
        self.add(*dot, *truth)
        off = np.linalg.norm(guess - center)
        self.say(f"As trained here, the answer lands {off:.0f} px from the true center.", COORDS)
        self.play(*self.fade(1, dot, truth), *self.fade(0, lines), run_time=0.4)
        self.play(image.pose.animate.to(center=(*((center + guess) / 2), 0), width=90), run_time=1.2)
        self.hold(2.2)


class Easier(Explainer):
    """The question the next video answers."""

    def construct(self) -> None:
        xs = np.array([(i - 3.5) * 1.55 for i in range(8)])
        frames, fills = boxes(xs, 1.25, 1.35, CIRCLE_HEX)
        unknown = [put(text("?", 76, ADDS), x, -0.75) for x in xs]
        known = [put(text(str(i + 1), 76, ADDS), x, -0.75) for i, x in enumerate(xs)]
        self.add(*frames, *fills)
        self.play(*self.fade(1, frames, fills[2]), *map(FadeIn, unknown), run_time=0.6)
        self.say("This network had to learn from scratch what every place means.")
        self.hold(3.4)
        self.say("Is there an easier way?", ADDS, 42)
        self.hold(0.8)
        self.play(LaggedStart(*(AnimationGroup(FadeOut(a), FadeIn(b)) for a, b in zip(unknown, known)), lag_ratio=0.25,
                              run_time=1.6))
        self.hold(2.4)


PARTS = (Question, Shrink, OneFilter, DenseLayer, ToScale, Unroll, Stripes, Ruler, OneUnit, WhatItLooksFor, AllUnits,
         RunningTotal, Easier)  # in playing order
