"""Report 1, second video, in progress: coordinates or a map. ``two_numbers.py`` is the first.

Every image, feature map, number and output here is real, written by ``export_coordinates_vs_map.py``.
See ``animations/README.md`` for how to render this.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from manim import (
    AnimationGroup,
    FadeIn,
    FadeOut,
    LaggedStart,
    ValueTracker,
)

from animations.plates import (
    INK,
    MUTED,
    UNKNOWN,
    Drawn,
    Explainer,
    Laid,
    Panel,
    View,
    cross,
    facing,
    heat,
    marker,
    plate_size,
    put,
    text,
)
from animations.two_numbers import COORDS, LEFT_PANEL, MAP, TILT, TURN, D, build

DEEPER = "#00b894"  # the deeper of two map networks, as in report 2's animation
RIGHT_PANEL = (3.5, 0.5, 5.8)  # x, y, side
SIZES = ("20-40", "40-64", "64-96", "96-128")
ZOOM = 3.0  # how far the landscape is zoomed in around its peak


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


class TheMap(Explainer):
    """The map network: shrink, grow back, and end up with a picture."""

    opening = "A network that answers with a map shrinks the image too,"
    back_up = "then scales it back up into a picture."

    def construct(self) -> None:
        view = View(0, 0, (0, 0, 0), 1)
        view.pose.to(**facing(*LEFT_PANEL))
        net = build(view, "map")
        for layer in net:
            self.add(*layer.parts)
        net[0].front.filled.set_value(1)
        self.play(*self.fade(1, net[0].front), run_time=0.4)
        self.say(self.opening, parts={"a map": MAP})
        end = net[-1].x.get_value()
        self.play(view.pose.animate.to(plain=(TURN, TILT, 0), center=(end * 0.47, 0.2, 0),
                                       width=end * np.cos(np.radians(TURN)) + 3.6), run_time=1.3)
        self.play(*self.fade(1, net[0]), run_time=0.2)
        self.play(self.flow(net[1:5], 1.9))
        self.say(self.back_up, MAP)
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


PARTS = (TwoWays, TheMap, Peak, AddOrFind, Typical, Misses, Next)  # in playing order
