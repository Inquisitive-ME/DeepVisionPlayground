"""Report 1: two ways to say where something is, as two coordinates or as a map.

Every image, feature map, number and output here is real, written by ``export_coordinates_vs_map.py``.
See ``animations/README.md`` for how to render this.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
from manim import (
    UP,
    AnimationGroup,
    FadeIn,
    FadeOut,
    LaggedStart,
    ValueTracker,
    always_redraw,
    linear,
    smooth,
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
    facing,
    heat,
    plate_size,
    spread,
    text,
)

D = np.load(Path(__file__).parents[1] / "docs/reports/data/01_activations.npz")
COORDS, MAP, MAPS = "#d95fb5", "#f47230", "#5aa9e6"  # MAP and MAPS mean the same as in report 2's animation
LEFT_PANEL, RIGHT_PANEL = (-3.5, 0.5, 5.8), (3.5, 0.5, 5.8)  # (x, y, side)
WIDE = 13.2  # width of the unrolled list on screen
MIXED = (0, -1.5, WIDE, 0.5)  # where its 256 mixed numbers appear: x, y, width, height
TURN, TILT = 38.0, 17.0  # steeper than in report 2, to fill the frame with a shorter network
GRID, STRIP = (-4.0, 0.95, 4.6), -2.2  # where the 16x16 map sits before it is unrolled, and the height of its list
SIZES = ("20-40", "40-64", "64-96", "96-128")
# layer sizes of each network, and which of the exported channels goes in front of its stack
NETS = {
    "coordinates": ((256, 128, 64, 32, 16), (0, 0, 3, 3, 0)),
    "map": ((256, 128, 64, 32, 16, 32, 64, 64), (0, 0, 1, 3, 0, 1, 0, 0)),
}


def build(view: View, net: str) -> list[Layer]:
    sizes, fronts = NETS[net]
    maps = [[D["image"]]]
    for i, front in list(enumerate(fronts))[1:5 if net == "coordinates" else 7]:
        layer = [heat(m, MAPS, m[1:-1, 1:-1].max()) for m in D[f"{net}_layer{i}"]]
        maps.append(layer[:front] + layer[front + 1:] + [layer[front]])
    names = [f"{n}×{n}" for n in sizes]
    if net == "map":
        maps.append([heat(D["map_heatmap"], MAP)])
        names[-1] = "output"
    return [Layer(view, *args) for args in zip(maps, spread(sizes, TURN), map(plate_size, sizes), names)]


def cross(panel: Panel, at: Sequence[float], size: float = 0.17, z: float = 20, width: float = 5) -> list[Drawn]:
    """The true center: a white cross that stays the same size when the panel zooms."""
    def draw(m: Drawn) -> None:
        c = panel.spot(*at)
        arms = np.array([[size, 0, 0], [0, size, 0]])
        m.set_segments(c - arms, c + arms)
    return [Drawn(draw, "#000000", width + 4, z=z), Drawn(draw, "#ffffff", width, z=z + 0.1)]


def marker(panel: Panel, at: Any, color: str, radius: float = 0.1, z: float = 21) -> list[Drawn]:
    """A model's answer: a dot. ``at`` can be a function, for a dot that moves."""
    turn = np.linspace(0, 2 * np.pi, 33)

    def ring(r: float) -> Any:
        circle = np.stack([r * np.cos(turn), r * np.sin(turn), 0 * turn], axis=1)
        return lambda m: m.set_points_as_corners(panel.spot(*(at() if callable(at) else at)) + circle)
    return [Drawn(ring(radius + 0.035), "#000000", 0, fill=1, z=z), Drawn(ring(radius), color, 0, fill=1, z=z + 0.1)]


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
        self.hold(2)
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
        self.play(self.flow(net[1:], 2))
        self.hold(0.5)
        self.play(*self.fade(0, net[:-1], net[-1].label, net[-1].rims, net[-1].plates[:-1], run_time=0.8),
                  view.pose.animate(run_time=1.1).to(**facing(*GRID, plate_size(16))))


class Unroll(Explainer):
    """The last maps are laid out, row by row, as one long list."""

    def construct(self) -> None:
        front = D["coordinates_layer4"][NETS["coordinates"][1][4]]
        colors = heat(front, MAPS, front[1:-1, 1:-1].max())
        which = int(np.flatnonzero((D["list"] == front.ravel()).all(axis=1))[0])  # this map's place in the list
        x, y, side = GRID
        cell = side / 16
        rows = [Picture(colors[r:r + 1], (x, y + (7.5 - r) * cell), (side, cell), shown=1) for r in range(16)]
        back = Panel(np.full((16, 16, 3), UNKNOWN, np.uint8), (x, y), side, shown=1, z=-1)
        rim, lines = back.frame(z=3), back.grid(color="#3a4552", width=1)
        lines.set_z_index(-0.5)
        image = Panel(D["image"], (-x, y), side)
        band = ValueTracker(0)  # the row being unrolled, and the pixels of the image it stands for
        where = Drawn(lambda m: m.set_loop(image.corners(16 * band.get_value() + np.array([0, 15]), (0, 255))),
                      INK, 4, z=4)
        notes = [text(s, 26, MUTED).move_to([at, y + side / 2 + 0.28, 0])
                 for s, at in (("one of 128 maps, 16×16", x), ("the image", -x))]
        self.add(back, lines, *rows, image, where)
        self.play(*self.fade(1, rim, lines, image, where), *map(FadeIn, notes), run_time=0.4)
        self.say("Then the grid is unrolled, row by row, into a list.")
        self.play(LaggedStart(*(row.go((-WIDE / 2 + (r + 0.5) * WIDE / 16, STRIP), (WIDE / 16, 0.34))
                                for r, row in enumerate(rows)), lag_ratio=0.35, run_time=3.5),
                  band.animate(run_time=2.95, rate_func=linear).set_value(15))
        self.hold(0.2)

        self.say("All 128 maps together: 32,768 numbers.")
        numbers = D["list"].astype(float)
        high, middle = 5.2, 0.45
        full = Picture(heat(numbers, MAPS, np.percentile(numbers[numbers > 0], 98)), (0, middle), (WIDE, high), z=2)
        strip = Picture(colors.reshape(1, 256, 3), (0, STRIP), (WIDE, 0.34), shown=1, z=3)
        self.add(full, strip)
        self.remove(*rows)
        self.play(*self.fade(0, back, rim, lines, image, where), *map(FadeOut, notes),
                  strip.go((0, middle + high / 2 - (which + 0.5) * high / 128), (WIDE, high / 128)), run_time=0.8)
        self.show(full, run_time=0.8)
        self.hide(strip, run_time=0.2)
        self.hold(0.9)
        self.say("The triangle is still in there, as scattered stripes.")
        self.hold(2.7)

        # each new number is a weighted sum over the whole list, set to zero if it comes out negative
        self.say("Then 256 new numbers, each a weighted mix of the whole list.")
        top, bottom = 1.75, MIXED[1]
        new = heat(D["hidden"][None], MAPS)
        hidden = Picture(np.full_like(new, UNKNOWN), (0, bottom), MIXED[2:], z=3)
        at = ValueTracker(0)

        def reach(m: Drawn) -> None:
            x = -WIDE / 2 + (at.get_value() + 0.5) * WIDE / 256
            m.set_loop(np.array([[-WIDE / 2, top - 1.3, 0], [WIDE / 2, top - 1.3, 0], [x, bottom + 0.25, 0]]))
        fan = Drawn(reach, MAPS, 1.5, fill=0.16, z=1)

        def fill(_: Any) -> None:
            hidden.cells = np.where((np.arange(256) <= at.get_value())[None, :, None], new, UNKNOWN).astype(np.uint8)
        self.add(hidden, fan)
        self.play(full.go((0, top), (WIDE, 2.6)), *self.fade(1, hidden, fan), run_time=0.8)
        at.add_updater(fill)
        self.add(at)
        self.play(at.animate.set_value(255), run_time=2.2, rate_func=linear)
        at.clear_updaters()
        self.play(*self.fade(0, fan, full), run_time=0.4)
        self.hold(0.1)


class Sum(Explainer):
    """Each coordinate is a sum of the 256 numbers' pushes, shown one by one on the image."""

    def construct(self) -> None:
        x, y, side = -4.0, 0.0, 4.2  # leaves room around the image, since the sum overshoots it on the way
        image = Panel(D["image"], (x, y), side)
        pushes = D["weights"] * D["hidden"] * 256  # in px: how far each number moves x, and y
        active = np.flatnonzero(D["hidden"])
        left, wide, base, scale = -0.6, 7.2, 0.35, 1.5 / abs(pushes).max()
        slots = left + (np.arange(256) + 0.5) / 256 * wide
        hidden = Picture(heat(D["hidden"][None], MAPS), MIXED[:2], MIXED[2:], shown=1, z=3)
        self.add(image, hidden)
        self.say(f"Here all but {len(active)} are zero. Each of those pushes x left or right.", parts={"x": COORDS})
        self.play(hidden.go((left + wide / 2, 3.2), (wide, 0.4)), *self.fade(1, image), run_time=0.8)

        guess, rulers = [ValueTracker(v) for v in D["bias"] * 256], []
        for axis, name in ((0, "x"), (1, "y")):
            done = ValueTracker(0)  # pushes so far
            since = ValueTracker(guess[axis].get_value())  # where the line was before the latest one

            def bars(m: Drawn, axis: int = axis, done: ValueTracker = done, past: bool = True) -> None:
                n = round(done.get_value())
                pick = active[:n] if past else active[n:]
                if not len(pick):
                    m.clear_points()
                    return
                m.set_segments(np.stack([slots[pick], 0 * pick + base, 0 * pick], axis=1),
                               np.stack([slots[pick], base + pushes[axis][pick] * scale, 0 * pick], axis=1))
            waiting = Drawn(lambda m, bars=bars: bars(m, past=False), "#5d6b7c", 9, z=4)
            used = Drawn(bars, COORDS, 9, z=5, shown=1)
            ends = np.array([[left, base, 0]]), np.array([[left + wide, base, 0]])
            ticks = np.stack([slots[active], 0 * active + base, 0 * active], axis=1)  # so that small pushes can be counted
            zero = [Drawn(lambda m: m.set_segments(*ends), MUTED, 1.5, z=3),
                    Drawn(lambda m: m.set_segments(ticks - [0, 0.09, 0], ticks + [0, 0.09, 0]), MUTED, 3, z=3)]

            def ruler(m: Drawn, axis: int = axis) -> None:
                v = guess[axis].get_value()
                a, b = image.spot([v, v], [0, 256]) if axis == 0 else image.spot([0, 256], [v, v])
                m.set_segments(a[None], b[None])

            def push(m: Drawn, axis: int = axis, since: ValueTracker = since) -> None:
                a, b = since.get_value(), guess[axis].get_value()
                if abs(b - a) < 1:
                    m.clear_points()
                    return
                start, tip = image.spot([a, b], [150, 150]) if axis == 0 else image.spot([150, 150], [a, b])
                along = (tip - start) / np.linalg.norm(tip - start)
                size = min(0.22, float(np.linalg.norm(tip - start)))
                across = np.array([-along[1], along[0], 0])
                barbs = [tip - (along + side * across) * size for side in (0.7, -0.7)]
                m.set_segments(np.array([start, tip, tip]), np.array([tip, *barbs]))
            line, arrow = Drawn(ruler, COORDS, 5, z=6), Drawn(push, INK, 5, z=7, shown=1)
            rulers.append(line)
            ways = ("pushes right", "pushes left") if axis == 0 else ("pushes down", "pushes up")
            signs = [text(w, 26, MUTED).move_to([left + 0.9, base + h, 0]) for w, h in zip(ways, (1.45, -1.45))]
            self.add(waiting, used, *zero, line, arrow)

            def total_at(name: str = name, axis: int = axis) -> Any:
                value = f"{guess[axis].get_value():.0f}".replace("-", "\u2212")
                return text(f"{name} = {value}", 64, COORDS).move_to([left + wide / 2, -2.0, 0])
            if axis:
                self.say("y is made the same way.", parts={"[0:1]": COORDS})
            total = always_redraw(total_at)
            self.play(*self.fade(1, waiting, zero, line), *map(FadeIn, signs), run_time=0.4)
            self.add(total)
            for i, unit in enumerate(active):
                step = pushes[axis][unit]
                since.set_value(guess[axis].get_value())
                done.set_value(i + 1)
                small = abs(step) < 25
                self.play(guess[axis].animate.set_value(guess[axis].get_value() + step),
                          run_time=(0.25 if small else 0.7) * (1 if axis == 0 else 0.7))
            self.play(*self.fade(0, arrow), run_time=0.2)
            total.clear_updaters()
            self.hold(0.5 if axis == 0 else 0.3)
            self.play(*self.fade(0, waiting, used, zero), *map(FadeOut, signs), FadeOut(total), run_time=0.3)

        center, answer = D["center"], D["coordinates_guess"]
        assert np.allclose([g.get_value() for g in guess], answer, atol=0.01)
        dot, truth = marker(image, answer, COORDS), cross(image, center)
        miss = Drawn(lambda m: m.set_segments(image.spot(*center)[None], image.spot(*answer)[None]), "#ffffff", 4, z=15)
        self.add(*dot, *truth, miss)
        off = np.linalg.norm(answer - center)
        self.play(*self.fade(1, dot, truth), *self.fade(0, rulers), run_time=0.4)
        self.say(f"The answer lands {off:.0f} px from the true center.", COORDS)
        self.play(*self.fade(1, miss), *self.fade(0, hidden, run_time=0.4),
                  image.pose.animate.to(LEFT_PANEL, ((center + answer) / 2).tolist() + [0], 60), run_time=1.1)
        words = [text(f"{off:.0f} px off", 76, COORDS).move_to([3.4, 1.0, 0]),
                 text("typical for this network and shape size", 27, MUTED).move_to([3.4, 0.1, 0])]
        self.play(*map(FadeIn, words), run_time=0.4)
        self.hold(1.7)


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


class ReadOff(Explainer):
    """The brightest cell is the answer, and a second output places the point inside it."""

    def construct(self) -> None:
        output = D["map_heatmap"]
        image = Panel(D["image"], LEFT_PANEL[:2], LEFT_PANEL[2])
        out = Panel(heat(output, MAP), RIGHT_PANEL[:2], RIGHT_PANEL[2], shown=1, z=2)
        over = Panel(out.cells, RIGHT_PANEL[:2], RIGHT_PANEL[2], z=3)  # a copy to lay over the image
        over.opacity = np.clip(output.astype(float) / output.max() * 1.6, 0, 1)
        rim = out.frame()
        row, col = np.unravel_index(output.argmax(), output.shape)
        gap = ValueTracker(24)

        def closing(m: Drawn) -> None:
            around = gap.get_value() * np.array([-1, 1])
            m.set_loop(out.corners(row + around, col + around))
        aim = Drawn(closing, INK, 4, z=9)
        self.add(image, out, over, rim, aim)
        self.show(image, rim, run_time=0.4)
        self.say("Its answer is wherever that picture is brightest.")
        self.play(*self.fade(1, aim), gap.animate.set_value(0.6), run_time=1.1)
        self.hold(1.8)

        # output cell c is centered on pixel 4c, so in cells the picture is half a cell further along than px / 4
        self.say("Laid over the image, that is right on the triangle.")
        over.shown.set_value(1)
        self.play(over.pose.animate.to(plain=LEFT_PANEL, center=(32.5, 32.5, 0)), over.solid.animate.set_value(0),
                  run_time=1.2)
        self.hold(1.5)

        center, answer = D["center"], D["map_prediction"]
        near, wide = (answer + center) / 2, 34
        cells = {"center": (*(near / 4 + 0.5), 0), "width": wide / 4}
        self.say("Each cell covers 4×4 pixels; a second output fine-tunes it.")
        self.play(image.pose.animate.to(center=(*near, 0), width=wide), over.pose.animate.to(**cells),
                  out.pose.animate.to(**cells), *self.fade(0, aim, run_time=0.4), run_time=1.4)
        grids = [image.grid(color="#1f8a50", width=1), over.grid(color=BG, width=2), out.grid(color=BG, width=2)]
        grids[0].set_z_index(1)
        values = [text(f"{output[r, c]:.2f}", 22, BG if output[r, c] > 0.5 else INK)
                  .move_to(out.spot(c + 0.5, r + 0.5)).set_z_index(6)
                  for r in range(row - 3, row + 4) for c in range(col - 3, col + 4) if output[r, c] > 0.02]
        self.add(*grids)
        self.play(*self.fade(1, grids), *map(FadeIn, values), run_time=0.4)
        self.hold(0.6)
        slide = ValueTracker(0)
        cell = np.array([col, row]) * 4.0
        dot = marker(image, lambda: cell + (answer - cell) * slide.get_value(), MAP, 0.14)
        self.add(*dot)
        self.show(dot, run_time=0.3)
        self.play(slide.animate.set_value(1), run_time=0.8, rate_func=smooth)
        self.hold(0.9)
        truth = cross(image, center, 0.22, z=30)
        self.add(*truth)
        off = np.linalg.norm(answer - center)
        self.say(f"It lands {off:.0f} px from the true center.", MAP)
        words = [text(f"{off:.0f} px off", 76, MAP).move_to([3.5, 1.0, 0]),
                 text("typical for this network and shape size", 27, MUTED).move_to([3.5, 0.1, 0])]
        self.play(*self.fade(1, truth), over.shown.animate.set_value(0.45), *self.fade(0, out, rim, grids[2]),
                  *map(FadeOut, values), run_time=0.4)
        self.play(*map(FadeIn, words), run_time=0.4)
        self.hold(2.1)


class Typical(Explainer):
    """Two typical test images from each size group with both answers, all zoomed in to the same scale."""

    across = 112  # px of the image shown in each panel

    def construct(self) -> None:
        panels, marks = [], []
        for i in range(8):
            center = D["example_centers"][i]
            panel = Panel(D["example_pictures"][i], ((i % 4 - 1.5) * 3.3, 0.57 + (0.5 - i // 4) * 3.2), 3.05)
            panels.append(panel)
            marks.append([*marker(panel, D["example_coordinate_guesses"][i], COORDS, 0.13),
                          *marker(panel, D["example_map_guesses"][i], MAP, 0.13, z=22),
                          *cross(panel, center, 0.08, z=30, width=3)])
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

    reach = 44.0  # px from the middle of a target to its edge

    def cloud(self, points: np.ndarray, color: str, side: float) -> np.ndarray:
        """All misses as small see-through dots."""
        n = round(side * 135)
        at = np.round((points.reshape(-1, 2) / self.reach + 1) / 2 * n).astype(int)
        count = np.zeros((n, n))
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                if dx * dx + dy * dy <= 10:
                    c, r = at[:, 0] + dx, at[:, 1] + dy
                    ok = (c >= 0) & (c < n) & (r >= 0) & (r < n)
                    np.add.at(count, (r[ok], c[ok]), 1)
        cover = (1 - 0.72 ** count)[..., None]
        low, high = np.array(UNKNOWN), np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)])
        return (low + (high - low) * cover).round().astype(np.uint8)

    def construct(self) -> None:
        # the median miss of each network, averaged over the three of its kind, as in the report's table
        typical = np.median(np.linalg.norm(D["misses"].astype(float), axis=-1), axis=-1).mean(axis=1)
        side, y = 5.2, 0.05
        clouds = [[self.cloud(D["misses"][m][:, s].astype(float), color, side) for s in range(4)]
                  for m, color in enumerate((COORDS, MAP))]
        targets = [Panel(clouds[m][0], (x, y), side) for m, x in enumerate((-4.05, 4.05))]
        self.add(*targets)
        extras: list[Any] = []
        for target in targets:
            middle = target.cells.shape[0] / 2
            turn = np.linspace(0, 2 * np.pi, 97)
            for px in (20, 40) if target is targets[1] else (40,):
                r = px / self.reach * middle
                extras.append(Drawn(lambda m, t=target, r=r, c=middle: m.set_points_as_corners(
                    t.spot(c + r * np.cos(turn), c + r * np.sin(turn))), "#5d6875", 1.5, z=3))
                label = text(f"{px} px", 21, MUTED).move_to(target.spot(middle, middle + r) + UP * 0.17)
                label.shown = ValueTracker(0)
                label.add_updater(lambda m: m.set_opacity(m.shown.get_value()))
                extras.append(label.set_z_index(4))
            extras += [target.frame(), *cross(target, (middle, middle), 0.1)]
        self.add(*extras)
        self.play(*self.fade(1, targets, extras), run_time=0.5)
        self.say("Each dot is one answer, placed by how far off it was.")
        counts = [text(f"{n:,} parameters", 22, MUTED).move_to([x, 2.88, 0])
                  for n, x in zip(D["parameters"], (-4.05, 4.05))]
        self.add(*counts)
        shown: list[Any] = []
        for s, size in enumerate(SIZES):
            old, shown = shown, [
                text(f"coordinates: typically {typical[0][s]:.1f} px", 30, COORDS).move_to([-4.05, 3.35, 0]),
                text(f"map: typically {typical[1][s]:.1f} px", 30, MAP).move_to([4.05, 3.35, 0]),
                Panel(D["example_pictures"][2 * s], (0, y + 0.45), 2.3, shown=1),
                text("shapes of", 24, MUTED).move_to([0, y - 1.05, 0]),
                text(f"{size.replace('-', ' to ')} px", 28, INK).move_to([0, y - 1.45, 0]),
            ]
            for m, target in enumerate(targets):
                target.cells = clouds[m][s]
                target.redraw()  # hold() shows a still frame, which does not run updaters
            self.remove(*old)
            self.add(*shown)
            if s < 3:
                self.hold(3)
        assert abs(typical[0][3] - typical[1][3]) < 0.5
        self.say("On the largest shapes, the two tie.")
        self.hold(3.8)


class Next(Explainer):
    """Large shapes are where the map slips, which is the subject of report 2."""

    def construct(self) -> None:
        image = Panel(D["large"], LEFT_PANEL[:2], LEFT_PANEL[2])
        out = Panel(heat(D["large_heatmap"], MAP), RIGHT_PANEL[:2], RIGHT_PANEL[2])
        rim = out.frame()
        truth = cross(image, D["large_center"])
        self.add(image, out, rim, *truth)
        self.show(image, truth, run_time=0.5)
        self.say("On large shapes, the map has lost its whole lead.", parts={"the map": MAP})
        self.hold(1.1)
        self.show(out, rim, run_time=0.6)
        self.hold(1.4)
        self.say("Instead of a point, it draws a block. Why?", MAP)
        self.hold(3.2)


PARTS = (TwoWays, Shrink, Unroll, Sum, TheMap, ReadOff, Typical, Misses, Next)  # in playing order
