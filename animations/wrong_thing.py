"""Report 12: chasing the wrong thing.

A network that is stuck, the usual fixes that do not help, and how its error weighs its two parts. Every image, answer
and curve here is real, written by ``export_wrong_thing.py``. See ``animations/README.md`` for how to render this.

Every scene is a row of beats: a caption, something that moves, and a picture that can stand still for as long as it
takes to talk about it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from manim import LEFT, AnimationGroup, FadeIn, FadeOut, LaggedStart, ValueTracker, VGroup, always_redraw, linear

from animations.plates import (
    BG,
    CAPTION,
    INK,
    MUTED,
    Drawn,
    Examples,
    Explainer,
    Panel,
    cross,
    diagnosis,
    heat,
    marker,
    put,
    text,
)
from animations.two_numbers import ADDS, COORDS, MAPS

DATA = Path(__file__).parents[1] / "docs/reports/data"
G = np.load(DATA / "12_wrong_thing.npz")
E = np.load(DATA / "openings.npz")
RING = np.load(DATA / "01_average.npz")  # the hollow shape the next video opens with
MANY = 1_500_000  # images in a training: 1,500 rounds of 1,000 new ones
CENTER, NAME, QUIET, WRONG = COORDS, ADDS, "#8d98a5", "#ff6b6b"  # the first two are the parts of the error
NAMES = "rectangle", "circle", "triangle"
CLOSE = 44  # px across, in the close-ups
MORE = 4096  # how many times more the center counts after the change
REACH = 12.0  # px from the center to the edge of the pictures of misses


def price(sure: float) -> float:
    """What being this sure of the right name costs in the total."""
    return float(-np.log(sure))


def same_miss(cost: float) -> float:
    """The straight miss, in px, that costs as much: the mean of the squared x and y, with the image 1 wide."""
    return float(256 * np.sqrt(2 * cost))


def smooth(values: np.ndarray, reach: int = 12) -> np.ndarray:
    """The median over the rounds around each round."""
    return np.array([np.median(values[max(0, i - reach):i + reach + 1]) for i in range(len(values))])


class Story(Explainer):
    """Scenes whose captions have the names in yellow and the centers in pink."""

    def say(self, s: str, color: str = INK, size: float = 34, parts: dict[str, str] | None = None,
            at: Any = CAPTION) -> None:
        words = {word + "s" * (word + "s" in s): c for word, c in (("name", NAME), ("center", CENTER)) if word in s}
        super().say(s, color, size, parts or words, at)


def bar(left: float, y: float, width: Any, color: str, height: float = 0.5) -> Drawn:
    """A bar from ``left`` to the right. ``width`` can be a function, for a bar that grows."""
    def draw(m: Drawn) -> None:
        a, b = left, left + max(width() if callable(width) else width, 0.03)
        m.set_loop(np.array([[a, y + height, 0], [b, y + height, 0], [b, y, 0], [a, y, 0]]))
    return Drawn(draw, color, 0, fill=1)


def strike(word: Any) -> Drawn:
    """A line through a word."""
    a, b = word.get_left() + [-0.15, 0, 0], word.get_right() + [0.15, 0, 0]
    return Drawn(lambda m: m.set_segments(a[None], b[None]), WRONG, 5, z=8)


def curve(xs: np.ndarray, ys: np.ndarray, reach: ValueTracker, color: str, width: float = 4) -> Drawn:
    """A line that is drawn up to ``reach``, from 0 to 1 of the way."""
    points = np.stack([xs, ys, 0 * xs], axis=1)

    def so_far(m: Drawn) -> None:
        m.set_points_as_corners(points[:max(2, round(reach.get_value() * len(points)))])
    return Drawn(so_far, color, width, z=5)


def colored(network: str) -> list[list[np.ndarray]]:
    """What a network computes for the first picture of the opening, layer by layer."""
    maps = [E[f"{network}_layer{i}"].astype(float) for i in range(1, 5)]
    return [[heat(m, MAPS, m[1:-1, 1:-1].max()) for m in sorted(layer, key=lambda m: m.std())] for layer in maps]


class TwoThingsAtOnce(Story):
    """The goal, and why the data is synthetic."""

    def construct(self) -> None:
        examples = Examples(self, E["pictures"], E["centers"], E["rounds"], E["stuck"], CENTER, MANY)
        self.say("Let's say we want to teach a computer two things at once: "
                 "what shape is in an image, and exactly where its center is.")
        self.play(*self.fade(1, examples.panels[0]), run_time=0.5)
        self.hold(3)
        name = put(text(NAMES[E["kinds"][0]], 44, NAME), 4.6, 0.4)
        self.play(FadeIn(name), run_time=0.4)
        self.hold(0.9)
        self.play(*self.fade(1, examples.big_cross), run_time=0.4)
        self.hold(1.9)
        self.say("We'll generate synthetic data.")
        self.hold(2.3)
        self.play(FadeOut(name), run_time=0.3)
        self.say("That way we have as many images as we want, and we always know exactly where the center is.")
        examples.draw_many()
        self.hold(1.6)


class NameAndCenter(Story):
    """What the network gets, and what it gives."""

    def construct(self) -> None:
        self.in_and_out(E["pictures"][0], colored("stuck"), E["stuck"][-1, 0], CENTER,
                        "So we build a neural network and train it.", "",
                        "For every image, it gives us a name, and two numbers: "
                        "how far across the center is, and how far down.", NAMES[E["kinds"][0]], NAME)


class WatchItTrain(Story):
    """The network's answers to the same pictures, round after round."""

    def construct(self) -> None:
        Examples(self, E["pictures"], E["centers"], E["rounds"], E["stuck"], CENTER, MANY, drawn=True).train(5)
        self.say("And it works.")
        self.hold(2.8)


class StillOff(Story):
    """The network names every shape right, and misses every center by a bit."""

    def construct(self) -> None:
        side = 2.5
        places = [((i % 3 - 1) * 4.3, 2.55 - (i // 3) * 3.1) for i in range(6)]
        panels = [Panel(p, at, side, z=1) for p, at in zip(G["pictures"], places)]
        assert (G["named"] == G["kinds"]).all()
        dots = [d for p, a in zip(panels, G["answers"]) for d in marker(p, a, CENTER, 0.09)]
        self.add(*panels, *dots)
        self.say("Look at these.")
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, p)) for p in panels), lag_ratio=0.1, run_time=0.8))
        self.play(*self.fade(1, dots), run_time=0.4)
        self.hold(1.8)
        self.say("Every name is right.")
        words = [text(NAMES[n], 30, NAME).move_to([x, y - side / 2 - 0.26, 0])
                 for n, (x, y) in zip(G["named"], places)]
        self.play(LaggedStart(*map(FadeIn, words), lag_ratio=0.2, run_time=1.2))
        self.hold(2)
        self.say("But zoom in on the centers.")
        self.play(*map(FadeOut, words), run_time=0.3)
        self.play(*(p.pose.animate.to(center=(*c, 0), width=CLOSE) for p, c in zip(panels, G["centers"])),
                  run_time=1.6)
        truth = [d for p, c in zip(panels, G["centers"]) for d in cross(p, c, 0.13, z=18, width=4)]
        self.add(*truth)
        self.play(*self.fade(1, truth), run_time=0.4)
        self.hold(1.4)
        off = np.linalg.norm(G["answers"] - G["centers"], axis=1)
        assert abs(off.mean() - 3) < 0.25
        self.say("Every one of them is a little off, by about three pixels on average.",
                 parts={"about three pixels on average": CENTER})
        notes = [text(f"{v:.1f} px", 30, INK).move_to([x, y - side / 2 - 0.26, 0])
                 for v, (x, y) in zip(off, places)]
        self.play(*map(FadeIn, notes), run_time=0.4)
        self.hold(4)
        self.say("On images this simple, that shouldn't happen.")
        self.hold(2.6)
        self.say("So why does it?")
        self.hold(2.4)
        self.pause()


def ideas() -> list[tuple[Any, Any, Drawn]]:
    """What one would try first, why that is not it, and a line to cross it off."""
    rows = []
    for idea, had, y in (("more data", "1.5 million images, all different", 2.2),
                         ("a bigger network", "4 times the parameters: still 2.7 px off", 0.7),
                         ("longer training", "500 more rounds, and back at 3 px", -0.8)):
        word = text(idea, 44, INK).move_to([-6.2, y, 0], LEFT)
        rows.append((word, text(had, 30, QUIET).move_to([-1.0, y, 0], LEFT), strike(word)))
    return rows


class UsualFixes(Story):
    """More data, a bigger network, longer training, and what came of it (12_bigger_network.json)."""

    def construct(self) -> None:
        (data, seen, no_data), (bigger, size, no_bigger), (longer, _, _) = ideas()
        self.add(no_data, no_bigger)
        self.say("The first thing you'd reach for is more data.")
        self.play(FadeIn(data), run_time=0.4)
        self.hold(2.4)
        self.say("But it has already seen 1.5 million images, and never the same one twice.")
        self.play(FadeIn(seen), run_time=0.4)
        self.hold(2.4)
        self.play(*self.fade(1, no_data), run_time=0.3)
        self.hold(1)
        self.say("A bigger network?")
        self.play(FadeIn(bigger), run_time=0.4)
        self.hold(2.4)
        self.say("And with four times as many parameters, it's still almost three pixels off.")
        self.play(FadeIn(size), run_time=0.4)
        self.hold(2.4)
        self.play(*self.fade(1, no_bigger), run_time=0.3)
        self.hold(1)
        self.say("Longer training?")
        self.play(FadeIn(longer), run_time=0.4)
        self.hold(2.4)


class NoBetter(Story):
    """The real curve of the average miss, over the first training and 500 more rounds."""

    def construct(self) -> None:
        first, more = G["stuck_miss"].astype(float), G["mse_1_miss"].astype(float)
        left, right, low, high, top = -5.6, 6.3, -2.2, 3.1, 32.0
        rounds = np.arange(1, len(first) + len(more) + 1)
        xs = left + (right - left) * rounds / len(rounds)
        ys = low + (high - low) * np.clip(np.concatenate([first, more]), 0, top) / top
        n = len(first)
        reach = ValueTracker(0), ValueTracker(0)
        lines = [curve(xs[:n], ys[:n], reach[0], CENTER), curve(xs[n:], ys[n:], reach[1], INK)]
        axis = Drawn(lambda m: m.set_segments(np.array([[left, high, 0], [left, low, 0]]),
                                              np.array([[left, low, 0], [right, low, 0]])), QUIET, 2, shown=1)
        ticks = [text(f"{v} px", 24, MUTED).move_to([left - 0.55, low + (high - low) * v / top, 0])
                 for v in (0, 10, 20, 30)]
        names = [put(text(s, 26, MUTED), x, low - 0.45) for s, x in
                 (("1,500 rounds of training", (left + xs[n]) / 2), ("500 more", (xs[n] + right) / 2))]
        self.add(axis, *lines, *ticks, names[0])
        average = put(text("average miss", 28, CENTER), left + 1.3, high + 0.15)
        self.play(FadeIn(average), run_time=0.3)
        lines[0].shown.set_value(1)
        self.play(reach[0].animate(rate_func=linear).set_value(1), run_time=2.6)
        end = put(text(f"{first[-1]:.1f} px", 40, CENTER), xs[n] - 0.75, ys[n - 1] + 0.45)
        self.play(FadeIn(end), run_time=0.3)
        self.hold(1)
        self.say("We gave it 500 more rounds, and it ended up right back where it was.")
        lines[1].shown.set_value(1)
        self.play(FadeIn(names[1]), reach[1].animate(rate_func=linear).set_value(1), run_time=3)
        self.play(FadeIn(put(text(f"{more[-1]:.1f} px", 40, INK), right - 0.55, ys[-1] + 0.45)), run_time=0.3)
        assert f"{first[-1]:.1f}" == f"{more[-1]:.1f}"
        self.hold(1.2)
        self.say("Three pixels off.")
        self.hold(2.8)


class NothingLeft(Story):
    """All three crossed off."""

    def construct(self) -> None:
        rows = ideas()
        self.add(*(line for _, _, line in rows))
        self.play(*(FadeIn(w) for word, had, _ in rows for w in (word, had)),
                  *self.fade(1, *(line for _, _, line in rows[:2])), run_time=0.4)
        self.play(*self.fade(1, rows[2][2]), run_time=0.3)
        self.say("More data and more training don't help.")
        self.hold(2.8)
        self.say("So let's look at what we're actually asking it to do.")
        self.hold(3.2)
        self.pause()


PLACES = {"": (-4.3, -2.6, -0.5, 1.6, 3.5), "1 ×": (-5.3, -3.7, -0.6, 1.4, 4.4),
          f"{MORE:,} ×": (-5.5, -4.0, 0.9, 2.9, 4.8)}  # of the five words, with this much room in front of the center


def formula(y: float) -> list[Any]:
    """The error and its two parts: five words."""
    words = ("error", INK), ("=", INK), ("center", CENTER), ("+", INK), ("name", NAME)
    return [put(text(s, 54, color), x, y) for (s, color), x in zip(words, PLACES[""])]


def make_room(words: Sequence[Any], number: str) -> list[Any]:
    return [w.animate.shift([to - x, 0, 0]) for w, x, to in zip(words, PLACES[""], PLACES[number])]


class TwoParts(Story):
    """What training really looks at: one number, made of two parts."""

    def construct(self) -> None:
        error, equals, center, plus, name = formula(1.2)
        far, wrong = (put(text(s, 32, QUIET), x, 0.25)
                      for s, x in (("how far off it is", -0.5), ("how wrong it is", 3.5)))
        self.say("The network has two outputs, so the error has two parts: "
                 "how far off the center is, and how wrong the name is.")
        self.play(FadeIn(error), FadeIn(equals), run_time=0.4)
        self.hold(1.2)
        self.play(FadeIn(center), FadeIn(far), run_time=0.4)
        self.hold(1.2)
        self.play(FadeIn(name), FadeIn(wrong), run_time=0.4)
        self.hold(2)
        self.say("And we just added them up.")
        self.play(FadeIn(plus), run_time=0.4)
        self.hold(2.4)
        self.say("That sounds like both count the same.")
        self.play(*make_room((error, equals, VGroup(center, far), plus, VGroup(name, wrong)), "1 ×"), run_time=0.5)
        self.play(*(FadeIn(put(text("1 ×", 54, INK), x, 1.2)) for x in (-2.5, 2.6)), run_time=0.3)
        self.hold(2)
        self.say("They don't.")
        self.hold(2.6)


class SamePrice(Story):
    """What costs as much as the last bit of doubt about a name, and what our miss costs."""

    def construct(self) -> None:
        far, near, left, long = same_miss(price(0.99)), 3.0, 0.9, 4.6
        assert round(far) == 36
        center = E["centers"][0]
        panel = Panel(E["pictures"][0], (-3.7, 0.55), 5.6, tuple(center), 150)
        way = np.array([np.cos(-0.5), np.sin(-0.5)])  # to where the dot is drawn
        dots = [marker(panel, center + way * d, CENTER, 0.11) for d in (far, near)]
        turn = np.linspace(0, 2 * np.pi, 97)
        ring = Drawn(lambda m: m.set_points_as_corners(
            panel.spot(center[0] + far * np.cos(turn), center[1] + far * np.sin(turn))), INK, 2.5, z=9)
        truth = cross(panel, center)
        costs = (("99% sure of the name", NAME, price(0.99), "0.010", 1.75),
                 ("36 px off center", CENTER, (far / 256) ** 2 / 2, "0.010", 0.05),
                 ("3 px off center", CENTER, (near / 256) ** 2 / 2, "0.00007", -1.65))
        bars = [bar(left, y, long * cost / price(0.99), color) for _, color, cost, _, y in costs]
        words = [(text(label, 36, color).move_to([left, y + 0.85, 0], LEFT),
                  text(told, 32, INK).move_to([left + long * cost / price(0.99) + 0.2, y + 0.25, 0], LEFT))
                 for label, color, cost, told, y in costs]
        assert [f"{c:.3f}" for _, _, c, _, _ in costs[:2]] == ["0.010"] * 2 and f"{costs[2][2]:.5f}" == "0.00007"
        self.add(panel, *truth, ring, *(d for dot in dots for d in dot), *bars)

        def row(i: int) -> None:
            self.play(*self.fade(1, bars[i]), *map(FadeIn, words[i]), run_time=0.4)
        self.say("Being 99% sure of the name, instead of 100%, costs as much as missing the center by 36 pixels.")
        self.play(FadeIn(put(text("what it adds to the error", 28, MUTED), left + 2.0, 3.25)),
                  *self.fade(1, panel, truth), run_time=0.4)
        row(0)
        self.hold(1.4)
        self.play(*self.fade(1, dots[0], ring), run_time=0.4)
        row(1)
        self.hold(2.6)
        self.say("So a miss of three pixels is basically free.")
        self.play(*self.fade(0, dots[0]), *self.fade(0.35, ring), *self.fade(1, dots[1]), run_time=0.4)
        row(2)
        self.hold(2.8)
        self.say("The network isn't failing.")
        self.hold(2.8)
        self.say("It's doing exactly what we asked: get the names right.")
        self.hold(3.4)


class WhatFillsTheError(Story):
    """How the two parts share the total, over the real training."""

    def construct(self) -> None:
        center, naming = (smooth(G[f"stuck_{k}"].astype(float)) for k in ("position", "naming"))
        share = naming / (naming + center)
        left, right, low, high = -6.0, 6.0, -1.9, 2.5
        xs = left + (right - left) * np.arange(len(share)) / (len(share) - 1)
        middle = low + (high - low) * (1 - share)  # the center below, the name above
        reach = ValueTracker(0)

        def area(m: Any, above: bool) -> None:
            k = max(2, round(reach.get_value() * len(xs)))
            edge = np.full(k, high if above else low)
            m.set_loop(np.concatenate([np.stack([xs[:k], middle[:k], 0 * xs[:k]], axis=1),
                                       np.stack([xs[:k], edge, 0 * xs[:k]], axis=1)[::-1]]))
        areas = [Drawn(lambda m: area(m, True), NAME, 0, fill=1, z=2, shown=1),
                 Drawn(lambda m: area(m, False), CENTER, 0, fill=1, z=3, shown=1)]
        ends = [put(text("round 1", 24, MUTED), left + 0.45, low - 0.42),
                put(text("round 1,500", 24, MUTED), right - 0.7, low - 0.42)]
        keys = [put(text("share of the error: name", 32, NAME), -3.4, 2.85),
                put(text("center", 32, CENTER), 0.7, 2.85)]
        self.add(*areas)
        self.play(*map(FadeIn, [*ends, *keys]), run_time=0.4)
        k = 300
        most = 100 * float(np.median(share[:k]))
        assert 98.5 < most < 99.5
        self.say(f"For the first {k} rounds, about {most:.0f}% of the error came from the names.")
        self.play(reach.animate(rate_func=linear).set_value(k / len(share)), run_time=1.8)
        line = Drawn(lambda m: m.set_segments(np.array([[xs[k], low, 0]]), np.array([[xs[k], high, 0]])), INK, 3, z=6)
        self.add(line)
        self.play(*self.fade(1, line), FadeIn(put(text(f"round {k}", 24, INK), xs[k], low - 0.42)),
                  FadeIn(put(text(f"{most:.0f}%", 54, BG), (left + xs[k]) / 2, 0.5).set_z_index(7)), run_time=0.4)
        self.hold(2.6)
        self.play(reach.animate(rate_func=linear).set_value(1), run_time=2.5)
        self.hold(1.6)


class TheUnits(Story):
    """Where the weighting came from: the miss was measured as a fraction of the image."""

    def construct(self) -> None:
        center, side, at = E["centers"][0], 4.6, (-3.7, 0.85)
        panel = Panel(E["pictures"][0], at, side)
        low = at[1] - side / 2 - 0.3
        ends = np.array([[at[0] - side / 2, low, 0], [at[0] + side / 2, low, 0]])
        up = np.array([0, 0.12, 0])
        ruler = Drawn(lambda m: m.set_segments(np.array([ends[0], ends[0] - up, ends[1] - up]),
                                               np.array([ends[1], ends[0] + up, ends[1] + up])), INK, 3)
        truth = cross(panel, center)
        dot = marker(panel, center + [3, 0], CENTER, 0.06, z=22)
        self.add(panel, ruler, *truth, *dot)
        self.say("And nobody picked that weighting.")
        self.play(*self.fade(1, panel, truth, dot), FadeIn(put(text("3 px off is", 40, INK), 3.2, 2.6)), run_time=0.4)
        self.hold(2.4)
        self.say("The units did.")
        self.play(*self.fade(1, ruler), run_time=0.4)
        self.hold(2.4)
        self.say("We measured the miss as a fraction of the image.")
        one = put(text("1", 36, INK), at[0], low - 0.45)
        self.play(FadeIn(one), FadeIn(put(text(f"{3 / 256:.3f}", 60, CENTER), 1.9, 1.3)),
                  FadeIn(put(text("of the image", 32, QUIET), 4.8, 1.3)), run_time=0.4)
        self.hold(2.8)
        self.say("In pixels, the same miss would count 65,000 times more.")
        self.play(FadeOut(one), run_time=0.2)
        self.play(FadeIn(put(text("256 px", 36, INK), at[0], low - 0.45)),
                  FadeIn(put(text("3", 60, CENTER), 1.9, 0.0)), FadeIn(put(text("pixels", 32, QUIET), 4.8, 0.0)),
                  run_time=0.4)
        self.hold(1)
        assert 256 * 256 == 65_536
        self.play(FadeIn(put(text("counts 65,536 times more", 40, INK), 3.2, -1.4)),
                  FadeIn(put(text("256 × 256", 28, MUTED), 3.2, -2.1)), run_time=0.4)
        self.hold(3.4)
        self.pause()


def ends(kind: str) -> np.ndarray:
    """The average miss of three networks after 500 more rounds."""
    return G[f"{kind}_ends"].astype(float)


def each(left: float, y: float, widths: Sequence[float]) -> Drawn:
    """A small mark on a bar for every single network."""
    a = np.array([[left + w, y - 0.13, 0] for w in widths])
    return Drawn(lambda m: m.set_segments(a, a + [0, 0.76, 0]), INK, 2.5, z=6)


class NameOff(Story):
    """The check: the same networks, trained on without the name in the error."""

    def construct(self) -> None:
        parts, left, scale = formula(2.6), -1.6, 1.9
        both, alone = ends("mse_1"), ends("mse_0")
        plus, name = parts[3:]
        off = strike(name)
        self.add(off)
        rows: list[tuple[Drawn, Drawn, Any, Any]] = []
        for label, misses_, color, y in (("center and name", both, QUIET, 0.35), ("center only", alone, CENTER, -1.15)):
            miss = float(misses_.mean())
            rows.append((bar(left, y, miss * scale, color), each(left, y, misses_ * scale),
                         put(text(label, 34, INK), -4.2, y + 0.08),
                         put(text(f"{miss:.1f} px", 44, INK if miss > 1 else CENTER),
                             left + max(misses_) * scale + 0.95, y + 0.05)))
        self.add(*(m for row in rows for m in row[:2]))
        note = "three networks (marks) and their average, after 500 more rounds"
        self.say("There's a quick way to check.")
        self.play(*map(FadeIn, parts), run_time=0.4)
        self.hold(0.6)
        self.play(*self.fade(1, *rows[0][:2]), *map(FadeIn, rows[0][2:]),
                  FadeIn(put(text("average miss", 28, MUTED), left + 0.9, 1.2)),
                  FadeIn(put(text(note, 24, MUTED), 0, -2.5)), run_time=0.4)
        self.hold(2.2)
        self.say("Turn the name part off, and train the same network on centers alone.")
        self.play(*self.fade(1, off), *(w.animate.set_opacity(0.3) for w in (plus, name)), run_time=0.5)
        self.hold(3.4)
        self.say("It goes from three pixels off, to about 0.3.")
        self.play(*self.fade(1, *rows[1][:2]), *map(FadeIn, rows[1][2:]), run_time=0.5)
        self.hold(3)
        self.say("So it could find the center all along.")
        self.hold(3)
        self.say("The names were drowning it out.")
        self.hold(3)
        self.pause()


class OneNumber(Story):
    """The change: the center counts more."""

    def construct(self) -> None:
        parts = formula(1.0)
        off = strike(parts[4])
        for w in parts[3:]:
            w.set_opacity(0.3)
        off.shown.set_value(1)
        self.add(off, *parts)
        self.say("But we want both.")
        self.play(*self.fade(0, off), *(w.animate.set_opacity(1) for w in parts[3:]), run_time=0.5)
        self.hold(2.4)
        self.say("So we keep the names, and make the center count about 4,000 times more.")
        self.play(*make_room(parts, f"{MORE:,} ×"), run_time=0.6)
        self.play(FadeIn(put(text(f"{MORE:,} ×", 54, INK), -2.0, 1.0)), run_time=0.4)
        self.hold(3.4)


def misses(off: np.ndarray, side: int = 640) -> np.ndarray:
    """Every answer as a dot, with the true center in the middle."""
    picture = np.full((side, side, 3), (24, 30, 38), np.uint8)
    at = np.round((off / REACH + 1) * side / 2).astype(int)
    r = 5
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r + 2:
                x, y = at[:, 0] + dx, at[:, 1] + dy
                inside = (x >= 0) & (x < side) & (y >= 0) & (y < side)
                picture[y[inside], x[inside]] = (217, 95, 181)
    return picture


def target(panel: Panel) -> tuple[list[Drawn], list[Any]]:
    """What goes over a picture of misses: the true center, circles at 5 and 10 px, and their labels."""
    x, y, side = panel.pose.points[0]
    turn = np.linspace(0, 2 * np.pi, 97)
    ring = np.stack([np.cos(turn), np.sin(turn), 0 * turn], axis=1)
    reach = {r: side / 2 / REACH * r for r in (5, 10)}
    lines = [Drawn(lambda m, d=d: m.set_points_as_corners(np.array([x, y, 0]) + d * ring), "#5d6875", 1.5, z=5)
             for d in reach.values()]
    tags = [text(f"{r} px", 20, INK).move_to([x, y - d - 0.16, 0]).set_z_index(22) for r, d in reach.items()]
    return [*lines, *cross(panel, (320, 320), 0.13, width=3)], tags


class Moving(Story):
    """The same stuck network, trained on with the old and with the new weighting: every answer to 500 images."""

    def construct(self) -> None:
        rounds, off = G["rounds"], G["off"].astype(float)
        average, right = G["off_average"].astype(float), 100 * G["names_right"].astype(float)
        xs, y, side = (-3.6, 3.6), 0.7, 5.0
        now = ValueTracker(0)  # where in ``rounds``

        def between(values: np.ndarray) -> Any:
            i = int(np.clip(now.get_value(), 0, len(rounds) - 1.001))
            t = np.clip(now.get_value() - i, 0, 1)
            return values[i] * (1 - t) + values[i + 1] * t
        panels = [Panel(misses(off[k][0]), (x, y), side) for k, x in enumerate(xs)]

        def move(_: Any) -> None:
            for k, p in enumerate(panels):
                p.cells = misses(between(off[k]))
        over = [target(p) for p in panels]
        lines, tags = [line for lines, _ in over for line in lines], [tag for _, tags in over for tag in tags]
        titles = [put(text(s, 32, c), x, y + side / 2 + 0.18)
                  for s, c, x in (("the old weighting", INK, xs[0]), ("center × 4,096", CENTER, xs[1]))]

        def number(k: int) -> Any:
            miss = between(average[k])
            return VGroup(put(text(f"{miss:.{1 if miss >= 1 else 2}f} px off on average", 32, CENTER), xs[k], -2.32),
                          put(text(f"{between(right[k]):.0f}% of names right", 26, NAME), xs[k], -2.77))
        numbers = [always_redraw(lambda k=k: number(k)) for k in (0, 1)]
        clock = always_redraw(lambda: put(text(f"round {between(rounds.astype(float)):.0f}", 30, INK), 0, y))
        self.add(*panels, *lines, *numbers, clock)
        self.say("Every dot is one image, and the middle is a perfect answer.")
        self.play(*self.fade(1, panels, lines), *map(FadeIn, tags), run_time=0.6)
        self.hold(3)
        self.say("On the left, the old weighting.")
        self.play(FadeIn(titles[0]), run_time=0.4)
        self.hold(1.8)
        self.say("On the right, the new one.")
        self.play(FadeIn(titles[1]), run_time=0.4)
        self.hold(1.8)
        self.say("Same network, same data.")
        self.hold(1.4)
        now.add_updater(move)
        self.add(now)
        self.play(now.animate(rate_func=linear).set_value(1), run_time=1.2)
        self.hold(0.6)
        self.play(now.animate(rate_func=linear).set_value(20), run_time=3)
        self.play(now.animate(rate_func=linear).set_value(len(rounds) - 1), run_time=5)
        now.clear_updaters()
        self.say("One ends up right where it started.")
        self.hold(2.8)
        self.say("The other gets down to a little over half a pixel, and it still knows its names.")
        self.hold(4.5)


class ThreeNetworks(Story):
    """The same for three separate networks."""

    def construct(self) -> None:
        old, new, left, scale = ends("mse_1"), ends("mse_cells_1"), -2.6, 2.1
        assert MORE == 256 ** 2 / 4 ** 2  # what mse_cells does: it measures the miss in cells of 4 px
        self.say("We did this with three separate networks, and it came out the same every time.")
        self.play(FadeIn(put(text("the old weighting", 32, QUIET), -0.9, 3.1)),
                  FadeIn(put(text(f"center × {MORE:,}", 32, CENTER), 3.2, 3.1)), run_time=0.4)
        for i, (a, b) in enumerate(zip(old, new)):
            y = 1.75 - i * 1.6
            bars = bar(left, y, a * scale, QUIET, 0.45), bar(left, y - 0.55, b * scale, CENTER, 0.45)
            self.add(*bars)
            self.play(*self.fade(1, *bars), FadeIn(put(text(f"network {i + 1}", 34, INK), -4.6, y - 0.12)),
                      FadeIn(put(text(f"{a:.1f} px", 34, INK), left + a * scale + 0.8, y + 0.05)),
                      FadeIn(put(text(f"{b:.2f} px", 34, CENTER), left + b * scale + 0.95, y - 0.5)), run_time=0.5)
            self.hold(0.5)
        self.play(FadeIn(put(text("average miss on 1,000 images, other ones than the dots", 24, MUTED), 0, -2.65)),
                  run_time=0.3)
        self.hold(3)


SWEPT = (("coord_headnorm_decay_s1", 1), ("coordloss_balance_512_s1", 8), ("coordloss_balance_64_s1", 64),
         ("coordloss_balance_8_s1", 512), ("coord_msec_s1", 4096), ("coordloss_balance_0.125_s1", 32768))


class HowMuch(Story):
    """One slider, how much the center counts, and what it does to the center and to the names."""

    def construct(self) -> None:
        runs = {r["run"]: r["by_size"] for r in json.loads((DATA / "12_error_functions.json").read_text())}
        miss = [float(np.mean([size["mean_px"] for size in runs[name].values()])) for name, _ in SWEPT]
        right = [100 * runs[name]["20-40"]["accuracy"] for name, _ in SWEPT]
        xs = -2.7 + 1.72 * np.arange(len(SWEPT))
        floors, tall, slot = (1.05, -1.5), (1.65 / max(miss), 1.45 / 100), -2.05
        knob, seen = ValueTracker(0), ValueTracker(0)  # where the slider is, and how far it has been

        def column(i: int, k: int) -> Drawn:
            value = (miss, right)[k][i] * tall[k]

            def draw(m: Drawn) -> None:
                h = max(value * float(np.clip((seen.get_value() - i) * 2 + 1, 0, 1)), 0.001)
                a, b, y = xs[i] - 0.42, xs[i] + 0.42, floors[k]
                m.set_loop(np.array([[a, y + h, 0], [b, y + h, 0], [b, y, 0], [a, y, 0]]))
            return Drawn(draw, (CENTER, NAME)[k], 0, fill=1, z=3)

        def at() -> float:
            return float(np.interp(knob.get_value(), range(len(xs)), xs))

        def light(m: Drawn) -> None:
            a, b = at() - 0.8, at() + 0.8
            m.set_loop(np.array([[a, 3.35, 0], [b, 3.35, 0], [b, -2.85, 0], [a, -2.85, 0]]))
        turn = np.linspace(0, 2 * np.pi, 33)
        circle = 0.17 * np.stack([np.cos(turn), np.sin(turn), 0 * turn], axis=1)
        guess = floors[1] + 100 / 3 * tall[1]
        dashes = np.array([[x, guess, 0] for x in np.arange(-3.5, 6.7, 0.3)])
        drawn = [Drawn(light, "#2a333e", 0, fill=1, z=-1), *(column(i, k) for i in range(len(SWEPT)) for k in (0, 1)),
                 Drawn(lambda m: m.set_segments(np.array([[xs[0], slot, 0]]), np.array([[xs[-1], slot, 0]])),
                       QUIET, 6, z=4),
                 Drawn(lambda m: m.set_points_as_corners(np.array([at(), slot, 0]) + circle), INK, 0, fill=1, z=6),
                 Drawn(lambda m: m.set_segments(dashes, dashes + [0.17, 0, 0]), INK, 2, z=5)]
        numbers = [(put(text(f"{m:.{1 if m > 1 else 2}f} px", 28, INK), x, floors[0] + m * tall[0] + 0.12),
                    put(text(f"{r:.{1 if r > 99 else 0}f}%", 28, INK), x, floors[1] + r * tall[1] + 0.12))
                   for m, r, x in zip(miss, right, xs)]
        still = [put(text("average miss", 30, CENTER), -5.3, 1.75), put(text("names right,", 30, NAME), -5.3, -0.28),
                 put(text("shapes of 20 to 40 px", 24, NAME), -5.3, -0.66),
                 put(text("guessing: 33%", 22, INK), -4.55, guess - 0.07),
                 put(text("the center counts", 30, INK), -5.2, -2.6),
                 *(put(text(f"× {n:,}", 28, INK), x, -2.68) for (_, n), x in zip(SWEPT, xs)),
                 put(text("trained like this from the start, one training each", 24, MUTED), 1.6, 3.5)]
        self.add(*drawn)

        def go(i: int) -> None:
            self.play(knob.animate.set_value(i), seen.animate.set_value(max(i, seen.get_value())), run_time=0.7)
            if i >= len(shown):
                shown.append(i)
                self.play(*map(FadeIn, numbers[i]), run_time=0.2)
        shown = [0]
        self.say("So why not turn it up even more?")
        self.play(*self.fade(1, *drawn), *map(FadeIn, [*still, *numbers[0]]), run_time=0.5)
        self.hold(2.5)
        self.say("Because it breaks the other way, too.")
        for i in (1, 2, 3):
            go(i)
        self.hold(0.8)
        self.say("Train with that weighting from the very beginning, "
                 "and on the smallest shapes, only 83% of the names are right.")
        go(4)
        self.hold(4)
        self.say("Turn it up further, and the names are just guesses.")
        go(5)
        self.hold(3)
        self.say("At 64 times, we get both: about one pixel off, and practically every name right.")
        self.play(knob.animate.set_value(2), run_time=1.2)
        self.hold(4)
        self.pause()


class Detectors(Story):
    """Where else there is such a weighting."""

    def construct(self) -> None:
        picture, center = E["pictures"][0], E["centers"][0]
        panel = Panel(picture, (-3.9, 0.6), 5.0)
        shape = (picture == picture[int(center[1]), int(center[0])]).all(axis=-1)
        rows, cols = np.flatnonzero(shape.any(axis=1)), np.flatnonzero(shape.any(axis=0))
        box = Drawn(lambda m: m.set_loop(panel.corners((rows[0] - 4, rows[-1] + 4), (cols[0] - 4, cols[-1] + 4))),
                    CENTER, 6, z=8)
        what = text(NAMES[E["kinds"][0]], 34, BG).move_to(panel.spot(center[0], rows[0] - 18)).set_z_index(9)
        self.add(panel, box)
        any_model = [put(text(s, 44, c), x, 0.8) for s, c, x in (
            ("error  =", INK, -5.0), ("? ×", INK, -2.8), ("one output", CENTER, -0.7), ("+", INK, 1.3),
            ("? ×", INK, 2.3), ("another", NAME, 4.1))]
        self.say("If your model has more than one output, it has a weighting like this, "
                 "whether you picked it or not.")
        self.play(*map(FadeIn, any_model), run_time=0.4)
        self.hold(4.6)
        self.play(*map(FadeOut, any_model), *self.fade(1, panel), run_time=0.4)
        self.say("Object detectors have to say what something is, and where.")
        self.play(FadeIn(what), FadeIn(put(text("what", 48, NAME), 1.2, 2.4)), run_time=0.4)
        self.hold(1.2)
        self.play(*self.fade(1, box), FadeIn(put(text("where", 48, CENTER), 3.9, 2.4)), run_time=0.4)
        self.hold(1.8)
        self.say("The first YOLO multiplied its position part by 5.")
        self.play(*(FadeIn(put(text(s, size, c), x, 0.4)) for s, size, c, x in (
            ("error  =", 40, INK, 0.2), ("5 ×", 58, INK, 1.95), ("box", 44, CENTER, 3.25),
            ("+  the rest", 40, INK, 5.2))),
            FadeIn(put(text("YOLO, Redmon et al., 2015", 26, MUTED), 2.7, -0.7)), run_time=0.5)
        self.hold(3.6)


class Diagnosis(Story):
    """The card."""

    def construct(self) -> None:
        rim, lines = diagnosis("Your model is stuck, whatever you try.",
                               "Turn one part of the error off. Does the other get better?",
                               "Change the weighting between the parts.")
        self.add(rim)
        self.say("So before you collect more data or build a bigger model, turn one part of the error off.")
        self.play(*self.fade(1, rim), FadeIn(lines[0]), run_time=0.5)
        self.hold(1.6)
        self.play(FadeIn(lines[1]), run_time=0.5)
        self.hold(2.4)
        self.say("If the other part suddenly gets better, the weighting is holding it back.")
        self.play(FadeIn(lines[2]), run_time=0.5)
        self.hold(3.8)


class HollowNext(Story):
    """What this network can do now, and what the next video opens with."""

    def construct(self) -> None:
        y, side = 0.75, 4.8
        dots = Panel(misses(G["off"][1, -1].astype(float)), (-3.4, y), side)
        ring, center, answer = RING["hollow_pictures"][1], RING["hollow_center"], RING["ring_dense"][1]
        panel = Panel(ring, (3.4, y), side, tuple(center), 140)
        shown = [*marker(panel, answer, CENTER, 0.12), *cross(panel, center)]
        lines, tags = target(dots)
        self.add(dots, *lines, panel, *shown)
        self.say("Now our network finds the center to within about half a pixel.")
        self.play(*self.fade(1, dots, lines), *map(FadeIn, tags),
                  FadeIn(put(text(f"{G['off_average'][1, -1]:.2f} px off on average", 32, CENTER), -3.4, -2.25)),
                  run_time=0.5)
        self.hold(3)
        self.say("Then we showed a network like this one a hollow shape.")
        self.play(*self.fade(1, panel), run_time=0.5)
        self.hold(1.4)
        self.play(*self.fade(1, shown), FadeIn(put(text(f"{np.linalg.norm(answer - center):.1f} px off", 32, CENTER),
                                                   3.4, -2.25)), run_time=0.5)
        self.hold(1.8)
        self.say("That's the next video.")
        self.hold(3)


# in playing order
PARTS = (TwoThingsAtOnce, NameAndCenter, WatchItTrain, StillOff, UsualFixes, NoBetter, NothingLeft, TwoParts, SamePrice,
         WhatFillsTheError, TheUnits, NameOff, OneNumber, Moving, ThreeNetworks, HowMuch, Detectors, Diagnosis,
         HollowNext)
