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
        super().say(s, color, size, parts, at)

    def caption(self, s: str, color: str = INK, size: float = 34, parts: dict[str, str] | None = None,
                at: Any = CAPTION) -> Any:
        found = ("shape type", NAME), ("shape category", NAME), ("shapes", NAME), ("center", CENTER)
        words = {word + "s" * (word + "s" in s): c for word, c in found if word in s}
        return super().caption(s, color, size, parts or words, at)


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
        self.say("Today, we're going to teach a computer how to recognize a shape in an image "
                 "and find exactly where its center is.")
        self.play(*self.fade(1, examples.panels[0]), run_time=0.5)
        self.until(4.3, "shape in an image")
        name = put(text(NAMES[E["kinds"][0]], 44, NAME), 4.6, 0.4)
        self.play(FadeIn(name), run_time=0.4)
        self.until(7, "center is")
        self.play(*self.fade(1, examples.big_cross), run_time=0.4)
        self.until(8.5)
        self.say("To do that, we'll need lots of data, so we're going to generate synthetic data.")
        examples.draw_many(1.9, ((14.4, "That way, we can make as many images as we need,"),
                                 (17.7, "and we will always know what the shape is in the image "
                                        "and exactly where its center is.")),
                           [name])
        self.until(22.5)


class NameAndCenter(Story):
    """What the network gets, and what it gives."""

    def construct(self) -> None:
        self.in_and_out(E["pictures"][0], colored("stuck"), E["stuck"][-1, 0], CENTER,
                        "Then, we will build a neural network and train it.",
                        "For every image, it gives us the shape category,",
                        "and two numbers: how far across the center is, and how far down the center is.",
                        NAMES[E["kinds"][0]], NAME, when=((1.2, "will build"), (4.4, "For every image"),
                                                          (7.5, "shape category"), (8.7, "and two numbers"),
                                                          (10.8, "across the"), (12.4, "down the"),
                                                          (13.1, "center is"), (14.5, "@end")))


class WatchItTrain(Story):
    """The network's answers to the same pictures, epoch after epoch."""

    def construct(self) -> None:
        examples = Examples(self, E["pictures"], E["centers"], E["rounds"], E["stuck"], CENTER, MANY, drawn=True)
        self.say("This is a visualization of the model being trained over 1,500 epochs.")
        examples.train(7.3, ((5.1, "The pink dots are the model's center predictions,"),
                             (7.6, "and you can see them getting closer to the true centers as training continues.")))
        self.until(11.7)


class StillOff(Story):
    """The network names every shape right, and misses every center by a bit."""

    pace = 1

    def construct(self) -> None:
        side = 2.5
        places = [((i % 3 - 1) * 4.3, 2.55 - (i // 3) * 3.1) for i in range(6)]
        panels = [Panel(p, at, side, z=1) for p, at in zip(G["pictures"], places)]
        assert (G["named"] == G["kinds"]).all()
        dots = [d for p, a in zip(panels, G["answers"]) for d in marker(p, a, CENTER, 0.09)]
        self.add(*panels, *dots)
        self.say("Here are some example images with the model's predictions.")
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, p)) for p in panels), lag_ratio=0.1, run_time=0.8))
        self.play(*self.fade(1, dots), run_time=0.4)
        self.until(4.9)
        self.say("It gets every shape right,", parts={"shape": NAME})
        self.until(5.5, "shape right")
        words = [text(NAMES[n], 30, NAME).move_to([x, y - side / 2 - 0.26, 0])
                 for n, (x, y) in zip(G["named"], places)]
        self.play(LaggedStart(*map(FadeIn, words), lag_ratio=0.2, run_time=1.2))
        self.until(6.8)
        self.say("but if we zoom in on the centers,")
        self.play(*map(FadeOut, words), run_time=0.3)
        self.play(*(p.pose.animate.to(center=(*c, 0), width=CLOSE) for p, c in zip(panels, G["centers"])),
                  run_time=1.1 if self.cut else 1.6)
        off = np.linalg.norm(G["answers"] - G["centers"], axis=1)
        assert abs(off.mean() - 3) < 0.25
        self.say("every one of them is a little off, by about 3 pixels on average.", parts={"about 3 pixels": CENTER})
        truth = [d for p, c in zip(panels, G["centers"]) for d in cross(p, c, 0.13, z=18, width=4)]
        self.add(*truth)
        self.play(*self.fade(1, truth), run_time=0.4)
        self.until(10.1)
        self.until(12.1, "about 3 pixels")
        notes = [text(f"{v:.1f} px", 30, INK).move_to([x, y - side / 2 - 0.26, 0])
                 for v, (x, y) in zip(off, places)]
        self.play(*map(FadeIn, notes), run_time=0.4)
        self.until(14.5)
        self.say("On a simple problem like this, we would expect a model to perform much better.")
        self.until(19.3)
        self.say("So why are the center predictions off?")
        self.until(22.4)


def ideas() -> list[tuple[Any, Any, Drawn]]:
    """What one would try first, why that is not it, and a line to cross it off."""
    rows = []
    for idea, had, y in (("more data", "1.5 million images, all different", 2.2),
                         ("a bigger network", "4 times the parameters: still 2.7 px off", 0.7),
                         ("longer training", "500 more epochs, and back at 3 px", -0.8)):
        word = text(idea, 44, INK).move_to([-6.2, y, 0], LEFT)
        rows.append((word, text(had, 30, QUIET).move_to([-1.0, y, 0], LEFT), strike(word)))
    return rows


class UsualFixes(Story):
    """More data, a bigger network, longer training, and what came of it (12_bigger_network.json).

    The curve is the real average miss, over the first training and 500 more epochs.
    """
    pace = 1

    def construct(self) -> None:
        rows = (data, seen, no_data), (bigger, size, no_bigger), (longer, back, no_longer) = ideas()
        self.add(no_data, no_bigger, no_longer)
        self.say("And what can we do about it?")
        self.until(2.9)
        self.say("Well, the first thing you would normally try is more data,")
        self.until(4.8, "more data")
        self.play(FadeIn(data), run_time=0.4)
        self.until(5.8)
        self.say("but the model's already been trained on 1.5 million images,")
        self.until(7.4, "million")
        self.play(FadeIn(seen), run_time=0.4)
        self.until(8.9)
        self.say("and all of them have been different, because we were able to generate them synthetically.")
        self.until(12.8, "synthetically")
        self.play(*self.fade(1, no_data), run_time=0.3)
        self.until(13.8)
        self.say("The next thing would be a bigger network, but we did try that.")
        self.until(15, "bigger network")
        self.play(FadeIn(bigger), run_time=0.4)
        self.until(17.4)
        self.say("A network that was 4 times bigger still had roughly a 3 pixel offset from the center predictions.")
        self.until(19.5, "still had")
        self.play(FadeIn(size), run_time=0.4)
        self.until(22.8, "center predictions")
        self.play(*self.fade(1, no_bigger), run_time=0.3)
        self.until(24.1)
        self.say("Then we looked at longer training times.")
        self.until(25.4, "longer training")
        self.play(FadeIn(longer), run_time=0.4)
        self.until(27.3)
        self.say("Maybe the model just can't learn the center predictions in 1,500 epochs.")
        shown = [w for word, had, _ in rows[:2] for w in (word, had)] + [longer]
        self.play(*map(FadeOut, shown), *self.fade(0, no_data, no_bigger), run_time=0.3)
        graph = self.more_epochs()
        self.until(38.2)
        self.say("So none of that fixes our center prediction problem.")
        self.play(*(FadeOut(g) for g in graph if not isinstance(g, Drawn)),
                  *self.fade(0, *(g for g in graph if isinstance(g, Drawn))), run_time=0.3)
        self.play(*map(FadeIn, [*shown, back]), *self.fade(1, no_data, no_bigger), run_time=0.4)
        self.play(*self.fade(1, no_longer), run_time=0.3)
        self.until(41.7)
        self.say("Let's look at what we're actually asking the model to do.")
        self.until(43.6, "@end", 0.3)
        self.play(FadeOut(self.line), run_time=0.2)
        self.line = None
        self.until(43.8)

    def more_epochs(self) -> list[Any]:
        """Draw the curve while it is being talked about, and give back everything it is made of."""
        first, more = G["stuck_miss"].astype(float), G["mse_1_miss"].astype(float)
        left, right, low, high, top = -5.6, 6.3, -2.2, 3.1, 32.0
        epochs = np.arange(1, len(first) + len(more) + 1)
        xs = left + (right - left) * epochs / len(epochs)
        ys = low + (high - low) * np.clip(np.concatenate([first, more]), 0, top) / top
        n = len(first)
        reach = ValueTracker(0), ValueTracker(0)
        lines = [curve(xs[:n], ys[:n], reach[0], CENTER), curve(xs[n:], ys[n:], reach[1], INK)]
        axis = Drawn(lambda m: m.set_segments(np.array([[left, high, 0], [left, low, 0]]),
                                              np.array([[left, low, 0], [right, low, 0]])), QUIET, 2)
        dashes = np.arange(xs[n - 1], right, 0.24)  # from where it was to where it ends up
        level = Drawn(lambda m: m.set_segments(np.stack([dashes, 0 * dashes + ys[n - 1], 0 * dashes], axis=1),
                                               np.stack([dashes + 0.12, 0 * dashes + ys[n - 1], 0 * dashes], axis=1)),
                      CENTER, 4, z=7)
        ticks = [text(f"{v} px", 24, MUTED).move_to([left - 0.55, low + (high - low) * v / top, 0])
                 for v in (0, 10, 20, 30)]
        names = [put(text(s, 26, MUTED), x, low - 0.45) for s, x in
                 (("1,500 epochs of training", (left + xs[n]) / 2), ("500 more", (xs[n] + right) / 2))]
        average = put(text("average miss", 28, CENTER), left + 1.3, high + 0.15)
        ends = [put(text(f"{first[-1]:.1f} px", 40, CENTER), xs[n] - 0.75, ys[n - 1] + 0.45),
                put(text(f"{more[-1]:.1f} px", 40, INK), right - 0.55, ys[-1] + 0.45)]
        assert f"{first[-1]:.1f}" == f"{more[-1]:.1f}"
        self.add(axis, *lines, level)
        self.play(*self.fade(1, axis), *map(FadeIn, [*ticks, names[0], average]), run_time=0.3)
        lines[0].shown.set_value(1)
        self.play(reach[0].animate(rate_func=linear).set_value(1),
                  run_time=self.time_to(31.1, "However", early=0.9))
        self.play(FadeIn(ends[0]), run_time=0.3)
        self.until(32.7)
        self.say("However, when we trained it for 500 more, it ended up being right back where it was.")
        self.until(33.7, "500 more")
        self.play(FadeIn(names[1]), run_time=0.2)
        lines[1].shown.set_value(1)
        self.play(reach[1].animate(rate_func=linear).set_value(1),
                  run_time=self.time_to(36.1, "where it was", early=0.2))
        self.play(FadeIn(ends[1]), *self.fade(1, level), run_time=0.4)
        return [axis, *lines, level, *ticks, *names, average, *ends]


PLACES = {"": (-4.3, -2.6, -0.5, 1.6, 3.5), "? ×": (-5.0, -3.4, -0.2, 1.9, 3.8), "1 ×": (-5.3, -3.7, -0.6, 1.4, 4.4),
          f"{MORE:,} ×": (-5.5, -4.0, 0.9, 2.9, 4.8)}  # of the five words, with this much room in front of the center


def formula(y: float) -> list[Any]:
    """The error and its two parts: five words."""
    words = ("error", INK), ("=", INK), ("center", CENTER), ("+", INK), ("shape", NAME)
    return [put(text(s, 54, color), x, y) for (s, color), x in zip(words, PLACES[""])]


def make_room(words: Sequence[Any], number: str) -> list[Any]:
    return [w.animate.shift([to - x, 0, 0]) for w, x, to in zip(words, PLACES[""], PLACES[number])]


class TwoParts(Story):
    """What training really looks at: one number, made of two parts, and what each of them costs."""

    def construct(self) -> None:
        error, equals, center, plus, shape = formula(1.2)
        far, wrong = (put(text(s, 32, QUIET), x, 0.25)
                      for s, x in (("how far off is it?", -0.5), ("is it correct?", 3.5)))
        self.say("The network has two outputs, so the error has two parts:")
        self.until(2.9, "error has 2")
        self.play(FadeIn(error), FadeIn(equals), run_time=0.4)
        self.until(4.6)
        self.say("how far off the center prediction is from the true center,")
        self.until(5.4, "center prediction")
        self.play(FadeIn(center), FadeIn(far), run_time=0.4)
        self.until(8.0)
        self.say("and if the shape category prediction is correct.")
        self.until(8.5, "shape category")
        self.play(FadeIn(shape), FadeIn(wrong), run_time=0.4)
        self.until(11.2)
        self.say("To get the final error, we just add the two errors together.")
        self.until(12.8, "add the 2")
        self.play(FadeIn(plus), run_time=0.4)
        self.until(14.6)
        self.say("So both count the same.")
        self.play(*make_room((error, equals, VGroup(center, far), plus, VGroup(shape, wrong)), "1 ×"), run_time=0.4)
        ones = [put(text("1 ×", 54, INK), x, 1.2) for x in (-2.5, 2.6)]
        self.play(*map(FadeIn, ones), run_time=0.3)
        self.until(16.6)
        self.say("But do they really?")
        self.until(18.1, "If we look", 0.6)
        self.play(*map(FadeOut, [error, equals, center, far, plus, shape, wrong, *ones]), run_time=0.3)
        self.same_price()

    def same_price(self) -> None:
        """What costs as much as the last bit of doubt about a shape, and what our miss costs."""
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
        costs = (("99% sure of the shape", NAME, price(0.99), "0.010", 1.75),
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
        self.say("If we look at how the error is calculated,")
        self.play(FadeIn(put(text("what it adds to the error", 28, MUTED), left + 2.0, 3.25)),
                  *self.fade(1, panel, truth), run_time=0.4)
        self.until(21.2)
        self.say("being 99% sure of the shape category instead of 100%")
        row(0)
        self.until(25.4)
        self.say("adds the same amount of error as missing the center by 36 pixels.")
        self.until(27.5, "missing the center")
        self.play(*self.fade(1, dots[0], ring), run_time=0.4)
        row(1)
        self.until(29.7)
        self.say("So clearly, a miss of 3 pixels adds almost nothing to the total error.")
        self.until(31.2, "3 pixels")
        self.play(*self.fade(0, dots[0]), *self.fade(0.35, ring), *self.fade(1, dots[1]), run_time=0.4)
        row(2)
        self.until(35.2)
        self.say("So the network is not failing. It's doing exactly what we asked.")
        self.until(39.4)
        self.say("It's getting the shapes right, and not being very specific about the centers.")
        self.until(44)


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
        ends = [put(text("epoch 1", 24, MUTED), left + 0.45, low - 0.42),
                put(text("epoch 1,500", 24, MUTED), right - 0.7, low - 0.42)]
        keys = [put(text("share of the error: shape", 32, NAME), -3.4, 2.85),
                put(text("center", 32, CENTER), 0.7, 2.85)]
        self.add(*areas)
        self.play(*map(FadeIn, [*ends, *keys]), run_time=0.4)
        k = 300
        most = 100 * float(np.median(share[:k]))
        assert 98.5 < most < 99.5
        self.say(f"If we look at the contributions to the total loss through the first {k} epochs,")
        self.play(reach.animate(rate_func=linear).set_value(k / len(share)),
                  run_time=self.time_to(4.5, "we see that"))
        self.until(4.7)
        self.say(f"we see that about {most:.0f}% of the error came from the shape category.")
        line = Drawn(lambda m: m.set_segments(np.array([[xs[k], low, 0]]), np.array([[xs[k], high, 0]])), INK, 3, z=6)
        self.add(line)
        self.play(*self.fade(1, line), FadeIn(put(text(f"epoch {k}", 24, INK), xs[k], low - 0.42)),
                  FadeIn(put(text(f"{most:.0f}%", 54, BG), (left + xs[k]) / 2, 0.5).set_z_index(7)), run_time=0.4)
        self.until(8.8)
        self.say("It isn't until later epochs that the center prediction error actually starts being meaningful.")
        self.play(reach.animate(rate_func=linear).set_value(1),
                  run_time=self.time_to(11.4, "@end", early=1) if self.cut else 1.8)
        self.until(11.9)


def ends(kind: str) -> np.ndarray:
    """The average miss of three networks after 500 more rounds, in the test that the report uses."""
    name = {"mse_1": "unstuck_mse", "mse_0": "unstuck_mse_noname", "mse_cells_1": "unstuck_mse_cells"}[kind]
    runs = {r["run"]: r["by_size"] for r in json.loads((DATA / "12_unstuck.json").read_text())}
    return np.array([np.mean([size["mean_px"] for size in runs[f"{name}_s{k}"].values()]) for k in (1, 2, 3)])


def each(left: float, y: float, widths: Sequence[float]) -> Drawn:
    """A small mark on a bar for every single network."""
    a = np.array([[left + w, y - 0.13, 0] for w in widths])
    return Drawn(lambda m: m.set_segments(a, a + [0, 0.76, 0]), INK, 2.5, z=6)


class NameOff(Story):
    """The check: the same networks, trained on without the name in the error."""

    def construct(self) -> None:
        parts, left, scale = formula(2.6), -1.6, 1.9
        guess = put(text("? ×", 54, INK), -2.1, 2.6)
        both, alone = ends("mse_1"), ends("mse_0")
        plus, name = parts[3:]
        off = strike(name)
        self.add(off)
        rows: list[tuple[Drawn, Drawn, Any, Any]] = []
        for label, misses_, color, y in (("center and shape", both, QUIET, 0.35),
                                         ("center only", alone, CENTER, -1.15)):
            miss = float(misses_.mean())
            rows.append((bar(left, y, miss * scale, color), each(left, y, misses_ * scale),
                         put(text(label, 34, INK), -4.2, y + 0.08),
                         put(text(f"{miss:.1f} px", 44, INK if miss > 1 else CENTER),
                             left + max(misses_) * scale + 0.95, y + 0.05)))
        self.add(*(m for row in rows for m in row[:2]))
        note = "three trainings (marks) and their average, after 500 more epochs"
        self.say("So how do we test that changing the weighting will fix it, "
                 "without having to guess the correct weighting?")
        self.play(*map(FadeIn, parts), run_time=0.4)
        self.until(2.6, "without having")
        self.play(*make_room(parts, "? ×"), FadeIn(guess), run_time=0.5)
        self.until(7.8)
        self.play(*self.fade(1, *rows[0][:2]), *map(FadeIn, rows[0][2:]),
                  FadeIn(put(text("average miss", 28, MUTED), left + 0.9, 1.2)),
                  FadeIn(put(text(note, 24, MUTED), 0, -2.5)), run_time=0.4)
        self.say("We can turn the shape part off, and keep training the same network on the centers alone.")
        self.until(9, "part off")
        moves = [w.animate.shift([x - at, 0, 0]) for w, x, at in zip(parts, PLACES[""], PLACES["? ×"])]
        self.play(FadeOut(guess), *moves, run_time=0.4)
        self.play(*self.fade(1, off), *(w.animate.set_opacity(0.3) for w in (plus, name)), run_time=0.5)
        self.until(12.9)
        self.say("If we do that, the average miss goes from about 3 pixels to about 0.3 pixels.")
        self.until(15.8, "to about 0.3")
        self.play(*self.fade(1, *rows[1][:2]), *map(FadeIn, rows[1][2:]), run_time=0.5)
        self.until(17.7)
        self.say("So the network could find the centers all along.")
        self.until(20.5)
        self.say("The shape category was just drowning it out.")
        self.until(23.4)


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
    """The center counts more: the same stuck network, trained on with both weightings, and every answer to
    500 images."""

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
                          put(text(f"{between(right[k]):.0f}% of shapes right", 26, NAME), xs[k], -2.77))
        numbers = [always_redraw(lambda k=k: number(k)) for k in (0, 1)]
        clock = always_redraw(lambda: put(text(f"epoch {between(rounds.astype(float)):.0f}", 30, INK), 0, y))
        parts, off_name = formula(1.0), strike(formula(1.0)[4])
        for w in parts[3:]:
            w.set_opacity(0.3)
        off_name.shown.set_value(1)
        self.add(off_name, *parts)
        self.say("But we want the centers and the shapes,")
        self.until(1.6, "and the shapes")
        self.play(*self.fade(0, off_name), *(w.animate.set_opacity(1) for w in parts[3:]), run_time=0.5)
        self.until(4)
        self.say("so we keep the shape category and make the center count 4,000 times more.")
        self.until(5.9, "count 4000")
        more = put(text(f"{MORE:,} ×", 54, INK), -2.0, 1.0)
        self.play(*make_room(parts, f"{MORE:,} ×"), run_time=0.5)
        self.play(FadeIn(more), run_time=0.3)
        self.until(9.2)
        self.say("So what do the predictions look like now?")
        self.play(*map(FadeOut, [*parts, more]), run_time=0.3)
        self.add(*panels, *lines, *numbers, clock)
        self.play(*self.fade(1, panels, lines), *map(FadeIn, tags), run_time=0.5)
        self.until(12)
        self.say("On the left is the old weighting, and on the right is the new weighting.")
        self.play(FadeIn(titles[0]), run_time=0.3)
        self.until(13.9, "on the right")
        self.play(FadeIn(titles[1]), run_time=0.3)
        self.until(16)
        self.say("Every dot is one image, and the middle is the true center.")
        self.until(20)
        self.say("Both start from the same network.")
        self.until(22)
        now.add_updater(move)
        self.add(now)
        self.say("After 500 more epochs, the old weighting is still about 3 pixels off.")
        self.play(now.animate(rate_func=linear).set_value(20),
                  run_time=self.time_to(27, "And the new one") * 0.4 if self.cut else 1.6)
        self.play(now.animate(rate_func=linear).set_value(len(rounds) - 1),
                  run_time=self.time_to(27, "And the new one") if self.cut else 2.2)
        now.clear_updaters()
        self.until(27.2)
        self.say("And the new one is down to a little over half a pixel, and it still gets the shapes correct.")
        self.until(33.2)
        self.say("We repeated the whole thing three times, and it came out the same every time.")
        every = [put(text(f"three trainings: {', '.join(f'{v:.{d}f}' for v in ends(kind))} px", 30, INK), x, -2.45)
                 for kind, d, x in (("mse_1", 1, xs[0]), ("mse_cells_1", 2, xs[1]))]
        self.remove(*numbers)
        self.play(*map(FadeIn, every), run_time=0.4)
        self.until(38)


SWEPT = (("coord_headnorm_decay_s1", 1), ("coordloss_balance_512_s1", 8), ("coordloss_balance_64_s1", 64),
         ("coordloss_balance_8_s1", 512), ("coord_msec_s1", 4096), ("coordloss_balance_0.125_s1", 32768))


class HowMuch(Story):
    """One slider, how much the center counts, and what it does to the center and to the names."""

    def construct(self) -> None:
        runs = {r["run"]: r["by_size"] for r in json.loads((DATA / "12_error_functions.json").read_text())}
        miss = [float(np.mean([size["mean_px"] for size in runs[name].values()])) for name, _ in SWEPT]
        right = [100 * float(np.mean([size["accuracy"] for size in runs[name].values()])) for name, _ in SWEPT]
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

        def light(m: Drawn, x: float | None = None) -> None:
            a, b = (x or at()) - 0.8, (x or at()) + 0.8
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
                    put(text(f"{r:.{1 if 99 < r < 99.9 else 0}f}%", 28, INK), x, floors[1] + r * tall[1] + 0.12))
                   for m, r, x in zip(miss, right, xs)]
        still = [put(text("average miss", 30, CENTER), -5.3, 1.75), put(text("shapes right", 30, NAME), -5.3, -0.4),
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
        self.say("So, why not increase the weighting even more? We tried that, too.")
        self.play(*self.fade(1, *drawn), *map(FadeIn, [*still, *numbers[0]]), run_time=0.5)
        self.until(4.8)
        self.say("Each of these columns is a network trained from scratch with a different weighting.")
        self.until(6, "columns")
        for i in (1, 2, 3):
            go(i)
        self.until(9.8)
        self.say("The higher the weighting, the better the centers get,")
        self.until(13)
        self.say("but at 4,000, the shape predictions start to suffer.")
        go(4)
        self.until(19.6)
        self.say("Turn it up even more, and it gets less than half of the shapes correct.")
        go(5)
        self.until(24.6)
        self.say("So the centers can drown out the shape category, too, if the weighting is too high.")
        self.until(29.7)
        self.say("When you train from scratch, 64 and 512 times worked best: "
                 "about 1 pixel off, and practically every shape correct.")
        self.play(knob.animate.set_value(2), run_time=1)
        both = Drawn(lambda m: light(m, xs[3]), "#2a333e", 0, fill=1, z=-1)
        self.add(both)
        self.until(32, "512 times")
        self.play(*self.fade(1, both), run_time=0.3)
        self.until(36)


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
        self.say("So, what can we learn from this?")
        self.until(2.6)
        self.say("First of all, if your model has multiple outputs, "
                 "the weighting of your loss function is very important.")
        self.until(4, "multiple outputs")
        self.play(*map(FadeIn, any_model), run_time=0.4)
        self.until(9, "You see this", 0.6)
        self.play(*map(FadeOut, any_model), *self.fade(1, panel), run_time=0.4)
        self.say("You see this a lot in object detectors, which have to learn what something is, and where it is.")
        self.play(FadeIn(what), FadeIn(put(text("what", 48, NAME), 1.2, 2.4)), run_time=0.4)
        self.until(13.3, "where it is")
        self.play(*self.fade(1, box), FadeIn(put(text("where", 48, CENTER), 3.9, 2.4)), run_time=0.4)
        self.until(15.6)
        self.say("In the original YOLO paper, "
                 "the bounding box loss gets 5 times the weight of the classification loss.")
        self.until(17.2, "5 times")
        self.play(*(FadeIn(put(text(s, size, c), x, 0.4)) for s, size, c, x in (
            ("error  =", 38, INK, -0.2), ("5 ×", 58, INK, 1.6), ("box", 44, CENTER, 2.85),
            ("+", 40, INK, 3.65), ("class", 44, NAME, 4.6), ("+", 40, INK, 5.6), ("…", 40, INK, 6.15))),
            FadeIn(put(text("YOLO, Redmon et al., 2015", 26, MUTED), 2.7, -0.7)), run_time=0.5)
        self.until(22.8)


class Diagnosis(Story):
    """The card."""

    def construct(self) -> None:
        rim, lines = diagnosis("Your model is stuck, whatever you try.",
                               "Turn one part of the error off. Does the other get better?",
                               "Dig deeper into your loss functions, starting with the weighting.")
        self.add(rim)
        self.say("So if you're working on a model and it seems stuck,")
        self.play(*self.fade(1, rim), FadeIn(lines[0]), run_time=0.5)
        self.until(2.9)
        self.say("a good thing to check is the weighting of your loss function")
        self.until(5.7)
        self.say("before you try different architectures, more parameters, or more data.")
        self.until(9.8)
        self.say("Turn one part off, and see if the other one gets better.")
        self.play(FadeIn(lines[1]), run_time=0.5)
        self.until(12.9)
        self.say("If it does, then digging deeper into your loss functions is likely beneficial.")
        self.play(FadeIn(lines[2]), run_time=0.5)
        self.until(18)


class HollowNext(Story):
    """What this network can do now, and its own answer to a hollow shape."""

    def construct(self) -> None:
        y, side = 0.75, 4.8
        dots = Panel(misses(G["off"][1, -1].astype(float)), (-3.4, y), side)
        # an average case of 300 hollow circles, 96 to 128 px: 11.2 px off, and all 300 are called a triangle
        hollow = np.load(DATA / "12_hollow_ring.npz")
        ring, center, answer = hollow["picture"], hollow["center"], hollow["answer"]
        panel = Panel(ring, (3.4, y), side, tuple(center), 140)
        shown = [*marker(panel, answer, CENTER, 0.12), *cross(panel, center)]
        lines, tags = target(dots)
        self.add(dots, *lines, panel, *shown)
        self.say("Now, our network finds the centers to within about half a pixel,")
        self.play(*self.fade(1, dots, lines), *map(FadeIn, tags),
                  FadeIn(put(text(f"{G['off_average'][1, -1]:.2f} px off on average", 32, CENTER), -3.4, -2.25)),
                  run_time=0.5)
        self.until(4.3)
        self.say("but it has only ever been trained on solid shapes.")
        self.until(7.2)
        self.say("What happens if we use the model to predict centers on an image with a hollow shape?")
        self.play(*self.fade(1, panel), run_time=0.5)
        self.until(10.2, "The center is still", 0.7)
        self.play(*self.fade(1, shown),
                  FadeIn(put(text(f"{np.linalg.norm(answer - center):.1f} px off", 32, CENTER), 3.4, -2.25)),
                  FadeIn(put(text(f"and it says: {NAMES[int(hollow['says'])]}", 26, NAME), 3.4, -2.7)), run_time=0.5)
        self.until(11.4)
        self.say("The center is still in the same place. So why is it off?")
        self.until(15.4)
        self.say("We'll explore this in the next video.")
        self.until(18)


# in playing order
PARTS = (TwoThingsAtOnce, NameAndCenter, WatchItTrain, StillOff, UsualFixes, TwoParts,
         WhatFillsTheError, NameOff, Moving, HowMuch, Detectors, Diagnosis,
         HollowNext)
