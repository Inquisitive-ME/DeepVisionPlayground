"""Report 12: chasing the wrong thing.

A network that is stuck, the usual fixes that do not help, and what its error really counts. Every image, answer
and curve here is real, written by ``export_wrong_thing.py``. See ``animations/README.md`` for how to render this.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from manim import AnimationGroup, FadeIn, FadeOut, LaggedStart, ValueTracker, always_redraw, linear

from animations.plates import INK, MUTED, Drawn, Examples, Explainer, Panel, cross, diagnosis, heat, marker, put, text
from animations.two_numbers import ADDS, COORDS, MAPS

DATA = Path(__file__).parents[1] / "docs/reports/data"
G = np.load(DATA / "12_wrong_thing.npz")
E = np.load(DATA / "openings.npz")
MANY = 1_500_000  # images in a training: 1,500 rounds of 1,000 new ones
POSITION, NAMING, QUIET = COORDS, ADDS, "#8d98a5"  # the two parts of the error
NAMES = "rectangle", "circle", "triangle"
CLOSE = 44  # px across, in the close-ups
MORE = 4096  # how many times more the position counts after the change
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


class TwoThingsAtOnce(Explainer):
    """The goal, and why the data is synthetic."""

    def construct(self) -> None:
        examples = Examples(self, E["pictures"], E["centers"], E["rounds"], E["stuck"], POSITION, MANY)
        self.say("Let's say we want to teach a computer two things at once: "
                 "what shape is in an image, and exactly where its center is.",
                 parts={"what shape": NAMING, "where its center is": POSITION})
        self.play(*self.fade(1, examples.panels[0]), run_time=0.5)
        self.hold(3)
        name = put(text(NAMES[E["kinds"][0]], 44, NAMING), 4.6, 0.4)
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


class NameAndCenter(Explainer):
    """What the network gets, and what it gives."""

    def construct(self) -> None:
        self.in_and_out(E["pictures"][0], colored("stuck"), E["stuck"][-1, 0], POSITION,
                        "So we build a neural network and train it.", "",
                        "For every image, it gives us a name, and two numbers: "
                        "how far across the center is, and how far down.", NAMES[E["kinds"][0]], NAMING)


class WatchItTrain(Explainer):
    """The network's answers to the same pictures, round after round."""

    def construct(self) -> None:
        Examples(self, E["pictures"], E["centers"], E["rounds"], E["stuck"], POSITION, MANY, drawn=True).train(5)
        self.say("And it works.")
        self.hold(2.8)


class StillOff(Explainer):
    """The network names every shape right, and misses every center by a bit."""

    def construct(self) -> None:
        side = 2.5
        places = [((i % 3 - 1) * 4.3, 2.55 - (i // 3) * 3.1) for i in range(6)]
        panels = [Panel(p, at, side, z=1) for p, at in zip(G["pictures"], places)]
        assert (G["named"] == G["kinds"]).all()
        dots = [d for p, a in zip(panels, G["answers"]) for d in marker(p, a, POSITION, 0.09)]
        self.add(*panels, *dots)
        self.say("Look at these.")
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, p)) for p in panels), lag_ratio=0.1, run_time=0.8))
        self.play(*self.fade(1, dots), run_time=0.4)
        self.hold(1.8)
        self.say("Every name is right.", parts={"name": NAMING})
        words = [text(NAMES[n], 30, NAMING).move_to([x, y - side / 2 - 0.26, 0])
                 for n, (x, y) in zip(G["named"], places)]
        self.play(LaggedStart(*map(FadeIn, words), lag_ratio=0.2, run_time=1.2))
        self.hold(2)
        self.say("But zoom in on the centers.", parts={"the centers": POSITION})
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
                 parts={"about three pixels on average": POSITION})
        notes = [text(f"{v:.1f} px", 30, INK).move_to([x, y - side / 2 - 0.26, 0])
                 for v, (x, y) in zip(off, places)]
        self.play(*map(FadeIn, notes), run_time=0.4)
        self.hold(4)
        self.say("On images this simple, that shouldn't happen.")
        self.hold(2.6)
        self.say("So why does it?")
        self.hold(2.4)
        self.pause()


class UsualFixes(Explainer):
    """More data, a bigger network, longer training: what it already had, and what 500 more rounds do."""

    def construct(self) -> None:
        self.say("What would you try?")
        ideas = [put(text(s, 40, INK), -3.4, y) for s, y in (("more images", 2.4), ("a bigger network", 1.2),
                                                             ("longer training", 0.0))]
        self.play(LaggedStart(*map(FadeIn, ideas), lag_ratio=0.5, run_time=1.6))
        self.hold(2)
        self.say("It never saw the same image twice, in 1,500 rounds of training.")
        had = [put(text("1.5 million, all different", 34, QUIET), 3.0, 2.4),
               put(text("already 8.5 million weights", 34, QUIET), 3.0, 1.2)]
        self.play(FadeIn(had[0]), run_time=0.4)
        self.hold(3)
        self.say("And it already has 8.5 million weights, to tell three shapes apart.")
        self.play(FadeIn(had[1]), run_time=0.4)
        self.hold(3.4)
        self.say("So train it longer: 500 more rounds.")
        self.hold(3.2)


class NoBetter(Explainer):
    """The real curve of the average miss, over the first training and 500 more rounds."""

    def construct(self) -> None:
        first, more = G["stuck_miss"].astype(float), G["mse_1_miss"].astype(float)
        left, right, low, high, top = -5.6, 6.3, -2.2, 3.1, 32.0
        rounds = np.arange(1, len(first) + len(more) + 1)
        xs = left + (right - left) * rounds / len(rounds)
        ys = low + (high - low) * np.clip(np.concatenate([first, more]), 0, top) / top
        n = len(first)
        reach = ValueTracker(0), ValueTracker(0)
        lines = [curve(xs[:n], ys[:n], reach[0], POSITION), curve(xs[n:], ys[n:], reach[1], INK)]
        axis = Drawn(lambda m: m.set_segments(np.array([[left, high, 0], [left, low, 0]]),
                                              np.array([[left, low, 0], [right, low, 0]])), QUIET, 2, shown=1)
        ticks = [text(f"{v} px", 24, MUTED).move_to([left - 0.55, low + (high - low) * v / top, 0])
                 for v in (0, 10, 20, 30)]
        names = [put(text(s, 26, MUTED), x, low - 0.45) for s, x in
                 (("1,500 rounds of training", (left + xs[n]) / 2), ("500 more", (xs[n] + right) / 2))]
        self.add(axis, *lines, *ticks, names[0])
        self.say("Its average miss, over the whole training.")
        lines[0].shown.set_value(1)
        self.play(reach[0].animate(rate_func=linear).set_value(1), run_time=2.6)
        end = put(text(f"{first[-1]:.1f} px", 40, POSITION), xs[n] - 0.75, ys[n - 1] + 0.45)
        self.play(FadeIn(end), run_time=0.3)
        self.hold(1.2)
        self.say("Starting again with large steps throws it off at first.")
        lines[1].shown.set_value(1)
        self.play(FadeIn(names[1]), reach[1].animate(rate_func=linear).set_value(0.12), run_time=1.2)
        self.hold(2.4)
        self.say("Then it comes back, to where it was.")
        self.play(reach[1].animate(rate_func=linear).set_value(1), run_time=2)
        self.play(FadeIn(put(text(f"{more[-1]:.1f} px", 40, INK), right - 0.55, ys[-1] + 0.45)), run_time=0.3)
        assert f"{first[-1]:.1f}" == f"{more[-1]:.1f}"
        self.hold(2.6)
        self.say("It is stuck. So maybe we are chasing the wrong thing.")
        self.hold(3.6)


class TheErrorFunction(Explainer):
    """What training really looks at: one number, made of two parts."""

    def construct(self) -> None:
        self.say("Training makes one number smaller: the error.")
        total = put(text("the error", 54, INK), 0, 2.3)
        self.play(FadeIn(total), run_time=0.5)
        self.hold(3.2)
        self.say("How it is calculated is called the error function, or loss.")
        self.hold(3.6)
        self.say("Ours adds up two parts, one for each job.")
        xs = -3.5, 3.5
        parts = [put(text("the position", 48, POSITION), xs[0], 0.7), put(text("+", 54, INK), 0, 0.7),
                 put(text("the name", 48, NAMING), xs[1], 0.7)]
        self.play(*map(FadeIn, parts), run_time=0.5)
        self.hold(3)
        self.say("For the position: the miss, squared, with the image 1 wide.", parts={"position": POSITION})
        example = 10
        cost = (example / 256) ** 2 / 2
        lines = [put(text(f"{example} px off", 34, INK), xs[0], -0.5),
                 put(text(f"adds {cost:.4f}", 40, POSITION), xs[0], -1.4)]
        self.play(*map(FadeIn, lines), run_time=0.5)
        self.hold(3.6)
        self.say("For the name: how far it is from being completely sure.", parts={"name": NAMING})
        lines = [put(text("99% sure", 34, INK), xs[1], -0.5),
                 put(text(f"adds {price(0.99):.4f}", 40, NAMING), xs[1], -1.4)]
        self.play(*map(FadeIn, lines), run_time=0.5)
        self.hold(3.8)


class SamePrice(Explainer):
    """How sure of the name costs as much as how large a miss."""

    def construct(self) -> None:
        sures: Sequence[tuple[str, float]] = (("90%", 0.9), ("99%", 0.99), ("99.9%", 0.999), ("99.99%", 0.9999))
        xs, scale = (-4.3, 0.2), 4.4 / same_miss(price(0.9))
        self.say("So compare. What adds the same amount to the error?")
        heads = [put(text("this sure of the name", 30, NAMING), xs[0], 2.75),
                 put(text("costs as much as a miss of", 30, POSITION), 3.0, 2.75)]
        self.play(*map(FadeIn, heads), run_time=0.4)
        self.hold(2.8)
        for i, (name, sure) in enumerate(sures):
            y, miss = 1.7 - i * 1.2, same_miss(price(sure))

            def bar(m: Any, y: float = y, miss: float = miss) -> None:
                a, b = xs[1], xs[1] + max(miss * scale, 0.03)
                m.set_loop(np.array([[a, y + 0.45, 0], [b, y + 0.45, 0], [b, y - 0.05, 0], [a, y - 0.05, 0]]))
            strip = Drawn(bar, POSITION, 0, fill=1)
            self.add(strip)
            if i == 1:
                self.say("From 99% to 99.9% sure is worth as much as from 36 px to 11 px.",
                         parts={"99% to 99.9% sure": NAMING, "36 px to 11 px": POSITION})
            if i == 3:
                self.say("At 99.99% sure, the last bit of doubt costs as much as 4 px.",
                         parts={"99.99% sure": NAMING, "4 px": POSITION})
            self.play(FadeIn(put(text(name, 48, NAMING), xs[0], y)), run_time=0.3)
            self.play(*self.fade(1, strip), FadeIn(put(text(f"{miss:.0f} px", 44, INK), xs[1] + miss * scale + 1.0, y)),
                      run_time=0.4)
            self.hold(1.2)
        assert [round(same_miss(price(s))) for _, s in sures] == [118, 36, 11, 4]
        self.hold(3.4)


class WhatFillsTheError(Explainer):
    """How the two parts share the total, over the real training."""

    def construct(self) -> None:
        position, naming = (smooth(G[f"stuck_{k}"].astype(float)) for k in ("position", "naming"))
        share = naming / (naming + position)
        naming_share = G["stuck_naming"].astype(float) / (G["stuck_naming"] + G["stuck_position"])
        left, right, low, high = -6.0, 6.0, -1.9, 2.5
        xs = left + (right - left) * np.arange(len(share)) / (len(share) - 1)
        middle = low + (high - low) * (1 - share)  # position below, naming above
        reach = ValueTracker(0)

        def area(m: Any, above: bool) -> None:
            k = max(2, round(reach.get_value() * len(xs)))
            edge = np.full(k, high if above else low)
            m.set_loop(np.concatenate([np.stack([xs[:k], middle[:k], 0 * xs[:k]], axis=1),
                                       np.stack([xs[:k], edge, 0 * xs[:k]], axis=1)[::-1]]))
        areas = [Drawn(lambda m: area(m, True), NAMING, 0, fill=1, z=2, shown=1),
                 Drawn(lambda m: area(m, False), POSITION, 0, fill=1, z=3, shown=1)]
        ends = [put(text("round 1", 24, MUTED), left + 0.45, low - 0.42),
                put(text("round 1,500", 24, MUTED), right - 0.7, low - 0.42)]
        keys = [put(text("the name's share of the error", 32, NAMING), -3.2, 2.85),
                put(text("the position's share", 32, POSITION), 3.4, 2.85)]
        self.add(*areas)
        self.say("What fills the error during the real training?")
        self.play(*map(FadeIn, [*ends, *keys]), run_time=0.4)
        self.hold(2.7)
        k = 300
        self.say(f"In the first {k} rounds, {100 * np.median(share[:k]):.0f}% of it is about the name.",
                 parts={"the name": NAMING})
        self.play(reach.animate(rate_func=linear).set_value(k / len(share)), run_time=1.8)
        self.hold(2.2)
        self.say("The name stays the larger part, round after round.")
        self.play(reach.animate(rate_func=linear).set_value(1), run_time=3)
        self.hold(1.4)
        last = 100 * np.median(1 - naming_share[-50:])
        assert 30 < last < 40
        self.say("Only near the end does the position's share grow to about a third.",
                 parts={"the position's share": POSITION})
        self.hold(4)
        self.say("So if you only check at the end, nothing looks badly wrong.")
        self.hold(4)


class SharedWeights(Explainer):
    """Why the balance matters: training one job moves the other."""

    def construct(self) -> None:
        steps, miss = G["names_only"].T.astype(float)
        left, right, low, high, top = -4.6, 5.6, -2.0, 3.0, 10.0
        self.say("Does that matter? Both jobs share the same weights.")
        axis = Drawn(lambda m: m.set_segments(np.array([[left, high, 0], [left, low, 0]]),
                                              np.array([[left, low, 0], [right, low, 0]])), QUIET, 2)
        ticks = [text(f"{v} px", 24, MUTED).move_to([left - 0.55, low + (high - low) * v / top, 0])
                 for v in (0, 5, 10)]
        self.add(axis)
        self.play(*self.fade(1, axis), *map(FadeIn, ticks), run_time=0.4)
        self.hold(2.8)
        self.say(f"So we trained the network on names only, for {steps[-1]:.0f} small steps.",
                 parts={"names only": NAMING})
        reach = ValueTracker(0)
        line = curve(left + (right - left) * steps / steps[-1], low + (high - low) * miss / top, reach, POSITION, 6)
        line.shown.set_value(1)
        self.add(line)
        start = put(text(f"{miss[0]:.1f} px", 40, POSITION), left + 0.95, low + (high - low) * miss[0] / top - 0.55)
        self.play(FadeIn(start), run_time=0.3)
        self.hold(1)
        self.play(reach.animate(rate_func=linear).set_value(1), run_time=2.4)
        end = put(text(f"{miss[-1]:.1f} px", 40, POSITION), right - 0.6, low + (high - low) * miss[-1] / top + 0.35)
        self.play(FadeIn(end), run_time=0.3)
        self.hold(1.4)
        self.say("Learning names shakes the centers.", parts={"shakes the centers": POSITION})
        self.hold(3.4)


class OneNumber(Explainer):
    """The change: the position counts more. And what costs the same afterwards."""

    def construct(self) -> None:
        self.say("So change one number: let the position count 4,096 times more.",
                 parts={"4,096 times more": POSITION})
        formula = [put(text("the error", 40, INK), -4.6, 2.75), put(text("=", 40, INK), -2.75, 2.75),
                   put(text("4,096 ×", 46, INK), -1.2, 2.75), put(text("the position", 40, POSITION), 1.6, 2.75),
                   put(text("+", 40, INK), 3.6, 2.75), put(text("the name", 40, NAMING), 5.2, 2.75)]
        self.play(*map(FadeIn, [formula[0], formula[1], *formula[3:]]), run_time=0.4)
        self.hold(0.8)
        self.play(FadeIn(formula[2]), run_time=0.5)
        self.hold(2.2)
        self.say("That is the same as measuring in steps of 4 px, not in whole images.")
        assert MORE == (256 / 4) ** 2
        self.hold(3.4)
        self.say("Now compare again. What costs the same?")
        heads = [put(text(s, 28, c), x, 1.75) for s, c, x in
                 (("this sure of the name", NAMING, -4.3), ("cost as much as", MUTED, 0.6),
                  ("now costs as much as", POSITION, 4.7))]
        self.play(*map(FadeIn, heads), run_time=0.4)
        self.hold(1)
        for i, (name, sure) in enumerate((("90%", 0.9), ("99%", 0.99), ("99.9%", 0.999), ("99.99%", 0.9999))):
            y, before = 0.85 - i * 0.95, same_miss(price(sure))
            now = before / np.sqrt(MORE)
            row = [put(text(name, 44, NAMING), -4.3, y), put(text(f"{before:.0f} px", 40, QUIET), 0.6, y),
                   put(text(f"{now:.{1 if now > 1 else 2}f} px", 48, POSITION), 4.7, y)]
            self.play(LaggedStart(*map(FadeIn, row), lag_ratio=0.3, run_time=0.6))
            self.hold(0.4)
        self.hold(1.6)
        self.say("Being off by a pixel finally costs something.", parts={"finally costs something": POSITION})
        self.hold(3.6)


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


class Moving(Explainer):
    """The same stuck network, trained on with the old and with the new error function: every answer to 500 images."""

    def construct(self) -> None:
        rounds, off, average = G["rounds"], G["off"].astype(float), G["off_average"].astype(float)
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
        turn = np.linspace(0, 2 * np.pi, 97)
        ring = side / 2 / REACH * np.stack([np.cos(turn), np.sin(turn), 0 * turn], axis=1)
        rings = [Drawn(lambda m, x=x, r=r: m.set_points_as_corners(np.array([x, y, 0]) + r * ring), "#5d6875", 1.5, z=5)
                 for x in xs for r in (5, 10)]
        truths = [c for p in panels for c in cross(p, (320, 320), 0.13, width=3)]
        tags = [text(f"{r} px", 20, INK).move_to([x, y - side / 2 / REACH * r - 0.16, 0]).set_z_index(22)
                for x in xs for r in (5, 10)]
        titles = [put(text(s, 32, c), x, y + side / 2 + 0.18)
                  for s, c, x in (("the old error function", INK, xs[0]),
                                  ("the new one: position × 4,096", POSITION, xs[1]))]

        def number(k: int) -> Any:
            return put(text(f"{between(average[k]):.1f} px off on average", 32, POSITION), xs[k], y - side / 2 - 0.45)
        numbers = [always_redraw(lambda k=k: number(k)) for k in (0, 1)]
        clock = always_redraw(lambda: put(text(f"round {between(rounds.astype(float)):.0f}", 30, INK), 0, -2.75))
        self.add(*panels, *rings, *truths)
        self.say("Every dot is one image: where the answer lands around the true center.")
        self.play(*self.fade(1, panels, rings, truths), *map(FadeIn, [*tags, *titles]), run_time=0.6)
        self.add(*numbers, clock)
        self.hold(3.4)
        self.say("We train the stuck network on. Both start with large steps, and fly apart.")
        now.add_updater(move)
        self.add(now)
        self.play(now.animate(rate_func=linear).set_value(1), run_time=1.2)
        self.hold(2.6)
        self.say("Then both come back.")
        self.play(now.animate(rate_func=linear).set_value(min(20, len(rounds) - 1)), run_time=4)
        self.say("With the old error function, they stop where they were. With the new one, they do not.")
        self.play(now.animate(rate_func=linear).set_value(len(rounds) - 1), run_time=7)
        now.clear_updaters()
        self.hold(3.6)


class IsItTheBalance(Explainer):
    """Four more trainings of the same stuck network, each to rule something out."""

    def construct(self) -> None:
        def end(name: str) -> float:
            return float(G[f"{name}_miss"][-1])
        self.say("But why did it help? Each answer needs its own test.")
        heads = [put(text("what we changed", 26, MUTED), -3.7, 2.95),
                 put(text("average miss after 500 rounds", 26, MUTED), 3.4, 2.95)]
        self.play(*map(FadeIn, heads), run_time=0.4)
        self.hold(2.8)
        scale = 3.9 / end("mse_1")
        rows: Sequence[tuple[str, str, str, dict[str, str]]] = (
            ("mse_1", "nothing: the old error function", "", {}),
            ("mse_cells_1", "position × 4,096", "", {}),
            ("mse_cells_4096", "position and name × 4,096",
             "Is it just larger numbers? Then making both larger must help, too.", {"both larger": INK}),
            ("l1_1", "plain distance, not squared",
             "Was squaring the problem? With plain distance, it comes unstuck, too.", {"plain distance": POSITION}),
            ("mse_0", "the old one, without the name",
             "But so does the old squared error, once the name does not count.", {"the name does not count": NAMING}))
        for i, (name, label, caption, parts) in enumerate(rows):
            y = 2.05 - i * 0.98
            if caption:
                self.say(caption, parts=parts)
                self.hold(1)
            value = end(name)

            def bar(m: Any, y: float = y, value: float = value) -> None:
                a, b = 0.7, 0.7 + max(value * scale, 0.03)
                m.set_loop(np.array([[a, y + 0.42, 0], [b, y + 0.42, 0], [b, y - 0.08, 0], [a, y - 0.08, 0]]))
            strip = Drawn(bar, QUIET if value > 2 else POSITION, 0, fill=1)
            self.add(strip)
            self.play(FadeIn(put(text(label, 29, INK), -3.7, y)), run_time=0.3)
            self.play(*self.fade(1, strip), FadeIn(put(text(f"{value:.1f} px", 38, INK if value > 2 else POSITION),
                                                       0.7 + value * scale + 0.85, y)), run_time=0.5)
            self.hold(2.6 if caption else 1.2)
        note = "one training each, from the same stuck network, tested on 1,000 other images than the dots"
        self.play(FadeIn(put(text(note, 22, MUTED), 0, -2.82)), run_time=0.3)
        self.say("So it was neither large numbers nor squaring. It was the balance.", parts={"the balance": NAMING})
        self.hold(4)


class NotFree(Explainer):
    """What the change costs: names on the smallest shapes."""

    def construct(self) -> None:
        rows = json.loads((DATA / "12_unstuck.json").read_text())
        right = {r["run"]: 100 * r["by_size"]["20-40"]["accuracy"] for r in rows}
        self.say("Is it free? Not quite. Names on the smallest shapes:", parts={"Names": NAMING})
        shown = (("the old error function", "unstuck_mse_s1", 2.0), ("position × 4,096", "unstuck_mse_cells_s1", 0.7),
                 ("without the name", "unstuck_mse_noname_s1", -0.6))
        for i, (label, run, y) in enumerate(shown):
            if i == 2:
                self.say("Without the name in the error, it forgets them. A third is pure guessing.")
            self.play(FadeIn(put(text(label, 36, INK), -2.9, y)),
                      FadeIn(put(text(f"{right[run]:.1f}% right", 46, NAMING), 3.0, y)), run_time=0.5)
            self.hold(1.6 if i < 1 else 3)
        self.hold(1)


class LookBehindTheError(Explainer):
    """What to take away."""

    def construct(self) -> None:
        lines = (("Endless images, a big network, more rounds: still stuck.", INK, 1.4),
                 ("And at the end, the error did not even look suspicious.", INK, 0.2))
        self.say("Before you chase more data, look at what the error function counts.")
        for i, (line, color, y) in enumerate(lines):
            self.play(FadeIn(put(text(line, 38, color), 0, y)), run_time=0.5)
            self.hold(2.4)


class Diagnosis(Explainer):
    """The card, and the question the next video opens with."""

    def construct(self) -> None:
        rim, lines = diagnosis("Your model is stuck, whatever you try.",
                               "Switch one part of the error off. Does the other get better?",
                               "Change the balance between the parts.")
        self.add(rim)
        self.say("So if your model is stuck, whatever you try,")
        self.play(*self.fade(1, rim), FadeIn(lines[0]), run_time=0.5)
        self.hold(2.8)
        self.say("switch one part of its error off, and see if the other part gets better.")
        self.play(FadeIn(lines[1]), run_time=0.5)
        self.hold(3.4)
        self.play(FadeIn(lines[2]), run_time=0.5)
        self.hold(3.4)
        self.say("But why 8.5 million weights, just to find the middle of a circle?")
        self.hold(4)


# in playing order; the sweep of how much the position counts belongs after IsItTheBalance, and is still to come
PARTS = (TwoThingsAtOnce, NameAndCenter, WatchItTrain, StillOff, UsualFixes, NoBetter, TheErrorFunction, SamePrice,
         WhatFillsTheError, SharedWeights, OneNumber, Moving, IsItTheBalance, NotFree, LookBehindTheError, Diagnosis)
