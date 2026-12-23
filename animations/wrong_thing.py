"""Report 12: chasing the wrong thing. In progress: the first two parts.

A network that is stuck, the usual fixes that do not help, and what it is really graded on. Every image, answer
and curve here is real, written by ``export_wrong_thing.py``. See ``animations/README.md`` for how to render this.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
from manim import AnimationGroup, FadeIn, FadeOut, LaggedStart, ValueTracker, linear

from animations.plates import INK, MUTED, Drawn, Explainer, Panel, cross, marker, put, text
from animations.two_numbers import ADDS, COORDS

G = np.load(Path(__file__).parents[1] / "docs/reports/data/12_wrong_thing.npz")
POSITION, NAMING, QUIET = COORDS, ADDS, "#8d98a5"  # the two parts of the grade
NAMES = "rectangle", "circle", "triangle"
CLOSE = 44  # px across, in the close-ups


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


class StillOff(Explainer):
    """The network names every shape right, and misses every center by a bit."""

    def construct(self) -> None:
        side = 2.5
        places = [((i % 3 - 1) * 4.3, 2.55 - (i // 3) * 3.1) for i in range(6)]
        panels = [Panel(p, at, side, z=1) for p, at in zip(G["pictures"], places)]
        assert (G["named"] == G["kinds"]).all()
        self.add(*panels)
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, p)) for p in panels), lag_ratio=0.1, run_time=0.8))
        self.say("This network has two jobs. It names the shape,", parts={"names the shape": NAMING})
        words = [text(NAMES[n], 30, NAMING).move_to([x, y - side / 2 - 0.26, 0])
                 for n, (x, y) in zip(G["named"], places)]
        self.play(LaggedStart(*map(FadeIn, words), lag_ratio=0.2, run_time=1.2))
        self.hold(2.4)
        self.say("and it says where the center is.", parts={"where the center is": POSITION})
        dots = [d for p, a in zip(panels, G["answers"]) for d in marker(p, a, POSITION, 0.09)]
        self.add(*dots)
        self.play(*self.fade(1, dots), run_time=0.5)
        self.hold(2.7)
        self.say("Every name is right. But look closely at the centers.")
        self.play(*map(FadeOut, words), run_time=0.3)
        self.play(*(p.pose.animate.to(center=(*c, 0), width=CLOSE) for p, c in zip(panels, G["centers"])),
                  run_time=1.6)
        truth = [d for p, c in zip(panels, G["centers"]) for d in cross(p, c, 0.13, z=18, width=4)]
        self.add(*truth)
        self.play(*self.fade(1, truth), run_time=0.4)
        self.hold(2)
        off = np.linalg.norm(G["answers"] - G["centers"], axis=1)
        self.say(f"Every one of them is off. The typical miss is {G['stuck_miss'][-1]:.1f} px.",
                 parts={"off": POSITION})
        notes = [text(f"{v:.1f} px", 30, INK).move_to([x, y - side / 2 - 0.26, 0])
                 for v, (x, y) in zip(off, places)]
        self.play(*map(FadeIn, notes), run_time=0.4)
        self.hold(3.4)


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
               put(text("already 8.5 million parameters", 34, QUIET), 3.0, 1.2)]
        self.play(FadeIn(had[0]), run_time=0.4)
        self.hold(3)
        self.say("And it is already 86 times the size of the network that colors in.")
        self.play(FadeIn(had[1]), run_time=0.4)
        self.hold(3.4)
        self.say("So train it longer: 500 more rounds.")
        self.hold(3.2)


class NoBetter(Explainer):
    """The real curve of the typical miss, over the first training and 500 more rounds."""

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
        self.say("Its typical miss, over the whole training.")
        lines[0].shown.set_value(1)
        self.play(reach[0].animate(rate_func=linear).set_value(1), run_time=2.6)
        end = put(text(f"{first[-1]:.1f} px", 40, POSITION), xs[n] - 0.75, ys[n - 1] + 0.45)
        self.play(FadeIn(end), run_time=0.3)
        self.hold(1.2)
        self.say("Starting again with large steps throws it off at first.")
        lines[1].shown.set_value(1)
        self.play(FadeIn(names[1]), reach[1].animate(rate_func=linear).set_value(0.12), run_time=1.2)
        self.hold(2.4)
        self.say("Then it comes back, to exactly where it was.")
        self.play(reach[1].animate(rate_func=linear).set_value(1), run_time=2)
        self.play(FadeIn(put(text(f"{more[-1]:.1f} px", 40, INK), right - 0.55, ys[-1] + 0.45)), run_time=0.3)
        assert f"{first[-1]:.1f}" == f"{more[-1]:.1f}"
        self.hold(2.6)
        self.say("It is stuck. So maybe we are chasing the wrong thing.")
        self.hold(3.6)


class TheGrade(Explainer):
    """What training really looks at: one number, made of two parts."""

    def construct(self) -> None:
        self.say("Training makes one number smaller. Let us call it the grade.")
        total = put(text("the grade", 54, INK), 0, 2.3)
        self.play(FadeIn(total), run_time=0.5)
        self.hold(3.2)
        self.say("The grade is a sum of two parts, one for each job.")
        xs = -3.5, 3.5
        parts = [put(text("the position", 48, POSITION), xs[0], 0.7), put(text("+", 54, INK), 0, 0.7),
                 put(text("the name", 48, NAMING), xs[1], 0.7)]
        self.play(*map(FadeIn, parts), run_time=0.5)
        self.hold(3)
        self.say("For the position: how far off it is, squared, with the image 1 wide.", parts={"position": POSITION})
        example = 10
        cost = (example / 256) ** 2 / 2
        lines = [put(text(f"{example} px off", 34, INK), xs[0], -0.5),
                 put(text(f"costs {cost:.4f}", 40, POSITION), xs[0], -1.4)]
        self.play(*map(FadeIn, lines), run_time=0.5)
        self.hold(3.6)
        self.say("For the name: how far it is from being completely sure.", parts={"name": NAMING})
        lines = [put(text("99% sure", 34, INK), xs[1], -0.5),
                 put(text(f"costs {price(0.99):.4f}", 40, NAMING), xs[1], -1.4)]
        self.play(*map(FadeIn, lines), run_time=0.5)
        self.hold(3.8)


class SamePrice(Explainer):
    """How sure of the name costs as much as how large a miss."""

    def construct(self) -> None:
        sures: Sequence[tuple[str, float]] = (("90%", 0.9), ("99%", 0.99), ("99.9%", 0.999), ("99.99%", 0.9999))
        xs, scale = (-4.3, 0.2), 4.4 / same_miss(price(0.9))
        self.say("So compare. What costs the same?")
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
            self.play(*self.fade(1, strip), FadeIn(put(text(f"{miss:.0f} px", 44, INK), xs[1] + miss * scale + 0.9, y)),
                      run_time=0.4)
            self.hold(1.2)
        assert [round(same_miss(price(s))) for _, s in sures] == [118, 36, 11, 4]
        self.hold(3.4)


class WhoGetsTheGrade(Explainer):
    """How the two parts share the total, over the real training."""

    def construct(self) -> None:
        position, naming = (smooth(G[f"stuck_{k}"].astype(float)) for k in ("position", "naming"))
        share = naming / (naming + position)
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
        keys = [put(text("the name's share of the grade", 32, NAMING), -3.2, 2.85),
                put(text("the position's share", 32, POSITION), 3.4, 2.85)]
        self.add(*areas)
        self.say("Who fills the grade during the real training?")
        self.play(*map(FadeIn, [*ends, *keys]), run_time=0.4)
        self.hold(2.7)
        k = 300
        self.say(f"In the first {k} rounds, {100 * np.median(share[:k]):.0f}% of it is about the name.",
                 parts={"the name": NAMING})
        self.play(reach.animate(rate_func=linear).set_value(k / len(share)), run_time=1.8)
        self.hold(2.2)
        self.say("The name stays the larger part, until it is nearly perfect.")
        self.play(reach.animate(rate_func=linear).set_value(1), run_time=3)
        self.hold(1.4)
        self.say("Only at the very end do the two look balanced. That is the trap.")
        self.hold(4)


PARTS = (StillOff, UsualFixes, NoBetter, TheGrade, SamePrice, WhoGetsTheGrade)
