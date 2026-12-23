"""Report 9: training on the same images again and again, or on new ones every time.

Every image and answer here is real, written by ``export_fixed_vs_unlimited.py``; the scores come from the
report's data files. See ``animations/README.md`` for how to render this.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from manim import FadeIn, FadeOut, LaggedStart, ValueTracker, VGroup, always_redraw, linear, smooth

from animations.plates import INK, MUTED, Drawn, Explainer, Panel, cross, marker, put, text

DATA = Path(__file__).parents[1] / "docs/reports/data"
D = np.load(DATA / "09_answers.npz")
SCORES = json.loads((DATA / "09_fixed_vs_unlimited.json").read_text())
CURVES = {r["run"]: r for r in json.loads((DATA / "09_learning_curves.json").read_text())}  # averages of 5 rounds
OLD, NEW = "#5aa9e6", "#f47230"  # images a model trained on, and new ones, as in the report's figure
ANSWER, WRONG = "#ffd84d", "#ff6b6b"
SETS = (100, 1000, 3000, 10000, 100000, 0)  # different training images; 0 is unlimited
NAMES = [str(n) for n in D["shape_names"]]
ACROSS = 160  # px of an image shown in the close-ups


def scores(images: int, key: str, kind: str) -> np.ndarray:
    """The three runs trained on this many images, tested on the images they ``trained_on`` or on ``new`` ones."""
    found = [r for r in SCORES if r["run"].startswith(f"fixed_joint_n{images}_s")]
    assert len(found) == 3
    return np.array([r["memorization"][kind][key] for r in found])


def rounded(values: np.ndarray, digits: int = 0) -> str:
    """The range of these values, or one number if it is the same to this many digits."""
    low, high = f"{values.min():.{digits}f}", f"{values.max():.{digits}f}"
    return low if low == high else f"{low} to {high}".replace("100.0", "100")


def typical_miss(images: int, kind: str) -> str:
    """The median miss in px, over three trainings, with as many digits as it takes to tell them apart from 0."""
    miss = scores(images, "median_px", kind)
    return rounded(miss, 3 if miss.max() < 0.01 else 1 if miss.max() < 5 else 0)


def share_named(images: int, kind: str) -> str:
    named = 100 * scores(images, "accuracy", kind)
    return rounded(named, 1 if named.min() > 99 else 0) + "%"


def close_up(kind: str, i: int, at: tuple[float, float], side: float) -> Panel:
    middle = np.clip(D[f"{kind}_centers"][i], ACROSS / 2, 256 - ACROSS / 2).tolist()
    return Panel(D[f"{kind}_pictures"][i], at, side, middle, ACROSS)


def verdict(kind: str, i: int, images: int, x: float, y: float, size: float = 30) -> Any:
    """What the model trained on this many images calls the shape: yellow if right, red if wrong."""
    name = D[f"{kind}_names_{images}"][i]
    return put(text(NAMES[name], size, ANSWER if name == D[f"{kind}_shapes"][i] else WRONG), x, y)


class TwoTrainings(Explainer):
    """The same 1,000 images again and again, or 1,000 new ones in every round."""

    def construct(self) -> None:
        wide, y, xs = 40 * 22 * 8 / 1080, 0.95, (-3.5, 3.5)  # one pixel of the wall is one on screen
        tall = wide * 25 / 40
        close = D["set_close"]
        rows, cols = close.shape[:2]
        # start on a few images, and end on all of them
        fixed = Panel(close, (0, 0.55), 14.4, (cols * 0.5, rows * 0.5), cols / 6)
        self.add(fixed)
        self.show(fixed, run_time=0.5)
        self.say("These are images for training a small network.")
        self.hold(1.6)
        self.play(fixed.pose.animate(rate_func=smooth).to(plain=(0, y - 0.35, 9.6), center=(cols / 2, rows / 2, 0),
                                                          width=cols), run_time=1.2)
        self.hold(0.7)
        self.say("One training shows it the same 1,000, again and again.", parts={"the same 1,000": OLD})
        far = Panel(D["set"], (0, y - 0.35), 9.6, shown=1)
        self.add(far)
        self.remove(fixed)
        self.play(far.pose.animate.to(plain=(xs[0], y, wide)), run_time=0.4)
        self.hold(0.4)

        epoch, slow = ValueTracker(1), 7  # rounds before this one are slow enough to follow
        shown_epochs, walls = D["shown_epochs"], D["shown"]
        size = walls.shape[1] // 25

        def now() -> int:
            return int(np.clip(epoch.get_value() + 1e-6, 1, 500))

        def row() -> int:
            """The row of the wall that is being shown right now."""
            return int((epoch.get_value() + 1e-6) % 1 * 25)
        fresh = Panel(walls[0], (xs[1], y), wide)

        def refill(_: Any) -> None:
            """New images replace the old ones row by row while a round goes by."""
            k = int(np.searchsorted(shown_epochs, now(), side="right")) - 1
            fresh.cells = walls[k]
            if now() < slow and k + 1 < len(walls):
                fresh.cells = np.concatenate([walls[k + 1][:row() * size], walls[k][row() * size:]])

        def sweep(panel: Panel) -> Drawn:
            def draw(m: Drawn) -> None:
                if not 1 < epoch.get_value() < slow:
                    m.clear_points()
                    return
                (x, middle, side), _, _ = panel.pose.points
                h = tall / 25
                a, b, top = x - side / 2, x + side / 2, middle + tall / 2 - row() * h
                m.set_loop(np.array([[a, top, 0], [b, top, 0], [b, top - h, 0], [a, top - h, 0]]))
            return Drawn(draw, INK, 3, z=5, shown=1)

        def count(x: float, words: Any, color: str) -> Any:
            return always_redraw(lambda: put(text(words(now()), 33, color), x, -1.8))
        left = count(xs[0], lambda n: f"each one shown {n} time{'s' * (n > 1)}", OLD)
        heads = [put(text(s, 27, MUTED), x, 3.2) for s, x in (("1,000 different images", xs[0]),
                                                              ("new images in every round", xs[1]))]
        self.play(FadeIn(heads[0]), run_time=0.3)
        self.add(left, sweep(far))
        self.play(epoch.animate.set_value(4), run_time=2.7, rate_func=linear)
        self.say("The other one gets new images every time.", parts={"new images": NEW})
        right = count(xs[1], lambda n: f"{n * 1000:,} so far, each shown once", NEW)
        total = always_redraw(lambda: put(text(f"images shown to each: {now() * 1000:,}", 27, INK), 0, -2.55))
        self.add(fresh)
        self.play(*self.fade(1, fresh, run_time=0.13), FadeIn(heads[1]), run_time=0.4)
        epoch.add_updater(refill)
        self.add(epoch, sweep(fresh), right, total)
        self.play(epoch.animate.set_value(slow), run_time=3, rate_func=linear)
        self.play(epoch.animate(rate_func=lambda t: (70 ** t - 1) / 69).set_value(500), run_time=2.4)
        for m in (epoch, left, right, total):
            m.clear_updaters()
        self.say("In the end, both were shown 500,000 images.")
        self.hold(3)


class OldAndNew(Explainer):
    """The model trained on the fixed set, on images from that set and on new ones; then the other model."""

    def construct(self) -> None:
        side, xs, rows, first = 2.72, (-0.55, 2.55, 5.65), (2.28, -0.98), 0.65
        far = Panel(D["set"], (0, 0.6), 9.6, shown=1)
        size = D["set"].shape[1] / 40
        self.add(far)
        old = [close_up("old", i, (x, first), side) for i, x in enumerate(xs)]
        homes = [p.pose.points.copy() for p in old]
        spots = []
        for p, i in zip(old, D["old_index"]):  # start as one image on the wall
            spot = far.spot((i % 40 + 0.5) * size, (i // 40 + 0.5) * size)
            p.pose.to(plain=(spot[0], spot[1], 9.6 / 40), center=(128, 128, 0), width=256)
            p.shown.set_value(1)
            p.set_z_index(3)
            spots.append(p.frame(INK, 4, z=4))
        self.add(*old, *spots)
        self.say("Three images it was trained on, from the set of 1,000.", parts={"trained on": OLD})
        self.show(spots, run_time=0.4)
        self.hold(1.6)

        def card(y: float, title: str, color: str, images: int, kind: str) -> list[Any]:
            """How a model does on one kind of image, over its three trainings."""
            return [put(text(title, 26, color), -4.6, y + 0.9),
                    put(text(f"{typical_miss(images, kind)} px off", 44, INK), -4.6, y + 0.1),
                    put(text(f"{share_named(images, kind)} named correctly", 25, INK), -4.6, y - 0.5),
                    put(text("typical, over three trainings", 21, MUTED), -4.6, y - 1.0)]

        def points(kind: str, i: int, panel: Panel) -> tuple[list[Drawn], ValueTracker]:
            """A model's dot, which can slide from the answer of one model to that of the other."""
            a, b, t = D[f"{kind}_points_1000"][i], D[f"{kind}_points_0"][i], ValueTracker(0)
            return marker(panel, lambda: a + (b - a) * t.get_value(), ANSWER, 0.1), t
        self.play(*(p.pose.animate.set(points=home) for p, home in zip(old, homes)),
                  *self.fade(0, far, spots, run_time=0.13), run_time=0.9)
        truths = [cross(p, D["old_centers"][i], 0.1, z=30, width=3) for i, p in enumerate(old)]
        dots = [points("old", i, p)[0] for i, p in enumerate(old)]
        self.add(*(m for group in (*dots, *truths) for m in group))
        words = [*(verdict("old", i, 1000, x, first - side / 2 - 0.32) for i, x in enumerate(xs)),
                 *card(first, "images it trained on", OLD, 1000, "trained_on")]
        self.say("It knows them by heart.")
        self.play(*self.fade(1, dots, truths), *map(FadeIn, words), run_time=0.6)
        self.hold(2.8)

        new = [close_up("new", i, (x, rows[1]), side) for i, x in enumerate(xs)]
        new_truths = [cross(p, D["new_centers"][i], 0.1, z=30, width=3) for i, p in enumerate(new)]
        moving = [points("new", i, p) for i, p in enumerate(new)]
        self.add(*new, *(m for group in (*(d for d, _ in moving), *new_truths) for m in group))
        self.say("Here are three it has never seen.", parts={"never seen": NEW})
        up = rows[0] - first
        self.play(*(p.pose.animate.to(plain=(x, rows[0], side)) for p, x in zip(old, xs)),
                  *(w.animate.shift([0, up, 0]) for w in words), run_time=0.6)
        self.play(LaggedStart(*(self.fade(1, p)[0] for p in new), lag_ratio=0.2, run_time=0.6))
        self.hold(0.5)
        lost = [verdict("new", i, 1000, x, rows[1] - side / 2 - 0.32) for i, x in enumerate(xs)]
        result = card(rows[1], "new images", NEW, 1000, "new")
        self.play(*self.fade(1, [d for d, _ in moving], new_truths), *map(FadeIn, [*lost, *result]), run_time=0.6)
        self.hold(1.6)
        self.say("Off the center, and the names are little more than guesses.")
        self.hold(3.4)

        self.say("The training with unlimited images gets the same three right.", parts={"unlimited images": NEW})
        found = [verdict("new", i, 0, x, rows[1] - side / 2 - 0.32) for i, x in enumerate(xs)]
        better = card(rows[1], "new images, other training", NEW, 0, "new")
        self.play(*(t.animate.set_value(1) for _, t in moving), *map(FadeOut, [*lost, *result]),
                  *self.fade(0.25, old, dots, truths), *(w.animate.set_opacity(0.25) for w in words), run_time=0.7)
        self.play(*map(FadeIn, [*found, *better]), run_time=0.4)
        self.hold(3)


class LearnsThenForgets(Explainer):
    """The error on old and new images while the model trains, next to its real answers at each moment."""

    def construct(self) -> None:
        epochs, last = D["epochs"], 500
        now = ValueTracker(1)
        side, xs, rows = 2.5, (-5.6, -2.95), (2.16, -1.24)
        left, right, low, high, top = 0.1, 6.6, -2.0, 2.75, 16  # the chart: its edges on screen, and its px at the top

        def at(values: np.ndarray) -> Any:
            """A value saved at some epochs, at this moment, sliding between them."""
            k = np.interp(now.get_value(), epochs, np.arange(len(epochs)))
            i = min(int(k), len(epochs) - 2)
            return values[i] + (values[i + 1] - values[i]) * (k - i)

        def latest(values: np.ndarray) -> Any:
            return values[np.searchsorted(epochs, now.get_value() + 1e-6, side="right") - 1]
        shown: list[Any] = []
        labels: list[Any] = []
        for kind, title, color, y in (("old", "images it trains on", OLD, rows[0]),
                                      ("new", "new images", NEW, rows[1])):
            labels.append(put(text(title, 26, color), sum(xs) / 2, y + side / 2 + 0.13))
            for i, x in enumerate(xs):
                panel = close_up(f"then_{kind}", i, (x, y), side)
                points = D[f"then_{kind}_points"][:, i]
                shown += [panel, *marker(panel, lambda points=points: at(points), ANSWER, 0.1),
                          *cross(panel, D[f"then_{kind}_centers"][i], 0.1, z=30, width=3)]

                def name(kind: str = kind, i: int = i, x: float = x, y: float = y) -> Any:
                    called = latest(D[f"then_{kind}_names"][:, i])
                    return put(text(NAMES[called], 25, ANSWER if called == D[f"then_{kind}_shapes"][i] else WRONG), x,
                               y - side / 2 - 0.3)
                labels.append(always_redraw(name))

        def reach() -> float:
            """The last round on the chart's axis, which grows as training goes on."""
            return max(30.0, min(now.get_value() * 1.08, last))

        def place(epoch: Any, px: Any) -> np.ndarray:
            epoch, px = np.broadcast_arrays(np.asarray(epoch, float), np.asarray(px, float))
            return np.stack([left + epoch / reach() * (right - left), low + np.minimum(px, top) / top * (high - low),
                             0 * epoch], axis=-1)

        def curve(values: np.ndarray, until: Any) -> Any:
            """The line up to this round, from where it first comes down into the chart."""
            enters = np.interp(-top, -values[:12], epochs[:12])

            def draw(m: Drawn) -> None:
                if until() <= enters:
                    m.clear_points()
                    return
                past = np.unique([enters, *epochs[(epochs > enters) & (epochs < until())], until()])
                m.set_points_as_corners(place(past, np.interp(past, epochs, values)))
            return draw
        ticks = np.array([0, 5, 10, 15])
        rules = Drawn(lambda m: m.set_segments(place(0, ticks), place(reach(), ticks)), "#2b343e", 1.5)
        scale = [text(f"{t}", 22, MUTED).move_to([left - 0.3, low + t / top * (high - low), 0]) for t in ticks]
        scale += [put(text("typical miss, px", 24, MUTED), left + 0.7, high + 0.35),
                  put(text("rounds of 1,000 images", 24, MUTED), (left + right) / 2, low - 0.75)]

        def steps() -> Any:
            step = 10 if reach() < 60 else 50 if reach() < 260 else 100
            return VGroup(*(text(f"{e}", 22, MUTED).move_to(place(e, 0) + [0, -0.27, 0])
                            for e in range(step, int(reach()) + 1, step)))
        axis = always_redraw(steps)
        lines = [Drawn(curve(D[f"median_{k}"], now.get_value), color, 5, z=5 + i)
                 for i, (k, color) in enumerate((("old", OLD), ("val", NEW)))]

        def tip(k: str, color: str) -> Any:
            """The value at the end of a line, above it, or below it while the other line is close above."""
            px = at(D[f"median_{k}"])
            up = -0.32 if k == "old" and px > 2 else 0.4
            return text(f"{px:.1f}", 30, color).move_to(place(now.get_value(), px) + [-0.1, up, 0]).set_z_index(8)
        tips = [always_redraw(lambda k=k, color=color: tip(k, color)) for k, color in (("old", OLD), ("val", NEW))]
        clock = always_redraw(lambda: put(text(f"round {int(now.get_value() + 1e-6)}", 40, INK), 5.2, high + 0.28))
        self.add(*shown, rules, *lines)
        self.play(*self.fade(1, shown, rules), *map(FadeIn, [*labels, *scale, axis, clock]), run_time=0.6)
        # when it does best on new images, going by averages of 5 rounds: a single round can be lucky
        smooth_curve = CURVES["fixed_joint_n1000_s1"]
        best = min(smooth_curve["single/median_center_px"])
        turn = smooth_curve["epoch"][smooth_curve["single/median_center_px"].index(best)]

        def level(m: Drawn) -> None:
            """A dashed line at its best result, from there to now."""
            a, b = place([turn, max(now.get_value(), turn)], best)
            starts = np.arange(a[0], b[0], 0.22)
            if not len(starts):
                m.clear_points()
                return
            m.set_segments(np.stack([starts, 0 * starts + a[1], 0 * starts], 1),
                           np.stack([np.minimum(starts + 0.12, b[0]), 0 * starts + a[1], 0 * starts], 1))
        dashes = Drawn(level, NEW, 2.5, z=4, shown=1)
        self.say("Now watch the training with 1,000 images from its first round.")
        self.play(*self.fade(1, lines), run_time=0.3)
        self.hold(0.7)
        self.play(now.animate.set_value(6), run_time=2, rate_func=linear)
        self.say("At first it really learns: new images get better too.", parts={"new images": NEW})
        self.play(now.animate.set_value(turn), run_time=4, rate_func=linear)
        self.add(*tips, dashes)
        self.say(f"After {turn} rounds it is about {best:.0f} px off on new ones. Its best.", parts={"new ones": NEW})
        self.hold(3)
        self.say("From here on, it learns its 1,000 images by heart,", parts={"its 1,000 images": OLD})
        self.play(now.animate.set_value(100), run_time=4, rate_func=linear)
        self.say("and gets worse on all others.", parts={"all others": NEW})
        self.play(now.animate(rate_func=linear).set_value(last), run_time=5)
        self.hold(2)

        drawn = ValueTracker(1)
        other = Drawn(curve(D["median_unlimited"], drawn.get_value), INK, 4, z=4, shown=1)
        end = text(f"unlimited images: {D['median_unlimited'][-1]:.1f}", 28, INK)
        end.move_to([right, low + 0.42, 0], [1, 0, 0])
        self.say("With new images every time, it just keeps learning.")
        self.add(other)
        self.play(drawn.animate(rate_func=linear).set_value(last), FadeOut(tips[0]), run_time=2)
        self.play(FadeIn(end), run_time=0.3)
        self.hold(2.2)


class HowMany(Explainer):
    """The same image through six models, and how well each does on new images."""

    def construct(self) -> None:
        side, pitch, first = 1.82, 1.97, -3.8
        xs = [first + pitch * i for i in range(6)]
        floors, tall = (-0.72, -2.72), (1.05, 1.2)  # where the bars of each row stand, and the height of the longest
        miss = [scores(n, "median_px", "new") for n in SETS]
        named = [100 * scores(n, "accuracy", "new") for n in SETS]
        labels = [put(text("trained on", 25, MUTED), -5.85, 3.42), put(text("WHERE", 40, INK), -5.85, -0.3),
                  put(text("px off", 24, MUTED), -5.85, -0.72), put(text("WHAT", 40, INK), -5.85, -2.2),
                  put(text("named correctly", 24, MUTED), -5.85, -2.62)]

        def bar(x: float, floor: float, height: float, grown: ValueTracker, color: str) -> Drawn:
            def draw(m: Drawn) -> None:
                h = max(height * grown.get_value(), 0.02)
                m.set_loop(np.array([[x - 0.55, floor + h, 0], [x + 0.55, floor + h, 0], [x + 0.55, floor, 0],
                                     [x - 0.55, floor, 0]]))
            return Drawn(draw, color, 0, fill=1, shown=1)

        def column(i: int) -> tuple[list[Any], list[Any], list[ValueTracker]]:
            """A model's answer, and its two bars: gray until that question is learned."""
            n, x = SETS[i], xs[i]
            panel = panels[i]
            answer = [*marker(panel, D[f"every_points_{n}"][0], ANSWER, 0.09),
                      *cross(panel, D["every_centers"][0], 0.09, z=30, width=3)]
            grown = [ValueTracker(0), ValueTracker(0)]
            where, what = miss[i].mean() / 20.5, named[i].mean() / 100
            bars = [bar(x, floors[0], where * tall[0], grown[0], ANSWER if miss[i].max() < 2 else "#6d7885"),
                    bar(x, floors[1], what * tall[1], grown[1], ANSWER if named[i].min() > 95 else "#6d7885")]
            words = [verdict("every", 0, n, x, 0.98, 25),
                     put(text(typical_miss(n, "new"), 25, INK), x, floors[0] + where * tall[0] + 0.1),
                     put(text(share_named(n, "new"), 21, INK), x, floors[1] + what * tall[1] + 0.1)]
            self.add(*answer, *bars)
            return answer, words, grown

        def reveal(which: tuple[int, ...]) -> None:
            for i in which:
                seen, words, grown = column(i)
                self.play(*self.fade(1, seen), *(g.animate.set_value(1) for g in grown), *map(FadeIn, words),
                          run_time=0.7)
        panels = [close_up("every", 0, (x, 2.3), side) for x in xs]
        heads = [put(text(f"{n:,}" if n else "unlimited", 30, INK), x, 3.42) for n, x in zip(SETS, xs)]
        self.add(*panels)
        self.play(*map(FadeIn, [*labels, *heads]), *self.fade(1, panels), run_time=0.5)
        self.say("So how many different images are enough?")
        reveal((0, 1))
        self.hold(1.7)
        self.say("About 3,000 teach it WHERE a new shape is, to within 2 px.", parts={"WHERE": ANSWER})
        reveal((2,))
        self.hold(2.9)
        self.say("WHAT it is takes about 10,000.", parts={"WHAT": ANSWER})
        reveal((3,))
        self.hold(2.8)
        self.say("100,000 are as good as unlimited.")
        reveal((4, 5))
        self.hold(2.9)


class Perfect(Explainer):
    """One line to take home."""

    def construct(self) -> None:
        wall = Panel((D["set"] * 0.16 + np.array([18, 22, 27]) * 0.84).astype(np.uint8), (0, 0.5), 14.3)
        wall.shown.set_value(1)
        self.add(wall)
        cards = []
        for x, title, color, kind in ((-3.5, "on its 1,000 training images", OLD, "trained_on"),
                                      (3.5, "on new images", NEW, "new")):
            cards.append([put(text(title, 32, color), x, 2.35),
                          put(text(f"{typical_miss(1000, kind)} px off", 62, INK), x, 0.75),
                          put(text(f"{share_named(1000, kind)} named", 44, INK), x, -0.75)])
        self.play(*map(FadeIn, cards[0]), run_time=0.6)
        self.say("A perfect training score says nothing by itself.", ANSWER)
        self.hold(1.3)
        self.play(*map(FadeIn, cards[1]), run_time=0.6)
        self.hold(3)


PARTS = (TwoTrainings, OldAndNew, LearnsThenForgets, HowMany, Perfect)  # in playing order
