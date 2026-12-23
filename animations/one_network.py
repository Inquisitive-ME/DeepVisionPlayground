"""When the pictures get worse: three networks in noise, textures and hollow shapes, and what training on them does.

The pictures and answers are real, written by ``export_one_network.py``. The typical misses come from the report's
data files. See ``animations/README.md`` for how to render this.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from manim import AnimationGroup, FadeIn, FadeOut, LaggedStart, ValueTracker, always_redraw, linear

from animations.keep_the_grid import G, numbers, rgb, tint
from animations.plates import (
    INK,
    MUTED,
    NETWORKS,
    Drawn,
    Explainer,
    Panel,
    Picture,
    cross,
    heat,
    marker,
    put,
    text,
)
from animations.rough import with_noise, with_texture
from animations.two_numbers import ADDS, MAPS, SUBTRACTS, signs

DATA = Path(__file__).parents[1] / "docs/reports/data"
W = np.load(DATA / "01_worse_pictures.npz")
STEPS = W["strengths"]
NAMES = list(NETWORKS)  # dense, average, map
COLORS = list(NETWORKS.values())
CLEAN, ROUGH = 0, 1  # the two trainings: on clean pictures only, and on noise and textures
TRAINED = "trained on clean pictures", "trained on noise and textures"
KINDS = "rectangle", "circle", "triangle"
RED = "#ff6b6b"
RUNS = "coord_l1", "coord_avg_l1", "decay_w16d6"  # three trainings each on clean pictures
AFTER = "dense_rough", "rough_average", "rough_map"  # one training each on noise and textures


def typical(condition: str, size: str = "64-96", key: str = "median_px") -> list[tuple[float | None, float | None]]:
    """The report's scores of the three networks: trained on clean pictures, and on noise and textures.

    None where there is no score yet.
    """
    before, after = (json.loads((DATA / f"01_{name}.json").read_text())
                     for name in ("changed_images", "trained_on_noise"))
    out: list[tuple[float | None, float | None]] = []
    for run, rough in zip(RUNS, AFTER):
        found = [[r["by_size"][size][key] for r in rows if r["condition"] == condition and r["run"].startswith(name)]
                 for rows, name in ((before, run), (after, rough))]
        assert len(found[0]) == 3
        out.append((float(np.mean(found[0])), float(np.mean(found[1])) if found[1] else None))
    return out


def px(value: float | None) -> str:
    return "?" if value is None else f"{value + 1e-9:.{0 if value >= 10 else 1 if value >= 1 else 2}f}"


class Noise(ValueTracker):
    """How strong the noise is, and everything on screen that follows it."""

    def __init__(self, name: str, panels: list[tuple[Panel, int, int]]) -> None:
        """``panels`` are pictures, each with the training and the network whose answer it shows."""
        super().__init__(0)
        self.panels, self.center = panels, W[f"{name}_center"]
        self.answers = W[f"{name}_answers"].astype(float)
        clean, which = W[f"{name}_picture"], int(W[f"{name}_which"])
        self.pictures = [with_noise(clean, which, float(s)) for s in STEPS]
        self.dots = [marker(p, lambda k=kind, n=n: self.answer(k, n), COLORS[n], 0.12) for p, kind, n in panels]
        self.truths = [cross(p, self.center, 0.1, z=30, width=3) for p, _, _ in panels]
        self.add_updater(lambda _: self.follow())  # this object, not the copies that an animation makes of it

    def follow(self) -> None:
        for panel, _, _ in self.panels:
            panel.cells = self.pictures[int(np.clip(round(self.get_value()), 0, len(STEPS) - 1))]

    def answer(self, kind: int, n: int) -> np.ndarray:
        at = np.clip(self.get_value(), 0, len(STEPS) - 1.001)
        i, t = int(at), at % 1
        return self.answers[kind, n, i] * (1 - t) + self.answers[kind, n, i + 1] * t

    def off(self, kind: int, n: int) -> str:
        miss = float(np.linalg.norm(self.answer(kind, n) - self.center))
        return f"{miss:.{int(miss < 10)}f} px off"


def closer(at: tuple[float, float], side: float, width: float = 150) -> Panel:
    """The small shape, with enough of the picture around it for the answers that slide away."""
    middle = np.clip(W["small_answers"][CLEAN, :, -1].mean(axis=0), width / 2, 256 - width / 2)
    return Panel(W["small_picture"], at, side, middle.tolist(), width)


def dots_of(noise: Noise) -> list[Drawn]:
    return [d for group in (*noise.dots, *noise.truths) for d in group]


class ThreeNetworks(Explainer):
    """Three ways to read a position, and the same noise for all of them."""

    def construct(self) -> None:
        xs, y, side = (-4.7, 0, 4.7), 0.85, 4.1
        panels = [closer((x, y), side) for x in xs]
        noise = Noise("small", [(p, CLEAN, n) for n, p in enumerate(panels)])
        names = [put(text(n, 36, c), x, y + side / 2 + 0.17) for n, c, x in zip(NAMES, COLORS, xs)]
        ways = [put(text(s, 23, MUTED), x, y - side / 2 - 0.42) for s, x in zip(
            ("adds up all its numbers", "average place of colored cells", "brightest spot of a map"), xs)]
        self.add(*panels, *dots_of(noise), noise)
        self.say("Here are three networks. They read the place in three different ways.")
        self.play(*self.fade(1, panels), *map(FadeIn, names), run_time=0.6)
        self.hold(3)
        for n, line in enumerate(("The dense one adds up every number it has, each with its own weight.",
                                  "The average colors in the shape, and takes the middle of all colored cells.",
                                  "The map lights up where the center is, and points at the brightest spot.")):
            self.say(line, parts={line.split(" ")[1]: COLORS[n]})
            self.play(FadeIn(ways[n]), *self.fade(1, noise.dots[n], noise.truths[n]), run_time=0.4)
            self.hold(3.4)
        misses = [always_redraw(lambda n=n: put(text(noise.off(CLEAN, n), 34, COLORS[n]), xs[n], y - side / 2 - 1.05))
                  for n in range(3)]
        self.add(*misses)
        self.say("All three were trained on clean pictures only. Now the same noise for each.")
        self.hold(1.8)
        self.play(noise.animate(rate_func=linear).set_value(len(STEPS) - 1), run_time=4)
        for m in misses:
            m.clear_updaters()
        self.hold(1.4)
        self.say("Two of them lose the shape. The map hardly moves.", parts={"The map": COLORS[2]})
        self.hold(3.4)
        self.play(*self.fade(0.35, panels), *self.fade(0, dots_of(noise)), *map(FadeOut, [*misses, *ways]),
                  run_time=0.5)
        self.question("Which one would you trust?", y)
        self.hold(3.2)
        self.pause()


def sheet_of(values: np.ndarray, x: float, side: float = 6.1, y: float = 0.35) -> tuple[Panel, Drawn, list[Any]]:
    """All 256 scores as whole numbers."""
    colors = heat(np.maximum(values + 12, 0), ADDS)
    sheet = Panel(colors, (x, y), side)
    words = [signs(f"{v:.0f}").replace("−0", "0") for v in values.flatten()]
    return sheet, sheet.grid(color="#2b343e", width=1), numbers(sheet, words, colors, 15)


class WhyItSlides(Explainer):
    """The scores of the averaging network, clean and with noise."""

    def construct(self) -> None:
        clean = W["small_picture"]
        pictures = clean, with_noise(clean, int(W["small_which"]), float(STEPS[-1]))
        scores = W["small_clean_scores"].astype(float)
        images = [Panel(p, (-3.6, 0.35), 6.1) for p in pictures]
        sheets = [sheet_of(v, 3.6) for v in scores]
        for image, (sheet, mesh, _) in zip(images, sheets):
            self.add(image, sheet, mesh)
        self.say("Why does the average slide off? It gives each of 256 cells a score: is this the shape?",
                 parts={"the average": COLORS[1]})
        self.play(*self.fade(1, images[0], *sheets[0][:2]), *map(FadeIn, sheets[0][2]), run_time=0.6)
        self.hold(4)
        self.say("On a clean picture: high on the shape, very low everywhere else.", parts={"high on the shape": ADDS})
        self.hold(3.6)
        self.say("With noise, the shape still scores high. But the background rises.",
                 parts={"the background rises": SUBTRACTS})
        self.play(*map(FadeOut, sheets[0][2]), run_time=0.3)
        self.play(*self.fade(1, images[1], *sheets[1][:2]), *map(FadeIn, sheets[1][2]), run_time=0.7)
        self.hold(3.8)
        low, high = W["small_clean_background"]
        self.say(signs(f"Typically from {low:.0f} to {high:.0f}. It never had to learn what noise looks like."))
        self.hold(4)


def haze(kind: str, x: float, side: float, z: float = 0) -> tuple[Panel, Panel]:
    """The noisy picture, dimmed, with the votes of an averaging network. Weak votes are drawn brighter."""
    noisy = with_noise(W["small_picture"], int(W["small_which"]), float(STEPS[-1]))
    votes = W[f"small_{kind}_weights"][1].astype(float)
    panel = Panel((noisy * 0.4).astype(np.uint8), (x, 0.55), side, z=z)
    return panel, tint((votes / votes.max()) ** 0.35, panel, z=z + 1)


class ManyWeakVotes(Explainer):
    """Weak votes from everywhere, for the average, and what the other two do with noise."""

    def construct(self) -> None:
        xs, side = (-3.6, 3.6), 5.4
        panel, over = haze("clean", xs[0], side)
        answer, center = W["small_answers"][CLEAN, 1, -1], W["small_center"]
        marks = [*marker(panel, answer, COLORS[1], 0.13), *cross(panel, center, 0.12, z=30, width=4)]
        off = 100 * float(W["small_clean_votes_off"][1])
        self.add(panel, over, *marks)
        self.say("Every cell of the background now gets a tiny vote. And there are many of them.")
        note = put(text("picture dimmed, weak votes drawn brighter", 22, MUTED), xs[0], -2.72)
        self.play(*self.fade(1, panel, over), FadeIn(note), run_time=0.6)
        self.hold(3.8)
        self.say(f"Together, they typically hold {off:.0f}% of the vote. They pull the answer away.")
        lines = [put(text(f"{off:.0f}% of the vote", 44, ADDS), xs[1], 1.5),
                 put(text("is off the shape", 30, INK), xs[1], 0.85),
                 put(text("shapes of 20 to 40 px, 400 pictures", 24, MUTED), xs[1], 0.1)]
        self.play(*map(FadeIn, lines), *self.fade(1, marks), run_time=0.5)
        self.hold(4.2)
        self.say("A map does not count votes. It only looks at its brightest spot.", parts={"A map": COLORS[2]})
        output = W["small_map"].astype(float)
        sheet = Panel(heat(output, COLORS[2]), (xs[1], 0.55), side, (32.5, 32.5), 64)
        self.add(sheet)
        self.play(*map(FadeOut, lines), run_time=0.3)
        self.play(*self.fade(1, sheet), FadeIn(put(text("the map for the same picture", 28, COLORS[2]), xs[1], 3.42)),
                  FadeIn(put(text(f"brightest spot: {output.max():.2f}", 28, COLORS[2]), xs[1], -2.72)), run_time=0.5)
        self.hold(4)


class EveryNumber(Explainer):
    """What the dense layers get to add up, clean and with noise."""

    def construct(self) -> None:
        lists = W["small_lists"].astype(float)
        top = np.quantile(lists[0], 0.995)
        clean, noisy = (Picture(heat(v, MAPS, top), (0, y), (13.2, 2.3)) for v, y in zip(lists, (1.95, -1.1)))
        names = [put(text(s, 26, MUTED), 0, y) for s, y in (
            ("all 32,768 numbers that the dense layers add up, for the clean picture", 3.25),
            ("the same, with noise", 0.2))]
        self.add(clean, noisy)
        self.say("The dense layers have the same trouble. They add up every number there is,",
                 parts={"dense layers": COLORS[0]})
        self.play(*self.fade(1, clean), FadeIn(names[0]), run_time=0.6)
        self.hold(3.4)
        assert (abs(lists[1] - lists[0]) > 0.01).mean() > 0.6
        self.say("and noise changes most of them.")
        self.play(*self.fade(1, noisy), FadeIn(names[1]), run_time=0.6)
        self.hold(3.4)
        self.pause()


class TrainOnIt(Explainer):
    """The obvious fix: pictures like that in the training."""

    def construct(self) -> None:
        side = 2.6
        places = [((i % 4 - 1.5) * 3.2, 2.1 - (i // 4) * 3.0) for i in range(8)]
        plain = [W["training_solid"][i // 2] if i % 2 == 0 else W["training_gray"][3 - i // 2] for i in range(8)]
        rough = [with_noise(p if i % 2 == 0 else with_texture(p, i), 100 + i, 25) for i, p in enumerate(plain)]
        panels = [Panel(p, at, side) for p, at in zip(rough, places)]
        self.add(*panels)
        self.say("So here is the obvious fix: train on pictures like that.")
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, p)) for p in panels), lag_ratio=0.1, run_time=0.8))
        self.hold(3)
        self.say("Noise on every picture, half as strong as before. And a texture behind half of the shapes.")
        self.hold(4.2)
        self.say("Everything else stays the same: the three networks, and how long they train.")
        self.hold(3.8)


class NowTheyHold(Explainer):
    """The same noise again, for both trainings."""

    def construct(self) -> None:
        xs, ys, side = (-2.6, 1.0, 4.6), (2.0, -1.05), 2.7
        panels = [closer((x, y), side) for y in ys for x in xs]
        noise = Noise("small", [(p, i // 3, i % 3) for i, p in enumerate(panels)])
        names = [put(text(n, 28, c), x, 3.48) for n, c, x in zip(NAMES, COLORS, xs)]
        rows = [text(s, 24, MUTED).move_to([-5.6, y + d, 0])
                for y, what in zip(ys, ("clean pictures", "noise and textures"))
                for s, d in (("trained on", 0.2), (what, -0.2))]
        self.add(*panels, *dots_of(noise), noise)
        self.say("The same picture and the same noise as before.")
        self.play(*self.fade(1, panels, dots_of(noise)), *map(FadeIn, [*names, *rows]), run_time=0.6)
        misses = [always_redraw(lambda k=k, n=n, x=x, y=y: put(text(noise.off(k, n), 25, COLORS[n]), x,
                                                               y - side / 2 - 0.29))
                  for k, y in enumerate(ys) for n, x in enumerate(xs)]
        self.add(*misses)
        self.hold(2.2)
        self.play(noise.animate(rate_func=linear).set_value(len(STEPS) - 1), run_time=4)
        for m in misses:
            m.clear_updaters()
        self.hold(1.4)
        self.say("Trained on noise, all three hold on to the shape.", parts={"Trained on noise": INK})
        self.hold(4)


class WhyItHolds(Explainer):
    """The votes of the averaging network, before and after training on noise."""

    def construct(self) -> None:
        xs, side = (-3.6, 3.6), 5.0
        shown = [haze(kind, x, side) for kind, x in zip(("clean", "rough"), xs)]
        self.add(*(p for pair in shown for p in pair))
        titles = [put(text(s, 28, INK), x, 0.55 + side / 2 + 0.18) for s, x in zip(TRAINED, xs)]
        votes = [100 * float(W[f"small_{kind}_votes_off"][1]) for kind in ("clean", "rough")]
        low, high = (float(W[f"small_{kind}_background"][1]) for kind in ("rough", "clean"))
        self.say("What changed inside the average? Here are its votes again.", parts={"the average": COLORS[1]})
        self.play(*self.fade(1, shown[0]), FadeIn(titles[0]), run_time=0.5)
        self.hold(2.8)
        self.say("After training on noise, the background is quiet.")
        self.play(*self.fade(1, shown[1]), FadeIn(titles[1]), run_time=0.6)
        self.hold(3.4)
        self.say(signs(f"It now gives noise a very low score: typically {low:.0f}, not {high:.0f}."))
        ends = [put(text(f"{v:.{int(v < 1)}f}% of the vote is off the shape", 30, ADDS), x, -2.6)
                for v, x in zip(votes, xs)]
        self.play(*map(FadeIn, ends), run_time=0.5)
        self.hold(4)


class TheRankingTurns(Explainer):
    """Typical misses with heavy noise and on textures, before and after."""

    def construct(self) -> None:
        columns = (("heavy noise", "noise50"), ("texture", "texture"))
        found = [typical(key) for _, key in columns]
        xs, ys = ((-2.5, -0.3), (2.9, 5.1)), (1.35, 0.15, -1.05)
        heads = [put(text(s, 32, INK), sum(x) / 2, 3.1) for (s, _), x in zip(columns, xs)]
        heads += [put(text(s, 23, MUTED), x, 2.45)
                  for pair in xs for s, x in zip(("never saw it", "trained on it"), pair)]
        names = [put(text(n, 34, c), -5.5, y) for n, c, y in zip(NAMES, COLORS, ys)]
        note = [put(text("typical miss in px, shapes of 64 to 96 px", 23, MUTED), 0, -2.05),
                put(text("never saw it: three trainings each. Trained on noise and textures: one training each", 23,
                         MUTED), 0, -2.5)]

        def cells(when: int) -> list[Any]:
            out = []
            for column, pair in zip(found, xs):
                best = min(v for c in column if (v := c[when]) is not None)
                out += [put(text(px(c[when]), *((46, color) if c[when] == best else (38, "#8d98a5"))), pair[when], y)
                        for c, color, y in zip(column, COLORS, ys)]
            return out
        self.say("If they never saw such pictures, the map is far ahead.", parts={"the map": COLORS[2]})
        self.play(*map(FadeIn, [*heads, *names, *note, *cells(CLEAN)]), run_time=0.6)
        self.hold(4)
        self.say("After training on them, the ranking turns around.")
        self.play(*map(FadeIn, cells(ROUGH)), run_time=0.6)
        self.hold(4)
        self.say("So which one to trust depends on what was in its training.")
        self.hold(4)
        self.pause()


class NobodyThoughtOf(Explainer):
    """Hollow shapes: the place is still found, the name is lost."""

    def construct(self) -> None:
        side = 2.6
        places = [((i % 3 - 1) * 4.4, 2.25 - (i // 3) * 3.25) for i in range(6)]
        order = [0, 2, 4, 1, 3, 5]  # one of each kind in every row
        panels = [Panel(W["hollow_pictures"][i], at, side) for i, at in zip(order, places)]
        dots = [d for i, p in zip(order, panels) for d in (
            *marker(p, W["hollow_answers"][ROUGH, 1, i], COLORS[1], 0.1),
            *cross(p, W["hollow_centers"][i], 0.09, z=30, width=3))]
        self.add(*panels, *dots)
        self.say("Now something that nobody put into the training: hollow shapes.")
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, p)) for p in panels), lag_ratio=0.1, run_time=0.8))
        self.hold(2.8)
        before, after = typical("outline")[1]
        assert W["hollow_votes_on"].min() > 0.95
        self.say("The average still finds the middle: its votes are on the outline, all around it.",
                 parts={"The average": COLORS[1]})
        self.play(*self.fade(1, dots), run_time=0.4)
        self.hold(3.8)
        self.say(f"Typically {px(after)} px off. Training on noise did not help: it was {px(before)} px before.")
        self.hold(4)
        self.say("And the names? It calls every single one a triangle.")
        said = [KINDS[W["hollow_names"][ROUGH, 1, i]] for i in order]
        assert set(said) == {"triangle"}
        words = [put(text(s, 30, INK if s == KINDS[W["hollow_kinds"][i]] else RED), x, y - side / 2 - 0.28)
                 for s, i, (x, y) in zip(said, order, places)]
        self.play(LaggedStart(*map(FadeIn, words), lag_ratio=0.2, run_time=1.2))
        self.hold(3.4)


class HollowMap(Explainer):
    """The map on a large shape, filled and hollow."""

    def construct(self) -> None:
        xs, y, side, wide = (-3.6, 3.6), 0.75, 4.9, 150
        middle = np.clip(G["hollow_center"], wide / 2, 256 - wide / 2)
        pictures, maps = G["hollow_pictures"], G["hollow_maps"].astype(float)
        panels = [Panel(p, (x, y), side, middle.tolist(), wide) for p, x in zip(pictures, xs)]
        glows = []
        for x, m in zip(xs, maps):
            glow = Panel(np.broadcast_to(rgb(COLORS[2]), (64, 64, 3)), (x, y), side,
                         (middle / 4 + 0.5).tolist(), wide / 4, z=2)
            glow.opacity = np.clip(m, 0, 1)
            glow.solid.set_value(0)
            glows.append(glow)
        filled, hollow = (float(v) for v in G["hollow_there"])
        miss = [float(v) for v in G["hollow_miss"]]
        titles = [put(text(s, 30, INK), x, y + side / 2 + 0.2) for s, x in zip(("filled", "hollow"), xs)]
        self.add(*panels, *glows)
        self.say("A map has to light up at the center itself.", parts={"A map": COLORS[2]})
        self.play(*self.fade(1, panels[0], glows[0]), FadeIn(titles[0]), run_time=0.6)
        turn = np.linspace(0, 2 * np.pi, 49)
        ring = 0.32 * np.stack([np.cos(turn), np.sin(turn), 0 * turn], axis=1)
        rims = [Drawn(lambda m, p=p, c=c: m.set_points_as_corners(p.spot(*c) + ring), INK, 4, z=9)
                for p, c in zip(panels, (G["hollow_center"],) * 2)]
        self.add(*rims)
        words = [put(text(f"at the center: {v}", 34, COLORS[2]), x, -2.17)
                 for v, x in zip((f"{filled:.2f}", f"{hollow:.3f}"), xs)]
        self.play(*self.fade(1, rims[0]), FadeIn(words[0]), run_time=0.4)
        self.hold(2.6)
        self.say("In a large hollow shape, the center looks just like background.")
        self.play(*self.fade(1, panels[1], glows[1]), FadeIn(titles[1]), run_time=0.6)
        self.hold(2.8)
        self.say("Nothing lights up there. The map has no peak left to look at.", parts={"no peak left": COLORS[2]})
        self.play(*self.fade(1, rims[1]), FadeIn(words[1]), run_time=0.4)
        self.hold(3.6)
        after = [px(v[ROUGH]) for v in typical("outline", "96-128")]
        self.say(f"On large hollow shapes, the map is typically {miss[1]:.0f} px off, the average {miss[0]:.1f} px.",
                 parts={f"{miss[1]:.0f} px": COLORS[2], f"{miss[0]:.1f} px": COLORS[1]})
        note = f"{TRAINED[CLEAN]}. After training on noise and textures: {after[2]} and {after[1]} px"
        self.play(FadeIn(put(text(note, 23, MUTED), 0, -2.72)), run_time=0.4)
        self.hold(4)


class AlwaysTriangle(Explainer):
    """The same for every training of all three networks."""

    def construct(self) -> None:
        rows = json.loads((DATA / "01_hollow_names.json").read_text())
        sizes = "40-64", "64-96", "96-128"
        found, words = typical("outline"), []
        xs, ys = (-2.5, 0.2, 4.4), (1.25, 0.05, -1.15)
        heads = [put(text(s, 25, MUTED), x, y) for s, x, y in (
            ("typical miss, trained on", (xs[0] + xs[1]) / 2, 2.85), ("clean pictures", xs[0], 2.35),
            ("noise, textures", xs[1], 2.35), ("called a triangle", xs[2], 2.35))]
        names = [put(text(n, 34, c), -5.7, y) for n, c, y in zip(NAMES, COLORS, ys)]
        triangles = []
        for n, (name, y) in enumerate(zip(NAMES, ys)):
            shares = [100 * r["by_size"][s]["says"][2] for r in rows if r["network"] == name for s in sizes]
            assert len(shares) == 4 * len(sizes)
            low, high = round(min(shares)), round(max(shares))
            words += [put(text(f"{px(v)} px" if v else "?", 34, INK), x, y) for v, x in zip(found[n], xs)]
            triangles.append(put(text(f"{high}%" if low == high else f"{low} to {high}%", 40, RED), xs[2], y))
        self.say("Training on noise and textures did not help here, for the average or the map.",
                 parts={"the average": COLORS[1], "the map": COLORS[2]})
        self.play(*map(FadeIn, [*heads[:3], *names, *words]), run_time=0.6)
        self.hold(4.2)
        self.say("And the names: all twelve trainings call most hollow shapes a triangle.")
        what = "four trainings of each network, hollow shapes of 40 to 128 px; only a third of them are triangles"
        note = put(text(what, 23, MUTED), 0, -2.3)
        self.play(FadeIn(heads[3]), LaggedStart(*map(FadeIn, triangles), lag_ratio=0.3, run_time=1), FadeIn(note))
        self.hold(4.2)


class OnlyWhatYouThoughtOf(Explainer):
    """The bridge to the second half: train on everything, and ask what it costs."""

    def construct(self) -> None:
        size, xs = 2.9, (-5.1, -1.7, 1.7, 5.1)
        noisy = with_noise(W["normal_picture"], int(W["normal_which"]), 50.0)
        texture = with_texture(W["texture_picture"], int(W["texture_which"]))
        panels = [Panel(p, (x, 1.35), size) for p, x in zip(
            (noisy, texture, W["hollow_pictures"][2], G["huge_picture"]), xs)]
        words = [put(text(s, 28, MUTED), x, -0.55) for s, x in zip(("noise", "texture", "hollow", "very large"), xs)]
        self.add(*panels)
        self.say("You can only repair what you thought of.")
        self.play(*self.fade(1, panels[:2]), *map(FadeIn, words[:2]), run_time=0.5)
        self.hold(3.2)
        self.say("So put everything you can think of into the training, all at once.")
        self.play(*self.fade(1, panels[2:]), *map(FadeIn, words[2:]), run_time=0.5)
        self.hold(3.8)
        self.play(*self.fade(0.4, panels), run_time=0.4)
        self.question("Can one network do all of it?", -1.7)
        self.hold(3.4)
        self.pause()


# in playing order. The opening, and what comes out of training on everything at once, are still to come
PARTS = (ThreeNetworks, WhyItSlides, ManyWeakVotes, EveryNumber, TrainOnIt, NowTheyHold,
         WhyItHolds, TheRankingTurns, NobodyThoughtOf, HollowMap, AlwaysTriangle, OnlyWhatYouThoughtOf)
