"""Report 7: two small networks joined into one model, and how they turn out to share the work.

Every image, feature map and answer here is real, written by ``export_joined_branches.py``; the scores
come from the report's data files. See ``animations/README.md`` for how to render this.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from manim import AnimationGroup, FadeIn, FadeOut, LaggedStart, ValueTracker, VGroup, config, linear

from animations.plates import (
    INK,
    MIDDLE,
    MUTED,
    UNKNOWN,
    Block,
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
    spread,
    text,
    windows,
)

DATA = Path(__file__).parents[1] / "docs/reports/data"
D = np.load(DATA / "07_activations.npz")
ROLES = json.loads((DATA / "07_branch_roles.json").read_text())
SCORES = json.loads((DATA / "07_joined_models.json").read_text())
SHALLOW, DEEP, ANSWER = "#f47230", "#00b894", "#ffd84d"  # each branch, and what the joined model says
SIZES = ("20-40", "40-64", "64-96", "96-128")
NAMES = [str(n) for n in D["shape_names"]]
FOLLOWED = int(D["followed"])  # the example that is followed through both branches
IMAGE = D["pictures"][FOLLOWED]
TURN, TILT = 36.0, 6.0
CELL = tuple(int(v) for v in D["centers"][FOLLOWED] / 4 + 0.5)  # (column, row) of the output cell at its center
# layer sizes of each branch, and how many layers shrink and grow the map
BRANCHES = {
    "shallow": ((256, 128, 64, 32, 16, 32, 64), 4, 2, SHALLOW),
    "deep": ((256, 128, 64, 32, 16, 8, 4, 8, 16, 32, 64), 6, 4, DEEP),
}
# where the 16 stacked maps are drawn: 8 from the shallow branch above 8 from the deep one
SPOTS = [(-6.2 + 1.5 * (i % 4), (2.82, 1.32, -0.52, -2.02)[i // 4]) for i in range(16)]
SMALL = 64 * 3 * 8 / 1080  # their size: 3 pixels per cell in 1080p
TOPS = D["last"][:, :, 2:-2, 2:-2].astype(float).max(axis=(0, 2, 3))  # the brightest value of each map


def color_of(channel: int) -> str:
    return SHALLOW if channel < 8 else DEEP


def last_map(example: int, channel: int) -> np.ndarray:
    return heat(D["last"][example, channel], color_of(channel), TOPS[channel])


def flat_map(channel: int) -> np.ndarray:
    """What a silenced branch says: this map's average, everywhere."""
    return heat(np.full((64, 64), D["average"][channel]), color_of(channel), TOPS[channel])


def scores(run: str, key: str, rows: Any = SCORES, **match: str) -> np.ndarray:
    """One number per size group for every saved run whose name starts with ``run``: (runs, sizes)."""
    found = [r for r in rows if r["run"].startswith(run) and all(r[k] == v for k, v in match.items())]
    assert len(found) == 3, (run, len(found))
    return np.array([[r["by_size"][s][key] for s in SIZES] for r in found])


def put(word: Any, x: float, y: float) -> Any:
    """Center a word on x, with the bottom of its first letter on y, so that words in a row line up."""
    word.move_to([x, 0, 0])
    return word.shift([0, y - word[0].get_bottom()[1], 0])


def span(values: np.ndarray, digits: int = 0) -> str:
    return f"{values.min():.{digits}f} to {values.max():.{digits}f}"


class TwoNetworks(Explainer):
    """One image goes through a shallow and a deep network at the same time."""

    def construct(self) -> None:
        views, nets, seen = {}, {}, {}
        for name, (sizes, downs, ups, color) in BRANCHES.items():
            view = View(0, 0, (0, 0, 0), 1)
            view.pose.to(**facing(0, 0.5, 5.8))
            maps = [[IMAGE]] + [[heat(m, color, m[1:-1, 1:-1].max()) for m in D[f"{name}_layer{i}"]]
                                for i in range(1, len(sizes))]
            names = [f"{n}×{n}" for n in sizes]
            net = [Layer(view, *args) for args in zip(maps, spread(sizes, TURN), map(plate_size, sizes), names)]
            net[0].front.filled.set_value(1)
            ranges = [windows(c, ups, downs)[-1] for c in CELL]
            cols, rows = [(max(first, 0), min(last, 255)) for first, last in ranges]
            patch = Block(net[0], (rows, cols), color, name=False)
            views[name], nets[name], seen[name] = view, net, patch
            for layer in net:
                self.add(*layer.parts)
            self.add(*patch.parts)
        both = [nets[n][0].front for n in BRANCHES]
        self.play(*self.fade(1, both), run_time=0.5)
        self.say("Where is this shape, and what is it?")
        self.hold(2.9)

        self.say("One image goes into two small networks at once.")
        end = nets["deep"][-1].x.get_value()
        scale = 0.6
        poses = {}
        for name, y in (("shallow", 1.95), ("deep", -1.15)):
            lift = (MIDDLE[1] - y) / (scale * np.cos(np.radians(TILT)))
            poses[name] = {"plain": (TURN, TILT, 0), "center": (end * 0.48, lift, 0),
                           "width": config.frame_width / scale}
        self.play(*(views[n].pose.animate.to(**facing(-3.4 if n == "shallow" else 3.4, 0.5, 5.6)) for n in views),
                  run_time=0.9)
        self.hold(0.4)
        self.play(*(views[n].pose.animate.to(**poses[n]) for n in views), run_time=1.4)
        self.hold(0.2)

        notes = {}
        for name, at, words in (("shallow", (4.9, 2.0), "47 to 63 px"), ("deep", (4.9, 0.2), "191 to 255 px")):
            notes[name] = [text(name, 40, BRANCHES[name][3]).move_to([at[0], at[1] + 0.3, 0]).set_z_index(500),
                           text(f"sees {words}", 28, INK).move_to([at[0], at[1] - 0.25, 0]).set_z_index(500)]
        self.say("In the shallow one, each output sees a small patch.", parts={"shallow": SHALLOW})
        self.play(self.flow(nets["shallow"][1:], 1.9))
        self.play(*self.fade(1, seen["shallow"]), *map(FadeIn, notes["shallow"]), run_time=0.4)
        self.hold(1.5)
        self.say("In the deep one, each output sees most of the image.", parts={"deep": DEEP})
        self.play(self.flow(nets["deep"][1:], 2.3))
        self.play(*self.fade(1, seen["deep"]), *map(FadeIn, notes["deep"]), run_time=0.4)
        self.hold(1.9)

        gone = [nets[n][:-1] + [nets[n][-1].label, nets[n][-1].rims, nets[n][-1].plates[:-1], seen[n]] for n in nets]
        self.play(*self.fade(0, gone, run_time=0.5), *(FadeOut(m, run_time=0.4) for n in notes for m in notes[n]),
                  *(views[n].pose.animate(run_time=1.1).to(**facing(x, 0.4, 5.4, plate_size(64)))
                    for n, x in (("shallow", -3.4), ("deep", 3.4))))


def stacked(example: int, shown: float = 1) -> list[Panel]:
    return [Panel(last_map(example, i), at, SMALL, shown=shown, z=2) for i, at in enumerate(SPOTS)]


def titles() -> list[Any]:
    return [text(s, 24, c).move_to([-3.95, y, 0])
            for s, c, y in (("8 maps from the shallow one", SHALLOW, 3.74), ("8 maps from the deep one", DEEP, 0.4))]


class Join(Explainer):
    """The 16 maps are mixed, position by position, into one answer."""

    def construct(self) -> None:
        last = D["last"][FOLLOWED].astype(float)
        maps = stacked(FOLLOWED)
        for i, panel in enumerate(maps):  # start as the two maps the last scene ended on
            net, k = ("shallow", i) if i < 8 else ("deep", i - 8)
            front = D[f"{net}_layer{len(BRANCHES[net][0]) - 1}"][-1].astype(float)
            unlike = abs(last[8 * (i // 8):8 * (i // 8) + 8] - front).mean(axis=(1, 2))
            assert unlike.min() < 0.01, "the last scene's maps are of another image"
            panel.set_z_index(3 if k == unlike.argmin() else 2)
            panel.pose.to(plain=(-3.4 if i < 8 else 3.4, 0.4, 5.4))
            panel.redraw()
        self.add(*maps)
        self.say("Their outputs are stacked: 8 maps and 8 maps.", parts={"8 maps and": SHALLOW, "8 maps.": DEEP})
        rows = [t.move_to([0, y, 0]) for t, y in zip(titles(), (2.95, -0.25))]
        self.play(*(p.pose.animate.to(plain=((i % 8 - 3.5) * 1.7, 1.9 if i < 8 else -1.3, SMALL))
                    for i, p in enumerate(maps)), *map(FadeIn, rows), run_time=0.8)
        self.hold(2.2)

        output = D["answer_map"][FOLLOWED, 0].astype(float)
        peak = np.unravel_index(output.argmax(), output.shape)
        at = [ValueTracker(peak[0]), ValueTracker(peak[1])]  # row and column of the position being mixed

        def here() -> tuple[int, int]:
            row, col = (int(np.clip(round(t.get_value()), 0, 63)) for t in at)
            return row, col

        def box(panel: Panel) -> Any:
            def draw(m: Drawn) -> None:
                row, col = here()
                m.set_loop(panel.corners((row - 1, row + 1), (col - 1, col + 1)))
            return Drawn(draw, "#ffffff", 2.5, z=6)

        def numbers() -> list[np.ndarray]:
            row, col = here()
            return [np.stack([heat(last[i, row:row + 1, col:col + 1], color_of(i), TOPS[i])[0] for i in part])
                    for part in (range(8), range(8, 16))]
        x, wide, tall, middles = -0.4, 0.46, 2.92, (2.07, -1.27)
        strips = [Picture(cells, (x, y), (wide, tall), z=4) for cells, y in zip(numbers(), middles)]
        slots = [(x, middles[i // 8] + (3.5 - i % 8) * tall / 8) for i in range(16)]
        boxes = [box(p) for p in maps]
        self.say("At every position, one tiny layer mixes all 16 numbers.")
        node, half = np.array([1.35, 0.4, 0]), np.array([1.0, 0.6, 0])
        fan = Drawn(lambda m: m.set_loop(np.array([[x + wide / 2, middles[0] + tall / 2, 0], node + half * [-1, 1, 0],
                                                   node - half, [x + wide / 2, middles[1] - tall / 2, 0]])),
                    INK, 0, fill=0.13, z=1)
        block = Drawn(lambda m: m.set_loop(node + half * np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]])),
                      INK, 2.5, fill=0.16, z=2)
        words = [text("mix", 36).move_to(node + [0, 0.17, 0]).set_z_index(3),
                 text("390 parameters", 18, MUTED).move_to(node + [0, -0.27, 0]).set_z_index(3)]
        ends = np.array([[2.72, 2.0, 0], [2.72, -0.75, 0], [2.72, -1.95, 0]])
        wires = Drawn(lambda m: m.set_segments(np.repeat([node + half * [1, 0, 0]], 3, axis=0), ends), INK, 2, z=1)

        out = heat(output, ANSWER)
        done = np.zeros((64, 64), bool)
        answer = Panel(np.full_like(out, UNKNOWN), (5.35, 1.9), 3.1, z=2)
        rim, spot = answer.frame(), box(answer)
        kinds = [put(text(s, 26, MUTED), 3.3, y) for s, y in (("map", 1.92), ("offset", -0.85), ("name", -2.08))]
        self.add(*boxes, fan, block, wires, answer, rim, spot)
        self.play(*(p.pose.animate.to(plain=(*spot, SMALL)) for p, spot in zip(maps, SPOTS)),
                  *(old.animate.move_to(new) for old, new in zip(rows, titles())), run_time=0.6)
        self.play(*self.fade(1, boxes, fan, block, wires, answer, rim), *map(FadeIn, [*words, kinds[0]]), run_time=0.5)
        starts = [p.spot(peak[1] + 0.5, peak[0] + 0.5).tolist()[:2] for p in maps]
        flying = [Picture(np.concatenate(numbers())[i:i + 1], start, (0.12, 0.12), shown=1, z=7)
                  for i, start in enumerate(starts)]
        self.add(*flying)
        self.play(LaggedStart(*(f.go(slot, (wide, tall / 8)) for f, slot in zip(flying, slots)), lag_ratio=0.05,
                              run_time=1.1))
        for strip in strips:
            strip.shown.set_value(1)
        self.add(*strips)
        self.remove(*flying)
        done[peak] = True
        answer.cells = np.where(done[..., None], out, UNKNOWN).astype(np.uint8)
        self.show(spot, run_time=0.2)
        self.hold(0.6)

        # go over the whole map in bands of 8 rows, filling in the output on the way
        sweep = ValueTracker(0)

        def move(_: Any) -> None:
            t = min(sweep.get_value(), 511.99)
            band, col = int(t // 64), int(t % 64)
            at[0].set_value(band * 8 + 4)
            at[1].set_value(col)
            done[:band * 8] = True
            done[band * 8:band * 8 + 8, :col + 1] = True
            answer.cells = np.where(done[..., None], out, UNKNOWN).astype(np.uint8)
            for strip, cells in zip(strips, numbers()):
                strip.cells = cells
        sweep.add_updater(move)
        self.add(sweep)
        self.play(sweep.animate.set_value(512), run_time=2.6, rate_func=linear)
        sweep.clear_updaters()
        done[:] = True
        answer.cells = out
        for t, v in zip(at, peak):
            t.set_value(v)
        for strip, cells in zip(strips, numbers()):
            strip.cells = cells

        self.say("Out come a map, a fine-tuning offset, and a name.",
                 parts={"map": ANSWER, "offset": ANSWER, "name": ANSWER})
        fine = D["answer_point"][FOLLOWED, 0] - 4 * np.array(peak[::-1])
        moves = f"x {fine[0]:+.1f} px, y {fine[1]:+.1f} px".replace("-", "\u2212")
        says = [text(moves, 26, ANSWER).move_to([5.45, -0.75, 0]),
                text(NAMES[D["answer_name"][FOLLOWED, 0]], 46, ANSWER).move_to([5.5, -1.95, 0])]
        self.play(LaggedStart(*(AnimationGroup(FadeIn(k), FadeIn(s)) for k, s in zip(kinds[1:], says)),
                              lag_ratio=0.5, run_time=1))
        self.hold(2.1)
        self.say("No vote, no switch: every answer is mixed from both.")
        self.hold(3.1)


class Expected(Explainer):
    """What we thought would happen: one branch per size."""

    def construct(self) -> None:
        xs, side = (-5.35, -2.1, 2.1, 5.35), 3.1
        pictures = [Panel(D["pictures"][i], ((i - 1.5) * 3.35, 1.0), side) for i in range(4)]
        self.add(*pictures)
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, p)) for p in pictures), lag_ratio=0.15, run_time=0.7))
        self.say("We expected them to split the work by size:")
        self.hold(1.2)
        marks = []
        for color, guess, first in ((SHALLOW, "shallow: small shapes?", 0), (DEEP, "deep: large shapes?", 2)):
            left, right = xs[first] - side / 2, xs[first + 1] + side / 2
            line = Drawn(lambda m, a=left, b=right: m.set_segments(np.array([[a, -0.8, 0]]), np.array([[b, -0.8, 0]])),
                         color, 6)
            marks.append((line, text(guess, 40, color).move_to([(left + right) / 2, -1.45, 0])))
            self.add(line)
        for i, (line, words) in enumerate(marks):
            self.play(*(pictures[j].pose.animate.to(plain=(xs[j], 1.0, side)) for j in (2 * i, 2 * i + 1)),
                      *self.fade(1, line), FadeIn(words), run_time=0.7)
        self.hold(1.4)
        self.say("To find out, we silenced one branch and looked at what broke.")
        self.hold(3)


class Silenced(Explainer):
    """A silenced branch says the same thing whatever the image is."""

    def construct(self) -> None:
        maps = stacked(FOLLOWED, 0)
        for panel, (x, y) in zip(maps, SPOTS):
            panel.pose.to(plain=(x + 7.95, y, SMALL))
        image = Panel(IMAGE, (-3.9, 0.45), 5.8)
        names = [t.shift([7.95, 0, 0]) for t in titles()]
        quiet = text("the shallow one, silenced", 24, MUTED).move_to(names[0])
        wires = Drawn(lambda m: m.set_segments(np.array([[-0.85, 0.6, 0], [-0.85, 0.3, 0]]),
                                               np.array([[0.75, 2.07, 0], [0.75, -1.27, 0]])), MUTED, 3)
        self.add(*maps, image, wires)
        self.play(*self.fade(1, maps, image, wires), *map(FadeIn, names), run_time=0.5)
        self.say("Silenced: each map is replaced by its average over many images.", parts={"Silenced": SHALLOW})
        flat = [Panel(flat_map(i), maps[i].pose.points[0, :2], SMALL, z=3) for i in range(8)]
        self.add(*flat)
        self.play(LaggedStart(*(AnimationGroup(*self.fade(1, p)) for p in flat), lag_ratio=0.12), FadeOut(names[0]),
                  FadeIn(quiet), run_time=1.5)
        self.hold(1.6)
        self.say("Now it says the same thing for every image.")
        for example in (0, 1, 2, 3):
            image.cells = D["pictures"][example]
            for i in range(8, 16):
                maps[i].cells = last_map(example, i)
            for panel in (image, *maps):
                panel.redraw()
            self.hold(0.85)


class WhatBreaks(Explainer):
    """The same four images with both branches, without the shallow one, and without the deep one."""

    def construct(self) -> None:
        xs, y, side = (-5.25, -1.75, 1.75, 5.25), 0.85, 3.2
        wide = 160  # px of each image shown, the same for all four
        middle = np.clip(D["answer_point"].mean(axis=1), wide / 2, 256 - wide / 2)
        panels = [Panel(D["pictures"][i], (x, y), side, middle[i].tolist(), wide) for i, x in enumerate(xs)]
        sizes = [text(f"{s.replace('-', ' to ')} px", 22, MUTED).move_to([x, y - side / 2 - 0.24, 0])
                 for s, x in zip(SIZES, xs)]
        state = ValueTracker(0)  # which answers are shown: 0 both, 1 without shallow, 2 without deep

        def point(i: int) -> np.ndarray:
            t, points = state.get_value(), D["answer_point"][i]
            k = min(int(t), 1)
            return points[k] + (points[k + 1] - points[k]) * (t - k)
        dots = [marker(p, lambda i=i: point(i), ANSWER, 0.1) for i, p in enumerate(panels)]
        truths = [cross(p, D["centers"][i], 0.1, z=30, width=3) for i, p in enumerate(panels)]
        misses = [Drawn(lambda m, i=i, p=p: m.set_segments(p.spot(*D["centers"][i])[None], p.spot(*point(i))[None]),
                        ANSWER, 4, z=15) for i, p in enumerate(panels)]
        off = np.linalg.norm(D["answer_point"] - D["centers"][:, None], axis=2)  # example, state

        chips = {}
        for name, color, x in (("shallow", SHALLOW, -1.7), ("deep", DEEP, 1.7)):
            word = put(text(name, 34, color), x, 3.2)
            quiet = put(text(f"{name}: silenced", 34, "#6d7885"), x * 1.35, 3.2)
            chips[name] = (word, quiet)

        def names(state: int, key: str = "answer_name") -> list[Any]:
            """The model's names, in yellow where they are right and red where they are wrong."""
            out = []
            for i, x in enumerate(xs):
                right = D[key][i, state] == D["shapes"][i]
                out.append(put(text(NAMES[D[key][i, state]], 36, ANSWER if right else "#ff6b6b"), x, -1.72))
            return out

        def distances(state: int) -> list[Any]:
            return [put(text(f"{miss:.{int(miss < 10)}f} px off", 26, INK), x, -2.25)
                    for miss, x in zip(off[:, state], xs)]

        def typical(silenced: str, key: str) -> np.ndarray:
            return scores("decay_joint_e1500", key, ROLES, condition=f"without_{silenced}")

        def note(s: str) -> Any:
            return put(text(f"three trained models, all sizes: {s}", 23, MUTED), 0, -2.76)

        self.add(*panels, *(m for group in (*misses, *zip(*dots), *zip(*truths))
                            for m in (group if isinstance(group, tuple) else (group,))))
        self.play(*self.fade(1, panels), *map(FadeIn, [*sizes, chips["shallow"][0], chips["deep"][0]]), run_time=0.5)
        self.say("With both branches, the point and the name are right.")
        called, far = names(0), distances(0)
        self.play(*self.fade(1, dots, truths), *map(FadeIn, [*called, *far]), run_time=0.5)
        self.hold(2.6)

        self.say("Shallow one silenced: the point stays on the shape.", parts={"Shallow one silenced": SHALLOW})
        after = [*distances(1), note(f"typically {span(typical('8x4', 'median_px'), 1)} px off")]
        self.play(FadeOut(chips["shallow"][0]), FadeIn(chips["shallow"][1]), *map(FadeOut, [*called, *far]),
                  run_time=0.4)
        self.play(state.animate.set_value(1), *map(FadeIn, after), run_time=0.6)
        self.hold(2.4)
        called = [*names(1), note(f"{span(100 * typical('8x4', 'accuracy_at_true_center'))}% named correctly")]
        self.say("But it calls every shape a rectangle.")
        self.play(LaggedStart(*map(FadeIn, called), lag_ratio=0.3), FadeOut(after.pop()), run_time=1)
        self.hold(2.6)

        far, after = after, [*distances(2), note(f"typically {span(typical('8x6', 'median_px'))} px off")]
        self.play(FadeOut(chips["shallow"][1]), FadeIn(chips["shallow"][0]), *map(FadeOut, [*called, *far]),
                  state.animate.set_value(0), run_time=0.5)
        self.say("Deep one silenced: the point flies off.", parts={"Deep one silenced": DEEP})
        self.play(FadeOut(chips["deep"][0]), FadeIn(chips["deep"][1]), run_time=0.3)
        state.set_value(2)
        fly = ValueTracker(0)

        def away(i: int) -> np.ndarray:
            points = D["answer_point"][i]
            return points[0] + (points[2] - points[0]) * fly.get_value()
        for i, p in enumerate(panels):
            for old, new in zip(dots[i], marker(p, lambda i=i: away(i), ANSWER, 0.1)):
                old.redraw = new.redraw
            misses[i].redraw = lambda m, i=i, p=p: m.set_segments(p.spot(*D["centers"][i])[None],
                                                                  p.spot(*away(i))[None])
        self.play(fly.animate.set_value(1), *self.fade(1, misses), *map(FadeIn, after), run_time=1.1)
        self.hold(2.7)
        self.say("Asked at the true center, it still names most shapes.")
        called = [*names(2, "answer_name_at_true_center"),
                  note(f"{span(100 * typical('8x6', 'accuracy_at_true_center'))}% named correctly")]
        self.play(*self.fade(0, dots, misses), *map(FadeOut, after), LaggedStart(*map(FadeIn, called), lag_ratio=0.2),
                  run_time=0.8)
        self.hold(3)


class Split(Explainer):
    """The same split of work in all nine models that were trained together from scratch."""

    runs = ("decay_joint_e1500", "decay_joint_e500", "joint_8x4_8x6_long")

    def construct(self) -> None:
        self.say("So one branch finds WHERE, and the other says WHAT.", parts={"WHERE": DEEP, "WHAT": SHALLOW})
        words = []
        for x, name, job, color in ((-3.5, "deep", "WHERE", DEEP), (3.5, "shallow", "WHAT", SHALLOW)):
            words.append(VGroup(text(f"the {name} one finds" if x < 0 else f"the {name} one says", 40, MUTED)
                                .move_to([x, 1.75, 0]), text(job, 150, color).move_to([x, 0.2, 0])))
        self.play(LaggedStart(*map(FadeIn, words), lag_ratio=0.4, run_time=1.2))
        self.hold(2)

        left, right, low, high = -0.6, 6.3, -1.75, 3.2

        def place(named: Any, px: Any) -> np.ndarray:
            """Where on the chart: names right, 0 to 1, and px off, on a log scale from 0.1 to 100."""
            named, px = np.asarray(named, float), np.asarray(px, float)
            up = np.log10(px / 0.1) / 3
            return np.stack([left + named * (right - left), low + up * (high - low), 0 * named], axis=-1)
        ticks = np.array([0.1, 1, 10, 100])
        rules = Drawn(lambda m: m.set_segments(place(0 * ticks, ticks), place(0 * ticks + 1, ticks)), "#2b343e", 1.5)
        axes = Drawn(lambda m: m.set_segments(place([0, 0], [0.1, 0.1]), place([0, 1], [100, 0.1])), MUTED, 2)
        labels = [*(text(f"{t:g} px", 21, MUTED).move_to(place(0, t) + [-0.5, 0, 0]) for t in ticks),
                  *(text(f"{t}%", 21, MUTED).move_to(place(t / 100, 0.1) + [0, -0.25, 0]) for t in (0, 50, 100)),
                  text("names right, at the true center", 23, MUTED).move_to(place(0.5, 0.1) + [0, -0.62, 0]),
                  text("point off by", 23, MUTED).move_to(place(0, 100) + [-0.25, 0.32, 0]),
                  text("one dot: one training,", 23, MUTED).move_to([-4.7, -1.95, 0]),
                  text("average over all shape sizes", 23, MUTED).move_to([-4.7, -2.3, 0])]
        self.add(rules, axes)
        self.say("Nine models trained from scratch, and nine times this split.")
        self.play(*(w.animate.scale(0.62).move_to([-4.7, y, 0]) for w, y in zip(words, (2.35, 0.05))), run_time=0.8)
        self.play(*self.fade(1, rules, axes), *map(FadeIn, labels), run_time=0.4)
        groups = (("both", INK, "both working", -1), ("without_8x4", SHALLOW, "shallow silenced", 1),
                  ("without_8x6", DEEP, "deep silenced", -1))
        for condition, color, name, side in groups:
            named, px = (np.concatenate([scores(r, key, ROLES, condition=condition).mean(axis=1) for r in self.runs])
                         for key in ("accuracy_at_true_center", "median_px"))
            assert len(px) == 9
            spots = place(named, px)
            turn = np.linspace(0, 2 * np.pi, 33)
            ring = 0.1 * np.stack([np.cos(turn), np.sin(turn), 0 * turn], axis=1)
            dots = [Drawn(lambda m, s=s: m.set_points_as_corners(s + ring), color, 0, fill=0.85, z=5) for s in spots]
            label = text(name, 27, color)  # beside its dots
            edge = spots[:, 0].min() if side < 0 else spots[:, 0].max()
            height = spots[:, 1].max() if side > 0 else np.median(spots[:, 1])
            label.move_to([edge + side * (0.3 + label.width / 2), height, 0])
            self.add(*dots)
            self.play(LaggedStart(*(AnimationGroup(*self.fade(1, d)) for d in dots), lag_ratio=0.15),
                      FadeIn(label), run_time=0.8)
        self.hold(1.9)
        self.say("Nobody asked them to.")
        self.hold(3)


class Worth(Explainer):
    """What joining gained: fewer parameters and less training, not a better end result."""

    def construct(self) -> None:
        shallow, deep, joined = (int(n) for n in D["parameters"])
        sizes = {r["run"][:-3]: r["params"] for r in SCORES if r["run"].startswith(("size_w8d6", "decay_"))}
        rows = (("one bigger", 2.2, "#8a94a0"), ("two joined", 0.65, ""), ("one small", -0.9, DEEP))
        runs = {"one bigger": ("decay_w16d6_e500", "decay_w16d6_e1500"), "one small": ("decay_w8d6_e500", "size_w8d6"),
                "two joined": ("decay_joint_e500", "decay_joint_e1500")}
        left, long, columns = -4.1, 3.6, (1.2, 4.0, 5.9)
        biggest = sizes["decay_w16d6_e1500"]
        assert joined == sizes["decay_joint_e1500"]

        def bar(y: float, start: float, count: int, color: str) -> Drawn:
            a, b = (left + long * n / biggest for n in (start, start + count))
            return Drawn(lambda m: m.set_loop(np.array([[a, y + 0.3, 0], [b, y + 0.3, 0], [b, y - 0.3, 0],
                                                        [a, y - 0.3, 0]])), color, 0, fill=1)

        def solved(run: str) -> int:
            return int(((scores(run, "median_px") <= 2) & (scores(run, "accuracy") >= 0.99)).all(axis=1).sum())
        bars, names = [], []
        cells: list[list[Any]] = [[], [], []]  # one list per column
        for name, y, color in rows:
            short, full = runs[name]
            bars += [bar(y, 0, shallow, SHALLOW), bar(y, shallow, joined - shallow, DEEP)] if name == "two joined" \
                else [bar(y, 0, sizes[full], color)]
            names += [put(text(name, 32), -5.65, y - 0.12),
                      text(f"{sizes[full]:,} parameters", 24, MUTED).move_to([left, y - 0.58, 0], [-1, 0, 0])]
            miss = scores(full, "median_px").mean(axis=0)  # over the three trainings, for each size
            cells[0].append(put(text(f"{span(miss, 2)} px", 32), columns[0], y - 0.12))
            for column, x, run in zip(cells[1:], columns[1:], (short, full)):
                n = solved(run)
                column.append(put(text(f"{n} of 3", 34, INK if n == 3 else "#7d8793"), x, y - 0.12))
        heads = [[put(text("typical miss", 23, MUTED), columns[0], 3.6),
                  put(text("after 1,500 epochs", 23, MUTED), columns[0], 3.24)],
                 [put(text("solved the task after", 23, MUTED), sum(columns[1:]) / 2, 3.6),
                  put(text("500 epochs", 23, MUTED), columns[1], 3.24)],
                 [put(text("1,500 epochs", 23, MUTED), columns[2], 3.24)]]
        notes = [put(text(s, 21, MUTED), 0, y) for s, y in (
            ("Solved: typically within 2 px, and at least 99% of names right, at every shape size.", -2.3),
            ("Three trainings each, with a shrinking learning rate and 1,000 new images per epoch.", -2.65))]
        self.add(*bars)
        self.say(f"Joined, they match one network {biggest / joined:.1f} times their size.")
        self.play(*self.fade(1, bars), *map(FadeIn, names), run_time=0.6)
        self.play(*map(FadeIn, [*heads[0], *cells[0]]), run_time=0.4)
        self.hold(2.8)
        self.say("They also got there with less training.")
        self.play(*map(FadeIn, [*heads[1], *cells[1], *notes]), run_time=0.5)
        self.hold(3.1)
        self.say("But trained for longer, all three solve the task.")
        self.play(*map(FadeIn, [*heads[2], *cells[2]]), run_time=0.5)
        self.hold(2.9)
        self.say("Joining saved parameters and training, not precision.", ANSWER)
        self.hold(3.6)


PARTS = (TwoNetworks, Join, Expected, Silenced, WhatBreaks, Split, Worth)  # in playing order
