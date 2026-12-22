"""Report 2: why a shallow model cannot find the middle of a large shape.

Every image, feature map and output here is real, written by ``export_activations.py``.
See ``animations/README.md`` for how to render this.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from manim import (
    DOWN,
    RIGHT,
    UP,
    AnimationGroup,
    Dot,
    FadeIn,
    FadeOut,
    LaggedStart,
    ValueTracker,
    config,
    linear,
)

from animations.plates import (
    BG,
    INK,
    MIDDLE,
    MUTED,
    UNKNOWN,
    Block,
    Cone,
    Drawn,
    Explainer,
    Layer,
    Panel,
    View,
    heat,
    text,
    windows,
)

D = np.load(Path(__file__).parents[1] / "docs/reports/data/02_activations.npz")
SHALLOW, DEEP, MAPS, KERNEL = "#f47230", "#00b894", "#5aa9e6", "#ffd84d"
OUTPUT = (29, 18)  # the output pixel that gets traced (row, column), near the large shape's center
STAGE = (-3.5, 0.5, 5.8)  # where the image sits (x, y, side) while the first layer reads it
SEEN = (-4.6, 0.3, 4.6)  # and later, next to what one output pixel sees
AROUND = (88, 112, 0), 176  # the part of the large image shown there: its center (column, row) and width in px

TURN, TILT, IMAGE_SIZE = 47.0, 9.0, 4.4
# layer sizes, and which of the exported channels goes in front of its stack
NETS = {
    "shallow": ((256, 128, 64, 32, 16, 32, 64, 64), (0, 2, 1, 3, 4, 4, 0, 0)),
    "deep": ((256, 128, 64, 32, 16, 8, 16, 32, 64, 64), (0, 0, 1, 2, 5, 3, 5, 4, 3, 0)),
}


def plate_size(n: int) -> float:
    """Drawn height of an n x n map. Compressed, or the 16x16 maps would be specks next to the image."""
    return IMAGE_SIZE * (n / 256) ** 0.45


def maps_for(which: str, net: str) -> list[list[np.ndarray]]:
    """What each layer computed for an image, as colors. Each map's brightness is scaled to its own peak."""
    out = [[D[which]]]
    for i, front in list(enumerate(NETS[net][1]))[1:-1]:
        layer = [heat(m, MAPS, m[1:-1, 1:-1].max()) for m in D[f"{which}_{net}_layer{i}"]]
        out.append(layer[:front] + layer[front + 1:] + [layer[front]])
    return [*out, [heat(D[f"{which}_{net}_heatmap"], SHALLOW if net == "shallow" else DEEP)]]


def positions(net: str, gap: float = 0.34) -> list[float]:
    """Spread the layers along the axis so that they are evenly spaced on screen."""
    cos, sin = np.cos(np.radians(TURN)), np.sin(np.radians(TURN))
    sizes, xs = [plate_size(n) for n in NETS[net][0]], [0.0]
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        xs.append(xs[-1] + ((a + b) / 2 * sin + gap) / cos + (0.45 if i else 0))
    return xs


def build(view: View, which: str, net: str) -> list[Layer]:
    sizes = NETS[net][0]
    names = [f"{n}×{n}" for n in sizes[:-1]] + ["output"]
    return [Layer(view, *args) for args in zip(maps_for(which, net), positions(net), map(plate_size, sizes), names)]


def whole(net: str) -> dict[str, Any]:
    """The pose that shows a whole network."""
    x = positions(net)[-1]
    return {"plain": (TURN, TILT, 0), "center": (x * 0.475, 0.35, 0), "width": x * np.cos(np.radians(TURN)) + 4.3}


def facing(x: float, y: float, side: float) -> dict[str, Any]:
    """The pose that shows the image plate flat, at this place and size on screen."""
    k = side / IMAGE_SIZE
    return {"plain": (90, 0, 0), "center": (0, (MIDDLE[1] - y) / k, x / k), "width": config.frame_width / k}


def uncropped() -> tuple[float, float, float]:
    """Where the whole large image sits when its ``AROUND`` part is at ``SEEN``."""
    k = SEEN[2] / AROUND[1]
    return SEEN[0] + (128 - AROUND[0][0]) * k, SEEN[1] - (128 - AROUND[0][1]) * k, 256 * k


def seen(cell: tuple[int, int], downs: int) -> list[Any]:
    """The (rows, columns) one output cell depends on in each layer, from the image up to the output."""
    rows, cols = (windows(c, downs - 2, downs) for c in cell)
    return [*zip(rows, cols)][::-1] + [((cell[0],) * 2, (cell[1],) * 2)]


def face_image(scene: Explainer, view: View, rest: list[Any]) -> None:
    """Fade the rest of the network and turn the image, with the window on it, toward the viewer."""
    scene.play(*scene.fade(0, rest, run_time=0.35), view.pose.animate(run_time=1.1).to(**facing(*uncropped())))


class Samples(Explainer):
    """Real images from the generator, the task, and what an image is made of."""

    def construct(self) -> None:
        pictures = [*D["samples"][:30], D["large"]]
        centers = [*D["sample_centers"][:30], D["large_center"]]
        pictures.insert(11, D["small"])
        centers.insert(11, D["small_center"])
        wall = [Panel(p, ((i % 8 - 3.5) * 1.68, 0.55 + (1.5 - i // 8) * 1.68), 1.56) for i, p in enumerate(pictures)]
        self.add(*wall)
        self.play(LaggedStart(*(a for p in wall for a in self.fade(1, p)), lag_ratio=0.04, run_time=1.6))
        self.say("Every image has one shape. The model has to find its center.")
        dots = [Dot(p.spot(*c), radius=0.075, color="#ffffff", stroke_color="#000000", stroke_width=2.5)
                for p, c in zip(wall, centers)]
        self.play(LaggedStart(*(FadeIn(d, scale=3) for d in dots), lag_ratio=0.05, run_time=1.5))
        self.hold(0.6)
        star = wall[11].set_z_index(5)
        self.play(*self.fade(0, wall[:11], wall[12:]), *map(FadeOut, dots),
                  star.pose.animate.to(plain=(0, STAGE[1], STAGE[2])), run_time=0.9)
        grid = star.grid()
        self.add(grid)
        self.say("Up close, an image is just a grid of colored pixels.")
        self.play(star.pose.animate.to(center=(94, 104, 0), width=16), run_time=1.6)
        self.show(grid, run_time=0.3)
        self.hold(0.8)


class Convolution(Explainer):
    """One real first-layer channel: 3x3 pixels in, one number out, hop two pixels, repeat."""

    def construct(self) -> None:
        x, y, side = STAGE
        image = Panel(D["small"], (0, y), side, (94, 104), 16, shown=1)
        values = D["small_edges"].astype(float)
        colors = heat(values, MAPS, 9)
        out = Panel(np.full_like(colors, UNKNOWN), (-x, y), side / 2, (47, 52), 8, z=1)
        known = np.zeros(values.shape, bool)
        at = ValueTracker(45)  # column of the output cell being computed
        row = [52]

        def reads() -> Any:
            r, c = row[0], at.get_value()
            return image.corners((2 * r - 1, 2 * r + 1), (2 * c - 1, 2 * c + 1))

        def writes() -> Any:
            return out.corners((row[0], row[0]), (at.get_value(), at.get_value()))
        box = Drawn(lambda m: m.set_loop(reads()), KERNEL, 5, z=3)
        cell = Drawn(lambda m: m.set_loop(writes()), KERNEL, 4, z=3)
        rays = Drawn(lambda m: m.set_segments(reads()[[1, 2]], writes()[[0, 3]]), KERNEL, 2, z=2)
        grids, rim = [image.grid(), out.grid()], out.frame()
        grids[0].shown.set_value(1)
        self.add(image, out, *grids, rim, box, cell, rays)

        def compute(col: int) -> None:
            known[row[0], col] = True
            out.cells = np.where(known[..., None], colors, UNKNOWN)

        number: Any = None

        def write(col: int) -> None:
            nonlocal number
            if number:
                self.remove(number)
            v = values[row[0], col]
            number = text(f"{v:.1f}", 54, "#ffffff" if v > 1 else MUTED).move_to([-x, y - 2.1, 0])
            self.add(number)
            compute(col)

        self.play(image.pose.animate.to(plain=STAGE), run_time=0.7)
        self.say("A layer looks at 3×3 pixels and turns them into one number.")
        self.show(box, run_time=0.3)
        self.show(out, rim, grids[1], cell, rays, run_time=0.5)
        write(45)
        self.hold(0.8)
        for col in range(46, 50):
            if col == 46:
                self.say("Flat color gives almost nothing. An edge lights it up.")
            self.play(at.animate.set_value(col), run_time=0.3)
            write(col)
            self.hold(0.8 if col == 46 else 0.3)
        self.hold(0.3)
        self.remove(number)

        # the rest of the shape, quickly
        order = [(r, c) for r in range(40, 57) for c in range(43, 64)]
        step = ValueTracker(0)

        def scan(_: Any) -> None:
            i = min(int(step.get_value()), len(order) - 1)
            for r, c in order[:i + 1]:
                known[r, c] = True
            out.cells = np.where(known[..., None], colors, UNKNOWN)
            row[0] = order[i][0]
            at.set_value(order[i][1])
        self.say("It hops 2 pixels at a time, so the result is half the size.")
        self.play(image.pose.animate.to(center=(107, 97, 0), width=44),
                  out.pose.animate.to(center=(53.5, 48.5, 0), width=22), *self.fade(0, rays), run_time=0.8)
        step.add_updater(scan)
        self.add(step)
        self.play(step.animate.set_value(len(order) - 1), run_time=2, rate_func=linear)
        step.clear_updaters()
        known[:] = True
        out.cells = colors
        self.hide(box, cell, grids, run_time=0.3)
        sizes = [text(s, 28, MUTED).move_to([p.pose.points[0, 0], y - p.pose.points[0, 2] / 2 - 0.35, 0])
                 for p, s in ((image, "256×256"), (out, "128×128"))]
        self.play(image.pose.animate.to(center=(128, 128, 0), width=256),
                  out.pose.animate.to(center=(64, 64, 0), width=128), *map(FadeIn, sizes), run_time=1.1)
        self.hold(0.7)
        self.play(*self.fade(0, out, rim), *map(FadeOut, sizes), run_time=0.4)


class TheNetwork(Explainer):
    """The image turns to become the first layer; real activations flow through to the output."""

    def construct(self) -> None:
        view = View(0, 0, (0, 0, 0), 1)
        view.pose.to(**facing(*STAGE))  # exactly where the flat image was
        net = build(view, "small", "shallow")
        for layer in net:
            self.add(*layer.parts)
        net[0].front.shown.set_value(1)
        net[0].front.filled.set_value(1)
        self.say("Do that again on the result, and again.")
        self.play(view.pose.animate.to(**whole("shallow")), run_time=1.6)
        self.play(*self.fade(1, net[0]), run_time=0.2)

        def flow(layers: list[Layer], seconds: float, maps: Any = None) -> Any:
            return LaggedStart(*(AnimationGroup(*self.fade(1, layer), *layer.compute(maps and maps[i]))
                                 for i, layer in enumerate(layers)), lag_ratio=0.55, run_time=seconds)
        self.play(flow(net[1:5], 2))
        self.say("Then back up, to a map that should light up at the center.")
        self.play(flow(net[5:], 1.5))
        self.hold(0.3)
        close = {"center": (net[7].x.get_value(), 0, 0), "width": 6}
        self.play(view.pose.animate.to(**close), run_time=1.1)
        self.say("A small shape gives one sharp point.")
        self.hold(1)

        self.say("Now a large shape.")
        self.play(view.pose.animate.to(**whole("shallow")), run_time=1)
        self.play(flow(net, 1.9, maps_for("large", "shallow")))
        self.play(view.pose.animate.to(**close), run_time=1.1)
        self.say("A whole flat block. Why?", SHALLOW)
        self.hold(1.4)


class Trace(Explainer):
    """Follow one output pixel back to the part of the image it was computed from."""

    def construct(self) -> None:
        view = View(TURN, TILT, (positions("shallow")[7], 0, 0), 6)
        net = build(view, "large", "shallow")
        for layer in net:
            self.add(*layer.parts)
            for p in [*layer.shown, *(plate.filled for plate in layer.plates)]:
                p.set_value(1)
        cells = seen(OUTPUT, 4)
        blocks: list[Any] = [Block(layer, c, SHALLOW if i != 7 else INK, name=i != 7)
                             for i, (layer, c) in enumerate(zip(net, cells))]
        cones: list[Any] = [Cone(net[i], cells[i], net[i + 1], cells[i + 1], SHALLOW) for i in range(7)]
        for thing in (*blocks, *cones):
            self.add(*thing.parts)

        def look(i: int, width: float) -> Any:
            rows, cols = cells[i]
            x, y, z = net[i].front.world([sum(cols) / 2 + 0.5], [sum(rows) / 2 + 0.5])[0]
            return view.pose.animate.to(center=(x + 0.15 * width, y * 0.6, z * 0.6), width=width)

        def back(i: int, width: float, seconds: float) -> None:
            """Reach from layer i + 1 back to layer i."""
            self.play(*self.fade(1, cones[i]), run_time=0.1)
            self.play(cones[i].grown.animate.set_value(1), look(i, width), run_time=seconds)
            self.show(blocks[i], run_time=0.25)

        self.say("Take one pixel of the output. What was it computed from?")
        far = ValueTracker(20)  # a frame closes in on the pixel

        def closing() -> Any:
            return tuple((c - far.get_value(), c + far.get_value()) for c in OUTPUT)
        aim = Block(net[7], closing, INK, name=False).rim
        self.add(aim)
        blocks[7].rim.set_stroke(BG, 7)
        self.play(look(7, 2.6), *self.fade(1, aim), run_time=0.7)
        self.play(far.animate.set_value(0.8), *self.fade(1, blocks[7]), run_time=0.7)
        self.hold(0.6)
        back(6, 4.2, 0.7)
        self.hide(aim, run_time=0.1)
        back(5, 4.2, 0.7)
        back(4, 3.9, 0.7)
        self.hold(0.2)

        # slowly, once: why 3 cells need 7
        self.say("Each value here came from 3×3 values one layer back.")
        (r0, _), (c0, _) = cells[4]
        hop = ValueTracker(0)  # which of the 3x3 cells: its (row, column) steps from the middle one
        hop.set(points=np.zeros((1, 3)))

        def cell() -> Any:
            r, c = hop.points[0, :2] + (r0 + 1, c0 + 1)
            return (r, r), (c, c)

        def under() -> Any:
            (r, _), (c, _) = cell()
            return (2 * r - 1, 2 * r + 1), (2 * c - 1, 2 * c + 1)
        one: list[Any] = [Block(net[4], cell, KERNEL, name=False), Block(net[3], under, KERNEL, name=False),
                          Cone(net[3], under, net[4], cell, KERNEL)]
        for thing in one:
            self.add(*thing.parts)
        self.play(*self.fade(1, one[0], one[2]), look(3, 4.6), run_time=0.9)
        self.play(one[2].grown.animate.set_value(1), run_time=0.6)
        self.show(one[1], run_time=0.2)
        self.hold(0.6)
        self.say("One cell over here is two cells over there.")
        for step in ((-1, -1), (-1, 1), (1, 1), (1, -1), (0, 0)):
            self.play(hop.animate.set(points=np.array([[*step, 0]], float)), run_time=0.4)
        self.say("So 3 cells need 7.", SHALLOW)
        self.play(*self.fade(1, cones[3]), run_time=0.1)
        self.play(cones[3].grown.animate.set_value(1), *self.fade(0, one), run_time=0.7)
        self.show(blocks[3], run_time=0.2)
        self.hold(0.7)
        self.say("Every layer further back doubles it.")
        back(2, 7, 0.8)
        back(1, 11, 0.8)
        self.play(*self.fade(1, cones[0]), run_time=0.1)
        self.play(cones[0].grown.animate.set_value(1), view.pose.animate.to(**whole("shallow")), run_time=1.2)
        self.show(blocks[0], run_time=0.3)
        self.say("So this pixel only sees a 63×63 window of the image.")
        self.hold(1.2)
        face_image(self, view, [*net[1:], net[0].label, *blocks[1:], blocks[0].name, blocks[0].fill, *cones])


class Sees(Explainer):
    """Slide the window over the image and compare what it sees with what the model answers."""

    net, downs, color = "shallow", 4, SHALLOW

    def construct(self) -> None:
        self.build()
        self.say("All it sees is flat purple.")
        self.show(self.sight, self.crop, self.crop_rim, self.rays, run_time=0.5)
        self.reveal(OUTPUT)
        self.hold(1.2)
        self.say("Look from other spots: same view, same answer.")
        for cell in ((29, 22), (33, 22), (33, 18)):
            self.move_to_cell(cell)
        self.say("Only when an edge comes into view does the answer change.")
        self.move_to_cell((33, 30), 1)
        self.hold(1)
        self.say("So every spot that sees only purple lights up.", self.color)
        self.sweep()
        flat = self.flat()
        assert self.answer[flat].min() > self.answer[~flat].max()  # what the caption below says
        rows, cols = (np.flatnonzero(flat.any(axis=a)) for a in (1, 0))
        proof = Drawn(lambda m: m.set_loop(self.out.corners((rows[0], rows[-1]), (cols[0], cols[-1]))), INK, 4, z=6)
        self.add(proof)
        self.say(f"The {flat.sum()} brightest pixels are the {flat.sum()} that see only purple.")
        self.show(proof, run_time=0.4)
        self.hold(1.8)

    def build(self) -> None:
        x, y, side = SEEN
        self.image = Panel(D["large"], uncropped()[:2], uncropped()[2], shown=1)
        self.answer = D[f"large_{self.net}_heatmap"].astype(float)
        self.colors = heat(self.answer, self.color)
        self.known = np.zeros((64, 64), bool)
        self.out = Panel(np.full_like(self.colors, UNKNOWN), (-x, y), side, (20, 28), 36)
        self.crop = Panel(D["large"], (0, y + 0.55), 3.5, z=1)
        self.spot = ValueTracker(0)  # the current output cell: its (row, column)
        self.spot.set(points=np.array([[*OUTPUT, 0]], float))
        self.box = ValueTracker(0)  # its window: (first, last) row, then (first, last) column
        self.box.set(points=self.window_of(OUTPUT))
        self.window = Drawn(lambda m: m.set_loop(self.image.corners(*self.view())), self.color, 5, z=3, shown=1)
        self.sight = Drawn(lambda m: m.set_loop(self.out.corners(*((c, c) for c in self.spot.points[0, :2]))), INK, 3,
                           z=7)
        self.crop_rim = Drawn(lambda m: m.set_loop(self.crop.corners(*self.view())), self.color, 5, z=2)
        self.rays = Drawn(lambda m: m.set_segments(self.image.corners(*self.view())[[1, 2]],
                                                   self.crop.corners(*self.view())[[0, 3]]), self.color, 1.5, z=2)

        def follow(_: Any) -> None:
            rows, cols = self.view()
            self.crop.only = rows, cols
            self.crop.pose.to(center=(sum(cols) / 2 + 0.5, sum(rows) / 2 + 0.5, 0), width=2 ** (self.downs + 2) - 1)
        self.crop.pose.add_updater(follow)
        # the shape's outline on the output map, which has one cell for every 4 pixels
        ys, xs = np.nonzero(self.inside())
        tips = np.array([(xs[i], ys[i]) for i in (ys.argmin(), xs.argmax(), ys.argmax(), xs.argmin())]) / 4
        ghost = Drawn(lambda m: m.set_loop(self.out.spot(*tips.T)), MUTED, 1.5, z=5)
        heads = [text(s, 26, MUTED).move_to([p.pose.points[0, 0] if p is not self.image else x, 3.05, 0]) for p, s in
                 ((self.image, "the image"), (self.crop, "what one output pixel sees"), (self.out, "the real output"))]
        rim = self.out.frame()
        self.number: Any = None
        self.add(self.crop.pose, self.image, self.out, rim, ghost, self.crop, self.crop_rim, self.window, self.sight,
                 self.rays)
        self.play(self.image.pose.animate.to(SEEN, *AROUND), *self.fade(1, self.out, rim, ghost), *map(FadeIn, heads),
                  run_time=0.7)

    def inside(self) -> np.ndarray:
        """Which image pixels belong to the shape."""
        x, y = D["large_center"].astype(int)
        return (D["large"] == D["large"][y, x]).all(axis=-1)

    def window_of(self, cell: Any) -> np.ndarray:
        return np.array([[*windows(c, self.downs - 2, self.downs)[-1], 0] for c in cell], float)

    def view(self) -> Any:
        """The window being shown, as (rows, columns)."""
        return tuple(self.box.points[0, :2]), tuple(self.box.points[1, :2])

    def flat(self) -> np.ndarray:
        """Which output cells have only the shape's color in their window."""
        inside = self.inside()
        spans = [windows(c, self.downs - 2, self.downs)[-1] for c in range(64)]
        return np.array([[min(a, c) >= 0 and max(b, d) < 256 and inside[a:b + 1, c:d + 1].all() for c, d in spans]
                         for a, b in spans])

    def reveal(self, cell: tuple[int, int]) -> None:
        self.known[cell] = True
        self.out.cells = np.where(self.known[..., None], self.colors, UNKNOWN)
        if self.number:
            self.remove(self.number)
        v = self.answer[cell]
        self.number = text(f"its answer: {v:.2f}", 36, self.color if v > 0.1 else MUTED).move_to([0, -1.75, 0])
        self.add(self.number)

    def look_from(self, cell: tuple[int, int]) -> list[Any]:
        return [self.spot.animate.set(points=np.array([[*cell, 0]], float)),
                self.box.animate.set(points=self.window_of(cell))]

    def move_to_cell(self, cell: tuple[int, int], seconds: float = 0.6) -> None:
        self.remove(self.number)
        self.play(*self.look_from(cell), run_time=seconds)
        self.reveal(cell)
        self.hold(0.35)

    def sweep(self) -> None:
        """Compute the output column by column, showing the window for the traced pixel's row."""
        self.remove(self.number)
        self.play(*self.look_from((OUTPUT[0], 3)), run_time=0.6)
        col = ValueTracker(3)

        def fill(_: Any) -> None:
            c = round(col.get_value())
            self.spot.set(points=np.array([[OUTPUT[0], c, 0]], float))
            self.box.set(points=self.window_of((OUTPUT[0], c)))
            self.known[:, :c + 1] = True
            self.out.cells = np.where(self.known[..., None], self.colors, UNKNOWN)
        col.add_updater(fill)
        self.add(col)
        self.play(col.animate.set_value(37), run_time=3, rate_func=linear)
        col.clear_updaters()
        self.known[:] = True
        self.play(*self.look_from(OUTPUT), *self.fade(0, self.sight), run_time=0.6)


class OneMoreLayer(Explainer):
    """Insert a layer into the network and trace the same output pixel again."""

    def construct(self) -> None:
        view = View(TURN, TILT, (0, 0, 0), 1)
        view.pose.to(**whole("shallow"))
        old, new = build(view, "large", "shallow"), build(view, "large", "deep")
        for layer in (*old, *new):
            self.add(*layer.parts)
        for layer in old:
            for p in [*layer.shown, *(plate.filled for plate in layer.plates)]:
                p.set_value(1)
        self.say("Now give the model one more layer.")
        # the old layers slide to where their counterparts sit in the deeper model, then hand over to it
        same = [0, 1, 2, 3, 4, 7, 8, 9]
        self.play(*(o.x.animate.set_value(new[i].x.get_value()) for o, i in zip(old, same)),
                  view.pose.animate.to(**whole("deep")), run_time=1.1)
        for o, i in zip(old, same):
            for plate, was in zip(new[i].plates, o.plates):
                plate.before = was.cells
            for p in new[i].shown:
                p.set_value(1)
            self.remove(*o.parts)
        added = new[5:7]
        for rim in (r for layer in added for r in layer.rims):
            rim.set_stroke(DEEP, 3)
        self.say("Halve once more, and scale back up once more.")
        self.play(*self.fade(1, *added), run_time=0.6)
        self.play(LaggedStart(*(AnimationGroup(*layer.compute()) for layer in new), lag_ratio=0.4, run_time=2.2))
        self.say("Trace the same pixel again.")
        cells = seen(OUTPUT, 5)
        blocks: list[Any] = [Block(layer, c, DEEP if i != 9 else INK, name=i != 9)
                             for i, (layer, c) in enumerate(zip(new, cells))]
        cones: list[Any] = [Cone(new[i], cells[i], new[i + 1], cells[i + 1], DEEP) for i in range(9)]
        for thing in (*blocks, *cones):
            self.add(*thing.parts)
        self.show(blocks[9], run_time=0.2)
        for i in reversed(range(9)):
            self.play(*self.fade(1, cones[i]), cones[i].grown.animate.set_value(1), run_time=0.27)
            self.show(blocks[i], run_time=0.07)
        before = Block(new[0], seen(OUTPUT, 4)[0], SHALLOW, name=False)
        for part in before.parts:
            part.set_z_index(part.z_index + 0.1)  # over the cone
        self.add(*before.parts)
        self.say("One more doubling: the window went from 63 to 127.", DEEP)
        self.show(before, run_time=0.3)
        self.hold(1.2)
        face_image(self, view, [*new[1:], new[0].label, *blocks[1:], blocks[0].name, blocks[0].fill, *cones, before])


class SeesFurther(Sees):
    """The same slide, with the window of the deeper model."""

    net, downs, color = "deep", 5, DEEP

    def construct(self) -> None:
        self.build()
        self.say("Now the edges are in view.")
        self.show(self.sight, self.crop, self.crop_rim, self.rays, run_time=0.5)
        self.reveal(OUTPUT)
        self.hold(1)
        self.say("Move, and the view changes. So does the answer.")
        for cell in ((29, 26), (37, 26), (37, 18)):
            self.move_to_cell(cell)
        self.say("So only the center lights up.", self.color)
        self.sweep()
        self.hold(1.2)


class Result(Explainer):
    """The report's numbers, drawn to scale on the image."""

    def construct(self) -> None:
        cx, cy = D["large_center"]
        x, y, side = STAGE
        image = Panel(D["large"], (x, y), side, shown=1)
        center = Drawn(lambda m: m.set_segments(image.spot([cx - 0.6, cx], [cy, cy - 0.6]),
                                                image.spot([cx + 0.6, cx], [cy, cy + 0.6])), "#ffffff", 5, z=5)
        grid = image.grid(color="#5a3a90", width=1)

        def ring(radius: float, color: str) -> Drawn:
            turn = np.linspace(0, 2 * np.pi, 73)
            return Drawn(lambda m: m.set_points_as_corners(
                image.spot(cx + radius * np.cos(turn), cy + radius * np.sin(turn))), color, 6, fill=0.25, z=4)
        rings = [ring(7.6, SHALLOW), ring(1.2, DEEP)]
        self.add(image, center, grid, *rings)
        self.say("The typical miss on the largest shapes, drawn to scale.")
        self.show(center, run_time=0.3)
        self.play(image.pose.animate.to(center=(cx, cy, 0), width=26), run_time=1.3)
        self.show(grid, run_time=0.2)
        for ring_, color, miss, name, size, up in (
            (rings[0], SHALLOW, "7.6 px", "seeing 47 to 63 px", "25,710 parameters", 2.0),
            (rings[1], DEEP, "1.2 px", "seeing 95 to 127 px", "36,030 parameters", -0.4),
        ):
            words = [text(miss, 76, color), text(name, 30, INK), text(size, 26, MUTED)]
            words[0].move_to([0.2, up, 0], aligned_edge=np.array([-1, 0, 0]))
            words[1].next_to(words[0], RIGHT, buff=0.4).shift(UP * 0.22)
            words[2].next_to(words[1], DOWN, buff=0.12, aligned_edge=np.array([-1, 0, 0]))
            self.play(*self.fade(1, ring_), *map(FadeIn, words), run_time=0.6)
            self.hold(0.8)
        self.say("No training setting we tried did the same.")
        self.hold(2.2)


PARTS = (Samples, Convolution, TheNetwork, Trace, Sees, OneMoreLayer, SeesFurther, Result)  # in playing order
