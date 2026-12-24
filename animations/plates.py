"""Pieces shared by the report animations: real images and feature maps, drawn as grids of cells.

``Panel`` is a flat picture you can pan and zoom inside. ``View`` and ``Network`` draw a model as a row
of tilted plates, seen by a camera that can turn, pan and zoom. Things have a ``shown`` tracker, from
0 (invisible) to 1, which ``Explainer.show`` and ``Explainer.hide`` animate.
"""
from __future__ import annotations

import json
import os
import re
import wave
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from manim import (
    DOWN,
    LEFT,
    RESAMPLING_ALGORITHMS,
    AnimationGroup,
    FadeIn,
    FadeOut,
    ImageMobject,
    LaggedStart,
    ManimColor,
    Rectangle,
    Scene,
    Text,
    ValueTracker,
    VGroup,
    VMobject,
    always_redraw,
    config,
    linear,
)
from scipy.spatial import ConvexHull

BG, INK, MUTED = "#12161b", "#f2f2f2", "#a3abb5"
FONT = "Fira Sans"
config.background_color = BG
DARK = (33, 41, 51)  # a value of zero
UNKNOWN = (20, 25, 31)  # a cell that has not been computed yet
TURN, TILT, IMAGE_SIZE = 47.0, 9.0, 4.4  # how a network is seen, and how tall its image is drawn
MIDDLE = np.array([0, 0.45, 0])  # where the camera points, leaving room for a caption below

Cells = tuple[tuple[float, float], tuple[float, float]]  # (first, last) row and (first, last) column, inclusive


def text(s: str, size: float = 30, color: str = INK, parts: dict[str, str] | None = None) -> Any:
    """One line of text. ``parts`` gives some of its words another color."""
    return Text(s, font=FONT, font_size=size, color=color, line_spacing=0.8, t2c=parts or {})


def put(word: Any, x: float, y: float) -> Any:
    """Center a word on x, with the bottom of its first letter on y, so that words in a row line up. Signs, and a
    "y", do not stand on the line, so they do not count."""
    word.move_to([x, 0, 0])
    letters = word.original_text.replace(" ", "")
    first = next((i for i, c in enumerate(letters) if c not in "+\u2212×=…y"), 0)
    return word.shift([0, y - word[first].get_bottom()[1], 0])


def span(values: np.ndarray, digits: int = 0) -> str:
    return f"{values.min():.{digits}f} to {values.max():.{digits}f}"


def heat(values: np.ndarray, color: str, top: float | None = None) -> np.ndarray:
    """Numbers as colors: dark, through ``color``, to white at ``top`` (default: the largest value)."""
    v = np.clip(values.astype(float) / max(top or values.max(), 1e-6), 0, 1)[..., None]
    dark, mid = np.array(DARK), np.array(ManimColor(color).to_int_rgb())
    rgb = np.where(v < 0.7, dark + (mid - dark) * v / 0.7, mid + (255 - mid) * (v - 0.7) / 0.3)
    return rgb.astype(np.uint8)


def windows(cell: int, ups: int, downs: int) -> list[tuple[int, int]]:
    """The (first, last) cell of each earlier layer that one output cell depends on, along one axis.

    Goes back through ``ups`` transposed convolutions (4 wide, stride 2), then ``downs`` convolutions
    (3 wide, stride 2). The last entry is in image pixels.
    """
    first = last = cell
    found = [(first, last)]
    for _ in range(ups):
        first, last = (first - 1) // 2, (last + 1) // 2
        found.append((first, last))
    for _ in range(downs):
        first, last = 2 * first - 1, 2 * last + 1
        found.append((first, last))
    return found


class Pose(ValueTracker):
    """Three plain numbers, plus a center and a width that zoom evenly toward the target when animated."""

    def __init__(self, plain: Sequence[float], center: Sequence[float], width: float) -> None:
        super().__init__()
        self.set(points=np.array([plain, center, [np.log(width), 0, 0]], float))

    def to(self, plain: Any = None, center: Any = None, width: float | None = None) -> Pose:
        p = self.points.copy()
        p[0] = p[0] if plain is None else plain
        p[1] = p[1] if center is None else center
        p[2, 0] = p[2, 0] if width is None else np.log(width)
        self.set(points=p)
        return self

    def interpolate(self, start: Any, end: Any, alpha: float, path_func: Any = None) -> Pose:
        a, b = start.points, end.points
        p = a + (b - a) * alpha
        w0, w, w1 = np.exp([a[2, 0], p[2, 0], b[2, 0]])
        if abs(w1 - w0) > 1e-6:
            p[1] = a[1] + (b[1] - a[1]) * (w - w0) / (w1 - w0)
        self.set(points=p)
        return self

    @property
    def width(self) -> float:
        return float(np.exp(self.points[2, 0]))


class Lines(VMobject):
    """Separate straight lines that are cheap to move every frame."""

    def set_segments(self, starts: np.ndarray, ends: np.ndarray) -> None:
        k = np.array([0, 1 / 3, 2 / 3, 1])[None, :, None]
        self.set_points((starts[:, None] * (1 - k) + ends[:, None] * k).reshape(-1, 3))

    def set_loop(self, corners: np.ndarray) -> None:
        self.set_points_as_corners([*corners, corners[0], corners[1]])


class Drawn(Lines):
    """Lines redrawn every frame by ``draw(self)``, fading with ``shown``."""

    def __init__(self, draw: Any, color: str = INK, width: float = 4, fill: float = 0, z: float = 0,
                 shown: float = 0) -> None:
        super().__init__(stroke_color=color, stroke_width=width, fill_color=color, fill_opacity=fill)
        self.shown, self.fill, self.width_, self.redraw = ValueTracker(shown), fill, width, draw
        self.set_z_index(z)
        self.add_updater(Drawn.refresh)
        self.refresh()

    def refresh(self) -> None:
        shown = self.shown.get_value()
        if shown <= 0.001:
            self.clear_points()
            return
        self.redraw(self)
        self.set_stroke(opacity=shown if self.width_ else 0).set_fill(opacity=self.fill * shown)


class Panel(ImageMobject):
    """A flat square picture. ``pose`` holds its (x, y, side) and the (column, row) and width it shows."""

    def __init__(self, cells: np.ndarray, at: Sequence[float], side: float, center: Sequence[float] | None = None,
                 width: float | None = None, shown: float = 0, z: float = 0) -> None:
        super().__init__(np.zeros((2, 2, 3), np.uint8))
        self.cells, self.shown = cells, ValueTracker(shown)
        self.only: Cells | None = None  # leave out everything but these cells
        self.opacity: np.ndarray | None = None  # how solid each cell is, 0 to 1, for laying one picture over another
        self.solid = ValueTracker(1)  # at 1 all cells are solid, at 0 they are as see-through as ``opacity`` says
        rows, cols = cells.shape[:2]
        self.pose = Pose((at[0], at[1], side), (*(center or (cols / 2, rows / 2)), 0), width or cols)
        self.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        self.set_z_index(z)
        self.add_updater(Panel.redraw)
        self.redraw()

    def redraw(self) -> None:
        (x, y, side), (col, row, _), _ = self.pose.points
        n = max(2, round(side * config.pixel_height / config.frame_height))
        steps = ((np.arange(n) + 0.5) / n - 0.5) * self.pose.width
        rows, cols = np.floor(row + steps).astype(int), np.floor(col + steps).astype(int)
        h, w = self.cells.shape[:2]
        rgba = np.zeros((n, n, 4), np.uint8)
        rgba[..., :3] = self.cells[np.clip(rows, 0, h - 1)][:, np.clip(cols, 0, w - 1)]
        inside = ((rows >= 0) & (rows < h))[:, None] & ((cols >= 0) & (cols < w))[None]
        if self.only:
            (top, bottom), (left, right) = self.only
            inside &= ((rows >= top) & (rows <= bottom))[:, None] & ((cols >= left) & (cols <= right))[None]
        rgba[..., 3] = inside * round(255 * self.shown.get_value())
        if self.opacity is not None:
            cover = self.opacity[np.clip(rows, 0, h - 1)][:, np.clip(cols, 0, w - 1)]
            rgba[..., 3] = rgba[..., 3] * (cover + (1 - cover) * self.solid.get_value())
        self.pixel_array = rgba
        r = side / 2 if self.shown.get_value() > 0.001 else 0
        self.points = np.array([[x - r, y + r, 0], [x + r, y + r, 0], [x - r, y - r, 0], [x + r, y - r, 0]])

    def spot(self, col: Any, row: Any) -> np.ndarray:
        """Where a position in the picture, counted in cells from its top left, is on screen."""
        (x, y, side), (c, r, _), _ = self.pose.points
        col, row = np.broadcast_arrays(np.asarray(col, float), np.asarray(row, float))
        k = side / self.pose.width
        return np.stack([x + (col - c) * k, y - (row - r) * k, 0 * col], axis=-1)

    def corners(self, rows: Any, cols: Any) -> np.ndarray:
        """Screen corners of a block of cells, clipped to the panel."""
        (_, _, _), (c, r, _), _ = self.pose.points
        half = self.pose.width / 2
        left, right = np.clip([cols[0], cols[1] + 1], c - half, c + half)
        top, bottom = np.clip([rows[0], rows[1] + 1], r - half, r + half)
        return self.spot([left, right, right, left], [top, top, bottom, bottom])

    def frame(self, color: str = MUTED, width: float = 2, z: float | None = None) -> Drawn:
        def draw(m: Drawn) -> None:
            (x, y, side), _, _ = self.pose.points
            r = side / 2
            m.set_loop(np.array([[x - r, y + r, 0], [x + r, y + r, 0], [x + r, y - r, 0], [x - r, y - r, 0]]))
        return Drawn(draw, color, width, z=self.z_index + 0.1 if z is None else z)

    def grid(self, every: int = 1, color: str = BG, width: float = 1.5) -> Drawn:
        """Lines between the cells in view. Fade them out before zooming away."""
        def draw(m: Drawn) -> None:
            _, (c, r, _), _ = self.pose.points
            half = self.pose.width / 2
            xs = np.arange(np.ceil((c - half) / every), np.floor((c + half) / every) + 1) * every
            ys = np.arange(np.ceil((r - half) / every), np.floor((r + half) / every) + 1) * every
            if len(xs) > 70:
                m.clear_points()
                return
            m.set_segments(np.concatenate([self.spot(xs, r - half), self.spot(c - half, ys)]),
                           np.concatenate([self.spot(xs, r + half), self.spot(c + half, ys)]))
        return Drawn(draw, color, width, z=self.z_index + 0.05)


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


class Picture(ImageMobject):
    """A picture that can be moved and stretched. ``place`` holds its center (x, y) and its (width, height)."""

    def __init__(self, cells: np.ndarray, at: Sequence[float], size: Sequence[float], shown: float = 0,
                 z: float = 0) -> None:
        super().__init__(np.zeros((2, 2, 3), np.uint8))
        self.cells, self.shown, self.place = cells, ValueTracker(shown), ValueTracker(0)
        self.place.set(points=self.where(at, size))
        self.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        self.set_z_index(z)
        self.add_updater(Picture.redraw)
        self.redraw()

    @staticmethod
    def where(at: Sequence[float], size: Sequence[float]) -> np.ndarray:
        return np.array([[at[0], at[1], 0], [size[0], size[1], 0]], float)

    def go(self, at: Sequence[float], size: Sequence[float], **timing: Any) -> Any:
        return self.place.animate(**timing).set(points=self.where(at, size))

    def redraw(self) -> None:
        (x, y, _), (w, h, _) = self.place.points
        if self.shown.get_value() <= 0.001:
            w = h = 0
        alpha = np.full((*self.cells.shape[:2], 1), round(255 * self.shown.get_value()), np.uint8)
        self.pixel_array = np.concatenate([self.cells, alpha], axis=2)
        w, h = w / 2, h / 2
        self.points = np.array([[x - w, y + h, 0], [x + w, y + h, 0], [x - w, y - h, 0], [x + w, y - h, 0]])


class Laid(ImageMobject):
    """A picture whose corners (top left, top right, bottom left, bottom right) are wherever ``corners`` says."""

    def __init__(self, cells: np.ndarray, corners: Callable[[], np.ndarray], shown: float = 0, z: float = 0) -> None:
        super().__init__(np.zeros((2, 2, 3), np.uint8))
        self.cells, self.where, self.shown = cells, corners, ValueTracker(shown)
        self.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        self.set_z_index(z)
        self.add_updater(Laid.redraw)
        self.redraw()

    def redraw(self) -> None:
        shown = self.shown.get_value()
        alpha = np.full((*self.cells.shape[:2], 1), round(255 * shown), np.uint8)
        self.pixel_array = np.concatenate([self.cells, alpha], axis=2)
        self.points = self.where() if shown > 0.001 else np.zeros((4, 3))


def plate_size(n: int) -> float:
    """Drawn height of an n x n map. Compressed, or the 16x16 maps would be specks next to the image."""
    return IMAGE_SIZE * (n / 256) ** 0.45


def spread(sizes: Sequence[int], turn: float = TURN, gap: float = 0.34) -> list[float]:
    """Where to put layers of these sizes along the axis, so that they are evenly spaced on screen."""
    cos, sin = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    drawn, xs = [plate_size(n) for n in sizes], [0.0]
    for i, (a, b) in enumerate(zip(drawn, drawn[1:])):
        xs.append(xs[-1] + ((a + b) / 2 * sin + gap) / cos + (0.45 if i else 0))
    return xs


def facing(x: float, y: float, side: float, size: float = IMAGE_SIZE) -> dict[str, Any]:
    """The pose that shows the image plate, or one of another ``size``, flat at this place and size on screen."""
    k = side / size
    return {"plain": (90, 0, 0), "center": (0, (MIDDLE[1] - y) / k, x / k), "width": config.frame_width / k}


class View:
    """An orthographic camera. World axes: x along the network, y up, z toward the front."""

    def __init__(self, turn: float, tilt: float, center: Sequence[float], width: float) -> None:
        self.pose = Pose((turn, tilt, 0), center, width)  # degrees; width is the world units across the frame

    def screen(self, world: np.ndarray) -> np.ndarray:
        turn, tilt = np.radians(self.pose.points[0, :2])
        x, y, z = (np.asarray(world, float) - self.pose.points[1]).T
        near = x * np.sin(turn) + z * np.cos(turn)
        out = np.stack([x * np.cos(turn) - z * np.sin(turn), y * np.cos(tilt) - near * np.sin(tilt), 0 * x], axis=-1)
        return out * config.frame_width / self.pose.width + MIDDLE


class Plate(ImageMobject):
    """One feature map (or the image) standing upright across the network's axis at ``x``."""

    def __init__(self, view: View, cells: np.ndarray, x: ValueTracker, offset: float, size: float) -> None:
        super().__init__(np.zeros((2, 2, 3), np.uint8))
        self.view, self.cells, self.x, self.offset, self.size = view, cells, x, offset, size
        self.before = np.full_like(cells, UNKNOWN)  # shown where ``filled``, from 0 to 1, has not reached yet
        self.shown, self.filled = ValueTracker(0), ValueTracker(0)
        self.add_updater(Plate.redraw)
        self.redraw()

    def world(self, col: Any, row: Any) -> np.ndarray:
        n = len(self.cells)
        col, row = np.broadcast_arrays(np.asarray(col, float), np.asarray(row, float))
        x = self.x.get_value() + self.offset
        return np.stack([0 * col + x, (0.5 - row / n) * self.size, (0.5 - col / n) * self.size], axis=-1)

    def corners(self, rows: Any, cols: Any) -> np.ndarray:
        left, right, top, bottom = cols[0], cols[1] + 1, rows[0], rows[1] + 1
        return self.world([left, right, right, left], [top, top, bottom, bottom])

    def redraw(self) -> None:
        self.points = np.zeros((4, 3))
        shown, n = self.shown.get_value(), len(self.cells)
        if shown <= 0.001:
            return
        origin, along, down = self.view.screen(self.world([0, n, 0], [0, 0, n]))[:, :2]
        basis = np.stack([along - origin, down - origin], axis=1) / n
        if abs(np.linalg.det(basis)) < 1e-9:
            return
        # keep only the cells on screen, so that zooming in stays cheap
        half = np.array([config.frame_width, config.frame_height]) / 2 + 0.1
        edges = np.linalg.solve(basis, (half * [[-1, -1], [-1, 1], [1, -1], [1, 1]] - origin).T)
        (c0, r0), (c1, r1) = np.clip(np.floor(edges.min(1)), 0, n), np.clip(np.ceil(edges.max(1)), 0, n)
        if c1 <= c0 or r1 <= r0:
            return
        rgba = np.full((int(r1 - r0), int(c1 - c0), 4), round(255 * shown), np.uint8)
        done = np.arange(int(c0), int(c1)) < self.filled.get_value() * n
        part = np.s_[int(r0):int(r1), int(c0):int(c1)]
        rgba[..., :3] = np.where(done[None, :, None], self.cells[part], self.before[part])
        self.pixel_array = rgba
        pixels = np.linalg.norm(basis[:, 0]) * config.pixel_height / config.frame_height
        self.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest" if pixels > 3 else "bilinear"])
        self.points = self.view.screen(self.world([c0, c1, c0, c1], [r0, r0, r1, r1]))


class Layer:
    """One layer of a network: a stack of its feature maps, a label, and the block of cells being traced."""

    def __init__(self, view: View, maps: Sequence[np.ndarray], x: float, size: float, label: str) -> None:
        self.view, self.size, self.x = view, size, ValueTracker(x)
        self.plates = [Plate(view, m, self.x, 0.09 * i, size) for i, m in enumerate(maps)]
        self.front, self.back = self.plates[-1], self.plates[0]
        self.rims = [Drawn(lambda m, p=p, all_=(0, len(p.cells) - 1): m.set_loop(view.screen(p.corners(all_, all_))),
                           "#6d7885", 1.2) for p in self.plates]
        self.label = text(label, 23, MUTED)
        self.label.shown = ValueTracker(0)
        self.label.add_updater(self.place_label)
        for i, (plate, rim) in enumerate(zip(self.plates, self.rims)):
            plate.set_z_index(x + 0.09 * i)
            rim.set_z_index(x + 0.09 * i + 0.01)
        self.label.set_z_index(x + 0.8)
        self.place_label(self.label)

    def place_label(self, label: Any) -> None:
        n = len(self.front.cells)
        below = self.view.screen(self.front.world([n / 2], [n]))[0]
        label.move_to(below + DOWN * 0.42).set_opacity(self.label.shown.get_value())

    def compute(self, maps: Sequence[np.ndarray] | None = None) -> list[Any]:
        """Animations that fill the plates from left to right, optionally with new maps."""
        for plate, new in zip(self.plates, maps or []):
            plate.before, plate.cells = plate.cells, new
            plate.filled.set_value(0)
        return [p.filled.animate.set_value(1) for p in self.plates]

    @property
    def parts(self) -> list[Any]:
        return [*self.plates, *self.rims, self.label]

    @property
    def shown(self) -> list[ValueTracker]:
        return [p.shown for p in self.parts]


def small_network(maps: Sequence[Sequence[np.ndarray]], left: float, y: float, width: float, turn: float = TURN,
                  tilt: float = TILT) -> list[Layer]:
    """A network of these layers, from ``left`` on and around the height ``y``. A larger ``width`` draws it smaller."""
    view = View(turn, tilt, (0, 0, 0), width)
    sizes = [len(m[0]) for m in maps]
    net = [Layer(view, stack, x, plate_size(n), "") for stack, x, n in zip(maps, spread(sizes, turn, 0.5), sizes)]
    k = config.frame_width / width
    at = view.screen(np.concatenate([p.corners((0, len(p.cells) - 1), (0, len(p.cells) - 1)) for p in net[0].plates]))
    # the camera looks at a point in the plane of the screen
    right, up = (at[:, 0].min() - left) / k, (MIDDLE[1] - y) / k
    turn, tilt = np.radians(turn), np.radians(tilt)
    view.pose.to(center=(right * np.cos(turn), up / np.cos(tilt), -right * np.sin(turn)))
    return net


class Block:
    """An outlined block of cells on a layer's front plate, its cell grid if they are few, and its size above.

    ``cells`` can be a function, for a block that moves.
    """

    def __init__(self, layer: Layer, cells: Cells | Callable[[], Cells], color: str, name: bool = True) -> None:
        plate, view, now = layer.front, layer.view, cells if callable(cells) else lambda: cells
        n = round(now()[1][1] - now()[1][0] + 1)

        def corners() -> np.ndarray:
            return view.screen(plate.corners(*now()))

        def grid(m: Drawn) -> None:
            a, b, c, d = corners()
            if n < 2 or np.linalg.norm(a - d) / n < 0.07:
                m.clear_points()
                return
            k = np.arange(1, n)[:, None] / n
            m.set_segments(np.concatenate([a + (b - a) * k, a + (d - a) * k]),
                           np.concatenate([d + (c - d) * k, b + (c - b) * k]))

        z = plate.z_index
        self.fill = Drawn(lambda m: m.set_loop(corners()), color, 0, fill=0.25, z=z + 0.02)
        self.grid = Drawn(grid, color, 1.2, z=z + 0.021)
        self.rim = Drawn(lambda m: m.set_loop(corners()), color, 4, z=z + 0.022)
        self.parts: list[Any] = [self.fill, self.grid, self.rim]
        if name:
            self.name = text(f"{n}×{n}", 30, color).set_z_index(900)
            self.name.shown = ValueTracker(0)

            def place(m: Any) -> None:
                top = view.screen(plate.world([len(plate.cells) / 2], [0]))[0]
                top[1] = min(top[1] + 0.42, config.frame_height / 2 - 0.35)
                m.move_to(top).set_opacity(m.shown.get_value())
            self.name.add_updater(place)
            place(self.name)
            self.parts.append(self.name)

    @property
    def shown(self) -> list[ValueTracker]:
        return [p.shown for p in self.parts]


class Cone:
    """The cells of one layer that a block of cells in the next layer is computed from, as a solid."""

    def __init__(self, before: Layer, source: Cells | Callable[[], Cells], after: Layer,
                 target: Cells | Callable[[], Cells], color: str) -> None:
        self.grown = ValueTracker(0)  # how far it reaches from ``after`` back to ``before``

        def ends() -> tuple[np.ndarray, np.ndarray]:
            near = after.back.corners(*(target() if callable(target) else target))
            far = before.front.corners(*(source() if callable(source) else source))
            return near, near + (far - near) * self.grown.get_value()

        def body(m: Drawn) -> None:
            p = before.view.screen(np.concatenate(ends()))
            if np.ptp(p[:, 0]) < 1e-3:
                m.clear_points()
                return
            m.set_loop(p[ConvexHull(p[:, :2], qhull_options="QJ").vertices])

        z = before.front.z_index + 0.03
        self.body = Drawn(body, color, 0, fill=0.2, z=z)
        self.edges = Drawn(lambda m: m.set_segments(*map(before.view.screen, ends())), color, 2, z=z + 0.001)
        self.parts = [self.body, self.edges]
        self.shown = [p.shown for p in self.parts]


class Examples:
    """How a video opens: generated pictures with their true centers, and then a model that learns to find them.

    The crosses are there before the model answers anything. ``answers`` are (rounds, pictures, 2), in px.
    """

    def __init__(self, scene: Explainer, pictures: np.ndarray, centers: np.ndarray, rounds: np.ndarray,
                 answers: np.ndarray, color: str, total: int, drawn: bool = False) -> None:
        """``total`` is how many pictures there are in the end. ``drawn``: start with all of them on screen."""
        self.scene, self.rounds, self.answers = scene, rounds, answers.astype(float)
        self.spots = [((i % 8 - 3.5) * 1.66, 2.75 - i // 8 * 1.66) for i in range(len(pictures))]
        self.small = 1.52
        self.panels = [Panel(p, at, self.small) for p, at in zip(pictures, self.spots)]
        if not drawn:
            self.panels[0].pose.to(plain=(0, 0.55, 5.6))
            self.panels[0].redraw()
        self.panels[0].set_z_index(5)
        self.crosses = [cross(p, c.tolist(), 0.085, z=20, width=2.5) for p, c in zip(self.panels, centers)]
        self.big_cross = cross(self.panels[0], centers[0].tolist(), 0.22, z=20, width=6)
        self.now = ValueTracker(0)  # how far along ``rounds``
        self.dots = [marker(p, lambda i=i: self.answer(i), color, 0.06) for i, p in enumerate(self.panels)]
        self.total = total
        self.count = put(text(f"{total:,} images, all different", 36, INK), 0, -2.15)
        scene.add(*self.panels, *(d for c in (*self.crosses, self.big_cross) for d in c))
        if drawn:
            for shown in (*(p.shown for p in self.panels), *(d.shown for c in self.crosses for d in c)):
                shown.set_value(1)
            scene.add(self.count)

    def answer(self, i: int) -> np.ndarray:
        at = float(np.clip(self.now.get_value(), 0, len(self.rounds) - 1.001))
        k, t = int(at), at % 1
        # the first answers are far outside, so they wait at the edge
        return np.clip(self.answers[k, i] * (1 - t) + self.answers[k + 1, i] * t, 3, 253)

    def goal(self) -> None:
        """One picture, and the center we want."""
        self.scene.play(*Explainer.fade(1, self.panels[0]), run_time=0.5)
        self.scene.hold(1.4)
        self.scene.play(*Explainer.fade(1, self.big_cross), run_time=0.5)

    def draw_many(self, run_time: float = 5, captions: Sequence[tuple[float, str]] = (),
                  leaves: Sequence[Any] = ()) -> None:
        """More and more pictures, each with its center, and how many there will be.

        ``captions`` come while the pictures appear, each at its second of the voice: after half of the pictures, and
        then after equal parts of the rest. The last part then takes ``run_time``.
        """
        self.scene.play(*map(FadeOut, leaves), *Explainer.fade(0, self.big_cross), *Explainer.fade(1, self.crosses[0]),
                        self.panels[0].pose.animate.to(plain=(*self.spots[0], self.small)), run_time=0.8)
        appear = [AnimationGroup(*Explainer.fade(1, p, c)) for p, c in zip(self.panels[1:], self.crosses[1:])]
        far = ValueTracker(0)  # the count starts slowly, and is at the total when the last picture appears

        def counted() -> Any:
            n = round(self.total ** far.get_value())
            return put(text(f"{n:,} images, all different" if n > 1 else "1 image", 36, INK), 0, -2.15)
        count = always_redraw(counted)
        self.scene.add(count)
        rest = len(appear) - len(appear) // 2
        stops = [0, *(len(appear) // 2 + rest * i // len(captions) for i in range(len(captions))), len(appear)]
        for k, (a, b) in enumerate(zip(stops, stops[1:])):
            if k:
                self.scene.say(captions[k - 1][1])
            time = self.scene.time_to(*captions[k], early=0.4) if k < len(captions) else run_time
            self.scene.play(LaggedStart(*appear[a:b], lag_ratio=0.35, run_time=time),
                            far.animate(rate_func=linear, run_time=time).set_value(b / len(appear)))
        self.scene.remove(count)
        self.scene.add(self.count)

    def train(self, run_time: float = 6, captions: Sequence[tuple[float, str]] = ()) -> None:
        """The real answers of a model, from before its training to the end of it.

        Each caption comes at its second of the voice, and the training goes on meanwhile.
        """
        def clock() -> Any:
            at = float(np.interp(self.now.get_value(), range(len(self.rounds)), self.rounds))
            return put(text(f"epoch {at:,.0f} of {self.rounds[-1]:,}", 36, INK), 0, -2.15)

        done = 0.0

        def on(seconds: float, *changes: Any) -> None:
            nonlocal done
            done += seconds
            to = (len(self.rounds) - 1) * min(done / run_time, 1)
            self.scene.play(self.now.animate(rate_func=linear).set_value(to), *changes, run_time=seconds)
        label = always_redraw(clock)
        self.scene.add(*(d for dot in self.dots for d in dot))
        self.scene.play(*Explainer.fade(1, self.dots), FadeOut(self.count), run_time=0.5)
        self.scene.add(label)
        self.scene.hold(0.8)
        if self.scene.cut:
            run_time = self.scene.time_to(0, "@end", early=0.8)
        for moment, caption in captions:
            on(self.scene.time_to(moment, caption))
            old, self.scene.line = self.scene.line, self.scene.caption(caption)
            print(f"CAPTION {self.scene.renderer.time + 0.1:.2f} {caption}", flush=True)
            on(0.33, FadeOut(old), FadeIn(self.scene.line))
        on(run_time - done)
        label.clear_updaters()


def diagnosis(symptom: str, check: str, fix: str) -> tuple[Drawn, list[Any]]:
    """The card that ends a video: its frame, and its three lines, to be shown one after the other."""
    left, right, top, bottom = -6.1, 6.1, 3.0, -2.3
    corners = np.array([[left, top, 0], [right, top, 0], [right, bottom, 0], [left, bottom, 0]])
    rim = Drawn(lambda m: m.set_loop(corners), MUTED, 3, z=1)
    lines = []
    for i, (label, words, color) in enumerate((("SYMPTOM", symptom, "#ff6b6b"), ("HOW TO CHECK", check, "#ffd84d"),
                                               ("FIX", fix, "#3ecf8e"))):
        y = 2.35 - i * 1.75
        line = text(words, 36)
        if line.width > right - left - 0.9:
            line.scale_to_fit_width(right - left - 0.9)
        lines.append(VGroup(text(label, 24, color).move_to([left + 0.45, y, 0], LEFT),
                            line.move_to([left + 0.45, y - 0.62, 0], LEFT)))
    return rim, lines


# the three networks of the series, always in this order and in these colors
NETWORKS = {"dense": "#ffd84d", "vote": "#d95fb5", "map": "#f47230"}
TESTS = ("clean shapes", "very large", "noise", "texture", "hollow")


def scoreboard(found: dict[str, Sequence[Any]]) -> tuple[list[Drawn], dict[str, list[Any]]]:
    """How the three networks do in every test: the frames of the board, and the words of each column.

    ``found`` holds the results of a test, one for each network. A test that is not in it is still open. A result can
    be a pair: how the network does without ever having seen such images, and after training on them.
    """
    xs, ys = [-2.55 + 2.05 * i for i in range(len(TESTS))], (1.45, 0.1, -1.25)
    rims: list[Drawn] = []
    columns = {"": [put(text(name, 36, color), -5.35, y - 0.15) for (name, color), y in zip(NETWORKS.items(), ys)]}
    for x, test in zip(xs, TESTS):
        values = found.get(test)
        columns[test] = [put(text(test, 25, INK if values else MUTED), x, 2.45)]
        for k, (y, color) in enumerate(zip(ys, NETWORKS.values())):
            corners = np.array([x, y, 0]) + 0.5 * np.array([[-1.85, 1.15, 0], [1.85, 1.15, 0], [1.85, -1.15, 0],
                                                           [-1.85, -1.15, 0]])
            rims.append(Drawn(lambda m, c=corners: m.set_loop(c), color if values else "#3a4552", 2.5, z=1))
            first, *after = (values[k],) if values and isinstance(values[k], str) else values[k] if values else ("?",)
            up = 0.2 if after else 0
            columns[test].append(put(text(first, 40, INK if values else "#5d6875"), x, y - 0.17 + up))
            columns[test] += [put(text(f"● {v}", 25, "#3ecf8e"), x, y - 0.42) for v in after]
    return rims, columns


VOICE = Path(__file__).parent / "voice"  # spoken lines, if there are any: <video>/<Scene>_<n>.wav
CAPTION, WIDEST = DOWN * 3.45, 13.4


def halves(s: str) -> tuple[str, str]:
    """A long sentence on two lines of similar length, broken after a comma or a colon if there is one near."""
    words = s.split(" ")
    pairs = [(" ".join(words[:i]), " ".join(words[i:])) for i in range(1, len(words))]
    return min(pairs, key=lambda pair: max(map(len, pair)) - 8 * (pair[0][-1] in ",:."))


NUMBERS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}


def plain(words: str) -> str:
    """Only the letters and digits, with small numbers as digits, to find what was said however it is written."""
    return "".join(NUMBERS.get(w, w) for w in re.findall(r"[a-z]+|[0-9]+", words.lower().replace("'", "")))


class Explainer(Scene):
    """A scene with one caption line at the bottom and helpers to show, hide and hold."""

    line: Any = None
    said = 0  # captions so far
    voice_ends = 0.0  # when the last spoken line is over

    def setup(self) -> None:
        """Add a strip that keeps captions readable over whatever is behind them."""
        strip = Rectangle(width=15, height=1.2, stroke_width=0, fill_color=BG, fill_opacity=1)
        self.add(strip.move_to(DOWN * 3.5).set_z_index(999))

    def caption(self, s: str, color: str = INK, size: float = 34, parts: dict[str, str] | None = None,
                at: Any = CAPTION) -> Any:
        """The words of a caption, on two lines if it is long."""
        new = text(s, size, color, parts)
        if new.width > WIDEST:
            new = VGroup(*(text(line, size, color, parts) for line in halves(s)))
            for line, side in zip(new, (1, -1)):
                line.move_to([0, side * size * 0.0077, 0])
            assert new.width < WIDEST + 0.3, f"too long for two lines: {s}"
        return new.move_to(at).set_z_index(1000)

    def say(self, s: str, color: str = INK, size: float = 34, parts: dict[str, str] | None = None,
            at: Any = CAPTION) -> None:
        """Show a caption, and play the spoken line with its number, if there is one."""
        new = self.caption(s, color, size, parts, at)
        self.said += 1
        if self.cut:
            self.until(0, s, early=0.25 if self.line else 0.1)
            print(f"CAPTION {self.renderer.time + 0.1:.2f} {s}", flush=True)
        clip = VOICE / type(self).__module__.split(".")[-1] / f"{type(self).__name__}_{self.said}.wav"
        if clip.exists():
            self.wait_for_voice(0.25)
            with wave.open(str(clip)) as f:
                self.voice_ends = self.renderer.time + f.getnframes() / f.getframerate()
            # not self.add_sound: it adds nothing right after an animation that came from Manim's cache
            self.renderer.file_writer.add_sound(str(clip), self.renderer.time)
        old, self.line = self.line, new
        if old and self.cut:  # as fast as the speaker
            self.play(FadeOut(old), FadeIn(new), run_time=0.2)
            return
        if old:
            self.play(FadeOut(old), run_time=0.13)
        self.play(FadeIn(new), run_time=0.2)

    def wait_for_voice(self, pause: float = 0) -> None:
        """Hold the picture until the last spoken line is over, if there was one."""
        left = self.voice_ends + pause - self.renderer.time
        if self.voice_ends and left > 0:
            self.wait(max(left, 1 / config.frame_rate), frozen_frame=True)

    def in_and_out(self, picture: np.ndarray, layers: Sequence[Sequence[np.ndarray]], answer: np.ndarray, color: str,
                   build: str, goes_in: str, comes_out: str, name: str = "", name_color: str = "#ffd84d",
                   when: Sequence[tuple[float, str]] = ()) -> None:
        """A model, a picture that goes into it, and the position that comes out, and a name if there is one.

        The last three are the captions. ``goes_in`` can be empty. ``when``: the seconds of the voice at which the
        network appears, the picture goes in, the name, the numbers, the two rulers and the dot appear, and the
        scene ends.
        """
        panel = Panel(picture, (-4.5, 0.6), 4.8)
        net = small_network(layers, -1.55, 0.6, 24)
        last = net[-1].view.screen(net[-1].front.corners((0, 15), (0, 15)))
        start = np.array([last[:, 0].max() + 0.15, 0.6, 0])
        outs = [(f"x = {answer[0]:.0f}", 0.6 if name else 1.15, color),
                (f"y = {answer[1]:.0f}", -0.55 if name else 0.05, color)]
        outs = [(name, 1.75, name_color), *outs] if name else outs
        ends = np.array([[4.0, y, 0] for _, y, _ in outs])
        wires = Drawn(lambda m: m.set_segments(np.repeat([start], len(ends), axis=0), ends), INK, 2.5)
        words = [put(text(s, 44, c), 5.5, y - 0.17) for s, y, c in outs]
        x, y = answer

        def ruler(m: Drawn, across: bool) -> None:
            a, b = (panel.spot([0, x], [y, y]) if across else panel.spot([x, x], [0, y]))
            m.set_segments(a[None], b[None])
        rulers = [Drawn(lambda m, k=k: ruler(m, k), color, 5, z=8) for k in (True, False)]
        dot = marker(panel, answer, color, 0.13)
        self.add(panel, *(q for layer in net for q in layer.parts), wires, *rulers, *dot)
        self.say(build)
        if when:
            build_at, in_at, name_at, numbers_at, *others, end = when
            self.until(*build_at)
            self.play(*self.fade(1, *net), run_time=0.5)
            if not self.cut:  # the caption finds its own moment
                self.until(*in_at)
            self.say(goes_in)
            self.play(*self.fade(1, panel), run_time=0.4)
            self.play(self.flow(net, 1.2 if self.cut else 1.6))
            self.until(*name_at)
            self.play(*self.fade(1, wires), FadeIn(words[0]), run_time=0.4)
            if not self.cut:
                self.until(*numbers_at)
            self.say(comes_out)
            self.play(*map(FadeIn, words[1:]), run_time=0.4)
            for moment, thing in zip(others, (*rulers, dot)):
                self.until(*moment)
                self.play(*self.fade(1, thing), run_time=0.4)
            self.until(*end)
            return
        self.play(*self.fade(1, *net), run_time=0.5)
        self.hold(2.2)
        self.say(goes_in or comes_out)
        self.play(*self.fade(1, panel), run_time=0.4)
        self.play(self.flow(net, 1.6))
        if goes_in:
            self.hold(0.7)
            self.say(comes_out)
        for word in ([words[0]], words[1:]) if name else (words,):
            self.play(*self.fade(1, wires), *map(FadeIn, word), run_time=0.4)
            self.hold(0.7)
        for k in range(2):
            self.play(*self.fade(1, rulers[k]), run_time=0.5)
            self.hold(0.5)
        self.play(*self.fade(1, dot), run_time=0.3)
        self.hold(1.8)

    def pause(self) -> None:
        """End a chapter: the picture stays for a second, without its caption."""
        self.wait_for_voice()
        self.play(FadeOut(self.line), run_time=0.2)
        self.line = None
        self.hold(1)

    def tear_down(self) -> None:
        if self.cut:
            self.until(0, "@end", early=0)
        self.wait_for_voice()

    def question(self, words: str, y: float = MIDDLE[1]) -> None:
        """The question of a video, large and in the picture, in place of a caption."""
        self.say(words, "#ffd84d", 58, at=[0, y, 0])

    @staticmethod
    def fade(value: float, *things: Any, **timing: Any) -> list[Any]:
        """Animations that take things (anything with ``shown``, or a list of them) to an opacity."""
        out: list[Any] = []
        for t in things:
            if isinstance(t, (list, tuple)):
                out += Explainer.fade(value, *t, **timing)
            elif isinstance(t, ValueTracker):
                out.append(t.animate(**timing).set_value(value))
            else:
                out += Explainer.fade(value, t.shown, **timing)
        return out

    @staticmethod
    def flow(layers: Sequence[Layer], seconds: float, maps: Any = None) -> Any:
        """Show layers and fill them in one after the other, optionally with new maps."""
        return LaggedStart(*(AnimationGroup(*Explainer.fade(1, layer), *layer.compute(maps and maps[i]))
                             for i, layer in enumerate(layers)), lag_ratio=0.55, run_time=seconds)

    def show(self, *things: Any, run_time: float = 0.6) -> None:
        self.play(*self.fade(1, *things), run_time=run_time)

    def hide(self, *things: Any, run_time: float = 0.5) -> None:
        self.play(*self.fade(0, *things), run_time=run_time)

    pace = 0.8  # the silent video to talk over runs this much slower than the voice

    @cached_property
    def cut(self) -> dict[str, Any] | None:
        """The finished narration of this scene, if there is one (see VOICE_CUT): its length, and when
        every word is said."""
        path = os.environ.get("VOICE_CUT")
        scene = json.loads(Path(path).read_text()).get(type(self).__name__) if path else None
        if scene:
            said = [plain(w) for _, _, w in scene["words"]]
            scene["letters"] = "".join(said)
            scene["starts"] = [w[0] for w, s in zip(scene["words"], said) for _ in s]
            scene["heard"] = 0
        return scene

    def due(self, phrase: str, look: bool = False) -> float | None:
        """When the narration says this, after what was asked for before. ``look``: only have a look."""
        assert self.cut
        if phrase == "@end":
            return self.cut["total"]
        letters = plain(phrase)
        for length in (len(letters), 14, 9):
            at = self.cut["letters"].find(letters[:length], self.cut["heard"])
            if at >= 0:
                self.cut["heard"] = self.cut["heard"] if look else at
                return self.cut["starts"][at]
        print(f"NOT SAID in {type(self).__name__}: {phrase}", flush=True)
        return None

    def time_to(self, moment: float, phrase: str, early: float = 0.3) -> float:
        """How long it is until ``phrase`` in the finished narration, or until ``moment`` in the silent video."""
        if self.cut:
            due = self.due(phrase, look=True)
            return max((due or self.renderer.time + 1) - early - self.renderer.time, 0.3)
        return moment * self.pace - self.renderer.time

    def until(self, moment: float, phrase: str = "", early: float = 0.1) -> float:
        """Hold the picture until this second of the voice, counted from the start of the scene.

        With a finished narration, until ``phrase`` is said. Without a phrase the next caption decides.
        """
        if self.cut:
            due = self.due(phrase) if phrase else None
            left = due - early - self.renderer.time if due is not None else 0
        else:
            left = moment * self.pace - self.renderer.time
        if left > 1 / config.frame_rate:
            self.hold(left)
        return max(left, 0)

    def hold(self, seconds: float) -> None:
        self.wait(seconds, frozen_frame=True)
