"""Report 2: why a shallow model cannot find the middle of a large shape.

The maps shown are real model outputs, written by ``export_growing_shape.py``.
See ``animations/README.md`` for how to render this.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from manim import (
    DOWN,
    LEFT,
    RESAMPLING_ALGORITHMS,
    RIGHT,
    UP,
    WHITE,
    Create,
    Dot,
    FadeIn,
    FadeOut,
    GrowFromEdge,
    ImageMobject,
    ManimColor,
    Rectangle,
    Scene,
    Square,
    Text,
    ValueTracker,
    always_redraw,
    config,
    linear,
)

D = np.load(Path(__file__).parents[1] / "docs/reports/data/02_growing_shape.npz")
SIZES, IMGS, GT = D["sizes"], D["images"], D["center"]
BG, INK, MUTED = "#12161b", "#f2f2f2", "#a3abb5"
SHALLOW, DEEP = "#f47230", "#00b894"
PANEL = 4.3  # panel side, in scene units
FONT = "DejaVu Sans"
config.background_color = BG


def text(s, size=26, color=INK):
    return Text(s, font=FONT, font_size=size, color=color, line_spacing=0.9)


def frame(size):
    return int(np.argmin(abs(SIZES - size)))


def picture(pixels):
    m = ImageMobject(pixels)
    m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    m.height = PANEL
    return m


def heat(name, i, color):
    """A model's output map, scaled to its own peak: dark -> color -> white."""
    h = D[name][i].astype(float)
    h = np.clip(h / h.max(), 0, 1)[..., None]
    dark, mid = np.array([24, 29, 36]), np.array(ManimColor(color).to_int_rgb())
    rgb = np.where(h < 0.7, dark + (mid - dark) * (h / 0.7), mid + (255 - mid) * ((h - 0.7) / 0.3))
    return rgb.astype(np.uint8).repeat(4, 0).repeat(4, 1)


def crop(i, at, width):
    """The part of the image one output pixel can see, resized so frames can blend."""
    x, y, r = round(at[0]), round(at[1]), width // 2
    padded = np.pad(IMGS[i], ((r, r), (r, r), (0, 0)), constant_values=18)
    c = padded[y:y + 2 * r + 1, x:x + 2 * r + 1]
    k = np.linspace(0, len(c) - 1, 256).round().astype(int)
    return c[k][:, k]


class HowFarAModelSees(Scene):
    line: Any = None  # the caption on screen

    def on_image(self, xy):
        return self.img_c + np.array([xy[0] / 256 - 0.5, 0.5 - xy[1] / 256, 0]) * PANEL

    def say(self, s, color=INK):
        new = text(s, 27, color).move_to(DOWN * 3.05)
        if self.line is None:
            self.play(FadeIn(new), run_time=0.5)
        else:
            self.play(FadeOut(self.line, run_time=0.25), FadeIn(new, run_time=0.5))
        self.line = new

    def swap(self, old, new):
        self.play(*map(FadeOut, old), *map(FadeIn, new), run_time=0.5)
        self.remove(*old)

    def construct(self):
        self.img_c, right = LEFT * 3.4 + UP * 0.25, RIGHT * 3.4 + UP * 0.25
        title = text("Why can't a small model find\nthe middle of a big shape?", 42)
        self.play(FadeIn(title, shift=UP * 0.2))
        self.wait(1.6)
        self.play(FadeOut(title), run_time=0.5)

        size, window = ValueTracker(36), ValueTracker(63)
        px, py, color = ValueTracker(GT[0]), ValueTracker(GT[1]), [SHALLOW]

        def at():
            return px.get_value(), py.get_value()

        def heading(s):
            return text(s, 24, MUTED).move_to(right + UP * 2.5)

        img = always_redraw(lambda: picture(IMGS[frame(size.get_value())]).move_to(self.img_c))
        box = always_redraw(lambda: Square(window.get_value() / 256 * PANEL, color=color[0], stroke_width=4)
                            .move_to(self.on_image(at())))
        dot = always_redraw(lambda: Dot(self.on_image(at()), radius=0.06, color=WHITE))
        view = always_redraw(lambda: picture(crop(frame(size.get_value()), at(), int(window.get_value())))
                             .move_to(right))
        rim = always_redraw(lambda: Square(PANEL, color=color[0], stroke_width=4).move_to(right))
        head = always_redraw(lambda: heading(f"What one output pixel can see: {window.get_value():.0f} px"))
        left_head = text("The image", 24, MUTED).move_to(self.img_c + UP * 2.5)

        self.play(FadeIn(img), FadeIn(left_head))
        self.say("Each output pixel only sees a small window of the image.")
        self.play(FadeIn(dot), Create(box))
        self.play(FadeIn(view), Create(rim), FadeIn(head))
        self.wait(1)
        self.say("Small shape: the edges are in view, so it can tell where the middle is.")
        self.wait(2)
        self.say("Now the shape grows, but the window stays the same.")
        self.play(size.animate.set_value(120), run_time=4, rate_func=linear)
        self.say("No edges left. Just flat color.")
        self.wait(1.4)
        self.say("And every spot around the middle looks exactly the same.")
        for dx, dy in ((-24, -14), (24, -14), (24, 14), (0, 0)):
            self.play(px.animate.set_value(GT[0] + dx), py.animate.set_value(GT[1] + dy), run_time=0.8)
        self.wait(0.4)

        big = frame(120)
        out = picture(heat("shallow", big, SHALLOW)).move_to(right)
        out_head = heading("The shallow model's real output")
        self.swap([view, head], [out, out_head])
        self.say("So it lights up a whole block instead of one point.", SHALLOW)
        self.wait(2.4)

        self.swap([out, out_head], [view, head])
        self.say("Add one more layer, and the window doubles.")
        color[0] = DEEP
        self.play(window.animate.set_value(127), run_time=2.2)
        self.say("The edges are back in view.")
        self.wait(1.5)
        out = picture(heat("deep", big, DEEP)).move_to(right)
        out_head = heading("The deeper model's real output")
        self.swap([view, head], [out, out_head])
        self.say("Now it can point to the middle.", DEEP)
        self.wait(2.2)
        self.play(*map(FadeOut, (img, box, dot, rim, out, left_head, out_head, self.line)), run_time=0.6)
        self.line = None

        self.play(FadeIn(text("Typical error on the largest shapes", 32).move_to(UP * 2.6)))
        for y, name, px_off, c in ((0.9, "Shallow", 7.6, SHALLOW), (-0.5, "One layer deeper", 1.2, DEEP)):
            start = LEFT * 3.2 + UP * y
            bar = Rectangle(width=px_off * 0.85, height=0.55, fill_color=c, fill_opacity=1, stroke_width=0)
            bar.move_to(start, aligned_edge=LEFT)
            self.play(FadeIn(text(name).next_to(start, LEFT, buff=0.25)), GrowFromEdge(bar, LEFT), run_time=1)
            self.play(FadeIn(text(f"{px_off} px", 28).next_to(bar, RIGHT, buff=0.2)), run_time=0.3)
        self.say("Cost: about 10,000 extra parameters.\nNo training setting we tried did the same.")
        self.wait(3)
        self.play(*map(FadeOut, self.mobjects), run_time=0.6)
