"""Draw the report graphs from the saved numbers in docs/reports/data/.

    python -m scripts.make_report_figures

Each line is the mean over seeds and each dot is one seed, so the spread is visible.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from statistics import mean
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from data.augment import augment
from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts.confidence import KEPT, UNKNOWN, overall
from scripts.forecast_data import METRICS, curve, gap_line
from scripts.image_variations import draw_forms, example_images, images_of
from scripts.prepare import clean, familiar_pose
from scripts.what_names_a_shape import RULE, TESTS

REPORTS = Path("docs/reports")
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLORS = ("#257de0", "#f47230", "#00b894")  # fixed order; at most three lines per graph
RAMP = ("#84b9f3", "#338ced", "#1757ac", "#0a2a57")  # ordered groups, low to high
SOLVED_PX = 2.0

Run = dict[str, Any]


def load(name: str) -> list[Run]:
    return json.loads((REPORTS / "data" / name).read_text())


def lines_by_size(ax: Any, groups: list[tuple[str, list[Run]]], metric: str,
                  colors: tuple[str, ...] = COLORS, name_ends: bool = True) -> None:
    """One line per group across the shape-size groups, named at its right end, or
    in a legend when the ends are too close together to label."""
    sizes = list(groups[0][1][0]["by_size"])
    for (label, runs), color in zip(groups, colors):
        values = [[r["by_size"][s][metric] for r in runs] for s in sizes]
        ax.plot(range(len(sizes)), [mean(v) for v in values], color=color, lw=2, solid_capstyle="round",
                marker="o", ms=0, label=label)
        for x, vs in enumerate(values):
            ax.plot([x] * len(vs), vs, "o", ms=8, color=color, mec="white", mew=1.5)
        if name_ends:
            ax.annotate(label, (len(sizes) - 1, mean(values[-1])), xytext=(12, 0),
                        textcoords="offset points", va="center", color=INK, fontsize=10)
    ax.set_xticks(range(len(sizes)), [f"{s} px" for s in sizes])
    ax.set_xlabel("Shape size", color=MUTED)
    plain_axes(ax)
    ax.margins(x=0.06)


def solved_line(ax: Any) -> None:
    ax.axhline(SOLVED_PX, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.annotate(f"solved: {SOLVED_PX:g} px", (3, SOLVED_PX), xytext=(14, 5), textcoords="offset points",
                color=MUTED, fontsize=9, ha="right")


def plain_axes(ax: Any) -> None:
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


FAINT = ("120-441", "60-120", "30-60", "15-30", "8-15")  # color distance to the background, strong to faint
FINDERS = (("First rule: blur and split", "smooth_and_split", RAMP[0], "-"),
           ("Better rule: sum over areas", "sum_over_areas", RAMP[2], "-"),
           ("Network, first try (three trainings)", "hard_map_s", "#f59a6a", "-"),
           ("Network, four times more training (one)", "hard_map_long", "#a83503", "-"),
           ("Bigger network, three times more training (one)", "hard_map_big", "#a83503", (0, (3, 1.5))))


def faint_shapes(out: Path) -> None:
    runs = load("00_faint.json")
    sizes = list(runs[0]["by_size"])
    fig, axes = plt.subplots(2, len(sizes), figsize=(13, 6.4), sharex=True, sharey="row",
                             gridspec_kw={"wspace": 0.08, "hspace": 0.16})
    for row, metric, scale, chosen_for in zip(axes, ("mean_px", "accuracy"), (1, 100), ("position", "names")):
        for ax, size in zip(row, sizes):
            ax.axvspan(1.5, len(FAINT) - 0.5, color="#f5f5f5", zorder=0)
            for label, start, color, dashes in FINDERS:
                points = [[scale * r["by_size"][size][metric] for r in runs if r["run"].startswith(start)
                           and "{color_threshold}-{max_color_distance}".format(**r["test_images"]) == level
                           and r.get("chosen_for", chosen_for) == chosen_for] for level in FAINT]
                ax.plot(range(len(FAINT)), [mean(vs) for vs in points], color=color, lw=2, ls=dashes, label=label)
                for x, vs in enumerate(points):
                    ax.plot([x] * len(vs), vs, "o", ms=6, color=color, mec="white", mew=1)
            plain_axes(ax)
            ax.set_xlim(-0.3, len(FAINT) - 0.5)
        row[0].set_ylabel("Average miss (px, log scale)" if scale == 1 else "Named correctly", color=MUTED)
    for ax, size in zip(axes[0], sizes):
        ax.set_yscale("log")
        ax.set_yticks([0.1, 0.3, 1, 3, 10, 30, 100], ["0.1", "0.3", "1", "3", "10", "30", "100"])
        ax.minorticks_off()
        ax.set_title(f"{size} px shapes", loc="left", color=INK, fontsize=11)
    for ax in axes[1]:
        ax.set_ylim(0, 104)
        ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
        ax.axhline(100 / 3, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
        ax.set_xticks(range(len(FAINT)), ["120+", *FAINT[1:]], fontsize=9)
    axes[1, 0].annotate("guessing: 33%", (-0.2, 100 / 3), xytext=(0, -14), textcoords="offset points",
                        color=MUTED, fontsize=9)
    axes[0, 0].annotate("the networks trained\non these", (1.6, 0.118), color=MUTED, fontsize=9)
    fig.supxlabel("Color difference between shape and background: strong on the left, faint on the right",
                  color=MUTED, fontsize=10, y=0.02)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, labelcolor=INK, fontsize=10,
               loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=3)
    fig.suptitle("In heavy noise, the better rule is best at locating shapes, "
                 "and level with the networks at names",
                 x=0.125, y=0.96, ha="left", color=INK, fontsize=12)
    fig.savefig(out / "00_faint_shapes.png", dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def faint_examples(out: Path) -> None:
    fig, axes = plt.subplots(1, len(FAINT), figsize=(13, 3))
    for ax, level in zip(axes, FAINT):
        low, high = map(int, level.split("-"))
        config = DatasetConfig.default_for_task("single").merged({
            "color_threshold": low, "max_color_distance": high, "add_noise": True, "noise_std": 50,
            "shape_size_range": (30, 40)})
        images, anns = example_images(config, 1, 4)
        show(ax, images[0])
        box = anns[0][0]["bbox"]
        left, top, right, bottom = box.x_min - 8, box.y_min - 8, box.x_max + 8, box.y_max + 8
        for x, dx in ((left, 8), (right, -8)):
            for y, dy in ((top, 8), (bottom, -8)):
                ax.plot([x + dx, x, x], [y, y, y + dy], color="white", lw=2)
        ax.set_title("120 or more" if low == 120 else level, loc="left", color=INK, fontsize=11)
    fig.savefig(out / "00_faint_examples.png", dpi=110, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def three_ways(out: Path) -> None:
    runs = load("01_three_ways.json")
    ways = (("Dense layers, first way of training", "coord_headnorm_decay", "#b9b9b9"),
            ("Dense layers, position counts more", "coord_l1", "#c99a00"),
            ("Map", "decay_w16d6", COLORS[1]), ("Average", "coord_avg_l1", "#d95fb5"))  # as in the animations
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    lines_by_size(ax, [(name, [r for r in runs if r["run"].startswith(start)]) for name, start, _ in ways],
                  "median_px", tuple(color for *_, color in ways), name_ends=False)
    ax.set_yscale("log")
    ax.set_ylim(0.03, 8)
    ax.set_yticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5], ["0.05", "0.1", "0.2", "0.5", "1", "2", "5"])
    ax.minorticks_off()
    ax.set_ylabel("Median center error (px, log scale)", color=MUTED)
    for (name, start, _), size, below in zip(ways, ("8.5M parameters", "8.5M parameters", "184K", "98K"), (0, 1, 0, 0)):
        last = mean(r["by_size"]["96-128"]["median_px"] for r in runs if r["run"].startswith(start))
        ax.annotate(f"{name}\n{size}", (3, last), xytext=(14, -6 if below else 2), textcoords="offset points",
                    va="center", color=INK, fontsize=9.5)
    ax.set_title("Keeping the grid and averaging is the most precise, with the fewest parameters",
                 loc="left", color=INK, fontsize=12, pad=12)
    fig.savefig(out / "01_three_ways.png", dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def depth(out: Path) -> None:
    runs = load("02_depth.json")
    sees = {3: "23", 4: "47-63", 5: "95-127", 6: "191-255"}
    groups = [(f"Depth {d}: sees {px} px", [r for r in runs if r["config"]["depth"] == d])
              for d, px in sees.items()]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    lines_by_size(ax, groups, "median_px", RAMP, name_ends=False)
    ax.set_yscale("log")
    ax.set_ylim(0.5, 45)
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 40], ["0.5", "1", "2", "5", "10", "20", "40"])
    ax.minorticks_off()
    solved_line(ax)
    ax.set_ylabel("Median center error (px, log scale)", color=MUTED)
    ax.legend(frameon=False, labelcolor=INK, fontsize=10, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("A model loses shapes that are bigger than what it can see",
                 loc="left", color=INK, fontsize=12, pad=12)
    fig.savefig(out / "02_depth.png", dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def where_before_what(out: Path) -> None:
    runs = load("03_learning_curves.json")
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True, gridspec_kw={"hspace": 0.32})
    for ax, metric, scale, color in ((top, "single/median_center_px", 1, COLORS[0]),
                                     (bottom, "single/accuracy", 100, COLORS[1])):
        for run in runs:
            shown = [(e, scale * v) for e, v in zip(run["epoch"], run[metric]) if e <= 400]
            ax.plot(*zip(*shown), color=color, lw=2, alpha=0.75)
        plain_axes(ax)
    top.set_yscale("log")
    top.set_yticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    top.minorticks_off()
    top.axhline(SOLVED_PX, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
    top.annotate("solved: 2 px", (400, SOLVED_PX), xytext=(0, 5), textcoords="offset points", ha="right",
                 color=MUTED, fontsize=9)
    top.set_title("Where: median center error (px, log scale)", loc="left", color=INK, fontsize=11)
    bottom.axhline(100 / 3, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
    bottom.annotate("guessing: 33%", (400, 100 / 3), xytext=(0, 5), textcoords="offset points", ha="right",
                    color=MUTED, fontsize=9)
    bottom.set_ylim(0, 104)
    bottom.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    bottom.set_title("What: shapes named correctly", loc="left", color=INK, fontsize=11)
    bottom.set_xlabel("Epochs of 1,000 new images", color=MUTED)
    fig.suptitle("A model learns where a shape is long before it learns what it is",
                 x=0.125, y=0.985, ha="left", color=INK, fontsize=12)
    fig.savefig(out / "03_where_before_what.png", dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def small_shapes_look_alike(out: Path) -> None:
    runs = load("03_naming_errors.json")
    fig, (pixels, ax) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": (1.25, 1), "wspace": 0.16})
    canvas, places = np.zeros((72, 101)), ((2, 20), (30, 26), (65, 34))
    for left, size in places:  # a square above a circle of the same size
        y, x = np.mgrid[:size, :size] + 0.5 - size / 2
        circle = x ** 2 + y ** 2 <= (size / 2) ** 2
        canvas[35 - size:35, left:left + size] = np.where(circle, 1, 2)  # 2: the corners
        canvas[37:37 + size, left:left + size] = circle
        pixels.annotate(f"{size} px", (left + size / 2, 73), ha="center", va="top", color=INK, fontsize=10,
                        annotation_clip=False)
    pixels.imshow(canvas, cmap=ListedColormap(["white", "#b9b9b9", WRONG]), interpolation="nearest")
    pixels.axis("off")
    pixels.set_title("What tells a square from a circle: its corners", loc="left", color=INK, fontsize=11)
    short = [r for r in runs if r["run"].startswith("decay_w16d6_e500")]
    bins = list(short[0]["by_area"])
    for name, color in zip(("rectangle", "circle", "triangle"), COLORS):
        rows = [[r["by_area"][b][name] for r in short] for b in bins]
        points = [(i, 100 * sum(w for w, _ in row) / sum(n for _, n in row))
                  for i, row in enumerate(rows) if sum(n for _, n in row) >= 300]
        ax.plot(*zip(*points), color=color, lw=2, marker="o", ms=8, mec="white", mew=1.5, label=name.capitalize() + "s")
    ax.set_xticks(range(len(bins)), ["under\n500", "500-\n700", "700-\n900", "900-\n1,200", "1,200-\n1,600"])
    ax.set_xlabel("Pixels the shape covers", color=MUTED)
    ax.set_ylim(-0.5, 18)
    ax.set_yticks(range(0, 16, 5), [f"{v}%" for v in range(0, 16, 5)])
    ax.set_title("Shapes misnamed after 500 epochs", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, labelcolor=INK, fontsize=10, loc="upper right")
    plain_axes(ax)
    fig.savefig(out / "03_small_shapes_look_alike.png", dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# The four networks of the two studies on names. The map keeps its color of report 1.
NAMERS = (("Dense layers", "coord_l1_s", COLORS[0]), ("Average", "coord_avg_l1_s", "#a83280"),
          ("Map", "decay_w16d6_e1500_s", COLORS[1]),
          ("Average, trained on everything", "everything_average_look2_s", COLORS[2]))
CHANGED = (("rounded", "A square with rounder corners", "Corner radius (% of half the side)"),
           ("erased_corners", "A square losing its corners", "Outline that is gone (%)"),
           ("erased_edges", "A square losing the same length in between", "Outline that is gone (%)"),
           ("hole_square", "A square with a hole", "Width of the hole (%)"),
           ("hole_circle", "A circle with a hole", "Width of the hole (%)"),
           ("widened", "From triangle to rectangle", "Width of the top (% of the base)"))


def what_names_a_shape(out: Path) -> None:
    """How many of the changed shapes are called a rectangle, by four networks and by a rule."""
    side = "80"
    runs = load("03_what_names_a_shape.json")
    fig = plt.figure(figsize=(14, 8.6))
    grid = fig.add_gridspec(5, 3, height_ratios=(1, 5, 1.7, 1, 5), wspace=0.1, hspace=0.02)
    y, x = torch.meshgrid(*[torch.linspace(-1.05, 1.05, 211)] * 2, indexing="ij")
    for i, (test, title, label) in enumerate(CHANGED):
        row, column = 3 * (i // 3), i % 3
        top, ax = fig.add_subplot(grid[row, column]), fig.add_subplot(grid[row + 1, column])
        steps = TESTS[test][0]
        shown = steps if len(steps) <= 6 else steps[::2]
        for a in (top, ax):
            a.set_xlim(-0.08 * steps[-1], 1.08 * steps[-1])
        for step in shown:
            place = top.inset_axes((step - 0.09 * steps[-1], 0, 0.18 * steps[-1], 1), transform=top.transData)
            place.imshow(TESTS[test][1](x, y, step / 100), cmap=ListedColormap(["white", "#8c8c8c"]))
            place.axis("off")
        top.axis("off")
        top.set_title(title, loc="left", color=INK, fontsize=11)
        for name, start, color in ((RULE, RULE, MUTED), *NAMERS):
            shares = list(zip(*[[100 * c[0] / sum(c) for c in r["called"][test][side].values()]
                                for r in runs if r["run"].startswith(start)]))
            if name == RULE:
                ax.plot(steps, [v[0] for v in shares], color=color, lw=1.5, ls=(0, (6, 4)), zorder=4,
                        label="Rule: how much of its box it fills")
                continue
            ax.fill_between(steps, [min(v) for v in shares], [max(v) for v in shares], color=color, alpha=0.1, lw=0)
            ax.plot(steps, [mean(v) for v in shares], "o-", color=color, lw=2, ms=7, mec="white", mew=1.2, label=name)
        plain_axes(ax)
        ax.set_xticks(shown, [f"{s}%" for s in shown])
        ax.set_xlabel(label, color=MUTED)
        ax.set_ylim(-4, 104)
        ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)] if column == 0 else [""] * 5)
        if column == 0:
            ax.set_ylabel('Called "rectangle"', color=MUTED)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, labelcolor=INK, fontsize=10,
               loc="upper center", bbox_to_anchor=(0.5, 0.05), ncols=5)
    fig.suptitle("The networks do not go by how much of its box a shape fills: "
                 "a circle with a hole becomes a rectangle, a plus stays one",
                 x=0.125, y=0.965, ha="left", color=INK, fontsize=12)
    fig.text(0.125, 0.92, "All shapes start with the area of an 80 px square. Lines: average of three trainings. "
             "Bands: from the lowest to the highest of the three", color=MUTED, fontsize=10)
    fig.savefig(out / "03_what_names_a_shape.png", dpi=120, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def how_sure(out: Path) -> None:
    """Confidence against how often the name is right, and what a threshold on it lets through."""
    runs = load("14_confidence.json")
    fig = plt.figure(figsize=(14, 7.8))
    grid = fig.add_gridspec(2, 4, top=0.84, height_ratios=(1, 0.95), hspace=0.62, wspace=0.1)
    levels = list(runs[0]["normal"])
    for column, (name, start, _) in enumerate(NAMERS):
        ax = fig.add_subplot(grid[0, column])
        both = [[overall(r["normal"][n]) for n in levels] for r in runs if r["run"].startswith(start)]
        for which, label, color in ((0, "How sure it is", "#8c8c8c"), (1, "How often it is right", COLORS[0])):
            values = [[100 * run[x][which] for run in both] for x in range(len(levels))]
            ax.plot(range(len(levels)), [mean(v) for v in values], color=color, lw=2, label=label)
            for x, vs in enumerate(values):
                ax.plot([x] * len(vs), vs, "o", ms=8, color=color, mec="white", mew=1.5)
        plain_axes(ax)
        ax.set_xlim(-0.2, len(levels) - 0.8)
        ax.set_xticks(range(len(levels)), ["none", *levels[1:]])
        ax.set_ylim(20, 103)
        ax.set_yticks(range(25, 101, 25), [f"{v}%" for v in range(25, 101, 25)] if column == 0 else [""] * 4)
        ax.axhline(100 / 3, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
        ax.set_xlabel("Noise in the test images (levels)", color=MUTED)
        ax.set_title(name, loc="left", color=INK, fontsize=11)
        if column == 0:
            ax.annotate("guessing: 33%", (3, 100 / 3), xytext=(0, -14), textcoords="offset points", ha="right",
                        color=MUTED, fontsize=9)
            fig.legend(*ax.get_legend_handles_labels(), frameon=False, labelcolor=INK, fontsize=10,
                       loc="upper left", bbox_to_anchor=(0.115, 0.95), ncols=2)
    rows = [("passes_confidence", start) for _, start, _ in NAMERS] + [("passes_peak", NAMERS[2][1])]
    passed = [[100 * mean(r["unknown"][kind][key] for r in runs if r["run"].startswith(start)) for kind in UNKNOWN]
              for key, start in rows]
    ax = fig.add_subplot(grid[1, :])
    ax.pcolormesh(np.array(passed), cmap=LinearSegmentedColormap.from_list("blue", ["#ffffff", *RAMP]),
                  vmin=0, vmax=130, edgecolors="white", linewidth=3)
    for y, row in enumerate(passed):
        for x, value in enumerate(row):
            known = y == 3 and UNKNOWN[x] == "outline"
            ax.annotate(f"{value:.0f}%" + " (had them in training)" * known, (x + 0.5, y + 0.5), ha="center",
                        va="center", fontsize=11, color="white" if value > 55 else INK)
    ax.set_xticks([x + 0.5 for x in range(len(UNKNOWN))],
                  ["Hexagons", "Cups", "Outlines", "Random pixels", "Empty images"], color=INK)
    ax.set_yticks([y + 0.5 for y in range(len(passed))],
                  [*(name for name, *_ in NAMERS), "Map, by the height of its peak"], color=INK)
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    ax.invert_yaxis()
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(f"Things it never saw: how many reach the confidence that {KEPT:.0%} of the normal shapes reach",
                 loc="left", color=INK, fontsize=11, pad=12)
    fig.suptitle("Sure is not the same as right: in noise it never saw, the dense network is 99% sure and right "
                 "37% of the time", x=0.125, y=0.975, ha="left", color=INK, fontsize=12)
    fig.savefig(out / "14_how_sure.png", dpi=120, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def steady_vs_shrinking(out: Path) -> None:
    runs = load("05_learning_curves.json")
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.8), sharex=True, sharey="row",
                             gridspec_kw={"hspace": 0.3, "wspace": 0.08})
    columns = (("none", "Steady learning rate"), ("cosine", "Shrinking learning rate"))
    for (top, bottom), (decay, name) in zip(axes.T, columns):
        for run, color in zip([r for r in runs if r["lr_decay"] == decay], COLORS):
            top.plot(run["epoch"], [100 * v for v in run["single/accuracy"]], color=color, lw=1)
            bottom.plot(run["epoch"], run["single/median_center_px"], color=color, lw=1, label=f"Seed {run['seed']}")
        plain_axes(top)
        plain_axes(bottom)
        top.set_title(name, loc="left", color=INK, fontsize=11)
        bottom.set_xlabel("Epochs of 1,000 new images", color=MUTED)
    top, bottom = axes[:, 0]
    top.set_ylim(90, 100.3)
    top.set_yticks(range(90, 101, 2), [f"{v}%" for v in range(90, 101, 2)])
    top.set_ylabel("Named correctly", color=MUTED)
    bottom.set_yscale("log")
    bottom.set_ylim(0.18, 4)
    bottom.set_yticks([0.2, 0.5, 1, 2], ["0.2", "0.5", "1", "2"])
    bottom.minorticks_off()
    bottom.set_ylabel("Median error (px, log scale)", color=MUTED)
    axes[1, 1].legend(frameon=False, labelcolor=INK, fontsize=10, loc="upper right")
    fig.suptitle("With a steady learning rate, a good model can still have a bad epoch at any time",
                 x=0.125, y=0.98, ha="left", color=INK, fontsize=12)
    fig.savefig(out / "05_steady_vs_shrinking.png", dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def worst_group_wrong(run: Run) -> float:
    """Percent of shapes named wrong in the run's weakest size group."""
    return 100 * (1 - min(g["accuracy"] for g in run["by_size"].values()))


def joined_vs_single(out: Path) -> None:
    from_scratch = [r for r in load("07_joined_models.json")
                    if r["run"].startswith(("joint", "single", "decay", "size"))]
    models = (("One small, 46K parameters", 46_350), ("Two joined, 72K", 72_342), ("One bigger, 184K", 184_086))
    training = (("500 epochs", 500, "none"), ("1,500 epochs", 1500, "none"),
                ("500 epochs,\nshrinking learning rate", 500, "cosine"),
                ("1,500 epochs,\nshrinking learning rate", 1500, "cosine"))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, ((label, params), color) in enumerate(zip(models, COLORS)):
        for row, (_, epochs, decay) in enumerate(training):
            wrong = [max(worst_group_wrong(r), 0.01) for r in from_scratch if r["params"] == params
                     and r["config"]["epochs"] == epochs and r["config"].get("lr_decay", "none") == decay]
            if wrong:
                y = row + (i - 1) * 0.22
                ax.plot([min(wrong), max(wrong)], [y, y], color=color, lw=2, solid_capstyle="round", alpha=0.45)
                ax.plot(wrong, [y] * len(wrong), "o", ms=9, color=color, mec="white", mew=1.5,
                        label=label if row == 0 else None)
    ax.set_xscale("log")
    ax.set_xlim(0.008, 100)
    ax.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01% or less", "0.1%", "1%", "10%", "100%"])
    ax.minorticks_off()
    ax.set_yticks(range(len(training)), [name for name, *_ in training])
    ax.set_ylim(len(training) - 0.5, -0.6)
    plain_axes(ax)
    ax.grid(visible=False, axis="y")
    ax.grid(axis="x", color=GRID, lw=1)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.axvline(1, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.annotate("solved: under 1%", (1, -0.6), xytext=(-6, -12), textcoords="offset points", ha="right",
                color=MUTED, fontsize=9)
    ax.set_xlabel("Shapes named wrong, in each run's weakest size group (log scale)", color=MUTED)
    ax.legend(frameon=False, labelcolor=INK, fontsize=10, loc="upper center", bbox_to_anchor=(0.4, -0.14), ncols=3)
    ax.set_title("With enough training all three solve the task. The joined model gets there first",
                 loc="left", color=INK, fontsize=12, pad=12)
    fig.savefig(out / "07_joined_vs_single.png", dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def branch_roles(out: Path) -> None:
    runs = [r for r in load("07_branch_roles.json") if r["run"].startswith("decay_joint_e1500")]

    def pick(condition: str) -> list[Run]:
        return [r for r in runs if r["condition"] == condition]

    fig, (where, what) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"wspace": 0.22})
    shallow, deep, both = "Shallow branch alone", "Deep branch alone", "Both branches"
    lines_by_size(where, [(both, pick("both")), (deep, pick("without_8x4")), (shallow, pick("without_8x6"))],
                  "median_px", name_ends=False)
    where.set_yscale("log")
    where.set_yticks([0.2, 0.5, 1, 2, 5, 10, 20, 50], ["0.2", "0.5", "1", "2", "5", "10", "20", "50"])
    where.minorticks_off()
    where.set_title("Where: median center error (px, log scale)", loc="left", color=INK, fontsize=11)
    lines_by_size(what, [(deep, pick("names_in_8x6")), (shallow, pick("names_in_8x4"))],
                  "named_from_this_branch", COLORS[1:], name_ends=False)
    what.set_ylim(-0.04, 1.04)
    what.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    what.axhline(1 / 3, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
    what.annotate("guessing: 33%", (3, 1 / 3), xytext=(14, -16), textcoords="offset points", ha="right",
                  color=MUTED, fontsize=9)
    what.set_title("What: names that can be read from it", loc="left", color=INK, fontsize=11)
    fig.legend(*where.get_legend_handles_labels(), frameon=False, labelcolor=INK, fontsize=10,
               loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=3)
    fig.suptitle("The two branches split the work: the deep one finds the shape, the shallow one names it",
                 x=0.125, y=1.0, ha="left", color=INK, fontsize=12)
    fig.savefig(out / "07_branch_roles.png", dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)


SET_NAMES = {100: "100", 1_000: "1,000", 3_000: "3,000", 10_000: "10,000", 100_000: "100,000", 0: "Unlimited"}


def fixed_vs_unlimited(out: Path) -> None:
    runs = [r for r in load("09_fixed_vs_unlimited.json") if r["params"] == 72_342]
    fig, (where, what) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"wspace": 0.2})
    for ax, metric, scale in ((where, "median_px", 1), (what, "accuracy", 100)):
        for which, label, color in (("trained_on", "Images it trained on", COLORS[0]),
                                    ("new", "New images", COLORS[1])):
            points = [[scale * r["memorization"][which][metric] for r in runs if r["config"]["train_set_size"] == n]
                      for n in SET_NAMES if n or which == "new"]  # unlimited: it never sees an image twice
            ax.plot(range(len(points)), [mean(vs) for vs in points], color=color, lw=2, label=label)
            for x, vs in enumerate(points):
                ax.plot([x] * len(vs), vs, "o", ms=8, color=color, mec="white", mew=1.5)
        ax.set_xticks(range(len(SET_NAMES)), SET_NAMES.values())
        ax.set_xlabel("Different training images", color=MUTED)
        plain_axes(ax)
    where.set_yscale("symlog", linthresh=0.2, linscale=0.5)
    where.set_ylim(-0.02, 40)
    where.set_yticks([0, 0.2, 0.5, 1, 2, 5, 10, 20], ["0", "0.2", "0.5", "1", "2", "5", "10", "20"])
    where.minorticks_off()
    where.set_title("Where: median center error (px, log scale above 0.2)", loc="left", color=INK, fontsize=11)
    where.legend(frameon=False, labelcolor=INK, fontsize=10, loc="upper right")
    what.set_ylim(0, 104)
    what.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    what.axhline(100 / 3, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
    what.annotate("guessing: 33%", (5, 100 / 3), xytext=(12, -14), textcoords="offset points", ha="right",
                  color=MUTED, fontsize=9)
    what.set_title("What: named correctly", loc="left", color=INK, fontsize=11)
    fig.suptitle("With few images the model memorizes. Finding new shapes takes fewer images than naming them",
                 x=0.125, y=1.0, ha="left", color=INK, fontsize=12)
    fig.savefig(out / "09_fixed_vs_unlimited.png", dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def learning_then_memorizing(out: Path) -> None:
    runs = load("09_learning_curves.json")
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for n, color in zip((1_000, 3_000, 10_000, 0), RAMP):
        for i, run in enumerate([r for r in runs if r["train_set_size"] == n]):
            ax.plot(run["epoch"], run["single/median_center_px"], color=color, lw=2, alpha=0.8,
                    label=f"{SET_NAMES[n]} images" if i == 0 else None)
    ax.set_yscale("log")
    ax.set_ylim(0.3, 30)
    ax.set_yticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_ylabel("Median error on new images (px, log scale)", color=MUTED)
    ax.set_xlabel("Epochs (1,000 images shown in each)", color=MUTED)
    ax.legend(frameon=False, labelcolor=INK, fontsize=10, loc="center left", bbox_to_anchor=(1.0, 0.5))
    plain_axes(ax)
    ax.set_title("With 1,000 images, new shapes get harder to find after the first 20 epochs",
                 loc="left", color=INK, fontsize=12, pad=12)
    fig.savefig(out / "09_learning_then_memorizing.png", dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def stretching_a_small_set(out: Path) -> None:
    plain = [r for r in load("09_fixed_vs_unlimited.json") if r["params"] == 72_342]
    changed = load("09_augmented.json")
    fig, (where, what) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"wspace": 0.2})
    for ax, metric, scale in ((where, "median_px", 1), (what, "accuracy", 100)):
        for runs, label, color in ((plain, "The images as they are", COLORS[1]),
                                   (changed, "Augmented: zoomed, turned, moved, recolored", COLORS[2])):
            points = [[scale * r["memorization"]["new"][metric] for r in runs if r["config"]["train_set_size"] == n]
                      for n in SET_NAMES]
            points = [vs for vs in points if vs]
            ax.plot(range(len(points)), [mean(vs) for vs in points], color=color, lw=2, label=label)
            for x, vs in enumerate(points):
                ax.plot([x] * len(vs), vs, "o", ms=8, color=color, mec="white", mew=1.5)
        ax.set_xticks(range(len(SET_NAMES)), SET_NAMES.values())
        ax.set_xlabel("Different training images", color=MUTED)
        plain_axes(ax)
    where.set_yscale("log")
    where.set_ylim(0.3, 30)
    where.set_yticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    where.minorticks_off()
    where.set_title("Where: median error on new images (px, log scale)", loc="left", color=INK, fontsize=11)
    what.set_ylim(0, 104)
    what.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    what.set_title("What: new images named correctly", loc="left", color=INK, fontsize=11)
    fig.legend(*where.get_legend_handles_labels(), frameon=False, labelcolor=INK, fontsize=10,
               loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=2)
    fig.suptitle("With augmentation, a hundred images do the work of ten thousand",
                 x=0.125, y=1.0, ha="left", color=INK, fontsize=12)
    fig.savefig(out / "09_stretching_a_small_set.png", dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def how_much_data(out: Path) -> None:
    """The curve from 1,000 images up, and a forecast made from the smallest sets only."""
    runs = [r for r in load("09_learning_curve.json") if r["params"] == 72_342]
    points = {n: v for n, v in curve(runs, METRICS["center error, px"]).items() if n >= 1_000}
    sizes = list(points)
    trained, new = zip(*points.values())
    fig, (errors, gap) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"wspace": 0.2})
    errors.fill_between(sizes, trained, new, color=GRID, zorder=0)
    for values, label, color in ((new, "New images", COLORS[1]), (trained, "Images it trained on", COLORS[0])):
        errors.plot(sizes, values, color=color, lw=2, marker="o", ms=8, mec="white", mew=1.5, label=label)
    errors.annotate("the gap:\noverfitting", (1_080, 0.75), color=MUTED, fontsize=10)
    errors.set_yscale("symlog", linthresh=0.2, linscale=0.5)
    errors.set_ylim(-0.02, 15)
    errors.set_yticks([0, 0.2, 0.5, 1, 2, 5, 10], ["0", "0.2", "0.5", "1", "2", "5", "10"])
    errors.set_title("Median center error (px, log scale above 0.2)", loc="left", color=INK, fontsize=11)
    errors.legend(frameon=False, labelcolor=INK, fontsize=10, loc="upper right")

    real = [(n, new_ - trained_) for n, (trained_, new_) in points.items() if new_ > trained_]
    gap.plot(*zip(*real), "o", ms=9, color=COLORS[2], mec="white", mew=1.5, label="Measured", zorder=3)
    for own, color, label in (((2_000, 3_000, 5_000), COLORS[1], "Extended from 2,000 to 5,000: too early"),
                              ((5_000, 10_000, 20_000), COLORS[0], "Extended from 5,000 to 20,000")):
        slope, intercept = gap_line(own, [points[n][1] - points[n][0] for n in own])
        for xs, style in (((own[0], own[-1]), "-"), ((own[-1], sizes[-1]), (0, (4, 3)))):
            gap.plot(xs, np.exp(intercept + slope * np.log(xs)), color=color, lw=2, ls=style,
                     label=label if style == "-" else None)
    gap.set_yscale("log")
    gap.set_ylim(0.0015, 60)
    gap.set_yticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    gap.set_title("The gap (px, log scale), and where a line would take it", loc="left", color=INK, fontsize=11)
    gap.legend(facecolor="white", edgecolor="none", framealpha=1, labelcolor=INK, fontsize=10, loc="upper right")
    for ax in (errors, gap):
        ax.set_xscale("log")
        ax.set_xticks([1_000, 10_000, 100_000, 500_000], ["1,000", "10,000", "100,000", "500,000"])
        ax.minorticks_off()
        ax.set_xlabel("Different training images (log scale)", color=MUTED)
        plain_axes(ax)
    fig.savefig(out / "09_how_much_data.png", dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- report 10
WRONG = "#c9470b"
STUDY = Path("configs/image_variations.yaml")
SHAPES = ("rectangle", "circle", "triangle")
SHAPE_MARKS = ("s", "o", "^")  # so that no line is told apart by its color alone


def by_training(name: str) -> dict[str, list[Run]]:
    """The scored runs, grouped by what they were trained on."""
    groups: dict[str, list[Run]] = {}
    for r in load(name):
        groups.setdefault(re.sub(r"^img_|_s\d+$", "", r["run"]), []).append(r)
    return groups


def score(runs: list[Run], test: str, metric: str) -> float:
    """Mean over seeds, in percent. ``test`` is a kind of image, or "kind:size"."""
    kind, _, size = test.partition(":")
    parts = [r["tests"][kind]["by_size"][size] if size else r["tests"][kind] for r in runs]
    return 100 * mean(p[metric] for p in parts)


def percent(share: float) -> str:
    """Rounded, but never up to a perfect 100."""
    return ">99" if 99.5 <= share < 99.95 else f"{share:.0f}"


def show(ax: Any, image: torch.Tensor) -> None:
    ax.imshow(image.permute(1, 2, 0).clamp(0, 1))
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def changed_images(out: Path) -> None:
    """The first three test images of each kind, with the answers of a model trained on plain ones."""
    saved = json.loads((REPORTS / "data" / "10_examples.json").read_text())
    study = yaml.safe_load(STUDY.read_text())
    plain = by_training("10_scores.json")["plain"]
    unseen = [size for r in by_training("10_unseen_by_training.json")["plain"] for shape in ("hexagon", "cup", "star")
              for size in r["shapes"][shape].values()]
    kinds = [("plain", "Plain"), ("new shapes", "New shapes"), ("thin outline", "Thin outline"),
             ("texture", "Textured background"), ("noise 80", "Strong noise"), ("blur 4", "Blur"),
             ("contrast 5-10", "Low contrast"), ("10-20 px", "Tiny"), ("180-240 px", "Huge")]
    fig, axes = plt.subplots(3, len(kinds), figsize=(2.05 * len(kinds), 8))
    for column, (kind, label) in zip(axes.T, kinds):
        images, shapes = images_of(study, kind, 3, saved["seed"])
        for ax, image, shape, answer in zip(column, images, shapes, saved["answers"][kind]):
            show(ax, image)
            for color, width in (("white", 3.2), ("black", 1.4)):
                ax.plot(*answer["center"], "o", ms=9, mfc="none", mec=color, mew=width)
            right = answer["named"] == shape
            mark = "predicted: " if shape < 0 else "\u2713 " if right else "\u2717 "
            ax.set_xlabel(mark + SHAPES[answer["named"]], fontsize=10, color=INK if right or shape < 0 else WRONG,
                          fontweight="normal" if right or shape < 0 else "bold")
        found = 100 * mean(u["within_5_px"] for u in unseen) if kind == "new shapes" else score(plain, kind, "found")
        category = "" if kind == "new shapes" else f"category {percent(score(plain, kind, 'accuracy'))}%"
        column[0].set_title(f"{label}\nfound {percent(found)}%\n{category}", fontsize=9.5, color=INK, loc="left")
    fig.tight_layout(w_pad=0.4, h_pad=0.6)
    fig.savefig(out / "10_changed_images.png", dpi=90, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def trained_on_tested_on(out: Path) -> None:
    runs = by_training("10_scores.json")
    rows = [("plain", "Plain"), ("thin_outlines", "Thin outlines only"), ("fill_and_outlines", "Filled and outlined"),
            ("textures", "Flat and textured backgrounds"), ("cups_around", "Plain, unlabeled cups around"),
            ("warm_on_cool", "Warm on cool only"), ("upright", "Upright only"),
            ("mid_sizes", "40-64 px only"), ("narrow", "Those three limits at once"),
            ("narrow+all", "... with all augmentations"), ("everything", "All variation"),
            ("everything_long", "All variation, 1,500 epochs")]
    cols = [("plain", "plain"), ("thin outline", "thin\noutline"), ("thick outline", "thick\noutline"),
            ("texture", "texture"), ("noise 80", "strong\nnoise"), ("blur 4", "blur"),
            ("contrast 5-10", "low\ncontrast"), ("cool on warm", "cool on\nwarm"),
            ("plain:20-40", "20-40\npx"), ("plain:96-128", "96-128\npx"),
            ("10-20 px", "10-20\npx"), ("180-240 px", "180-240\npx"), ("many colors", "many\ncolors"),
            ("cups around", "cups\naround")]
    cmap = LinearSegmentedColormap.from_list("wrong", ["#c9470b", "#f47230", "#f9b48f", "#fdeee6", "#ffffff"])
    fig, axes = plt.subplots(1, 2, figsize=(20, 6), sharey=True)
    for ax, metric, title in zip(axes, ("found", "accuracy"), (
            "Center within 5 px (% of images)", "Shape category correct (% of images)")):
        values = np.array([[score(runs[row], col, metric) for col, _ in cols] for row, _ in rows])
        ax.imshow(values, cmap=cmap, vmin=33, vmax=100, aspect="auto")
        for (i, j), v in np.ndenumerate(values):
            ax.text(j, i, percent(v), ha="center", va="center", fontsize=10, color="white" if v < 52 else INK)
        ax.set_xticks(range(len(cols)), [label for _, label in cols], fontsize=9)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(rows)), [label for _, label in rows], fontsize=10)
        ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="both", length=0, colors=INK)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(title, loc="left", fontsize=12, color=INK, pad=12)
    axes[0].set_ylabel("Trained on", color=MUTED)
    fig.tight_layout()
    fig.savefig(out / "10_trained_on_tested_on.png", dpi=100, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def hollow_shapes(out: Path) -> None:
    """What decides whether a model trained on filled shapes finds and names a hollow one."""
    d = np.load(REPORTS / "data" / "10_outlines.npz")
    runs = [i for i, r in enumerate(d["runs"]) if re.fullmatch(r"img_plain_long_s\d", r)]
    box, share, hollow = d["box"].astype(float), d["share_filled"], d["share_filled"] < 0.999
    side = np.minimum(box[:, 2] - box[:, 0], box[:, 3] - box[:, 1])
    hole = side - 2 * d["stroke_px"]
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(16.5, 4.4))
    edges = (0, 16, 32, 48, 64, 80, 100, 125)
    for (lo, hi), color in zip(((20, 40), (40, 64), (64, 96), (96, 128)), RAMP):
        xs, ys = [], []
        for a, b in zip(edges, edges[1:]):
            q = hollow & (d["shape"] != 2) & (side >= lo) & (side < hi + (hi == 128)) & (hole >= a) & (hole < b)
            if q.sum() >= 50:
                xs.append((a + b) / 2)
                ys.append(100 * mean((d["error_px"][q, i] <= 5).mean() for i in runs))
        left.plot(xs, ys, "o-", color=color, lw=2, ms=7, mec="white", label=f"{lo}-{hi} px shapes")
    tinted = np.load(REPORTS / "data" / "10_tinted.npz")
    again = [i for i, r in enumerate(tinted["runs"]) if re.fullmatch(r"img_plain_long_s\d", r)]
    ys = []
    for a in range(0, 100, 10):
        q = (100 * tinted["tint"] >= a) & (100 * tinted["tint"] < a + 10)
        ys.append(100 * mean((tinted["error_px"][q, i] <= 5).mean() for i in again))
    middle.plot(range(5, 105, 10), ys, "o-", color=RAMP[-1], lw=2, ms=7, mec="white")
    for shape, (color, mark) in enumerate(zip(COLORS, SHAPE_MARKS)):
        ys = []
        for a in range(10, 100, 10):
            q = hollow & (d["shape"] == shape) & (100 * share >= a) & (100 * share < a + 10)
            ys.append(100 * mean((d["named"][q, i] == shape).mean() for i in runs))
        right.plot(range(15, 105, 10), ys, f"{mark}-", color=color, lw=2, ms=8, mec="white",
                   label=f"{SHAPES[shape]}s".title())
    left.set_xlabel("Width of the hole (px)", color=MUTED)
    left.set_title("Center: the wider the hole, the worse", loc="left", color=INK, fontsize=11)
    middle.set_xlabel("Tint inside a 96-128 px thin outline (% of its color)", color=MUTED)
    middle.set_title("Center: tinting the hole repairs it", loc="left", color=INK, fontsize=11)
    left.set_ylabel("Found within 5 px (%)", color=MUTED)
    right.set_xlabel("How much of the shape is filled (%)", color=MUTED)
    right.set_title("Category: hollow shapes become triangles", loc="left", color=INK, fontsize=11)
    right.set_ylabel("Category correct (%)", color=MUTED)
    for ax in (left, middle, right):
        plain_axes(ax)
        ax.set_ylim(-3, 104)
    left.legend(frameon=False, labelcolor=INK, fontsize=10)
    right.legend(frameon=False, labelcolor=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "10_hollow_shapes.png", dpi=110, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def color_reach(out: Path) -> None:
    """Models trained on warm shapes on cool backgrounds, tested on plain images of any color."""
    d = np.load(REPORTS / "data" / "10_colors.npz")
    difference = d["shape_color"].astype(float) - d["background_color"].astype(float)
    warm_minus_cool = np.array([1, 0, -1]) / 2 ** 0.5
    likeness = difference @ warm_minus_cool / np.linalg.norm(difference, axis=1)
    study = yaml.safe_load(STUDY.read_text())["train_on"]
    panels = [("warm_on_cool", "No augmentation"), ("warm_on_cool+color_jitter", "+ mild color jitter"),
              ("warm_on_cool+invert", "+ inverted colors"), ("warm_on_cool+channel_shuffle", "+ shuffled channels"),
              ("warm_on_cool+color_mix", "+ random color mixing")]
    fig = plt.figure(figsize=(16, 5.4))
    grid = fig.add_gridspec(3, len(panels), height_ratios=(1, 1, 3.4), hspace=0.08, wspace=0.12)
    edges = np.linspace(-1, 1, 11)
    curve_ax: Any = None
    for c, (name, label) in enumerate(panels):
        dc = DatasetConfig.default_for_task("heatmap").merged(study[name]["train"])
        images, anns = next(iter(build_gpu_loader(
            dc, batch_size=8, num_images=8, image_size=(256, 256), seed=4, device="cpu")))
        torch.manual_seed(4)
        # Augmentation changes half of the images; use five copies of each and show a changed one.
        many, _ = augment(images.repeat(5, 1, 1, 1), anns * 5, tuple(study[name].get("augment", ())))
        changed = (many != images.repeat(5, 1, 1, 1)).flatten(1).any(dim=1).view(5, 8)
        copy = changed.int().argmax(dim=0)  # the first copy that was changed, if any
        small = many[copy * 8 + torch.arange(8)][:, :, ::2, ::2]
        for r in range(2):
            ax = fig.add_subplot(grid[r, c])
            show(ax, torch.cat(list(torch.nn.functional.pad(small[4 * r:4 * r + 4], (3, 3, 3, 3), value=1.0)), dim=2))
            if r == 0:
                ax.set_title(label, loc="left", color=INK, fontsize=11)
        curve_ax = fig.add_subplot(grid[2, c], sharey=curve_ax)
        runs = [i for i, r in enumerate(d["runs"]) if re.fullmatch(rf"img_{re.escape(name)}_s\d", r)]
        for metric, color, mark in (("center within 5 px", COLORS[0], "o"), ("category correct", COLORS[1], "s")):
            right = d["error_px"][:, runs] <= 5 if mark == "o" else d["named"][:, runs] == d["shape"][:, None]
            ys = [100 * right[(likeness >= a) & (likeness <= b)].mean() for a, b in zip(edges, edges[1:])]
            curve_ax.plot((edges[1:] + edges[:-1]) / 2, ys, f"{mark}-", color=color, lw=2, ms=6, mec="white",
                          label=metric)
        plain_axes(curve_ax)
        curve_ax.set_ylim(-3, 104)
        curve_ax.set_xticks((-1, 0, 1), ("opposite", "unrelated", "same"))
        for tick, align in zip(curve_ax.get_xticklabels(), ("left", "center", "right")):
            tick.set_horizontalalignment(align)
        if c == 0:
            curve_ax.set_ylabel("% of test images", color=MUTED)
            curve_ax.legend(frameon=False, labelcolor=INK, loc="lower right")
        else:
            curve_ax.tick_params(labelleft=False)
    fig.supxlabel("Color difference between shape and background in the test image, compared with the training images",
                  color=MUTED, fontsize=11, y=-0.02)
    fig.savefig(out / "10_color_reach.png", dpi=100, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def turned_shapes(out: Path) -> None:
    """Names by angle, for networks that saw only upright shapes, with and without random turning."""
    d = np.load(REPORTS / "data" / "10_angles.npz")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4), sharey=True)
    names = ("Rectangles", "Ellipses", "Triangles")
    for ax, run, title in zip(axes, ("upright", "upright+rotate"), (
            "Trained on upright shapes", "The same, with random rotation as augmentation")):
        runs = [i for i, r in enumerate(d["runs"]) if re.fullmatch(rf"img_{re.escape(run)}_s\d", r)]
        for shape, (name, color, mark) in enumerate(zip(names, COLORS, SHAPE_MARKS)):
            ys = []
            for a in range(0, 180, 10):
                q = (d["shape"] == shape) & (d["angle"] >= a) & (d["angle"] < a + 10)
                ys.append(100 * mean((d["named"][q, i] == shape).mean() for i in runs))
            ax.plot(range(5, 185, 10), ys, f"{mark}-", color=color, lw=2, ms=7, mec="white", label=name)
        plain_axes(ax)
        ax.set_ylim(-3, 104)
        ax.set_xticks(range(0, 181, 45), [f"{a}\u00b0" for a in range(0, 181, 45)])
        ax.set_xlabel("Turned by", color=MUTED)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
    axes[0].set_ylabel("Category correct (%)", color=MUTED)
    axes[1].legend(frameon=False, labelcolor=INK, fontsize=10, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "10_turned_shapes.png", dpi=110, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def halves(out: Path) -> None:
    """Which half of a shape decides its predicted category, for networks trained on upright shapes."""
    d = np.load(REPORTS / "data" / "10_hybrids.npz")
    drawn = draw_forms("hybrids", random.Random(int(d["test_seed"])), torch.device("cpu"))
    upright = [i for i, r in enumerate(d["runs"]) if re.fullmatch(r"img_upright_s\d", r)]
    fig = plt.figure(figsize=(14, 4.6))
    grid = fig.add_gridspec(2, 5, width_ratios=(1, 1, 1, 1, 2.4), wspace=0.08, hspace=0.28)
    pairs = [(0, 2), (0, 1), (1, 0), (1, 2), (2, 0), (2, 1)]
    for k, (top, bottom) in enumerate(pairs):
        i = int(((drawn["shape"] == top) & (drawn["bottom"] == bottom)).nonzero()[0, 0])
        ax = fig.add_subplot(grid[k % 2, k // 2])
        show(ax, drawn["images"][i])
        ax.set_xlabel(f"predicted: {SHAPES[d['named'][i, upright[0]]]}", fontsize=10, color=INK)
    ax = fig.add_subplot(grid[:, 4])
    mixed = d["shape"] != d["bottom"]
    rows = (("upright", "Trained upright"), ("upright+rotate", "Trained upright,\n+ random rotation"),
            ("plain", "Trained at all angles"))
    for y, (name, _) in enumerate(rows):
        runs = [i for i, r in enumerate(d["runs"]) if re.fullmatch(rf"img_{re.escape(name)}_s\d", r)]
        for half, color, mark, shift in (("shape", COLORS[0], "^", -0.17), ("bottom", COLORS[1], "v", 0.17)):
            shares = [100 * (d["named"][mixed, i] == d[half][mixed]).mean() for i in runs]
            ax.plot(shares, [y + shift] * len(shares), mark, ms=11, color=color, mec="white",
                    label=f"like the {'upper' if half == 'shape' else 'lower'} half" if y == 0 else None)
    plain_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_yticks(range(len(rows)), [label for _, label in rows])
    ax.tick_params(axis="y", colors=INK)
    ax.set_xlim(0, 104)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel("Predicted category of a hybrid (% of images, one mark per training)", color=MUTED)
    ax.legend(frameon=False, labelcolor=INK, fontsize=10, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    fig.savefig(out / "10_halves.png", dpi=110, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def cleaned_pictures(out: Path) -> None:
    """What the network is shown once the picture has been cleaned and the object enlarged."""
    study = yaml.safe_load(STUDY.read_text())
    kinds = [("thin outline", "Thin outline"), ("texture", "Textured background"), ("noise 80", "Strong noise"),
             ("contrast 5-10", "Low contrast"), ("10-20 px", "Tiny"), ("180-240 px", "Huge"),
             ("many colors", "Many colors"), ("cups around", "Other things around")]
    fig, axes = plt.subplots(2, len(kinds), figsize=(2 * len(kinds), 4.4))
    for column, (kind, label) in zip(axes.T, kinds):
        picture = images_of(study, kind, 2, 5)[0][-1:]
        for ax, image in zip(column, (picture, familiar_pose(clean(picture))[0])):
            show(ax, image[0])
        column[0].set_title(label, loc="left", color=INK, fontsize=10)
    axes[0, 0].set_ylabel("The image", color=MUTED)
    axes[1, 0].set_ylabel("What the network gets", color=MUTED)
    fig.tight_layout(w_pad=0.4)
    fig.savefig(out / "10_cleaned_pictures.png", dpi=90, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# label: (test images, then what was trained on: without it, augmented, varied; what was prepared)
WAYS_OUT = (
    ("Other colors", "plain", "warm_on_cool", "warm_on_cool+color_mix", "plain", "clean"),
    ("Other angles", "plain", "upright", "upright+rotate", "plain", "clean, pose and turn"),
    ("Other sizes", "plain", "mid_sizes", "mid_sizes+zoom", "plain", "clean and pose"),
    ("Thin outlines", "thin outline", "plain", "plain+edges", "fill_and_outlines", "clean"),
    ("Textured background", "texture", "plain", "plain+degrade", "textures", "clean"),
    ("Strong noise", "noise 80", "plain", "plain+degrade", None, "clean"),
    ("Low contrast", "contrast 5-10", "plain", "plain+degrade", None, "clean"),
    ("Tiny shapes", "10-20 px", "plain", "plain+zoom", "sizes_from_10", "clean and pose"),
    ("Many colors", "many colors", "plain", None, "many_colors", "clean"),
    ("Other things around", "cups around", "plain", None, "cups_around", "clean"),
)


def three_ways_out(out: Path) -> None:
    runs = by_training("10_scores.json")
    prepared = by_training("10_prepared.json")
    looks = ((MUTED, "o", 9, "As it is"), (COLORS[0], "o", 13, "Trained on diverse images"),
             (COLORS[1], "D", 7, "Trained with augmentation"), (COLORS[2], "^", 9, "Preprocessing, no training"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), sharey=True)
    for ax, metric, title in zip(axes, ("found", "accuracy"), ("Center within 5 px (%)", "Category correct (%)")):
        for y, (_, test, before, augmented, varied, preparation) in enumerate(WAYS_OUT):
            values = [score(runs[name], test, metric) if name in runs else None for name in (before, varied, augmented)]
            values.append(score([r for r in prepared[before] if r["prepare"] == preparation], test, metric))
            known = [v for v in values if v is not None]
            ax.plot([min(known), max(known)], [y, y], color=GRID, lw=3, zorder=1)
            for v, (color, marker, size, _) in zip(values, looks):
                if v is not None:
                    ax.plot(v, y, marker, ms=size, color=color, mec="white", mew=1.2, zorder=3 - size / 20)
        ax.set_yticks(range(len(WAYS_OUT)), [w[0] for w in WAYS_OUT])
        ax.set_xlim(0, 104)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        plain_axes(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, lw=1)
        ax.tick_params(axis="y", colors=INK)
    axes[0].invert_yaxis()
    handles = [axes[0].plot([], [], marker, ms=size, color=color, label=label)[0]
               for color, marker, size, label in looks]
    fig.legend(handles=handles, frameon=False, labelcolor=INK, fontsize=10, loc="lower center", ncols=4,
               bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    fig.savefig(out / "10_three_ways_out.png", dpi=110, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def over_sizes(run: Run, metric: str) -> float:
    """The plain mean of the four size groups."""
    return mean(group[metric] for group in run["by_size"].values())


def what_unsticks(out: Path) -> None:
    runs = load("12_unstuck.json") + [r for r in load("12_bigger_network.json") if r["run"].startswith("dense_big")]
    rows = (("After the first 1,500 epochs", "coord_headnorm_decay", MUTED),
            ("Four times the parameters\n(1,500 epochs of its own)", "dense_big", MUTED),
            ("500 more epochs, nothing changed", "unstuck_mse_s", MUTED),
            ("500 more, both errors count 4,096 times", "unstuck_bothscaled", MUTED),
            ("500 more, only the center counts 4,096 times", "unstuck_mse_cells", COLORS[0]),
            ("500 more, the name does not count at all", "unstuck_mse_noname", COLORS[1]))
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    for y, (_, start, color) in enumerate(rows):
        group = [r for r in runs if r["run"].startswith(start)]
        misses = [over_sizes(r, "mean_px") for r in group]
        ax.plot(misses, [y] * len(misses), "o", ms=10, color=color, mec="white", mew=1.5, zorder=3)
        ax.text(4.0, y, f"{100 * mean(over_sizes(r, 'accuracy') for r in group):.1f}%", ha="right", va="center",
                color=INK, fontsize=10)
    ax.text(4.0, -0.75, "named correctly", ha="right", va="center", color=MUTED, fontsize=9.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -1)
    ax.set_xlim(0, 4.05)
    ax.set_xticks([0, 1, 2, 3], ["0", "1", "2", "3 px"])
    ax.set_xlabel("Average center miss, one dot per training", color=MUTED)
    plain_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.tick_params(axis="y", colors=INK)
    ax.set_title("In 500 more epochs, only changing how the two errors compare helps", loc="left", color=INK,
                 fontsize=12, pad=12)
    fig.savefig(out / "12_what_unsticks.png", dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def not_stuck(out: Path) -> None:
    """The average miss over the training: 1,500 epochs, 6,000 epochs, and 500 more with the center counting more."""
    curves = json.loads((REPORTS / "data" / "12_longer_training.json").read_text())["curves"]
    fixed = [over_sizes(r, "mean_px") for r in load("12_unstuck.json") if r["run"].startswith("unstuck_mse_cells")]
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    for start, color, label, place in (
        ("coord_headnorm_decay", MUTED, "1,500 epochs", (1400, 2.2)),
        ("stuck_long", COLORS[0], "6,000 epochs", (3300, 3.3)),
    ):
        group = [c for run, c in curves.items() if run.startswith(start)]
        for c in group:
            ax.plot(*zip(*c), color=color, lw=1, alpha=0.3)
        average = [mean(c[k][1] for c in group) for k in range(len(group[0]))]
        ax.plot([x for x, _ in group[0]], average, color=color, lw=2.5)
        ax.annotate(label, place, color=INK, fontsize=10.5)
    ax.plot([2000] * len(fixed), fixed, "o", ms=9, color=COLORS[1], mec="white", mew=1.5, zorder=3)
    ax.annotate("1,500 epochs, then 500 with the\ncenter counting 4,096 times", (2100, 0.12), color=INK, fontsize=10.5)
    ax.set_xlim(0, 6050)
    ax.set_ylim(0, 10)
    ax.set_xticks(range(0, 6001, 1000), [f"{x:,}" for x in range(0, 6001, 1000)])
    ax.set_xlabel("Epochs", color=MUTED)
    ax.set_title("Average center miss (px): not stuck, only extremely slow", loc="left", color=INK, fontsize=12, pad=12)
    plain_axes(ax)
    fig.savefig(out / "12_not_stuck.png", dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def weighting(out: Path) -> None:
    runs = load("12_error_functions.json")
    steps = ((1, "coord_headnorm_decay"), (8, "coordloss_balance_512"), (64, "coordloss_balance_64"),
             (512, "coordloss_balance_8_"), (4096, "coord_msec"), (32768, "coordloss_balance_0.125"))
    groups = [[r for r in runs if r["run"].startswith(start)] for _, start in steps]
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 5.6), sharex=True)
    for ax, value, color in (
        (axes[0], lambda r: over_sizes(r, "mean_px"), COLORS[0]),
        (axes[1], lambda r: 100 * r["by_size"]["20-40"]["accuracy"], COLORS[1]),
    ):
        values = [[value(r) for r in group] for group in groups]
        ax.plot(range(len(steps)), [mean(v) for v in values], color=color, lw=2)
        for x, v in enumerate(values):
            ax.plot([x] * len(v), v, "o", ms=8, color=color, mec="white", mew=1.5)
            number = f"{mean(v):.2f}" if ax is axes[0] else f"{mean(v):.0f}%" if mean(v) < 99 else f"{mean(v):.1f}%"
            ax.annotate(number, (x, max(v)), xytext=(0, 8), textcoords="offset points", ha="center", color=INK,
                        fontsize=10)
        plain_axes(ax)
    axes[0].set_ylim(0, 4.2)
    axes[0].set_title("Average center miss (px)", loc="left", color=INK, fontsize=11)
    axes[1].axhline(100 / 3, color=MUTED, lw=1.2, ls=(0, (5, 4)))
    axes[1].annotate("guessing", (0, 100 / 3), xytext=(0, 5), textcoords="offset points", color=MUTED, fontsize=9.5)
    axes[1].set_ylim(0, 118)
    axes[1].set_yticks([0, 50, 100])
    axes[1].set_title("Smallest shapes named correctly (%)", loc="left", color=INK, fontsize=11)
    axes[1].set_xticks(range(len(steps)), [f"\u00d7{weight:,}" for weight, _ in steps])
    axes[1].set_xlabel("How much the center counts in training", color=MUTED)
    fig.suptitle("The more the center counts, the closer it gets, until the names are lost", x=0.07, ha="left",
                 color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "12_weighting.png", dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def wrong_labels(out: Path) -> None:
    """Left: the miss over the training with 10,000 randomly wrong centers. Right: wrong shapes, by number of images."""
    curves = json.loads((REPORTS / "data" / "15_curves.json").read_text())
    counts = json.loads((REPORTS / "data" / "15_wrong_labels.json").read_text())
    counts = counts["wrong shapes by number of images, share correct"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))
    for key, color, label, place in (
        ("the same, against labels that are just as wrong", COLORS[1],
         "against labels that are just as wrong", (330, 13.1)),
        ("random centers, 10,000 images, miss against the true centers", COLORS[0],
         "against the true centers", (760, 4.7)),
        ("correct labels, 10,000 images", MUTED, "trained with correct labels", (640, 0.45)),
    ):
        for c in curves[key]:
            left.plot([5 * k + 1 for k in range(len(c))], c, color=color, lw=1.6, alpha=0.75)
        left.annotate(label, place, color=INK, fontsize=10)
    left.set_xlim(0, 1500)
    left.set_ylim(0, 14.5)
    left.set_xlabel("Epochs", color=MUTED)
    left.set_title("Average center miss (px)", loc="left", color=INK, fontsize=12, pad=12)
    sizes = (3_000, 10_000, 30_000, 100_000)
    for wrong, color in zip(("0", "0.1", "0.2", "0.4"), RAMP):
        shares = [100 * mean(counts[f"{n} images, {wrong} wrong"]) for n in sizes]
        right.plot(range(4), shares, "o-", color=color, lw=2.5, ms=7, mec="white", mew=1.2)
        right.annotate(f"{float(wrong):.0%} wrong", (0, shares[0]), xytext=(-8, 0), textcoords="offset points",
                       color=INK, fontsize=10, ha="right", va="center")
    right.set_xticks(range(4), [f"{n:,}" for n in sizes])
    right.set_xlim(-0.75, 3.15)
    right.set_ylim(30, 102)
    right.set_xlabel("Training images", color=MUTED)
    right.set_title("Shapes named correctly (%)", loc="left", color=INK, fontsize=12, pad=12)
    for ax in (left, right):
        plain_axes(ax)
    fig.tight_layout(w_pad=3)
    fig.savefig(out / "15_wrong_labels.png", dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)


FIGURES = (faint_shapes, faint_examples, three_ways, depth, where_before_what, small_shapes_look_alike,
           what_names_a_shape, how_sure, steady_vs_shrinking, joined_vs_single, branch_roles, fixed_vs_unlimited,
           learning_then_memorizing, stretching_a_small_set, how_much_data, what_unsticks,
           not_stuck, weighting, wrong_labels, changed_images, trained_on_tested_on, hollow_shapes, turned_shapes,
           halves, color_reach, three_ways_out, cleaned_pictures)


def main() -> None:
    out = REPORTS / "images"
    out.mkdir(parents=True, exist_ok=True)
    for draw in FIGURES:
        draw(out)
        print(f"drew {draw.__name__}")


if __name__ == "__main__":
    main()
