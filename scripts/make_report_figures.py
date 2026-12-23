"""Draw the report graphs from the saved numbers in docs/reports/data/.

    python -m scripts.make_report_figures

Each line is the mean over seeds and each dot is one seed, so the spread is visible.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any

import matplotlib.pyplot as plt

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


def coordinates_vs_heatmap(out: Path) -> None:
    runs = load("01_coordinates_vs_heatmap.json")

    def pick(**config: Any) -> list[Run]:
        return [r for r in runs if all(r["config"].get(k) == v for k, v in config.items())]

    groups = [
        ("Coordinates,\nfirst version", pick(task="single", encoder="simple")),
        ("Coordinates, best\n8.5M parameters", pick(task="single", head_norm=True, epochs=1500)),
        ("Map, best\n0.2M parameters", pick(task="heatmap", epochs=1500)),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    lines_by_size(ax, groups, "median_px", ("#b9b9b9", "#d95fb5", COLORS[2]))  # as in the animation
    ax.set_yscale("log")
    ax.set_ylim(0.15, 30)
    ax.set_yticks([0.2, 0.5, 1, 2, 5, 10, 20], ["0.2", "0.5", "1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_ylabel("Median center error (px, log scale)", color=MUTED)
    ax.set_title("A map locates shapes more precisely, even against a coordinate network at its best",
                 loc="left", color=INK, fontsize=12, pad=12)
    fig.savefig(out / "01_coordinates_vs_heatmap.png", dpi=130, facecolor="white", bbox_inches="tight")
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


FIGURES = (coordinates_vs_heatmap, depth, where_before_what)


def main() -> None:
    out = REPORTS / "images"
    out.mkdir(parents=True, exist_ok=True)
    for draw in FIGURES:
        draw(out)
        print(f"drew {draw.__name__}")


if __name__ == "__main__":
    main()
