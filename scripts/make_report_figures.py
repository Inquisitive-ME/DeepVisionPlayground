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
SOLVED_PX = 2.0

Run = dict[str, Any]


def load(name: str) -> list[Run]:
    return json.loads((REPORTS / "data" / name).read_text())


def lines_by_size(ax: Any, groups: list[tuple[str, list[Run]]], metric: str) -> None:
    """One line per group across the shape-size groups, named at its right end."""
    sizes = list(groups[0][1][0]["by_size"])
    for (label, runs), color in zip(groups, COLORS):
        values = [[r["by_size"][s][metric] for r in runs] for s in sizes]
        ax.plot(range(len(sizes)), [mean(v) for v in values], color=color, lw=2, solid_capstyle="round")
        for x, vs in enumerate(values):
            ax.plot([x] * len(vs), vs, "o", ms=8, color=color, mec="white", mew=1.5)
        ax.annotate(label, (len(sizes) - 1, mean(values[-1])), xytext=(12, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=10)
    ax.set_xticks(range(len(sizes)), [f"{s} px" for s in sizes])
    ax.set_xlabel("Shape size", color=MUTED)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.margins(x=0.06)


def solved_line(ax: Any) -> None:
    ax.axhline(SOLVED_PX, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.annotate(f"solved: {SOLVED_PX:g} px", (0, SOLVED_PX), xytext=(-14, 5), textcoords="offset points",
                color=MUTED, fontsize=9)


def coordinates_vs_heatmap(out: Path) -> None:
    runs = load("01_coordinates_vs_heatmap.json")
    groups = [
        ("Map\n0.4M parameters", [r for r in runs if r["config"].get("heatmap_stride") == 4
                                  and r["config"]["task"] == "heatmap"]),
        ("Coordinates\n8.5M parameters", [r for r in runs if r["config"]["task"] == "single"]),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    lines_by_size(ax, groups, "median_px")
    solved_line(ax)
    ax.set_ylim(0, 21.5)
    ax.set_yticks(range(0, 21, 5))
    ax.set_ylabel("Median center error (px)", color=MUTED)
    ax.set_title("Predicting a map locates shapes far better than predicting coordinates",
                 loc="left", color=INK, fontsize=12, pad=12)
    fig.savefig(out / "01_coordinates_vs_heatmap.png", dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)


FIGURES = (coordinates_vs_heatmap,)


def main() -> None:
    out = REPORTS / "images"
    out.mkdir(parents=True, exist_ok=True)
    for draw in FIGURES:
        draw(out)
        print(f"drew {draw.__name__}")


if __name__ == "__main__":
    main()
