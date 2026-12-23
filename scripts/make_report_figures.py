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
    groups = [(label, [r for r in runs if r["condition"] == condition]) for label, condition in
              (("Both branches", "both"), ("Shallow branch silenced", "without_8x4"),
               ("Deep branch silenced", "without_8x6"))]
    fig, (where, what) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"wspace": 0.22})
    lines_by_size(where, groups, "median_px", name_ends=False)
    where.set_yscale("log")
    where.set_yticks([0.2, 0.5, 1, 2, 5, 10, 20, 50], ["0.2", "0.5", "1", "2", "5", "10", "20", "50"])
    where.minorticks_off()
    where.set_title("Where: median center error (px, log scale)", loc="left", color=INK, fontsize=11)
    lines_by_size(what, groups, "accuracy_at_true_center", name_ends=False)
    what.set_ylim(-0.04, 1.04)
    what.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    what.axhline(1 / 3, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
    what.annotate("guessing: 33%", (3, 1 / 3), xytext=(14, -14), textcoords="offset points", ha="right",
                  color=MUTED, fontsize=9)
    what.set_title("What: named correctly at the true center", loc="left", color=INK, fontsize=11)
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


FIGURES = (coordinates_vs_heatmap, depth, where_before_what, steady_vs_shrinking, joined_vs_single, branch_roles,
           fixed_vs_unlimited, learning_then_memorizing)


def main() -> None:
    out = REPORTS / "images"
    out.mkdir(parents=True, exist_ok=True)
    for draw in FIGURES:
        draw(out)
        print(f"drew {draw.__name__}")


if __name__ == "__main__":
    main()
