"""Will more images help, and how much? Forecast it from training on parts of what you have.

    python -m scripts.forecast_data docs/reports/data/09_learning_curve.json

Train on about a quarter, half and all of your images, and score each model on images it
trained on and on new ones. The gap between the two scores is what more data can remove.
On log scales it falls roughly along a straight line, which is extended to larger sets
(Cortes et al., 1993, "Learning Curves: Asymptotic Values and Rate of Convergence"):

    error on new images with m images = error on trained images now + gap expected at m

Given scores for many set sizes, this pretends to own each size in turn, forecasts the
larger ones from it and the two sizes below, and prints the forecast next to the truth.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

METRICS = {"center error, px": lambda m: m["median_px"], "named wrong, %": lambda m: 100 * (1 - m["accuracy"])}


def gap_line(sizes: Sequence[float], gaps: Sequence[float]) -> tuple[float, float]:
    """(slope, intercept) of log(gap) against log(set size)."""
    slope, intercept = np.polyfit(np.log(sizes), np.log(np.maximum(gaps, 1e-6)), 1)
    return float(slope), float(intercept)


def forecast(sizes: Sequence[float], trained: Sequence[float], new: Sequence[float], larger: float) -> float:
    """Expected error on new images after training on ``larger`` images."""
    slope, intercept = gap_line(sizes, [n - t for n, t in zip(new, trained)])
    return trained[-1] + float(np.exp(intercept + slope * np.log(larger)))


def curve(runs: list[dict[str, Any]], metric: Any) -> dict[int, tuple[float, float]]:
    """Set size -> (error on trained images, error on new ones), averaged over seeds."""
    by_size: dict[int, list[Any]] = defaultdict(list)
    for r in runs:
        if r["config"]["train_set_size"]:
            by_size[r["config"]["train_set_size"]].append(r["memorization"])
    return {n: (mean(metric(m["trained_on"]) for m in ms), mean(metric(m["new"]) for m in ms))
            for n, ms in sorted(by_size.items())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scores", type=Path, help="From eval_by_size --memorization")
    p.add_argument("--params", type=int, default=0, help="Only runs of the model with this many parameters")
    args = p.parse_args()
    runs = [r for r in json.loads(args.scores.read_text()) if not args.params or r["params"] == args.params]
    for name, metric in METRICS.items():
        points = curve(runs, metric)
        sizes = list(points)
        print(f"\n{name}\n{'images':>9} {'trained':>8} {'new':>8} {'gap':>8}")
        for n, (trained, new) in points.items():
            print(f"{n:>9,} {trained:8.3f} {new:8.3f} {new - trained:8.3f}")
        for i in range(2, len(sizes) - 1):
            own = sizes[i - 2:i + 1]
            on_trained, on_new = zip(*(points[n] for n in own))
            print(f"with {own[-1]:,}: " + ", ".join(
                f"{m:,} -> {forecast(own, on_trained, on_new, m):.3f} (true {points[m][1]:.3f})"
                for m in sizes[i + 1:]))


if __name__ == "__main__":
    main()
