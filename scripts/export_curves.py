"""Save how runs learned over time, from their TensorBoard logs, as numbers a report can plot.

    python -m scripts.export_curves runs/heatmap_* --out docs/reports/data/my_curves.json

Each point is the mean of ``--every`` epochs, which smooths the wobble between epochs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

METRICS = ("single/median_center_px", "single/accuracy")


def curves(run_dir: Path, metrics: tuple[str, ...], every: int) -> dict[str, Any]:
    log = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    log.Reload()
    values = {m: [s.value for s in log.Scalars(m)] for m in metrics}
    epochs = len(values[metrics[0]])
    config = json.loads((run_dir / "config.json").read_text())
    return {
        "run": run_dir.name, "seed": config["seed"],
        "lr_decay": config.get("lr_decay", "none"), "train_set_size": config.get("train_set_size", 0),
        "epoch": list(range(every, epochs + 1, every)),
        **{m: [round(mean(v[e - every:e]), 4) for e in range(every, epochs + 1, every)] for m, v in values.items()},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", type=Path, nargs="+")
    p.add_argument("--metrics", default=",".join(METRICS))
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    runs = [curves(d, tuple(args.metrics.split(",")), args.every) for d in args.run_dirs]
    args.out.write_text(json.dumps(runs) + "\n")
    print(f"wrote {len(runs)} runs to {args.out}")


if __name__ == "__main__":
    main()
