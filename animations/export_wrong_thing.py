"""Save what wrong_thing.py shows: a network that is stuck, and the training logs of what was tried on it.

    python -m animations.export_wrong_thing runs/<stuck run> --continued runs/<run with --start-from it> ...

The logs are read from TensorBoard. Every continued run is saved under its --coord-loss and --lambda-class.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from animations.export_coordinates_vs_map import typical
from animations.export_keep_the_grid import KINDS, as_input, draw
from scripts.eval_sweep import _load_run

OUT = Path("docs/reports/data/12_wrong_thing.npz")
MARKERS = np.array([(217, 95, 181), (255, 255, 255)])  # what is drawn over the images
LOGGED = {"position": "train/mse_centers", "naming": "train/ce_class", "miss": "single/median_center_px"}


def log(run: Path) -> dict[str, np.ndarray]:
    """For every round: the two parts of the total, and the typical miss on validation images after it."""
    events = EventAccumulator(str(run), size_guidance={"scalars": 0})
    events.Reload()
    return {name: np.array([s.value for s in events.Scalars(tag)], np.float32) for name, tag in LOGGED.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--continued", type=Path, nargs="+", required=True)
    args = p.parse_args()
    data: dict[str, Any] = {f"stuck_{k}": v for k, v in log(args.run).items()}
    for run in args.continued:
        config = json.loads((run / "config.json").read_text())
        name = f"{config['coord_loss']}_{config['lambda_class']:g}"
        data |= {f"{name}_{k}": v for k, v in log(run).items()}
        print(name, "typical miss after rounds 1, 2 and the last", data[f"{name}_miss"][[0, 1, -1]].round(2))

    # two images of each kind of shape, missed by a typical distance, among those that are easy to see
    model: Any = _load_run(args.run)[0].cpu().eval()
    pictures, centers, kinds = draw(1000)
    with torch.no_grad():
        out = torch.cat([model(x) for x in as_input(pictures).split(100)]).numpy()
    answers, named = out[:, :2] * 256, out[:, 2:].argmax(axis=1)
    order = typical((answers - centers)[None], pictures, centers, MARKERS)
    which = [i for kind in KINDS for i in [j for j in order if kinds[j] == kind.value][:2]]
    miss = np.linalg.norm(answers - centers, axis=1)
    print("shown", which, "misses", miss[which].round(2), "typical", np.median(miss).round(2),
          "names right", (named == kinds).mean())
    data |= {"pictures": pictures[which], "centers": centers[which], "kinds": kinds[which], "answers": answers[which],
             "named": named[which]}
    np.savez_compressed(OUT, **data)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
