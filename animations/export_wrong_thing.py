"""Save what wrong_thing.py shows: a network that is stuck, and the training logs of what was tried on it.

    python -m animations.export_wrong_thing runs/<stuck run> --continued runs/<run with --start-from it> ... \\
        --answers runs/<--coord-loss mse> runs/<--coord-loss mse_cells>

The logs are read from TensorBoard. Every continued run is saved under its --coord-loss and --lambda-class. Runs
that continue other stuck networks in the same way can follow; only their last average miss is kept.
``--answers`` are two of them that kept their answers to the same images after every round, in shown_answers.pt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from animations.export_coordinates_vs_map import typical
from animations.export_keep_the_grid import KINDS, as_input, draw
from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts.eval_sweep import _load_run

OUT = Path("docs/reports/data/12_wrong_thing.npz")
MARKERS = np.array([(217, 95, 181), (255, 255, 255)])  # what is drawn over the images
LOGGED = {"position": "train/mse_centers", "naming": "train/ce_class", "miss": "single/mean_center_px"}


def log(run: Path) -> dict[str, np.ndarray]:
    """For every round: the two parts of the total, and the average miss on validation images after it."""
    events = EventAccumulator(str(run), size_guidance={"scalars": 0})
    events.Reload()
    return {name: np.array([s.value for s in events.Scalars(tag)], np.float32) for name, tag in LOGGED.items()}


def rounds(data: dict[str, Any], stuck: Any, runs: list[Path]) -> None:
    """How far off the answers to the same images are, in x and y, after every round of two runs."""
    pictures, centers, _ = draw(1000, seed=20261228)  # the images those runs were asked about
    start = predict(stuck, pictures)[:, :2] * 256 - centers
    kept = np.array([k for k in range(501) if k <= 30 or k % 5 == 0])
    data |= {"rounds": kept, "off": [], "off_average": []}
    for run in runs:
        answers = torch.load(run / "shown_answers.pt", map_location="cpu").numpy()[:, :, :2] * 256
        off = np.concatenate([start[None], answers - centers])
        shown = kept[kept < len(off)]
        data["rounds"] = shown
        off = off[:, :500]  # as many as are drawn
        data["off"].append(off[shown].astype(np.float16))
        data["off_average"].append(np.linalg.norm(off[shown], axis=2).mean(axis=1).astype(np.float32))
        print(run.name, "average miss at the start, after round 1 and at the end", data["off_average"][-1][[0, 1, -1]])


def names_only(data: dict[str, Any], model: Any, steps: int = 80) -> None:
    """Train the stuck network on names alone, in small steps, and watch the centers. This changes the network."""
    pictures, centers, _ = draw(3000, seed=4243)
    config = DatasetConfig.default_for_task("single")
    batches = build_gpu_loader(config, batch_size=100, num_images=100 * steps, image_size=(256, 256), seed=777,
                               device=torch.device("cpu"))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    def average_miss() -> float:
        return float(np.linalg.norm(predict(model, pictures)[:, :2] * 256 - centers, axis=1).mean())
    found = [(0, average_miss())]
    for step, (x, anns) in enumerate(batches, 1):
        loss = F.cross_entropy(model(x)[:, 2:], torch.tensor([a[0]["shape"] for a in anns]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 8 == 0:
            found.append((step, average_miss()))
    data["names_only"] = np.array(found, np.float32)
    print("trained on names only: average miss", found[0], found[-1])


@torch.no_grad()
def predict(model: Any, pictures: np.ndarray) -> np.ndarray:
    return torch.cat([model(x) for x in as_input(pictures).split(100)]).numpy()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--continued", type=Path, nargs="+", required=True)
    p.add_argument("--answers", type=Path, nargs=2, required=True)
    args = p.parse_args()
    data: dict[str, Any] = {f"stuck_{k}": v for k, v in log(args.run).items()}
    for run in args.continued:
        config = json.loads((run / "config.json").read_text())
        name = f"{config['coord_loss']}_{config['lambda_class']:g}"
        found = log(run)
        if f"{name}_ends" not in data:  # the whole training of the first network, and only the end of the others
            data |= {f"{name}_{k}": v for k, v in found.items()} | {f"{name}_ends": []}
        data[f"{name}_ends"].append(found["miss"][-1])
        print(run.name, name, "average miss after rounds 1, 2 and the last", found["miss"][[0, 1, -1]].round(2))

    # two images of each kind of shape, among those that are easy to see. Their misses are spread like those of all
    # images: each is close to the average of one sixth of them, so together they have the average of all
    model: Any = _load_run(args.run)[0].cpu().eval()
    pictures, centers, kinds = draw(1000)
    out = predict(model, pictures)
    answers, named = out[:, :2] * 256, out[:, 2:].argmax(axis=1)
    clear = typical((answers - centers)[None], pictures, centers, MARKERS, most=len(pictures))
    miss = np.linalg.norm(answers - centers, axis=1)
    sixths = [part.mean() for part in np.array_split(np.sort(miss), 6)]
    sixths = [sixths[k] for k in (3, 0, 1, 4, 5, 2)]  # so that neighbors differ
    which = [min((j for j in clear if kinds[j] == KINDS[i // 2].value and named[j] == kinds[j]),
                 key=lambda j: abs(miss[j] - sixths[i])) for i in range(6)]
    print("shown", which, "misses", miss[which].round(2), "their average", miss[which].mean().round(2),
          "of all", miss.mean().round(2), "names right", (named == kinds).mean())
    data |= {"pictures": pictures[which], "centers": centers[which], "kinds": kinds[which], "answers": answers[which],
             "named": named[which]}
    rounds(data, model, args.answers)
    names_only(data, model)
    np.savez_compressed(OUT, **data)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
