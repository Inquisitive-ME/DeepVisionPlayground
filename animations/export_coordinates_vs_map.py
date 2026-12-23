"""Save what the coordinate and map models of report 1 compute, for coordinates_vs_map.py.

    python -m animations.export_coordinates_vs_map --coordinates runs/<seed 1..3> --map runs/<seed 1..3>

The first run of each kind is followed through its layers. All of them are scored on the report's test images.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from animations.export_activations import LARGE, feature_maps, images, layers, to_uint8
from scripts.eval_by_size import SIZES, predict
from scripts.eval_sweep import _load_run
from utils.heatmap_loss import gaussian_target

OUT = Path("docs/reports/data/01_activations.npz")
PER_SIZE = 2000  # test images in each size group, as in the report
FOLLOWED = 1  # the size group (40-64 px) whose most typical image is followed through both networks
MARKERS = np.array([(217, 95, 181), (244, 114, 48)])  # the colors that mark the two models' answers


def typical(misses: np.ndarray, pictures: np.ndarray, centers: np.ndarray) -> list[int]:
    """Images from most to least typical: both models miss by close to their own median.

    Leaves out those where a marker would not stand out from the picture.
    """
    size = np.linalg.norm(misses, axis=-1)  # (model, image)
    order = np.abs(np.log(size / np.median(size, axis=1, keepdims=True))).sum(axis=0).argsort()

    def readable(i: int) -> bool:
        x, y = centers[i].astype(int)
        seen = np.array([pictures[i][y, x], pictures[i][0, 0], pictures[i][-1, -1]]).astype(int)
        return bool(np.linalg.norm(seen[:, None] - MARKERS, axis=-1).min() > 110)
    return [int(i) for i in order[:200] if readable(i)]


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coordinates", type=Path, nargs="+", required=True)
    p.add_argument("--map", type=Path, nargs="+", required=True)
    args = p.parse_args()
    models: dict[str, list[Any]] = {"single": [], "heatmap": []}
    for task, runs in (("single", args.coordinates), ("heatmap", args.map)):
        for run in runs:
            loaded, _, _, _ = _load_run(run)
            models[task].append(loaded.cpu().eval())

    data: dict[str, Any] = {
        "parameters": np.array([sum(p.numel() for p in nets[0].parameters()) for nets in models.values()]),
    }
    misses = np.zeros((2, len(args.map), len(SIZES), PER_SIZE, 2), np.float32)  # model, seed, size, image, (x, y)
    examples = []
    for s, size in enumerate(SIZES):
        x, centers = images(size, PER_SIZE)
        for m, (task, nets) in enumerate(models.items()):
            for seed, net in enumerate(nets):
                guesses = torch.cat([predict(net, task, batch)[0] for batch in x.split(100)]).numpy()
                misses[m, seed, s] = guesses - centers
        pictures = to_uint8(x)
        ranked = typical(misses[:, 0, s], pictures, centers)
        medians = np.median(np.linalg.norm(misses[:, :, s], axis=-1), axis=-1).round(2).tolist()
        print(size, "median miss per seed:", medians, "most typical images:", ranked[:4], flush=True)
        examples += [(pictures[i], centers[i], *(centers[i] + misses[:, 0, s, i])) for i in ranked[:2]]
        if s == FOLLOWED:
            follow(data, models, x[ranked[0]], centers[ranked[0]])
        if size == (96, 128):
            data["large"], data["large_center"] = pictures[LARGE], centers[LARGE]
            found = layers(models["heatmap"][0], x[LARGE], [])
            data["large_heatmap"], data["large_map_guess"] = found["heatmap"], found["prediction"]
            data["large_coordinates_guess"] = predict(models["single"][0], "single", x[LARGE:LARGE + 1])[0][0].numpy()
    data["misses"] = misses.astype(np.float16)
    for name, values in zip(("pictures", "centers", "coordinate_guesses", "map_guesses"), zip(*examples)):
        data[f"example_{name}"] = np.stack(values)
    np.savez_compressed(OUT, **data)
    print(f"wrote {OUT}")


def follow(data: dict[str, Any], models: dict[str, list[Any]], image: torch.Tensor, center: np.ndarray) -> None:
    """One image through both networks, including the sum that produces each coordinate."""
    net = models["single"][0]
    data |= {f"coordinates_{k}": v for k, v in feature_maps(net.features[0], image, []).items()}
    grid = net.features[0](image[None])
    hidden = net.head[2](net.head[1](grid.flatten(1)))[0]
    out = net.head[3]
    data |= {
        "image": to_uint8(image[None])[0], "center": center,
        "list": grid[0].flatten(1).numpy().astype(np.float16),  # one row per map, in the order the network reads them
        "hidden": hidden.numpy(), "weights": out.weight[:2].numpy(), "bias": out.bias[:2].numpy(),
        "coordinates_guess": net(image[None])[0, :2].numpy() * 256,
        "target": gaussian_target(torch.from_numpy(center)[None].float(), 64, 64, 4)[0, 0].numpy(),
    }
    data |= {f"map_{k}": v for k, v in layers(models["heatmap"][0], image, []).items()}


if __name__ == "__main__":
    main()
