"""Save what the coordinate and map networks of report 1 compute, for coordinates_vs_map.py.

    python -m animations.export_coordinates_vs_map \\
        --coordinates runs/<seed 1..3> --map runs/<seed 1..3> \\
        --best-coordinates runs/<seed 1..3> --best-map runs/<seed 1..3>

The first two are trained with the same simple settings, and the first run of each is followed through its
layers. All of them are scored on the report's test images.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from animations.export_activations import LARGE, feature_maps, images, layers, test_batches, to_uint8
from scripts.eval_by_size import SIZES, predict
from scripts.eval_sweep import _load_run
from utils.heatmap_loss import gaussian_target

OUT = Path("docs/reports/data/01_activations.npz")
SEED, PER_SIZE = 20261227, 10_000  # the report's test images: as in eval_by_size --test-seed and --num-images
SHOWN = 2000  # how many of them, per size group, are drawn as dots and searched for typical examples
FOLLOWED = 1  # the size group (40-64 px) whose most typical image is followed through both networks
MARKERS = np.array([(217, 95, 181), (244, 114, 48)])  # the colors that mark the two networks' answers


def typical(misses: np.ndarray, pictures: np.ndarray, centers: np.ndarray, markers: np.ndarray = MARKERS) -> list[int]:
    """Images from most to least typical: every model misses by close to its own median.

    Leaves out those that are hard to look at: where a marker would not stand out from the picture, or the
    shape from its background.
    """
    size = np.linalg.norm(misses, axis=-1)  # (model, image)
    order = np.abs(np.log(size / np.median(size, axis=1, keepdims=True))).sum(axis=0).argsort()

    def readable(i: int) -> bool:
        x, y = centers[i].astype(int)
        seen = np.array([pictures[i][y, x], pictures[i][0, 0], pictures[i][-1, -1]]).astype(int)
        return bool(np.linalg.norm(seen[:, None] - markers, axis=-1).min() > 110
                    and np.linalg.norm(seen[0] - seen[1:], axis=-1).min() > 110)
    return [int(i) for i in order[:200] if readable(i)]


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--coordinates", "--map", "--best-coordinates", "--best-map"):
        p.add_argument(name, type=Path, nargs=3, required=True)
    args = p.parse_args()
    # setup (simple settings, best settings), then kind (coordinates, map), then seed
    models = [[[_load_run(run)[0].cpu().eval() for run in runs] for runs in setup]
              for setup in ((args.coordinates, args.map), (args.best_coordinates, args.best_map))]
    tasks = ("single", "heatmap")

    data: dict[str, Any] = {"parameters": np.array([[sum(p.numel() for p in nets[0].parameters()) for nets in setup]
                                                    for setup in models])}
    misses = np.zeros((2, 2, 3, len(SIZES), PER_SIZE, 2), np.float32)  # setup, kind, seed, size, image, (x, y)
    examples = []
    for s, size in enumerate(SIZES):
        kept, spots = [], []
        for b, (x, centers) in enumerate(test_batches(size, PER_SIZE, SEED)):
            for i, setup in enumerate(models):
                for k, nets in enumerate(setup):
                    for seed, net in enumerate(nets):
                        misses[i, k, seed, s, 100 * b:100 * (b + 1)] = predict(net, tasks[k], x)[0].numpy() - centers
            if 100 * b < SHOWN:
                kept.append(to_uint8(x))
                spots.append(centers)
        medians = np.median(np.linalg.norm(misses[:, :, :, s], axis=-1), axis=-1)
        pictures, centers = np.concatenate(kept), np.concatenate(spots)
        ranked = typical(misses[0, :, 0, s, :SHOWN], pictures, centers)
        print(size, "median miss per seed:", medians.round(3).tolist(), "most typical images:", ranked[:4], flush=True)
        examples += [(pictures[n], centers[n], *(centers[n] + misses[0, :, 0, s, n])) for n in ranked[:2]]
        if s == FOLLOWED:
            image = torch.from_numpy(pictures[ranked[0]]).permute(2, 0, 1).float() / 255
            follow(data, models[0][0][0], models[0][1][0], image, centers[ranked[0]])
    data["medians"] = np.median(np.linalg.norm(misses, axis=-1), axis=-1)  # setup, kind, seed, size
    data["misses"] = misses[..., :SHOWN, :].astype(np.float16)
    for name, values in zip(("pictures", "centers", "coordinate_guesses", "map_guesses"), zip(*examples)):
        data[f"example_{name}"] = np.stack(values)

    # the large shape that report 2's animation follows, through the simple and the best map network
    x, centers = images((96, 128), LARGE + 1)
    data["large"], data["large_center"] = to_uint8(x[LARGE:])[0], centers[LARGE]
    for name, setup in zip(("simple", "best"), models):
        found = layers(setup[1][0], x[LARGE], [])
        data[f"large_{name}_heatmap"], data[f"large_{name}_guess"] = found["heatmap"], found["prediction"]
    np.savez_compressed(OUT, **data)
    print(f"wrote {OUT}")


def follow(data: dict[str, Any], coordinates: Any, map_: Any, image: torch.Tensor, center: np.ndarray) -> None:
    """One image through both networks, including the sum that produces each coordinate."""
    data |= {f"coordinates_{k}": v for k, v in feature_maps(coordinates.features[0], image, []).items()}
    grid = coordinates.features[0](image[None])
    hidden, out = coordinates.head[:-1](grid)[0], coordinates.head[-1]
    data |= {
        "image": to_uint8(image[None])[0], "center": center,
        "list": grid[0].flatten(1).numpy().astype(np.float16),  # one row per map, in the order the network reads them
        "hidden": hidden.numpy(), "weights": out.weight[:2].numpy(), "bias": out.bias[:2].numpy(),
        "coordinates_guess": coordinates(image[None])[0, :2].numpy() * 256,
        "target": gaussian_target(torch.from_numpy(center)[None].float(), 64, 64, 4)[0, 0].numpy(),
    }
    data |= {f"map_{k}": v for k, v in layers(map_, image, []).items()}


if __name__ == "__main__":
    main()
