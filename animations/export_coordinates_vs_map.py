"""Save what the coordinate and map networks of report 1 compute, for coordinates_vs_map.py.

    python -m animations.export_coordinates_vs_map \\
        --coordinates runs/<seed 1..3> --map runs/<seed 1..3> \\
        --best-coordinates runs/<seed 1..3> --best-map runs/<seed 1..3>

The first two are trained with the same simple settings, the others as well as we know how. All of them are
scored on the report's test images, and one image is followed through the first of each best three. To redo only
that last part, which takes a minute instead of an hour, add ``--followed-only``.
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
# The image followed through both networks: size group (64-96 px) and number. Of the group's large, bright circles
# on the left half of a dark background, it is the one that both networks miss by the most typical distance.
FOLLOWED = 2, 3189
AVERAGE_OVER = 1000  # images per size group over which a unit's average is taken
MARKERS = np.array([(217, 95, 181), (244, 114, 48)])  # the colors that mark the two networks' answers


def typical(misses: np.ndarray, pictures: np.ndarray, centers: np.ndarray, markers: np.ndarray = MARKERS,
            most: int = 200) -> list[int]:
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
    return [int(i) for i in order[:most] if readable(i)]


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--coordinates", "--map", "--best-coordinates", "--best-map"):
        p.add_argument(name, type=Path, nargs=3, required=True)
    p.add_argument("--followed-only", action="store_true", help="Keep everything else that is already saved")
    args = p.parse_args()
    if args.followed_only:
        saved = dict(np.load(OUT))
        follow(saved, *(_load_run(runs[0])[0].cpu().eval() for runs in (args.best_coordinates, args.best_map)))
        np.savez_compressed(OUT, **saved)
        print(f"updated {OUT}")
        return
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
    follow(data, models[1][0][0], models[1][1][0])
    np.savez_compressed(OUT, **data)
    print(f"wrote {OUT}")


class Circle:
    """The followed image, taken apart so that its circle can be put somewhere else."""

    def __init__(self, image: np.ndarray, center: np.ndarray) -> None:
        self.background, self.color = image[0, 0], image[int(center[1]), int(center[0])]
        self.mask = np.abs(image.astype(int) - self.background).sum(axis=2) > 30
        rows, cols = np.nonzero(self.mask)
        self.top, self.left = rows.min(), cols.min()
        self.shape = self.mask[self.top:rows.max() + 1, self.left:cols.max() + 1]
        self.height, self.width = self.shape.shape

    def at(self, left: int, top: int) -> torch.Tensor:
        """The image with the circle moved."""
        image = np.empty((256, 256, 3), np.uint8)
        image[:] = self.background
        image[top:top + self.height, left:left + self.width][self.shape] = self.color
        return torch.from_numpy(image).permute(2, 0, 1).float() / 255

    def cells(self) -> np.ndarray:
        """How much of what each cell of the 16x16 grid is centered on is circle, from 0 to 1."""
        padded = np.pad(self.mask, 8)  # cell c is centered on pixel 16c
        return np.array([[padded[16 * r:16 * r + 16, 16 * c:16 * c + 16].mean() for c in range(16)] for r in range(16)])


def follow(data: dict[str, Any], coordinates: Any, map_: Any) -> None:
    """One image through both networks, and how the coordinate network's dense layer turns it into x and y."""
    size, number = FOLLOWED
    x, centers = list(test_batches(SIZES[size], number // 100 * 100 + 100, SEED))[-1]
    image, center = x[number % 100], centers[number % 100]
    circle = Circle(to_uint8(image[None])[0], center)
    grid, (dense, norm, _, out) = coordinates.features, coordinates.head[1:]

    def units(images: torch.Tensor) -> torch.Tensor:
        """The 256 numbers that come out of the dense layer."""
        return torch.cat([norm(dense(grid(batch).flatten(1))).relu() for batch in images.split(50)])
    values = grid(image[None]).view(-1, 16, 16)
    cells = torch.from_numpy(circle.cells())
    inside = values[:, cells > 0.99].mean(dim=1) - values[:, cells < 0.01].mean(dim=1)
    shown = int(inside.argmax())  # the map in which the circle stands out as the brightest
    keep: list[list[int]] = []
    feature_maps(coordinates.features[0], image, keep)
    keep[-1] = [c for c in keep[-1] if c != shown][:len(keep[-1]) - 1] + [shown]
    data |= {f"coordinates_{k}": v for k, v in feature_maps(coordinates.features[0], image, keep).items()}

    # x = bias + the sum of weight * number. Measured from each unit's average, the same sum starts at the
    # network's average answer, and a unit that is always on no longer counts as a push.
    average = units(torch.cat([x for s in SIZES for x, _ in test_batches(s, AVERAGE_OVER, SEED)])).mean(dim=0)
    numbers, weights = units(image[None])[0], out.weight[:2] * 256
    # the unit to look at: the one whose push on x changes the most when this circle is moved around the image
    lefts = np.linspace(0, 256 - circle.width, 17).round().astype(int)
    tops = np.linspace(0, 256 - circle.height, 17).round().astype(int)
    moved = units(torch.stack([circle.at(a, b) for b in tops for a in lefts]))
    order = (moved.std(dim=0) * weights[0].abs()).argsort(descending=True)
    unit = int(order[0])
    steps = np.arange(0, 256 - circle.width + 1, 3)
    slide = units(torch.stack([circle.at(a, circle.top) for a in steps]))
    products = dense.weight[unit] * values.flatten()
    folded = dense.weight.view(256, 128, 16, 16)
    print("map", shown, "unit", unit, "answer", (coordinates(image[None])[0, :2] * 256).tolist(), "center", center)
    data |= {
        "image": to_uint8(image[None])[0], "center": center, "cells": circle.cells(), "shown_map": np.array(shown),
        "list": values.flatten(1).numpy().astype(np.float16),  # one row per map, in the order the network reads them
        "unit": np.array(unit), "unit_weights": folded[unit].numpy().astype(np.float16),
        "unit_sum": np.array([products.clamp(min=0).sum(), products.clamp(max=0).sum(), dense.bias[unit]]),
        "shown_weights": folded[:, shown].numpy().astype(np.float16),  # each unit's weights for the map that is shown
        # parameters of the shrinking steps together, and of the dense layer
        "sizes": np.array([sum(p.numel() for p in part.parameters()) for part in (coordinates.features, dense)]),
        "folded": folded.sum(dim=1).numpy().astype(np.float16),  # each unit's weights, added up over the 128 maps
        "slide_left": steps, "slide_center": steps + circle.width / 2, "slide_numbers": slide[:, unit].numpy(),
        "numbers": numbers.numpy(), "start": (weights @ average + out.bias[:2] * 256).numpy(),
        "pushes": (weights * (numbers - average)).numpy(),
        "coordinates_guess": coordinates(image[None])[0, :2].numpy() * 256,
        "target": gaussian_target(torch.from_numpy(center)[None].float(), 64, 64, 4)[0, 0].numpy(),
    }
    for old in ("hidden", "weights", "bias", *[k for k in data if k.startswith("map_")]):
        data.pop(old, None)
    data |= {f"map_{k}": v for k, v in layers(map_, image, []).items()}


if __name__ == "__main__":
    main()
