"""Save what a joined model's two branches compute, and what each is for, for joined_branches.py: with a different
shape for each branch, with the names read from one branch alone, and with one branch silenced.

    python -m animations.export_joined_branches runs/<joined run>

The tests are those of ``scripts/branch_roles.py``, whose saved scores the animation quotes.
"""
from __future__ import annotations

import argparse
from itertools import combinations, permutations
from pathlib import Path
from typing import Any

import numpy as np
import torch

from animations.export_activations import feature_maps, to_uint8
from animations.export_coordinates_vs_map import typical
from data.annotations import ShapeType
from scripts.branch_roles import average_features, features_at_center, images_of, name_reader
from scripts.eval_by_size import SIZES
from scripts.eval_sweep import _load_run

OUT = Path("docs/reports/data/07_activations.npz")
SEED, PER_SIZE = 20261228, 500  # the report's test images, and how many per size group are searched for examples
SHOWN = (ShapeType.TRIANGLE, ShapeType.CIRCLE, ShapeType.RECTANGLE, ShapeType.CIRCLE)  # one example per size group
FOLLOWED = 3  # which of them is followed through both branches
# drawn over the images: the model's point, the true center, and each branch's color
MARKERS = np.array([(255, 216, 77), (255, 255, 255), (244, 114, 48), (0, 184, 148)])
STATES = ("both", "shallow silenced", "deep silenced")


def answers(model: Any, features: torch.Tensor, centers: np.ndarray) -> dict[str, np.ndarray]:
    """The model's output for the stacked features of its branches: map, point, and the name read at two places."""
    mixed = model.decoder(features)
    heat = torch.sigmoid(model.heatmap_head(mixed))[:, 0]
    offset, names = model.offset_head(mixed), model.class_head(mixed)
    every, peak = torch.arange(len(heat)), heat.flatten(1).argmax(dim=1)
    y, x = peak // heat.shape[2], peak % heat.shape[2]
    fine = torch.sigmoid(offset[every, :, y, x]) - 0.5
    true = (torch.from_numpy(centers).float() / 4 + 0.5).long().clamp(0, heat.shape[2] - 1)
    return {
        "map": heat.numpy().astype(np.float16), "point": ((torch.stack([x, y], dim=1) + fine) * 4).numpy(),
        "scores": names[every, :, y, x].numpy(), "name": names[every, :, y, x].argmax(dim=1).numpy(),
        "name_at_true_center": names[every, :, true[:, 1], true[:, 0]].argmax(dim=1).numpy(),
    }


def swapped(model: Any) -> dict[str, np.ndarray]:
    """Three pictures with their shapes moved to the same place, and the answers when each branch sees another one."""
    shallow, deep = model.encoder.branches
    batches = list(images_of(SIZES[2], (256, 256), PER_SIZE, SEED, torch.device("cpu")))
    x = torch.cat([b for b, _ in batches])
    centers = np.array([a[0]["center"] for _, anns in batches for a in anns]) * 256
    shapes = np.array([a[0]["shape"] for _, anns in batches for a in anns])
    points = np.concatenate([answers(model, model.encoder(x[i:i + 100]), centers[i:i + 100])["point"]
                             for i in range(0, PER_SIZE, 100)])
    # typical ones near the middle, so that moving the whole picture there wraps only background
    order = [i for i in typical((points - centers)[None], to_uint8(x), centers, MARKERS)
             if abs(centers[i] - 128).max() < 50]
    which = [next(i for i in order if shapes[i] == s.value) for s in ShapeType]
    moves = [np.round(128 - centers[i]).astype(int) for i in which]
    pictures = torch.stack([torch.roll(x[i], (int(m[1]), int(m[0])), (1, 2)) for i, m in zip(which, moves)])
    middles = np.stack([centers[i] + m for i, m in zip(which, moves)])
    a, b = shallow(pictures), deep(pictures)
    pairs = [(0, 0), (1, 1), (2, 2), *permutations(range(3), 2)]  # what the shallow, and the deep one sees
    found = answers(model, torch.stack([torch.cat([a[i], b[j]]) for i, j in pairs]), middles[[j for _, j in pairs]])
    for pair, name, point in zip(pairs, found["name"], found["point"]):
        print("shallow and deep see", pair, "name", name, "px off", np.linalg.norm(point - middles[pair[1]]).round(2))
    data = {"swap_pictures": to_uint8(pictures), "swap_centers": middles, "swap_pairs": np.array(pairs),
            "swap_names": found["name"], "swap_points": found["point"]}
    for name, branch in (("shallow", shallow), ("deep", deep)):
        keep: list[list[int]] = []  # filled in by the first picture, so that all show the same maps
        maps = [feature_maps((*branch.encoder, *branch.decoder), p, keep) for p in pictures]
        data |= {f"swap_{name}_{k}": np.stack([m[k][:3] for m in maps]) for k in maps[0]}
    return data


def names_inside(model: Any) -> dict[str, np.ndarray]:
    """The numbers of each branch at the center of a shape: the two that tell its name best, for many images."""
    data: dict[str, np.ndarray] = {}
    for b, branch in enumerate(("shallow", "deep")):
        cpu, both = torch.device("cpu"), (20, 128)
        learn, kinds = features_at_center(model, b, images_of(both, (256, 256), 1500, SEED + 2, cpu))
        test, truth = features_at_center(model, b, images_of(both, (256, 256), 600, SEED, cpu))
        right = {}
        with torch.enable_grad():
            for pair in map(list, combinations(range(8), 2)):
                right[tuple(pair)] = (name_reader(learn[:, pair], kinds)(test[:, pair]) == truth).float().mean().item()
        best = list(max(right, key=lambda pair: right[pair]))
        print(branch, "names from its best two numbers", best, right[tuple(best)])
        data |= {f"inside_{branch}": test[:, best].numpy(), f"inside_{branch}_which": np.array(best),
                 f"inside_{branch}_right": np.array(right[tuple(best)]), "inside_shapes": truth.numpy()}
    return data


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path, help="A model trained with --branches <shallow>,<deep>")
    model: Any = _load_run(p.parse_args().run)[0].cpu().eval()
    shallow, deep = model.encoder.branches
    cpu, size = torch.device("cpu"), (256, 256)
    average = average_features(model, images_of((20, 128), size, 1000, SEED + 1, cpu))  # as branch_roles does

    def states(x: torch.Tensor) -> list[torch.Tensor]:
        a, b = shallow(x), deep(x)
        flat = [f.view(1, -1, 1, 1).expand_as(a) for f in average]
        return [torch.cat(pair, dim=1) for pair in ((a, b), (flat[0], b), (a, flat[1]))]

    kept: dict[str, list[np.ndarray]] = {}
    for group, shape in zip(SIZES, SHOWN):
        batches = list(images_of(group, size, PER_SIZE, SEED, cpu))
        x = torch.cat([b for b, _ in batches])
        centers = np.array([a[0]["center"] for _, anns in batches for a in anns]) * 256
        shapes = np.array([a[0]["shape"] for _, anns in batches for a in anns])
        parts = [centers[i:i + 100] for i in range(0, PER_SIZE, 100)]
        found = [[answers(model, f, c) for f in states(b)] for (b, _), c in zip(batches, parts)]
        points = np.stack([np.concatenate([batch[s]["point"] for batch in found]) for s in range(3)])
        order = [i for i in typical(points - centers, to_uint8(x), centers, MARKERS) if shapes[i] == shape.value]
        n = order[0]
        miss = np.linalg.norm(points - centers, axis=-1)
        print(group, shape.name, "image", n, "misses", miss[:, n].round(2), "medians", np.median(miss, axis=1).round(2))
        one = x[n:n + 1]
        row = [answers(model, f, centers[n:n + 1]) for f in states(one)]
        for key, value in {
            "pictures": to_uint8(one)[0], "centers": centers[n], "shapes": shapes[n],
            "last": torch.cat([shallow(one), deep(one)], dim=1)[0].numpy().astype(np.float16),
            **{f"answer_{k}": np.stack([r[k][0] for r in row]) for k in row[0]},
        }.items():
            kept.setdefault(key, []).append(value)
    data: dict[str, Any] = {k: np.stack(v) for k, v in kept.items()}  # one row per example, then one per state
    data["followed"] = np.array(FOLLOWED)
    data["average"] = np.concatenate([a.numpy() for a in average])
    data["shape_names"] = np.array([s.name.lower() for s in ShapeType])
    data["parameters"] = np.array([sum(p.numel() for p in part.parameters()) for part in (shallow, deep, model)])
    image = torch.from_numpy(data["pictures"][FOLLOWED]).permute(2, 0, 1).float() / 255
    for name, branch in (("shallow", shallow), ("deep", deep)):
        data |= {f"{name}_{k}": v for k, v in feature_maps((*branch.encoder, *branch.decoder), image, []).items()}
    data |= swapped(model) | names_inside(model)
    np.savez_compressed(OUT, **data)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
