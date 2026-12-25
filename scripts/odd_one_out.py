"""Which network finds the one shape that differs from all the others?

Every image holds several shapes with the same name and one with another. Colors, sizes and places are random, so no
single shape gives the answer away: a circle is the odd one only if the others are not circles. A network has found it
if the center nearest to its answer belongs to the odd one. One that cannot compare shapes is right as often as
chance: 1 in 5 with five shapes.

    python -m scripts.odd_one_out runs/<a> runs/<b> --out docs/reports/data/odd_one_out.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts.eval_by_size import predict
from scripts.eval_sweep import _load_run

if TYPE_CHECKING:
    from collections.abc import Sequence

HOW_MANY = (3, 5, 7, 10)  # shapes in an image; training had 3 to 7
TEST_SEED = 20270207


def found_it(answers: torch.Tensor, shapes_per_image: Sequence[Sequence[dict[str, Any]]], side: int) -> torch.Tensor:
    """(B,) bool: is the center nearest to the answer, in px, that of the first shape?"""
    nearest = []
    for answer, shapes in zip(answers, shapes_per_image):
        centers = torch.tensor([s["center"] for s in shapes], device=answer.device) * side
        nearest.append((centers - answer).norm(dim=1).argmin() == 0)
    return torch.stack(nearest)


@torch.no_grad()
def score_run(run_dir: Path, num_images: int, test_seed: int = TEST_SEED) -> dict[str, Any]:
    model, cfg, defaults, device = _load_run(run_dir)
    side = defaults.image_size[0]
    by_count = {}
    for n in HOW_MANY:
        images_of = DatasetConfig.default_for_task("single").merged(
            {**cfg["train"], "odd_one_out": True, "num_shapes_range": (n, n)})
        loader = build_gpu_loader(
            images_of, batch_size=100, num_images=num_images, image_size=defaults.image_size, seed=test_seed,
            device=device, reseed_each_epoch=True)
        found, names, misses = [], [], []
        for images, labels in loader:
            centers, classes = predict(model, cfg["task"], images)
            hit = found_it(centers, labels, side)
            found.append(hit)
            names.append(classes == torch.tensor([a[0]["shape"] for a in labels], device=device))
            odd = torch.tensor([a[0]["center"] for a in labels], device=device) * side
            misses.append((centers - odd).norm(dim=1)[hit])
        by_count[str(n)] = {
            "found": round(torch.cat(found).float().mean().item(), 4), "chance": round(1 / n, 4),
            "named": round(torch.cat(names).float().mean().item(), 4),
            "mean_px_if_found": round(torch.cat(misses).mean().item(), 3),
        }
    keys = ("task", "encoder", "coord_head", "width", "depth", "norm", "lr", "epochs", "train_set_size", "seed")
    return {
        "run": run_dir.name, "config": {k: cfg[k] for k in keys if k in cfg}, "test_seed": test_seed,
        "params": sum(p.numel() for p in model.parameters()), "by_count": by_count,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--num-images", type=int, default=1000)
    p.add_argument("--test-seed", type=int, default=TEST_SEED)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = [score_run(run, args.num_images, args.test_seed) for run in args.run_dirs]
    for r in rows:
        shares = "  ".join(f"{n}: {100 * s['found']:5.1f}%" for n, s in r["by_count"].items())
        print(f"{r['run']:28s} {r['params']:>9,} params  found with {shares}  (named right {100 * named(r):.1f}%)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1) + "\n")


def named(row: dict[str, Any]) -> float:
    """The share of images in which the odd one is named correctly, over all counts."""
    return sum(s["named"] for s in row["by_count"].values()) / len(row["by_count"])


if __name__ == "__main__":
    main()
