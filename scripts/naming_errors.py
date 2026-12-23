"""Which shapes does a model misname, and as what?

    python -m scripts.naming_errors runs/heatmap_* --out docs/reports/data/my_errors.json

Counts every (true name, given name) pair on small shapes, and the share misnamed by how
many pixels the shape covers and by how strongly its color stands out from the background.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from data.annotations import ShapeType
from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts.eval_by_size import predict
from scripts.eval_sweep import _load_run

NAMES = [s.name.lower() for s in ShapeType]
AREAS = (0, 500, 700, 900, 1200, 1600)  # px covered; a 20 px square covers 400
CONTRASTS = (0, 100, 150, 200, 250, 442)  # distance between the two colors in RGB, 0-442


def area_and_contrast(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Of the one shape in each image, given a plain background that fills the corner."""
    away = (images - images[:, :, :1, :1]).norm(dim=1).flatten(1) * 255
    return (away > 1).sum(dim=1), away.max(dim=1).values


def by_bin(values: torch.Tensor, edges: tuple[int, ...], truth: torch.Tensor, wrong: torch.Tensor) -> dict[str, Any]:
    """Per bin and true name: [misnamed, shown]."""
    out = {}
    for lo, hi in zip(edges, edges[1:]):
        inside = (values >= lo) & (values < hi)
        out[f"{lo}-{hi}"] = {
            name: [int((wrong & inside & (truth == i)).sum()), int((inside & (truth == i)).sum())]
            for i, name in enumerate(NAMES)
        }
    return out


@torch.no_grad()
def errors_of(run_dir: Path, num_images: int, test_seed: int) -> dict[str, Any]:
    model, cfg, defaults, device = _load_run(run_dir)
    loader = build_gpu_loader(
        DatasetConfig.default_for_task(cfg["task"]).merged({"shape_size_range": (20, 40)}),
        image_size=defaults.image_size, device=device, batch_size=100, num_images=num_images, seed=test_seed,
    )
    found = []
    for images, anns in loader:
        truth = torch.tensor([a[0]["shape"] for a in anns], device=device)
        found.append((truth, predict(model, cfg["task"], images)[1], *area_and_contrast(images)))
    truth, given, area, contrast = (torch.cat(column).cpu() for column in zip(*found))
    pairs = Counter(zip(truth.tolist(), given.tolist()))
    return {
        "run": run_dir.name, "test_seed": test_seed, "params": sum(p.numel() for p in model.parameters()),
        "named": {f"{NAMES[t]} as {NAMES[g]}": n for (t, g), n in sorted(pairs.items())},
        "by_area": by_bin(area, AREAS, truth, truth != given),
        "by_contrast": by_bin(contrast, CONTRASTS, truth, truth != given),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--num-images", type=int, default=10_000)
    p.add_argument("--test-seed", type=int, default=99, help="Which test images to generate")
    args = p.parse_args()
    results = [errors_of(d, args.num_images, args.test_seed) for d in args.run_dirs]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    for r in results:
        mixed_up = sorted(((n, k) for k, n in r["named"].items() if len(set(k.split(" as "))) == 2), reverse=True)
        print(f"{r['run']:32}", ", ".join(f"{k}: {n}" for n, k in mixed_up))


if __name__ == "__main__":
    main()
