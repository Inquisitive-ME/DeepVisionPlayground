"""Write this repo's own trained models' answers in the format ``benchmarks.score`` reads.

    python -m benchmarks.run_ours runs/heatmap_*
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from benchmarks.score import save_detections
from benchmarks.shapes import test_batches
from scripts.eval_by_size import predict
from scripts.eval_sweep import _load_run


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/benchmarks"))
    args = p.parse_args()
    for run_dir in args.run_dirs:
        model, cfg, _, device = _load_run(run_dir)
        found: dict[str, list[torch.Tensor]] = {}
        for group, batch in test_batches(device):
            centers, classes = predict(model, cfg["task"], batch.images)
            points = centers + 0.5  # the generator, and so our models, put pixel i at i, not at i + 0.5
            rows = torch.column_stack([points, points, torch.ones(len(points), device=device), classes])
            found.setdefault(group, []).extend(rows[:, None])
        seen = cfg["epochs"] * cfg["num_train_images"]
        save_detections(args.out / f"{run_dir.name}.npz", {
            "model": run_dir.name, "start": "scratch", "images": seen, "seen": seen, "seed": cfg["seed"],
            "lr": cfg["lr"], "params": sum(w.numel() for w in model.parameters()), "target": "centroid",
        }, found)


if __name__ == "__main__":
    main()
