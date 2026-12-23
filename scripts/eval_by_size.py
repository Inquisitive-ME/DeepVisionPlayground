"""Score finished single-shape runs by shape size, and save the numbers a report plots.

Every run is measured on the same generated test images. The default set is for exploring:
looking at it while choosing what to try next slowly turns it into tuning data. For the
numbers in a report, pass a ``--test-seed`` that has not been used before.
Works for ``single`` and ``heatmap`` runs.

    python -m scripts.eval_by_size runs/heatmap_* --out docs/reports/data/my_study.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts.eval_sweep import _load_run

SIZES = ((20, 40), (40, 64), (64, 96), (96, 128))
TEST_SEED = 99


def predict(model: Any, task: str, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(centers in px, class ids) for one batch."""
    out = model(images)
    if task == "heatmap":
        return model.decode(out)
    w, h = images.shape[-1], images.shape[-2]
    return out[:, :2] * torch.tensor([w, h], device=images.device), out[:, 2:].argmax(dim=1)


@torch.no_grad()
def score_run(run_dir: Path, num_images: int, test_seed: int = TEST_SEED) -> dict[str, Any]:
    model, cfg, defaults, device = _load_run(run_dir)
    if cfg["task"] not in ("single", "heatmap"):
        raise SystemExit(f"{run_dir}: only single-shape tasks are supported, got {cfg['task']!r}")
    size = torch.tensor(defaults.image_size, device=device)
    by_size: dict[str, dict[str, float]] = {}
    for lo, hi in SIZES:
        loader = build_gpu_loader(
            DatasetConfig.default_for_task(cfg["task"]).merged({"shape_size_range": (lo, hi)}),
            batch_size=100, num_images=num_images, image_size=defaults.image_size,
            seed=test_seed, device=device, reseed_each_epoch=True,
        )
        errors, correct = [], []
        for images, anns in loader:
            centers, classes = predict(model, cfg["task"], images)
            gt = torch.tensor([a[0]["center"] for a in anns], device=device) * size
            errors.append((centers - gt).norm(dim=1))
            correct.append(classes == torch.tensor([a[0]["shape"] for a in anns], device=device))
        err = torch.cat(errors)
        by_size[f"{lo}-{hi}"] = {
            "median_px": round(err.median().item(), 3), "mean_px": round(err.mean().item(), 3),
            "accuracy": round(torch.cat(correct).float().mean().item(), 4),
        }
    keys = ("task", "encoder", "heatmap_stride", "width", "depth", "branches",
            "freeze_branches", "skip", "train_set_size", "lr", "lr_decay", "lambda_class", "epochs", "seed")
    return {
        "test_seed": test_seed, "run": run_dir.name, "config": {k: cfg[k] for k in keys if k in cfg},
        "params": sum(p.numel() for p in model.parameters()), "by_size": by_size,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--num-images", type=int, default=2000, help="Test images per size group")
    p.add_argument("--test-seed", type=int, default=TEST_SEED, help="Which test images to generate")
    args = p.parse_args()
    results = [score_run(d, args.num_images, args.test_seed) for d in args.run_dirs]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    for r in results:
        cells = "  ".join(f"{k}px {v['median_px']:6.2f}/{v['accuracy']:.3f}" for k, v in r["by_size"].items())
        print(f"{r['run']:46} {r['params']:>10,}  {cells}")


if __name__ == "__main__":
    main()
