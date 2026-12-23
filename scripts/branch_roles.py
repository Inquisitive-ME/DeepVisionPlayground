"""What does each branch of a joined model do? Silence one at a time and see what breaks.

    python -m scripts.branch_roles runs/<joined run> --out docs/reports/data/my_roles.json

A silenced branch still runs, but its features are replaced by their average over mixed
images, so it says the same thing whatever the image shows. Names are scored twice: where
the model itself points, and at the true center, since a model that lost the position reads
the name off the wrong spot.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts.eval_by_size import SIZES
from scripts.eval_sweep import _load_run


def images_of(size_range: tuple[int, int], image_size: tuple[int, int], num: int, seed: int, device: Any) -> Any:
    return build_gpu_loader(
        DatasetConfig.default_for_task("heatmap").merged({"shape_size_range": size_range}),
        image_size=image_size, device=device, batch_size=100, num_images=num, seed=seed, reseed_each_epoch=True,
    )


@torch.no_grad()
def average_features(model: Any, loader: Any) -> list[torch.Tensor]:
    """Per branch, the mean of each output channel over all images and positions."""
    totals, batches = [torch.zeros(1)] * len(model.encoder.branches), 0
    for images, _ in loader:
        totals = [t.to(images.device) + b(images).mean(dim=(0, 2, 3))
                  for t, b in zip(totals, model.encoder.branches)]
        batches += 1
    return [t / batches for t in totals]


@torch.no_grad()
def score(
    model: Any, loader: Any, silenced: int | None = None, average: torch.Tensor | None = None,
) -> dict[str, float]:
    hook = None
    if silenced is not None:
        assert average is not None
        constant = average.view(1, -1, 1, 1)
        hook = model.encoder.branches[silenced].register_forward_hook(lambda _m, _in, out: constant.expand_as(out))
    errors, named, named_at_true = [], [], []
    for images, anns in loader:
        out = model(images)
        centers, classes = model.decode(out)
        true = torch.tensor([a[0]["center"] for a in anns], device=images.device) * images.shape[-1]
        shape = torch.tensor([a[0]["shape"] for a in anns], device=images.device)
        x, y = (true / out.stride + 0.5).long().clamp(0, out.heatmap.shape[-1] - 1).unbind(dim=1)
        at_true = out.class_logits[torch.arange(len(shape), device=images.device), :, y, x].argmax(dim=1)
        errors.append((centers - true).norm(dim=1))
        named.append(classes == shape)
        named_at_true.append(at_true == shape)
    if hook is not None:
        hook.remove()
    return {
        "median_px": round(torch.cat(errors).median().item(), 3),
        "accuracy": round(torch.cat(named).float().mean().item(), 4),
        "accuracy_at_true_center": round(torch.cat(named_at_true).float().mean().item(), 4),
    }


def roles(run_dir: Path, num_images: int, test_seed: int) -> list[dict[str, Any]]:
    model, cfg, defaults, device = _load_run(run_dir)
    if cfg["task"] != "heatmap" or not cfg.get("branches"):
        raise SystemExit(f"{run_dir}: needs a single-shape map model with --branches")
    averages = average_features(model, images_of((20, 128), defaults.image_size, 1000, test_seed + 1, device))
    rows = []
    for silenced in (None, *range(len(cfg["branches"]))):
        average = None if silenced is None else averages[silenced]
        rows.append({
            "run": run_dir.name,
            "condition": "both" if silenced is None else f"without_{cfg['branches'][silenced]}",
            "by_size": {f"{size[0]}-{size[1]}": score(
                model, images_of(size, defaults.image_size, num_images, test_seed, device), silenced, average,
            ) for size in SIZES},
        })
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--num-images", type=int, default=2000, help="Test images per size group")
    p.add_argument("--test-seed", type=int, default=99, help="Which test images to generate")
    args = p.parse_args()
    rows = [row for d in args.run_dirs for row in roles(d, args.num_images, args.test_seed)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1) + "\n")
    for r in rows:
        cells = "  ".join(f"{size}px {v['median_px']:6.2f}/{v['accuracy_at_true_center']:.3f}"
                          for size, v in r["by_size"].items())
        print(f"{r['run']:30} {r['condition']:14} {cells}")


if __name__ == "__main__":
    main()
