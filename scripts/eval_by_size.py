"""Score finished single-shape runs by shape size, and save the numbers a report plots.

Every run is measured on the same generated test images. The default set is for exploring:
looking at it while choosing what to try next slowly turns it into tuning data. For the
numbers in a report, pass a ``--test-seed`` that has not been used before.
Works for ``single`` and ``heatmap`` runs, and for ``multi`` by its most confident output.

    python -m scripts.eval_by_size runs/heatmap_* --out docs/reports/data/my_study.json

With ``--memorization``, a run trained on a fixed set of images (``--train-set-size``) is
also scored on those images and on as many new ones like them. The gap is what it memorized.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts.eval_sweep import _load_run

if TYPE_CHECKING:
    from collections.abc import Sequence

SIZES = ((20, 40), (40, 64), (64, 96), (96, 128))
TEST_SEED = 99


def predict(model: Any, task: str, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(centers in px, class ids) for one batch."""
    out = model(images)
    if task == "heatmap":
        return model.decode(out)
    if task == "multi":  # its most confident output
        best = model.decode(out, max_objects=1)
        return best.centers_px[:, 0], best.class_ids[:, 0]
    w, h = images.shape[-1], images.shape[-2]
    return out[:, :2] * torch.tensor([w, h], device=images.device), out[:, 2:].argmax(dim=1)


@torch.no_grad()
def score_images(model: Any, task: str, loader: Any, device: torch.device) -> dict[str, float]:
    errors, correct = [], []
    for images, anns in loader:
        centers, classes = predict(model, task, images)
        size = torch.tensor([images.shape[-1], images.shape[-2]], device=device)
        gt = torch.tensor([a[0]["center"] for a in anns], device=device) * size
        errors.append((centers - gt).norm(dim=1))
        correct.append(classes == torch.tensor([a[0]["shape"] for a in anns], device=device))
    err = torch.cat(errors)
    return {
        "median_px": round(err.median().item(), 3), "mean_px": round(err.mean().item(), 3),
        "accuracy": round(torch.cat(correct).float().mean().item(), 4),
    }


def score_memorization(
    model: Any, cfg: dict[str, Any], image_size: tuple[int, int], num_images: int, test_seed: int, device: torch.device,
) -> dict[str, dict[str, float]]:
    """The same model on images it trained on and on new ones drawn the same way. A model
    that trained on unlimited images never saw one twice, so it only has the second."""
    common: dict[str, Any] = {"image_size": image_size, "device": device, "batch_size": 100}
    train = DatasetConfig.from_dict(cfg["train"])
    loaders = {"new": build_gpu_loader(train, num_images=num_images, seed=test_seed, **common)}
    if set_size := cfg.get("train_set_size"):
        loaders["trained_on"] = build_gpu_loader(
            train, num_images=min(num_images, set_size), seed=cfg["seed"], fixed_set_size=set_size, **common,
        )
    return {name: score_images(model, cfg["task"], loader, device) for name, loader in loaders.items()}


def score_run(
    run_dir: Path, num_images: int, test_seed: int = TEST_SEED, memorization: bool = False,
    test_images: dict[str, Any] | None = None, sizes: Sequence[tuple[int, int]] = SIZES,
) -> dict[str, Any]:
    model, cfg, defaults, device = _load_run(run_dir)
    if cfg["task"] not in ("single", "heatmap", "multi"):
        raise SystemExit(f"{run_dir}: only single-shape tasks are supported, got {cfg['task']!r}")
    by_size: dict[str, dict[str, float]] = {}
    for lo, hi in sizes:
        loader = build_gpu_loader(
            DatasetConfig.default_for_task("single").merged({"shape_size_range": (lo, hi), **(test_images or {})}),
            batch_size=100, num_images=num_images, image_size=defaults.image_size,
            seed=test_seed, device=device, reseed_each_epoch=True,
        )
        by_size[f"{lo}-{hi}"] = score_images(model, cfg["task"], loader, device)
    keys = ("task", "encoder", "heatmap_stride", "width", "depth", "head_norm", "coord_head", "second_look",
            "coord_loss", "branches", "freeze_branches", "skip", "separable", "norm", "split_jobs", "freeze_features",
            "box", "train_set_size", "lr", "lr_decay", "lambda_class", "epochs", "seed")
    out = {
        "test_seed": test_seed, "run": run_dir.name, "config": {k: cfg[k] for k in keys if k in cfg},
        "params": sum(p.numel() for p in model.parameters()), "by_size": by_size,
    }
    if test_images:
        out["test_images"] = test_images
    if memorization:
        out["memorization"] = score_memorization(model, cfg, defaults.image_size, num_images, test_seed, device)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--num-images", type=int, default=2000, help="Test images per size group")
    p.add_argument("--test-seed", type=int, default=TEST_SEED, help="Which test images to generate")
    p.add_argument("--memorization", action="store_true", help="Also score each run on its own training images")
    p.add_argument("--test-images", type=json.loads, default={}, metavar="JSON",
                   help="Generator settings of the test images, e.g. '{\"center_x_range\": [0.65, 1]}'")
    p.add_argument("--sizes", default=",".join(f"{lo}-{hi}" for lo, hi in SIZES), help="Size groups in px")
    args = p.parse_args()
    sizes = [(int(lo), int(hi)) for lo, hi in (group.split("-") for group in args.sizes.split(","))]
    results = [score_run(d, args.num_images, args.test_seed, args.memorization, args.test_images, sizes)
               for d in args.run_dirs]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    for r in results:
        cells = "  ".join(f"{k}px {v['median_px']:6.2f}/{v['accuracy']:.3f}" for k, v in r["by_size"].items())
        print(f"{r['run']:46} {r['params']:>10,}  {cells}")
        if "memorization" in r:
            for name, m in r["memorization"].items():
                print(f"    {name:10} {m['median_px']:.2f}/{m['accuracy']:.3f}")


if __name__ == "__main__":
    main()
