"""How well do single-shape networks with a box (``--box``) fit it? Scored by shape size, on new images.

    python -m scripts.eval_boxes runs/<a> runs/<b> --out docs/reports/data/boxes.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from data.dataset_config import DatasetConfig, build_gpu_loader
from models.simple_center_net import SimpleCenterNet, box_sides
from scripts.eval_by_size import SIZES
from scripts.eval_sweep import _load_run

TEST_SEED = 20270210


def overlap(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(B,) intersection over union of boxes (left, top, right, bottom)."""
    both = (torch.minimum(a[:, 2:], b[:, 2:]) - torch.maximum(a[:, :2], b[:, :2])).clamp_min(0).prod(dim=1)
    area_a, area_b = ((box[:, 2:] - box[:, :2]).clamp_min(0).prod(dim=1) for box in (a, b))
    return both / (area_a + area_b - both)


@torch.no_grad()
def score_run(run_dir: Path, num_images: int, test_seed: int = TEST_SEED) -> dict[str, Any]:
    model, cfg, defaults, device = _load_run(run_dir)
    if not isinstance(model, SimpleCenterNet) or model.box is None:
        raise SystemExit(f"{run_dir} was not trained with --box")
    side = defaults.image_size[0]
    by_size = {}
    for lo, hi in SIZES:
        images_of = DatasetConfig.default_for_task("single").merged({"boxes": True, "shape_size_range": (lo, hi)})
        loader = build_gpu_loader(
            images_of, batch_size=100, num_images=num_images, image_size=defaults.image_size, seed=test_seed,
            device=device, reseed_each_epoch=True)
        ious, centered, center_misses, size_misses, names = [], [], [], [], []
        for images, labels in loader:
            answer, box = model.with_box(images)
            got = box_sides(answer, box)
            true = torch.tensor([a[0]["box"] for a in labels], device=device)
            ious.append(overlap(got, true))
            half = (got[:, 2:] - got[:, :2]).clamp_min(0) / 2  # its size, around the right center
            middle = (true[:, :2] + true[:, 2:]) / 2
            centered.append(overlap(torch.cat([middle - half, middle + half], dim=1), true))
            center_misses.append((got[:, :2] + got[:, 2:] - true[:, :2] - true[:, 2:]).norm(dim=1) / 2 * side)
            size_misses.append(((got[:, 2:] - got[:, :2]) - (true[:, 2:] - true[:, :2])).abs().mean(dim=1) * side)
            names.append(answer[:, 2:].argmax(dim=1) == torch.tensor([a[0]["shape"] for a in labels], device=device))
        iou = torch.cat(ious)
        by_size[f"{lo}-{hi}"] = {
            "iou": round(iou.mean().item(), 4), "over_50": round((iou >= 0.5).float().mean().item(), 4),
            "over_90": round((iou >= 0.9).float().mean().item(), 4),
            "iou_right_center": round(torch.cat(centered).mean().item(), 4),
            "center_px": round(torch.cat(center_misses).mean().item(), 3),
            "size_px": round(torch.cat(size_misses).mean().item(), 3),
            "accuracy": round(torch.cat(names).float().mean().item(), 4),
        }
    keys = ("encoder", "coord_head", "coord_loss", "box", "box_weight", "freeze_features", "train_set_size", "epochs",
            "lr", "lr_decay", "seed")
    return {
        "run": run_dir.name, "test_seed": test_seed,
        "config": {**{k: cfg[k] for k in keys if k in cfg}, "start_from": Path(cfg.get("start_from", "")).name},
        "params": sum(p.numel() for p in model.parameters()), "by_size": by_size,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--num-images", type=int, default=1000, help="Test images per size group")
    p.add_argument("--test-seed", type=int, default=TEST_SEED)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = [score_run(run, args.num_images, args.test_seed) for run in args.run_dirs]
    for r in rows:
        groups = r["by_size"].values()
        print(f"{r['run']:34s} IoU " + " ".join(f"{g['iou']:.3f}" for g in groups)
              + "   size off by " + " ".join(f"{g['size_px']:5.2f}" for g in groups) + " px")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
