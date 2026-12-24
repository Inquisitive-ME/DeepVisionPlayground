"""How well do segmentation runs find thin lines, on images they never saw?

    python -m scripts.eval_segmentation runs/seg_* --out docs/reports/data/my_study.json

IoU alone cannot tell a missed line from one drawn a pixel too wide, so lines are also scored with
a tolerance: how many of the drawn line pixels lie within a few px of a true one (``real``), and
how many of the true ones have a drawn one that close (``found``). Images without a line show how
often a network draws one anyway.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from data.annotations import ShapeType
from data.dataset_config import DatasetConfig, build_gpu_loader
from data.gpu_shapes import LINE_CLASS
from scripts.eval_sweep import _load_run
from utils.metrics import evaluate_segmentation, segmentation_confusion

if TYPE_CHECKING:
    from collections.abc import Iterable

NAMES = (*(s.name.lower() for s in ShapeType), "background", "line")
TOLERANCES = (0, 1, 2, 5)  # px
TEST_SEED = 20270201


def widened(mask: torch.Tensor, px: int) -> torch.Tensor:
    """Everything within ``px`` of a (B, H, W) mask, sideways, up and down."""
    return F.max_pool2d(mask[:, None].float(), 2 * px + 1, stride=1, padding=px)[:, 0] > 0


def score_masks(model: Any, batches: Iterable[Any], names: tuple[str, ...] = NAMES,
                thin: int = LINE_CLASS) -> dict[str, Any]:
    """``batches`` gives (images, anything, class maps). A coarser prediction is enlarged to the class map's size."""
    k = len(names)
    confusion = torch.zeros((k, k), dtype=torch.long)
    drawn_px = true_px = images_seen = without = drawn_anyway = 0
    real, found = dict.fromkeys(TOLERANCES, 0), dict.fromkeys(TOLERANCES, 0)
    with torch.no_grad():
        for images, _, truth in batches:
            answer = model.decode(model(images))
            if answer.shape != truth.shape:
                answer = F.interpolate(answer[:, None].float(), size=truth.shape[-2:], mode="nearest")[:, 0].long()
            known = truth < k  # anything else stands for no class and counts for nothing
            confusion += segmentation_confusion(answer[known], truth[known], k)
            drawn, line = (answer == thin) & known, truth == thin
            drawn_px += int(drawn.sum())
            true_px += int(line.sum())
            for px in TOLERANCES:
                real[px] += int((drawn & widened(line, px)).sum())
                found[px] += int((line & widened(drawn, px)).sum())
            no_line = ~line.flatten(1).any(dim=1)
            without += int(no_line.sum())
            drawn_anyway += int((drawn.flatten(1).any(dim=1) & no_line).sum())
            images_seen += len(images)
    result = evaluate_segmentation(confusion, names)
    return {
        "images": images_seen, "miou": round(result.miou, 4),
        "iou": {name: round(result.per_class_iou[i], 4) for i, name in enumerate(names)},
        "line_share": round(true_px / int(confusion.sum()), 5),
        "real": {str(px): round(real[px] / max(drawn_px, 1), 4) for px in TOLERANCES},
        "found": {str(px): round(found[px] / max(true_px, 1), 4) for px in TOLERANCES},
        "images_without_line": without,
        "line_drawn_anyway": round(drawn_anyway / without, 4) if without else None,
    }


def score_run(run_dir: Path, num_images: int, test_seed: int, test_images: dict[str, Any]) -> dict[str, Any]:
    model, cfg, defaults, device = _load_run(run_dir)
    if cfg["task"] != "segmentation":
        raise SystemExit(f"{run_dir}: not a segmentation run")
    images = DatasetConfig.from_dict(cfg["train"]).merged(test_images)

    def score(line_chance: float) -> dict[str, Any]:
        return score_masks(model, build_gpu_loader(
            images.merged({"line_chance": line_chance}), batch_size=50, num_images=num_images,
            image_size=defaults.image_size, seed=test_seed, device=device, with_masks=True))

    return {
        "run": run_dir.name, "params": sum(p.numel() for p in model.parameters()), "test_seed": test_seed,
        "trained_on": {k: cfg["train"][k] for k in ("line_chance", "line_width")}, "seg_stride": cfg["seg_stride"],
        "epochs": cfg["epochs"], "seed": cfg["seed"], "test_images": test_images,
        "with_line": score(1.0), "without_line": score(0.0),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--num-images", type=int, default=1000, help="Images with a line, and as many without")
    p.add_argument("--test-seed", type=int, default=TEST_SEED, help="Which test images to generate")
    p.add_argument("--test-images", type=json.loads, default={}, metavar="JSON", help="Generator settings to change")
    args = p.parse_args()
    results = [score_run(d, args.num_images, args.test_seed, args.test_images) for d in args.run_dirs]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    for r in results:
        w = r["with_line"]
        print(f"{r['run']:28} line {100 * w['line_share']:5.2f}% of px  IoU {w['iou']['line']:.3f}  "
              f"within 1 px: found {w['found']['1']:.3f} real {w['real']['1']:.3f}  "
              f"drawn where none is {r['without_line']['line_drawn_anyway']:.3f}  mIoU {w['miou']:.3f}")


if __name__ == "__main__":
    main()
