"""Score any model on the test images, from a file of its detections.

Each model gives one answer per image, because every test image holds exactly one shape:
its highest-scoring detection, however low that score is. This repo's own models are read
the same way, at the highest point of their map. Other detections are ignored, and an image
with none counts as a wrong name and as far off as the image allows, so staying silent can
never beat guessing.

A model is measured against the center it was trained to predict. Detectors predict a box,
so theirs is the middle of the true box. This repo's models predict the centroid. The two
differ only for triangles, so ``no_triangles_px`` repeats the comparison without them, where
every model has exactly the same target.

A detections file is an ``.npz`` with one array per size group, shaped (images, K, 6):
x0, y0, x1, y1, score, class in px, padded with NaN. It also holds ``meta``, a JSON string
saying what was run, with ``target`` one of box, centroid, or class for a model that only
names the shape. A model that predicts a point writes it as a box of size zero.

    python -m benchmarks.score runs/benchmarks/*.npz --out docs/reports/data/06_established_models.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from benchmarks.shapes import IMAGE_SIZE, test_batches
from data.annotations import ShapeType

KEEP = 5  # detections stored per image; only the best is scored


def save_detections(path: Path, meta: dict[str, Any], detections: dict[str, list[torch.Tensor]]) -> None:
    """``detections`` holds, per size group, one (N, 6) tensor per test image, in order."""
    arrays: dict[str, Any] = {}
    for group, per_image in detections.items():
        arrays[group] = np.full((len(per_image), KEEP, 6), np.nan, dtype=np.float32)
        for row, found in zip(arrays[group], per_image):
            best = found[found[:, 4].argsort(descending=True)[:KEEP]].cpu().numpy()
            row[:len(best)] = best
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, meta=json.dumps(meta), **arrays)


def score_group(
    detections: torch.Tensor, boxes: torch.Tensor, centroids: torch.Tensor, classes: torch.Tensor, target: str,
) -> dict[str, float]:
    """Score (N, K, 6) detections against the labels of the same N images."""
    if len(detections) != len(classes):
        raise ValueError(f"{len(detections)} images were predicted, but there are {len(classes)} to score")
    best = detections[..., 4].nan_to_num(nan=-torch.inf).argmax(dim=1)
    answer = detections[torch.arange(len(detections)), best]
    out = {
        "accuracy": round((answer[:, 5] == classes).float().mean().item(), 4),
        "missed": int(answer[:, 4].isnan().sum()),
    }
    if target == "class":
        return out

    def distance(true: torch.Tensor) -> torch.Tensor:
        found = (answer[:, :2] + answer[:, 2:4]) / 2
        farthest = torch.maximum(true, IMAGE_SIZE - true).norm(dim=1)
        return (found - true).norm(dim=1).nan_to_num(nan=torch.inf).minimum(farthest)

    error = distance({"box": (boxes[:, :2] + boxes[:, 2:]) / 2, "centroid": centroids}[target])
    symmetric = classes != ShapeType.TRIANGLE.value
    return {
        "median_px": round(error.median().item(), 3), "mean_px": round(error.mean().item(), 3), **out,
        "no_triangles_px": round(distance(centroids)[symmetric].median().item(), 3),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    truth: dict[str, list[tuple[torch.Tensor, ...]]] = {}
    for group, batch in test_batches("cuda" if torch.cuda.is_available() else "cpu"):
        truth.setdefault(group, []).append((batch.boxes.cpu(), batch.centroids.cpu(), batch.classes.cpu()))
    labels = {group: [torch.cat(parts) for parts in zip(*batches)] for group, batches in truth.items()}

    results = []
    for path in args.files:
        with np.load(path) as data:
            meta = json.loads(str(data["meta"]))
            by_size = {
                group: score_group(torch.from_numpy(data[group]), boxes, centroids, classes, meta["target"])
                for group, (boxes, centroids, classes) in labels.items()
            }
        results.append({"run": path.stem, **meta, "by_size": by_size})
        cells = [f"{g}px {s.get('median_px', torch.nan):6.2f}/{s['accuracy']:.3f}" for g, s in by_size.items()]
        missed = sum(s["missed"] for s in by_size.values())
        print(f"{path.stem:46} {meta['params']:>10,}  {'  '.join(cells)}  missed {missed}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
