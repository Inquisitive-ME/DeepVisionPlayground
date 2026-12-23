"""Score finished several-shape runs: what they find, miss, count twice, and mix up.

A detection is right if it lands within 16 px of the center of a shape nothing better has
claimed. Every run is scored on the same sets of generated images: ``scattered`` (0 to 3
shapes, the training default), ``overlapping`` (2 or 3 that may cover each other), and
``many`` (5 to 8). Shapes that are almost entirely covered count neither way.

    python -m scripts.eval_multi runs/multi_heatmap_* --test-seed 7 --out docs/reports/data/my_study.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts.eval_sweep import _load_run

MATCH_PX = 16.0
CUTOFFS = (0.1, 0.2, 0.3, 0.4, 0.5)
SIZES = ((0, 30), (30, 60), (60, 90), (90, 999))  # longest visible side, px
GAPS = ((0, 10), (10, 20), (20, 40), (40, 999))  # distance to the nearest other center, px
MIN_VISIBLE = 0.15  # of the shape's bounding box; a fully visible triangle fills about 0.5
SETS: dict[str, dict[str, Any]] = {
    "scattered": {"num_shapes_range": (0, 3), "max_overlap": 0.6},
    "overlapping": {"num_shapes_range": (2, 3), "max_overlap": 1.0},
    "many": {"num_shapes_range": (5, 8), "max_overlap": 0.6},
}


def match(centers: torch.Tensor, truth: torch.Tensor, max_px: float = MATCH_PX) -> list[int]:
    """For each detection, best score first: the shape it found, or -1 if it is an extra."""
    if not len(centers) or not len(truth):
        return [-1] * len(centers)
    claimed: set[int] = set()
    result = []
    for row in torch.cdist(centers, truth).tolist():
        gap, shape = min((g, i) if i not in claimed else (float("inf"), i) for i, g in enumerate(row))
        result.append(shape if gap <= max_px else -1)
        if gap <= max_px:
            claimed.add(shape)
    return result


def bucket(value: float, edges: tuple[tuple[int, int], ...]) -> str:
    return next(f"{lo}-{hi}" if hi < 999 else f"{lo}+" for lo, hi in edges if lo <= value < hi)


def ratio(hits: float, total: float) -> float | None:
    return round(hits / total, 4) if total else None


@torch.no_grad()
def score_images(model: Any, loader: Any, max_objects: int) -> dict[str, Any]:
    images_seen = shapes = 0
    at: dict[float, dict[str, int]] = {t: defaultdict(int) for t in CUTOFFS}
    size_shapes: dict[str, int] = defaultdict(int)
    size_extras: dict[str, int] = defaultdict(int)
    gap_found: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    errors: list[float] = []
    for images, anns, instances in loader:
        side = images.shape[-1]
        out = model.decode(model(images), max_objects=max_objects)
        found = [t.cpu() for t in (out.centers_px, out.scores, out.class_ids)]
        for centers, scores, classes, ann, inst in zip(*found, anns, instances.cpu()):
            boxes = [a["bbox"] for a in ann]
            areas = [(b.x_max - b.x_min) * (b.y_max - b.y_min) for b in boxes]
            hidden = {i for i, area in enumerate(areas) if int((inst == i + 1).sum()) < MIN_VISIBLE * area}
            real_shapes = len(ann) - len(hidden)
            images_seen += 1
            shapes += real_shapes
            truth = torch.tensor([a["center"] for a in ann]).reshape(-1, 2) * side
            sizes = [bucket(max(b.x_max - b.x_min, b.y_max - b.y_min), SIZES) for b in boxes]
            for i, size in enumerate(sizes):
                size_shapes[size] += i not in hidden
            keep = scores > CUTOFFS[0]
            centers, scores, classes = centers[keep], scores[keep].tolist(), classes[keep].tolist()
            matched = match(centers, truth)
            for t in CUTOFFS:
                kept = [(m, c) for m, s, c in zip(matched, scores, classes) if s > t and m not in hidden]
                hits = [(m, c) for m, c in kept if m >= 0]
                named = sum(c == int(ann[m]["shape"]) for m, c in hits)
                at[t]["detections"] += len(kept)
                at[t]["found"] += len(hits)
                at[t]["named"] += named
                at[t]["right_count"] += len(kept) == real_shapes
                at[t]["all_right"] += len(kept) == real_shapes == named
            for center, m in zip(centers, matched):
                if m >= 0:
                    if m not in hidden:
                        errors.append((center - truth[m]).norm().item())
                    continue
                x, y = center.long().clamp(0, side - 1).tolist()
                on = int(inst[y, x])
                size_extras[sizes[on - 1] if on > 0 else "background"] += 1
            if len(ann) > 1:
                gaps = torch.cdist(truth, truth).fill_diagonal_(float("inf")).min(dim=1).values.tolist()
                for i, gap in enumerate(gaps):
                    if i in hidden:
                        continue
                    group = gap_found[bucket(min(gap, 998), GAPS)]
                    group[0] += i in matched
                    group[1] += 1
    return {
        "images": images_seen, "shapes": shapes,
        "median_px": round(torch.tensor(errors).median().item(), 3) if errors else None,
        "by_cutoff": {str(t): {
            "found": ratio(c["found"], shapes), "real": ratio(c["found"], c["detections"]),
            "named": ratio(c["named"], c["found"]), "right_count": ratio(c["right_count"], images_seen),
            "all_right": ratio(c["all_right"], images_seen),
        } for t, c in at.items()},
        "extras_per_shape_by_size": {k: ratio(size_extras[k], n) for k, n in sorted(size_shapes.items())},
        "extras_on_background": size_extras["background"],
        "found_by_gap": {k: ratio(*v) for k, v in sorted(gap_found.items())},
    }


def score_run(run_dir: Path, num_images: int, test_seed: int) -> dict[str, Any]:
    model, cfg, defaults, device = _load_run(run_dir)
    if cfg["task"] not in ("multi", "multi_heatmap"):
        raise SystemExit(f"{run_dir}: expected a several-shape run, got {cfg['task']!r}")
    base = DatasetConfig.default_for_task("multi_heatmap")
    scores = {}
    for i, (name, changes) in enumerate(SETS.items()):
        loader = build_gpu_loader(
            base.merged(changes), batch_size=50, num_images=num_images, image_size=defaults.image_size,
            seed=test_seed + i, device=device, with_instances=True,
        )
        scores[name] = score_images(model, loader, cfg["max_objects"])
    size = {k: cfg.get(k) for k in ("width", "depth", "branches", "skip", "separable", "lr", "epochs", "seed")}
    return {
        "run": run_dir.name, "params": sum(p.numel() for p in model.parameters()), **size,
        "test_seed": test_seed, "match_px": MATCH_PX, **scores,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", type=Path, nargs="+")
    p.add_argument("--num-images", type=int, default=2000, help="Test images per set")
    p.add_argument("--test-seed", type=int, default=99)
    p.add_argument("--out", type=Path, default=None, help="Write the results as JSON")
    args = p.parse_args()
    results = []
    for run_dir in args.run_dirs:
        r = score_run(run_dir, args.num_images, args.test_seed)
        results.append(r)
        print(f"{r['run']}  {r['params']:,} parameters")
        for name in SETS:
            s = r[name]
            print(f"  {name}: {s['median_px']} px, extras per shape {s['extras_per_shape_by_size']}, "
                  f"found by gap {s['found_by_gap']}")
            for t, c in s["by_cutoff"].items():
                print(f"    cutoff {t}: " + "  ".join(f"{k} {v}" for k, v in c.items()))
    if args.out:
        args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
