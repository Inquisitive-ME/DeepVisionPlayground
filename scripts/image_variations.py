"""Train on one kind of image, test on all the others (report 10).

A study file (``configs/image_variations.yaml``) names the kinds of images to train on
and to test on. This script turns it into one config per training run, and later scores
the finished runs on every kind of test image:

    python -m scripts.image_variations STUDY --write-configs DIR --seeds 1 2 3
    python -m scripts.image_variations STUDY --score runs/a runs/b --out scores.json
    python -m scripts.image_variations STUDY --sweep outlines --score runs/a runs/b --out sweep.npz

A sweep keeps every single answer instead of averages, next to what was in the image:
``outlines`` has strokes of every width, ``colors`` is plain images in any color, and
``tinted`` is large thin outlines with a faint to full version of their color inside.
``angles`` is all three shapes, also ellipses, turned by up to half a circle, and
``hybrids`` puts the upper half of one shape on the lower half of another. With
``--examples N``, the first run's answers to the first N test images of each kind are saved.

As in ``eval_by_size``, the default test images are for exploring; pass an unused
``--test-seed`` for the numbers in a report.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torchvision import transforms

from data.annotations import ShapeOutline, ShapeType
from data.dataset_config import DatasetConfig, build_cpu_dataset, build_gpu_loader
from data.gpu_shapes import _pixel_grid, _sample_color_avoiding, plan_batch, render_batch
from data.synthetic_shapes_dataset import ShapeDataset
from scripts.classical_finder import answers, smooth_and_split
from scripts.eval_by_size import SIZES, TEST_SEED, predict
from scripts.eval_sweep import _load_run
from scripts.prepare import PREPARE

if TYPE_CHECKING:
    from collections.abc import Callable

IMAGE_SIZE = (256, 256)
FOUND_PX = 5.0  # a center closer than this counts as found


def write_configs(study: dict[str, Any], out: Path, seeds: list[int]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, row in study["train_on"].items():
        for seed in seeds:
            path = out / f"{name}_s{seed}.yaml"
            path.write_text(yaml.safe_dump({**study["base"], **row, "seed": seed}))
            print(path)


def test_images(dc: DatasetConfig, num_images: int, seed: int, device: torch.device, pil: bool) -> Any:
    if not pil:
        return build_gpu_loader(dc, batch_size=100, num_images=num_images, image_size=IMAGE_SIZE,
                                seed=seed, device=device, reseed_each_epoch=True)
    dataset = build_cpu_dataset(dc, num_images=num_images, image_size=IMAGE_SIZE, seed=seed * 100_000,
                                transform=transforms.ToTensor())
    return DataLoader(dataset, batch_size=100, collate_fn=ShapeDataset.collate_function, num_workers=8)


def summarize(errors: torch.Tensor, shape: torch.Tensor, named: torch.Tensor,
              named_there: torch.Tensor) -> dict[str, Any]:
    named_as = torch.bincount((shape * len(ShapeType) + named).long(), minlength=len(ShapeType) ** 2)
    return {
        "median_px": round(errors.median().item(), 3),
        "p90_px": round(errors.quantile(0.9).item(), 3),
        "found": round((errors <= FOUND_PX).float().mean().item(), 4),
        "accuracy": round((named == shape).float().mean().item(), 4),
        "accuracy_at_true_center": round((named_there == shape).float().mean().item(), 4),
        # How many shapes of each type (rows) were given each name (columns).
        "named_as": named_as.view(len(ShapeType), -1).tolist(),
    }


class Rule(torch.nn.Module):
    """The rules of scripts/classical_finder.py, to be scored like a coordinate network."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return answers(smooth_and_split, x).to(x.device)


def load(run_dir: Path) -> tuple[Any, dict[str, Any]]:
    """(model, training config); the name "rule" stands for hand-written rules."""
    if run_dir.name == "rule":
        return Rule(), {"task": "single"}
    model, cfg, _, _ = _load_run(run_dir)
    return model, cfg


@torch.no_grad()
def score(study: dict[str, Any], run_dirs: list[Path], num_images: int, test_seed: int,
          pil: bool = False, prepare: str = "nothing") -> list[dict[str, Any]]:
    """Score every run on every kind of test image, ``num_images`` for each shape size.
    ``prepare`` names what is done to a picture before the network sees it (scripts/prepare.py).

    ``accuracy`` names the shape at the center the model found. ``accuracy_at_true_center``
    reads the name at the true center instead: if only that one is high, the model can
    still name the shape and fails at finding it."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = [load(d) for d in run_dirs]
    results: list[dict[str, Any]] = [
        {"run": d.name, "epochs": cfg.get("epochs"), "seed": cfg.get("seed"), "test_seed": test_seed,
         "prepare": prepare, "tests": {}}
        for d, (_, cfg) in zip(run_dirs, runs)
    ]
    plain = DatasetConfig.default_for_task("heatmap")
    for name, overrides in study["test_on"].items():
        dc = plain.merged(overrides)
        sizes = SIZES if dc.shape_size_range == plain.shape_size_range else (dc.shape_size_range,)
        by_size: list[dict[str, torch.Tensor]] = [{} for _ in runs]
        for size in sizes:
            found: list[list[torch.Tensor]] = [[] for _ in runs]
            for images, anns in test_images(dc.merged({"shape_size_range": size}), num_images,
                                            test_seed, device, pil):
                images = images.to(device)
                truth = torch.tensor([a[0]["center"] for a in anns], device=device) * IMAGE_SIZE[0]
                shape = torch.tensor([a[0]["shape"] for a in anns], device=device)
                shown, carry_back = PREPARE[prepare](images)
                for i, (model, cfg) in enumerate(runs):
                    centers, classes = predict(model, cfg["task"], shown)
                    centers, there = carry_back(centers), classes
                    if cfg["task"] == "heatmap" and "pose" not in prepare:
                        out = model(shown)
                        cell = (truth / out.stride).round().long().clamp(0, out.heatmap.shape[-1] - 1)
                        there = out.class_logits[torch.arange(len(images)), :, cell[:, 1], cell[:, 0]].argmax(dim=1)
                    found[i].append(torch.stack(
                        [(centers - truth).norm(dim=1), shape, classes, there]).cpu())
            for i, parts in enumerate(found):
                by_size[i][f"{size[0]}-{size[1]}"] = torch.cat(parts, dim=1)
        for result, groups in zip(results, by_size):
            result["tests"][name] = {
                **summarize(*torch.cat(list(groups.values()), dim=1)),
                "by_size": {size: {k: summarize(*group)[k] for k in ("median_px", "found", "accuracy")}
                            for size, group in groups.items()},
            }
        print(f"scored {name}", flush=True)
    return results


SWEEPS: dict[str, dict[str, Any]] = {
    "outlines": {"shape_outline": ShapeOutline.RANDOM}, "colors": {},
    "tinted": {"shape_outline": ShapeOutline.THIN, "shape_size_range": (96, 128)}, "angles": {}, "hybrids": {},
}


# The three shapes, in a box from -1 to 1. The triangle has its tip at the top, at ``tip``.
FORMS: dict[int, Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor]] = {
    ShapeType.RECTANGLE.value: lambda u, v, tip: u.abs() <= 1,
    ShapeType.CIRCLE.value: lambda u, v, tip: u ** 2 + v ** 2 <= 1,
    ShapeType.TRIANGLE.value: lambda u, v, tip: (u - tip * (1 - v) / 2).abs() <= (1 + v) / 2,
}


def draw_forms(kind: str, rng: random.Random, device: torch.device) -> dict[str, torch.Tensor]:
    """Shapes the generator cannot draw. ``angles``: all three shapes turned, which it never does
    to ellipses. ``hybrids``: upright, with the upper half of one shape on the lower half of another."""
    grid = _pixel_grid(IMAGE_SIZE, device)
    drawn: dict[str, list[Any]] = {"images": [], "truth": [], "shape": [], "bottom": [], "angle": []}
    for i in range(99):
        shape, bottom = i % 3, i // 3 % 3 if kind == "hybrids" else i % 3
        degrees = 0.0 if kind == "hybrids" else rng.uniform(0, 180)
        a, b = rng.uniform(40, 90) / 2, rng.uniform(40, 90) / 2
        room = math.hypot(a, b) + 1
        cx, cy = (rng.uniform(room, side - 1 - room) for side in IMAGE_SIZE)
        dx, dy, turn, tip = grid[..., 0] - cx, grid[..., 1] - cy, math.radians(degrees), rng.uniform(-1, 1)
        u, v = (dx * math.cos(turn) + dy * math.sin(turn)) / a, (dy * math.cos(turn) - dx * math.sin(turn)) / b
        mask = (v.abs() <= 1) & torch.where(v < 0, FORMS[shape](u, v, tip), FORMS[bottom](u, v, tip))
        ground = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
        colors = torch.tensor([ground, _sample_color_avoiding(rng, ground)], device=device) / 255
        for key, value in (("images", colors[mask.long()].permute(2, 0, 1)), ("truth", grid[mask].mean(dim=0)),
                           ("shape", shape), ("bottom", bottom), ("angle", degrees)):
            drawn[key].append(value)
    return {k: torch.stack(v) if isinstance(v[0], torch.Tensor) else torch.tensor(v) for k, v in drawn.items()}


def draw_sweep(kind: str, rng: random.Random, device: torch.device) -> dict[str, torch.Tensor]:
    """About 100 images, their true centers, and what is in them."""
    if kind in ("angles", "hybrids"):
        return draw_forms(kind, rng, device)
    settings: dict[str, Any] = {"shape_size_range": (20, 128), **SWEEPS[kind]}
    plan = plan_batch(batch_size=100, image_size=IMAGE_SIZE, num_shapes_range=(1, 1),
                      shape_types=tuple(ShapeType), rotate_shapes=True, rng=rng, **settings)
    images, drawn = render_batch(plan, IMAGE_SIZE, device, with_instances=True)
    filled, whole = render_batch(replace(plan, outline_width=torch.zeros_like(plan.outline_width)),
                                 IMAGE_SIZE, device, with_instances=True)
    assert drawn is not None and whole is not None
    tint = torch.tensor([rng.random() for _ in plan.annotations]) if kind == "tinted" else torch.zeros(100)
    return {
        "images": images + tint.to(device)[:, None, None, None] * (filled - images),
        "truth": torch.tensor([a[0]["center"] for a in plan.annotations], device=device) * IMAGE_SIZE[0],
        "shape": plan.classes[:, 0], "stroke_px": plan.outline_width[:, 0],
        "box": torch.tensor([list(a[0]["bbox"]) for a in plan.annotations]),
        "tint": tint.half(), "share_filled": drawn.float().mean(dim=(1, 2)) / whole.float().mean(dim=(1, 2)),
        "shape_color": plan.colors[:, 0], "background_color": plan.bg_colors,
    }


@torch.no_grad()
def sweep(kind: str, run_dirs: list[Path], num_images: int, test_seed: int) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = [load(d) for d in run_dirs]
    rng = random.Random(test_seed)
    batches: list[dict[str, torch.Tensor]] = []
    for _ in range(math.ceil(num_images / 100)):
        seen = draw_sweep(kind, rng, device)
        images, truth = seen.pop("images"), seen.pop("truth")
        found = [predict(model, cfg["task"], images) for model, cfg in runs]
        batches.append({
            **seen, "error_px": torch.stack([(c - truth).norm(dim=1) for c, _ in found], dim=1).half(),
            "named": torch.stack([k for _, k in found], dim=1).byte(),
        })
    return {k: torch.cat([b[k].cpu() for b in batches]).numpy() for k in batches[0]}


def example_images(study: dict[str, Any], kind: str, count: int, seed: int) -> tuple[torch.Tensor, list[int]]:
    """(images, shape types) of one kind in the study file, or of "new shapes", which have no
    type (-1). Always drawn on the CPU, so that a figure can draw the same images again."""
    if kind == "new shapes":
        from scripts.unseen_shapes import SHAPES, draw  # it uses this module
        cpu = torch.device("cpu")
        images = torch.cat([draw(s, 1, (64, 96), IMAGE_SIZE[0], seed, cpu)[0] for s in list(SHAPES)[:count]])
        return images, [-1] * count
    dc = DatasetConfig.default_for_task("heatmap").merged(study["test_on"][kind])
    images, anns = next(iter(build_gpu_loader(
        dc, batch_size=count, num_images=count, image_size=IMAGE_SIZE, seed=seed, device="cpu")))
    return images, [a[0]["shape"] for a in anns]


@torch.no_grad()
def examples(study: dict[str, Any], run_dir: Path, count: int, seed: int) -> dict[str, Any]:
    model, _, _, device = _load_run(run_dir)
    kinds = {}
    for name in (*study["test_on"], "new shapes"):
        images, _ = example_images(study, name, count, seed)
        centers, classes = model.decode(model(images.to(device)))  # type: ignore[operator]
        kinds[name] = [{"center": [round(v, 1) for v in c], "named": k}
                       for c, k in zip(centers.tolist(), classes.tolist())]
    return {"run": run_dir.name, "seed": seed, "answers": kinds}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("study", type=Path)
    p.add_argument("--write-configs", type=Path, metavar="DIR")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--score", type=Path, nargs="+", metavar="RUN_DIR")
    p.add_argument("--out", type=Path)
    p.add_argument("--sweep", choices=SWEEPS, help="With --score: save every answer on this kind of image")
    p.add_argument("--prepare", choices=PREPARE, nargs="+", default=["nothing"],
                   help="With --score: change the pictures like this before the network sees them")
    p.add_argument("--examples", type=int, metavar="N", help="With --score: save answers to N images of each kind")
    p.add_argument("--num-images", type=int, default=1000, help="Test images per kind and size group")
    p.add_argument("--test-seed", type=int, default=TEST_SEED, help="Which test images to generate")
    p.add_argument("--pil", action="store_true", help="Draw the test images with the CPU dataset instead")
    args = p.parse_args()
    study = yaml.safe_load(args.study.read_text())
    if args.write_configs:
        write_configs(study, args.write_configs, args.seeds)
    if args.score:
        if not args.out:
            p.error("--score needs --out")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.sweep:
            answers = sweep(args.sweep, args.score, args.num_images, args.test_seed)
            names = np.array([d.name for d in args.score])
            np.savez_compressed(args.out, runs=names, test_seed=args.test_seed, **answers)
        elif args.examples:
            args.out.write_text(json.dumps(examples(study, args.score[0], args.examples, args.test_seed)) + "\n")
        else:
            results = [r for prepare in args.prepare
                       for r in score(study, args.score, args.num_images, args.test_seed, args.pil, prepare)]
            args.out.write_text("[\n" + ",\n".join(json.dumps(r) for r in results) + "\n]\n")


if __name__ == "__main__":
    main()
