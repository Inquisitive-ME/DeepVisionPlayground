"""Is a model's confidence worth anything? When it says 90%, is it right 90% of the time, and does it doubt
things it has never seen?

    python -m scripts.confidence runs/<single-shape runs> --out docs/reports/data/my_study.json

Confidence is the largest share that the softmax gives to a name. It is compared with how often the name is right, on
normal shapes with and without noise. Then come things it never saw, most of them no shape it knows. The threshold is
the confidence that ``KEPT`` of a model's clean normal shapes reach: how much of the rest does it let through? For a
map, the same is done with the height of its peak.

What is saved is the doubt, 1 minus the confidence, because confidences of 99.99999% would all round to 1.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from data.annotations import ShapeType
from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts import unseen_shapes
from scripts.eval_by_size import SIZES
from scripts.eval_sweep import _load_run
from scripts.what_names_a_shape import name_scores

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    Answers = dict[str, torch.Tensor]
    Named = tuple[torch.Tensor, torch.Tensor]  # images, true names

NOISE = (0, 10, 25, 50)  # levels out of 255
UNKNOWN = ("hexagon", "cup", "outline", "random pixels", "empty")
KEPT = 0.95
BINS = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0)  # of the confidence
IMAGE_SIZE = (256, 256)
CPU = torch.device("cpu")


def shapes(size: tuple[int, int], num_images: int, seed: int, **settings: Any) -> Iterator[Named]:
    loader = build_gpu_loader(
        DatasetConfig.default_for_task("single").merged({"shape_size_range": size, **settings}),
        batch_size=min(100, num_images), num_images=num_images, image_size=IMAGE_SIZE, seed=seed, device=CPU)
    for images, anns in loader:  # it only draws full batches, so the last one may be too long
        yield images[:num_images], torch.tensor([a[0]["shape"] for a in anns[:num_images]])
        num_images -= len(images)


def normal(size: tuple[int, int], noise: int, num_images: int, seed: int) -> Iterator[Named]:
    return shapes(size, num_images, seed, add_noise=noise > 0, noise_std=float(noise))


def unknown(kind: str, num_images: int, seed: int) -> Iterator[torch.Tensor]:
    """Batches of images that are in no training on filled shapes. Things come in all four size groups."""
    each = num_images // len(SIZES)
    generator = torch.Generator().manual_seed(seed)
    if kind in unseen_shapes.SHAPES:
        for size in SIZES:
            for images, _, _ in unseen_shapes.batches(kind, each, size, IMAGE_SIZE[0], seed, CPU):
                yield images
    elif kind == "outline":
        for size in SIZES:
            for outline in ("thin", "thick"):
                for images, _ in shapes(size, each // 2, seed, shape_outline=outline):
                    yield images
    else:
        for start in range(0, num_images, 100):
            count = min(100, num_images - start)
            height, width = IMAGE_SIZE if kind == "random pixels" else (1, 1)
            colors = torch.randint(0, 256, (count, 3, height, width), generator=generator) / 255
            yield colors.expand(count, 3, *IMAGE_SIZE).contiguous()


def doubt_of(scores: torch.Tensor) -> torch.Tensor:
    """1 minus the largest share, as the sum of the others, which stays exact close to 0."""
    shares = scores.double().softmax(dim=1)
    return shares.sort(dim=1).values[:, :-1].sum(dim=1)


def answer(model: Any, task: str, batches: Iterable[Named | torch.Tensor]) -> Answers:
    """Per image: the name given, the doubt, and if there are such things, whether it is right and the map's peak."""
    out: dict[str, list[torch.Tensor]] = {}
    for batch in batches:
        images, truth = batch if isinstance(batch, tuple) else (batch, None)
        scores, peak = name_scores(model, task, images)
        named = scores.argmax(dim=1)
        for key, values in (("named", named), ("doubt", doubt_of(scores)), ("peak", peak),
                            ("right", None if truth is None else named == truth)):
            if values is not None:
                out.setdefault(key, []).append(values)
    return {key: torch.cat(values) for key, values in out.items()}


def told_apart(known: torch.Tensor, others: torch.Tensor) -> float:
    """How often a random one of ``others`` has a higher value than a random one of ``known``: 0.5 is chance, 1 is
    always. Known as the area under the ROC curve."""
    known = known.sort().values
    below = torch.searchsorted(known, others)
    not_above = torch.searchsorted(known, others, right=True)
    return ((below + not_above).double().mean() / 2 / len(known)).item()


def summary(a: Answers, limits: dict[str, float]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "images": len(a["doubt"]), "confidence": round(1 - a["doubt"].mean().item(), 4),
        "called": a["named"].bincount(minlength=len(ShapeType)).tolist(),
        "passes_confidence": round((a["doubt"] <= limits["doubt"]).double().mean().item(), 4),
    }
    if "peak" in a:
        out["peak"] = round(a["peak"].mean().item(), 4)
        out["passes_peak"] = round((a["peak"] >= limits["peak"]).double().mean().item(), 4)
    if "right" in a:
        out["right"] = round(a["right"].double().mean().item(), 4)
        confidence, bins = 1 - a["doubt"], []
        for lo, hi in zip(BINS, BINS[1:]):
            inside = (confidence >= lo) & ((confidence < hi) | (hi == 1))
            bins.append([int(inside.sum()), int(a["right"][inside].sum()), round(confidence[inside].sum().item(), 3)])
        out["bins"] = bins  # per bin: answers, right ones, sum of the confidences
    return out


def report(known: dict[int, dict[str, Answers]], others: dict[str, Answers]) -> dict[str, Any]:
    """``known``: per noise level and size group. ``others``: per kind of unknown thing."""
    clean = {key: torch.cat([a[key] for a in known[0].values()]) for key in next(iter(known[0].values()))}
    limits = {"doubt": clean["doubt"].quantile(KEPT).item()}
    if "peak" in clean:
        limits["peak"] = clean["peak"].quantile(1 - KEPT).item()
    out: dict[str, Any] = {
        "limits": limits,
        "normal": {str(noise): {size: summary(a, limits) for size, a in by_size.items()}
                   for noise, by_size in known.items()},
        "unknown": {kind: summary(a, limits) for kind, a in others.items()},
    }
    for kind, a in others.items():
        out["unknown"][kind]["told_apart_by_confidence"] = round(told_apart(clean["doubt"], a["doubt"]), 4)
        if "peak" in a:
            out["unknown"][kind]["told_apart_by_peak"] = round(told_apart(-clean["peak"], -a["peak"]), 4)
    return out


@torch.no_grad()
def score_run(run_dir: Path, num_images: int, seed: int) -> dict[str, Any]:
    model, cfg = _load_run(run_dir)[:2]
    model = model.cpu()  # where the images are drawn
    model = model.to(CPU)
    known = {noise: {f"{size[0]}-{size[1]}": answer(model, cfg["task"], normal(size, noise, num_images, seed))
                     for size in SIZES} for noise in NOISE}
    others = {kind: answer(model, cfg["task"], unknown(kind, num_images, seed)) for kind in UNKNOWN}
    return {"run": run_dir.name, "params": sum(p.numel() for p in model.parameters()), "seed": seed,
            **report(known, others)}


def overall(by_size: dict[str, dict[str, Any]]) -> tuple[float, float]:
    """(mean confidence, share right) over all size groups."""
    groups: Sequence[dict[str, Any]] = list(by_size.values())
    images = sum(g["images"] for g in groups)
    return (sum(g["confidence"] * g["images"] for g in groups) / images,
            sum(g["right"] * g["images"] for g in groups) / images)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--num-images", type=int, default=1000,
                   help="Images per size group and noise level, and per kind of unknown thing")
    p.add_argument("--test-seed", type=int, default=20270302, help="Which test images to generate")
    args = p.parse_args()
    results = [score_run(d, args.num_images, args.test_seed) for d in args.run_dirs]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results) + "\n")
    for r in results:
        cells = "  ".join("noise {} {:.0%} sure {:.0%} right".format(n, *overall(g)) for n, g in r["normal"].items())
        passed = "  ".join(f"{kind} {u['passes_confidence']:.0%}" for kind, u in r["unknown"].items())
        print(f"{r['run']:30} {cells}\n{'':30} passes: {passed}")


if __name__ == "__main__":
    main()
