"""Hand-written rules against networks: faint shapes in noise, empty images, and several shapes.

    python -m scripts.rules_or_network faint --out faint.json
    python -m scripts.rules_or_network empty smooth_and_split sum_over_areas runs/<run> --out empty.json
    python -m scripts.rules_or_network several peel_colors runs/<run> --noise 25 --out several.json

- ``faint``: one shape, five levels of contrast. Each rule gets its best blur for every level, once for
  the position and once for the name, chosen on other images than it is tested on, and is also scored
  with one blur for everything. ``eval_by_size`` scores the networks: on a CPU it draws the same images.
- ``empty``: every finder gets a cutoff that lets 1 in 100 empty images fool it. How many shapes does it still find?
- ``several``: up to three shapes, apart or covering each other, scored as in ``eval_multi``.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import Executor, ProcessPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import torch

from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts import classical_finder as rules
from scripts.eval_by_size import SIZES, score_images
from scripts.eval_multi import MATCH_PX, SETS, match
from scripts.eval_multi import score_images as score_several
from scripts.eval_sweep import _load_run

if TYPE_CHECKING:
    from collections.abc import Iterable

Range = tuple[int, int]
LEVELS: tuple[Range, ...] = ((8, 15), (15, 30), (30, 60), (60, 120), (120, 441))  # color distance to the background
NOISE = 50.0
SETTINGS = {  # what each rule may choose from: the constant it changes, and the values
    "smooth_and_split": ("BLUR", (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)),
    "sum_over_areas": ("EDGE", (0.1, 0.15, 0.2, 0.25, 0.35, 0.5)),
}
DEFAULT = {rule: getattr(rules, constant) for rule, (constant, _) in SETTINGS.items()}
CHOOSE_SEED, TEST_SEED = 777002, 20270122
FOOLED = 0.01  # of the empty images
CUTOFF = 0.3  # for several shapes, as in report 4
HIDDEN_PX = 5.0  # partly hidden: what is visible is centered this far from the whole shape


def noisy(level: Range) -> dict[str, Any]:
    return {"color_threshold": level[0], "max_color_distance": level[1], "add_noise": True, "noise_std": NOISE}


def pixels(images: torch.Tensor) -> np.ndarray:
    return (images * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()


# ---------------------------------------------------------------- faint shapes
Setting = tuple[str, float]  # a rule and the value of its constant


def answers_with(setting: Setting, images: torch.Tensor) -> torch.Tensor:
    rule, value = setting
    setattr(rules, SETTINGS[rule][0], value)
    return rules.answers(rules.FINDERS[rule], images)


def score_faint(level: Range, size: Range, settings: list[Setting], num_images: int, seed: int,
                ) -> dict[Setting, dict[str, float]]:
    """All settings on the same images."""
    loader = build_gpu_loader(
        DatasetConfig.default_for_task("single").merged({**noisy(level), "shape_size_range": size}),
        batch_size=100, num_images=num_images, image_size=rules.IMAGE_SIZE, seed=seed, device="cpu",
        reseed_each_epoch=True)
    seen, answers = [], []
    for images, anns in loader:
        seen.append((torch.zeros(()).expand(images.shape), anns))  # the scoring only needs the shape of the images
        answers.append({s: answers_with(s, images) for s in settings})
    return {s: score_images(lambda _, kept=iter(answers): next(kept)[s], "single", seen, torch.device("cpu"))
            for s in settings}


def faint(pool: Executor, num_images: int) -> list[dict[str, Any]]:
    def all_cells(settings: dict[Range, list[Setting]], n: int, seed: int) -> dict[Range, list[dict[Setting, Any]]]:
        jobs = {level: [pool.submit(score_faint, level, size, settings[level], n, seed) for size in SIZES]
                for level in LEVELS}
        return {level: [job.result() for job in by_size] for level, by_size in jobs.items()}

    everything = [(rule, value) for rule, (_, values) in SETTINGS.items() for value in values]
    tried = all_cells({level: everything for level in LEVELS}, max(num_images // 10, 1), CHOOSE_SEED)
    best = {}
    for level in LEVELS:
        for rule in SETTINGS:
            own = [s for s in everything if s[0] == rule]
            best[level, rule, "position"] = min(own, key=lambda s: sum(cell[s]["mean_px"] for cell in tried[level]))
            best[level, rule, "names"] = max(own, key=lambda s: sum(cell[s]["accuracy"] for cell in tried[level]))
            best[level, rule, "nothing"] = (rule, DEFAULT[rule])  # one setting for everything, as a network has
    chosen = {level: sorted({s for (at, *_), s in best.items() if at == level}) for level in LEVELS}
    scores = all_cells(chosen, num_images, TEST_SEED)
    return [{
        "run": rule, "params": 0, "test_seed": TEST_SEED, "test_images": noisy(level), "chosen_for": chosen_for,
        SETTINGS[rule][0].lower(): setting[1],
        "by_size": {f"{lo}-{hi}": cell[setting] for (lo, hi), cell in zip(SIZES, scores[level])},
    } for (level, rule, chosen_for), setting in best.items()]


# ---------------------------------------------------------------- empty images
Asked = tuple[torch.Tensor, torch.Tensor]  # centers in px, and how sure


def ask_rule(rule: str, images: torch.Tensor) -> Asked:
    centers: list[tuple[float, float]] = []
    sure = []
    for image in pixels(images):
        if rule == "sum_over_areas":
            far, x, y, *_ = rules.strongest_area(image - image.mean(axis=(0, 1), dtype=np.float32))
            centers.append((x, y))
            sure.append(far)
            continue
        mask = rules.FINDERS[rule](image) > 0  # sure: its color difference, times the square root of its area
        ys, xs = mask.nonzero()
        centers.append((float(xs.mean()), float(ys.mean())))
        sure.append(float(np.linalg.norm(image[mask].mean(0) - image[~mask].mean(0)) * len(xs) ** 0.5))
    return torch.tensor(centers, dtype=torch.float32), torch.tensor(sure, dtype=torch.float32)


def ask_network(model: Any, images: torch.Tensor) -> Asked:
    best = model.decode(model(images), max_objects=1)
    return best.centers_px[:, 0].cpu(), best.scores[:, 0].cpu()


@torch.no_grad()
def ask_about(finder: str, shapes: int, num_images: int, seed: int, level: Range = LEVELS[0],
              size: Range = (20, 128)) -> Asked:
    """How far off it is in each image (0 if the image is empty), and how sure."""
    rule, _, value = finder.partition(":")
    device, ask = torch.device("cpu"), partial(ask_rule, rule)
    if rule in SETTINGS:
        setattr(rules, SETTINGS[rule][0], float(value or DEFAULT[rule]))
    elif rule not in rules.FINDERS:
        model, _, _, device = _load_run(Path(finder))
        ask = partial(ask_network, model)
    config = DatasetConfig.default_for_task("multi_heatmap").merged(
        {**noisy(level), "shape_size_range": size, "num_shapes_range": (shapes, shapes), "rotate_shapes": True})
    off, sure = [], []
    for images, anns, *_ in build_gpu_loader(
            config, batch_size=50, num_images=num_images, image_size=rules.IMAGE_SIZE, seed=seed, device=device):
        centers, s = ask(images)
        truth = torch.tensor([a[0]["center"] if a else (0.0, 0.0) for a in anns]) * images.shape[-1]
        off.append((centers - truth).norm(dim=1) if shapes else torch.zeros(len(images)))
        sure.append(s)
    return torch.cat(off), torch.cat(sure)


def empty(pool: Executor, finder: str, num_images: int, num_empty: int, seed: int) -> dict[str, Any]:
    nothing = [pool.submit(ask_about, finder, 0, num_empty, seed + i) for i in range(2)]
    shapes = {(level, size): pool.submit(ask_about, finder, 1, num_images, seed + 2, level, size)
              for level in LEVELS[:4] for size in SIZES}
    cutoff = nothing[0].result()[1].quantile(1 - FOOLED)
    found: dict[str, dict[str, float]] = {}
    for (level, size), job in shapes.items():
        off, sure = job.result()
        right = ((sure > cutoff) & (off < MATCH_PX)).float().mean().item()
        found.setdefault("{}-{}".format(*level), {})["{}-{}".format(*size)] = round(right, 4)
    fooled = (nothing[1].result()[1] > cutoff).float().mean().item()
    return {"run": Path(finder).name, "test_seed": seed, "fooled": round(fooled, 4), "found": found}


# ---------------------------------------------------------------- several shapes
class Peel(torch.nn.Module):
    """The color-peeling rule, answering like a network for several shapes."""

    def __init__(self, noise: float) -> None:
        super().__init__()
        self.noise = noise

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return images

    def decode(self, images: torch.Tensor, max_objects: int) -> SimpleNamespace:
        centers = torch.zeros(len(images), max_objects, 2)
        scores = torch.zeros(len(images), max_objects)
        names = torch.zeros(len(images), max_objects, dtype=torch.long)
        for i, image in enumerate(pixels(images)):
            for j, mask in enumerate(rules.peel_colors(image, self.noise)[:max_objects]):
                ys, xs = mask.nonzero()
                centers[i, j] = torch.tensor([xs.mean(), ys.mean()])
                scores[i, j] = 1
                names[i, j] = rules.name_of(rules.without_dents(mask)).value
        return SimpleNamespace(centers_px=centers, scores=scores, class_ids=names)


@torch.no_grad()
def partly_hidden(model: Any, loader: Iterable[Any], max_objects: int) -> dict[str, Any]:
    """Shapes whose visible part is centered somewhere else than the whole: how many does it find, and how far
    off is it? Next to that, how far off the center of the visible part is."""
    hidden = 0
    miss, visible = [], []
    for images, anns, instances in loader:
        found = model.decode(model(images), max_objects=max_objects)
        for centers, scores, ann, inst in zip(found.centers_px.cpu(), found.scores.cpu(), anns, instances.cpu()):
            truth = torch.tensor([a["center"] for a in ann]).reshape(-1, 2) * images.shape[-1]
            centers = centers[scores > CUTOFF]
            finds = {shape: center for center, shape in zip(centers, match(centers, truth, 40.0))}
            for i, whole in enumerate(truth):
                ys, xs = (inst == i + 1).nonzero(as_tuple=True)
                if len(ys) < 150:
                    continue
                off = (torch.stack([xs.float().mean(), ys.float().mean()]) - whole).norm().item()
                if off <= HIDDEN_PX:
                    continue
                hidden += 1
                if i in finds:
                    visible.append(off)
                    miss.append((finds[i] - whole).norm().item())
    out: dict[str, Any] = {"shapes": hidden, "found": len(miss)}
    for name, values in (("miss", miss), ("center_of_visible_part", visible)):
        out[f"{name}_mean_px"] = round(float(np.mean(values)), 3) if values else None
        out[f"{name}_median_px"] = round(float(np.median(values)), 3) if values else None
    return out


def score_set(finder: str, name: str, noise: float, num_images: int, seed: int) -> dict[str, Any]:
    model: Any = Peel(noise)
    device, max_objects = torch.device("cpu"), 8
    if finder != "peel_colors":
        model, cfg, _, device = _load_run(Path(finder))
        max_objects = cfg["max_objects"]
    config = DatasetConfig.default_for_task("multi_heatmap").merged(
        {**SETS[name], "add_noise": noise > 0, "noise_std": noise})
    make = partial(build_gpu_loader, config, batch_size=50, num_images=num_images, image_size=rules.IMAGE_SIZE,
                   seed=seed, device=device, with_instances=True)
    scores = score_several(model, make(), max_objects)
    return {"median_px": scores["median_px"], **scores["by_cutoff"][str(CUTOFF)],
            "partly_hidden": partly_hidden(model, make(), max_objects)}


def one_thread() -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("faint", "empty", "several"))
    p.add_argument("finders", nargs="*",
                   help="Rules by name (smooth_and_split:6 sets its blur), networks by run directory")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--num-images", type=int, default=2000, help="Test images per level and size group, or per set")
    p.add_argument("--num-empty", type=int, default=5000, help="Empty images to set the cutoff, and to check it")
    p.add_argument("--noise", type=float, default=0.0, help="For several shapes: spread of the noise in levels")
    p.add_argument("--test-seed", type=int, default=515201, help="For empty and several: which images to generate")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers, initializer=one_thread) as pool:
        if args.what == "faint":
            results = faint(pool, args.num_images)
        elif args.what == "empty":
            results = [empty(pool, f, args.num_images, args.num_empty, args.test_seed) for f in args.finders]
        else:
            jobs = {f: [pool.submit(score_set, f, name, args.noise, args.num_images, args.test_seed + i)
                        for i, name in enumerate(("scattered", "overlapping"))] for f in args.finders}
            results = [{"run": Path(f).name, "noise": args.noise, "test_seed": args.test_seed,
                        "scattered": scattered.result(), "overlapping": overlapping.result()}
                       for f, (scattered, overlapping) in jobs.items()]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    for r in results:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
