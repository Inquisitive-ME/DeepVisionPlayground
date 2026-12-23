"""Save what models trained on a fixed set of images and on unlimited ones answer, for fixed_vs_unlimited.py.

    python -m animations.export_fixed_vs_unlimited --runs 'runs/fixed_joint_n{}_s1' --history 'runs/history_n{}_s1'

``--runs`` are the report's runs, with their ``--train-set-size`` in place of ``{}`` (0 is unlimited).
``--history`` are the same runs for 1,000 and unlimited images, with the model also saved along the way, as
``epochs/001.pth`` and so on. ``run_training`` does not do that by itself: add a ``torch.save`` to its epoch loop.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

import data.gpu_shapes as drawing
from animations.export_activations import to_uint8
from animations.export_coordinates_vs_map import typical
from data.annotations import ShapeType
from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts.eval_sweep import _load_run

OUT = Path("docs/reports/data/09_answers.npz")
SETS = (100, 1000, 3000, 10000, 100000, 0)  # different training images; 0 is unlimited
NEW = 20261230  # the report's test images
COUNT = 1000  # how many of them, and of the training images, are used here
SHOWN = (4, 5, 6, 7, 15, 40, 100, 220, 500)  # epochs of the unlimited run whose images are saved
WALL, CLOSE = 22, 64  # size in px of an image on a wall of 1,000, from afar and from up close
# drawn over the images: a model's point, and the true center
MARKERS = np.array([(255, 216, 77), (255, 255, 255)])

Images = tuple[torch.Tensor, np.ndarray, np.ndarray]


def loader(cfg: dict[str, Any], seed: int, fixed: int = 0) -> Any:
    return build_gpu_loader(DatasetConfig.from_dict(cfg["train"]), batch_size=100, num_images=COUNT, seed=seed,
                            image_size=(256, 256), device=torch.device("cpu"), fixed_set_size=fixed)


def draw(images: Any) -> Images:
    """The next 1,000 images of a loader, their centers in px, and which shape each one shows."""
    batches = list(images)
    found = [a[0] for _, anns in batches for a in anns]
    return (torch.cat([x for x, _ in batches]), np.array([a["center"] for a in found]) * 256,
            np.array([a["shape"] for a in found]))


def unlimited(cfg: dict[str, Any], epochs: tuple[int, ...]) -> dict[int, Images]:
    """What the unlimited run was shown in these epochs. The others are planned, which moves the random numbers
    along as in training, but not drawn."""
    images, out = loader(cfg, cfg["seed"]), {}
    render: Any = drawing.render_batch
    skip: Any = lambda *_, **__: (None, None)  # noqa: E731
    for epoch in range(1, max(epochs) + 1):
        if epoch in epochs:
            out[epoch] = draw(images)
            continue
        drawing.render_batch = skip
        for _ in images:
            pass
        drawing.render_batch = render
    return out


def wall(x: torch.Tensor, size: int) -> np.ndarray:
    """1,000 images, shrunk, as one picture of 25 rows of 40."""
    small = to_uint8(torch.nn.functional.interpolate(x, size=(size, size), mode="area"))
    return small.reshape(25, 40, size, size, 3).swapaxes(1, 2).reshape(25 * size, 40 * size, 3)


@torch.no_grad()
def answers(model: Any, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """The model's points in px, and the names it gives."""
    points, names = zip(*(model.decode(model(batch)) for batch in x.split(100)))
    return torch.cat(points).numpy(), torch.cat(names).numpy()


def contrast(images: Images, i: int) -> float:
    """How far apart the colors of an image's shape and background are."""
    picture, (x, y) = to_uint8(images[0][i:i + 1])[0].astype(int), images[1][i].astype(int)
    return float(np.linalg.norm(picture[y, x] - picture[[0, -1], [0, -1]], axis=1).min())


def history(runs: str, cfg: dict[str, Any], old: Images, new: Images) -> dict[str, Any]:
    """How well the two trainings did along the way, and what the first one answered for a few images."""
    folders = {n: Path(runs.format(n)) for n in (1000, 0)}
    epochs = sorted(int(f.stem) for f in (folders[1000] / "epochs").iterdir())
    val = draw(loader(cfg, cfg["val_seed"]))  # the new images that training itself reports its error on
    points: dict[str, list[np.ndarray]] = {"old": [], "new": []}
    names: dict[str, list[np.ndarray]] = {"old": [], "new": []}
    out: dict[str, Any] = {"epochs": np.array(epochs)}
    curves: dict[str, list[float]] = {k: [] for k in ("old", "val", "unlimited")}
    named: dict[str, list[float]] = {k: [] for k in curves}
    models = {n: _load_run(folder)[0].cpu().eval() for n, folder in folders.items()}

    def score(curve: str, images: Images, model: Any) -> tuple[np.ndarray, np.ndarray]:
        at, called = answers(model, images[0])
        curves[curve].append(float(np.median(np.linalg.norm(at - images[1], axis=1))))
        named[curve].append(float((called == images[2]).mean()))
        return at, called
    for epoch in epochs:
        for n, model in models.items():
            model.load_state_dict(torch.load(folders[n] / "epochs" / f"{epoch:03d}.pth", map_location="cpu"))
        for kind, found in (("old", score("old", old, models[1000])), ("new", answers(models[1000], new[0]))):
            points[kind].append(found[0])
            names[kind].append(found[1])
        score("val", val, models[1000])
        score("unlimited", val, models[0])
    for kind, images in (("old", old), ("new", new)):
        # the two images whose misses stay closest to typical: early on, at the turning point, later, and at the end
        moments = [epochs.index(e) for e in (10, 20, 100, 500)]
        found_at = np.stack(points[kind])
        order = typical(found_at[moments] - images[1], to_uint8(images[0]), images[1], MARKERS)
        which = [i for i in order if contrast(images, i) > 170][:2]
        out |= {f"then_{kind}_index": np.array(which), f"then_{kind}_pictures": to_uint8(images[0][which]),
                f"then_{kind}_centers": images[1][which], f"then_{kind}_shapes": images[2][which],
                f"then_{kind}_points": found_at[:, which], f"then_{kind}_names": np.stack(names[kind])[:, which]}
        print(kind, which, "misses", np.linalg.norm(found_at[moments][:, which] - images[1][which], axis=2).round(3))
    for curve in curves:
        out[f"median_{curve}"], out[f"named_{curve}"] = np.array(curves[curve]), np.array(named[curve])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True)
    p.add_argument("--history", required=True)
    args = p.parse_args()
    out: dict[str, Any] = {"shape_names": np.array([s.name.lower() for s in ShapeType])}
    loaded = {n: _load_run(Path(args.runs.format(n))) for n in SETS}
    models: dict[int, Any] = {n: run[0].cpu().eval() for n, run in loaded.items()}
    cfg = loaded[1000][1]

    old, new = draw(loader(cfg, cfg["seed"], 1000)), draw(loader(cfg, NEW))
    out["set_close"], out["set"] = wall(old[0], CLOSE), wall(old[0], WALL)
    out["shown_epochs"] = np.array(SHOWN)
    out["shown"] = np.stack([wall(x, WALL) for x, _, _ in unlimited(loaded[0][1], SHOWN).values()])

    # typical answers: for each kind of shape, one image the model trained on and one new one
    def examples(kind: str, images: Images, which: list[int]) -> None:
        x, centers, shapes = images
        out.update({f"{kind}_index": np.array(which), f"{kind}_pictures": to_uint8(x[which]),
                    f"{kind}_centers": centers[which], f"{kind}_shapes": shapes[which]})
        for n, model in models.items():
            points, names = answers(model, x[which])
            out[f"{kind}_points_{n}"], out[f"{kind}_names_{n}"] = points, names
            print(kind, which, n, np.linalg.norm(points - centers[which], axis=1).round(3), names, shapes[which])

    def pick(images: Images, judges: tuple[int, ...]) -> tuple[list[int], np.ndarray]:
        """The images by how typical these models' misses are on them, and who names which one correctly."""
        x, centers, shapes = images
        found = [answers(models[n], x) for n in judges]
        order = typical(np.stack([points - centers for points, _ in found]), to_uint8(x), centers, MARKERS)
        return order, np.stack([names == shapes for _, names in found])
    kinds = ShapeType.TRIANGLE.value, ShapeType.CIRCLE.value, ShapeType.RECTANGLE.value
    order, right = pick(old, (1000,))
    examples("old", old, [next(i for i in order if old[2][i] == kind and right[0, i]) for kind in kinds])
    # one of the three named correctly, as it is for about one new image in three
    order, right = pick(new, (1000, 0))
    examples("new", new, [next(i for i in order if new[2][i] == kind and right[0, i] == ok)
                          for kind, ok in zip(kinds, (False, True, False))])
    # one image for all six models, each naming it as it does most images: wrong up to 3,000, then right
    order, right = pick(new, SETS)
    usual = np.array([False, False, False, True, True, True])
    examples("every", new, [next(i for i in order if (right[:, i] == usual).all() and contrast(new, i) > 170)])
    out.update(history(args.history, cfg, old, new))

    np.savez_compressed(OUT, **out)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
