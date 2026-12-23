"""Save what the three kinds of networks answer when the pictures get worse, for one_network.py.

    python -m animations.export_one_network --clean runs/<dense> runs/<average> runs/<map> \\
        --rough runs/<the same three, trained on noise and textures> --every runs/<all trainings of all three>

The typical misses that the video quotes are not from here, but from the report's own scores.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from animations.export_coordinates_vs_map import typical
from animations.export_keep_the_grid import as_input, ask_dense, ask_map, covered, draw, look, typical_miss
from animations.rough import GRAY, with_noise, with_texture
from scripts.eval_by_size import SIZES
from scripts.eval_sweep import _load_run

OUT = Path("docs/reports/data/01_worse_pictures.npz")
CALLED = Path("docs/reports/data/01_hollow_names.json")
SEED, COUNT = 31337, 400  # images that are shown, or counted for the video; the report's scores come from others
NAMES = "dense", "average", "map"
STEPS = np.arange(0, 51, 2)  # strengths of the noise
# drawn over the pictures: the colors of the networks, and the true center
MARKERS = np.array([(255, 216, 77), (217, 95, 181), (244, 114, 48), (255, 255, 255)])
GRAY_RANGE = [[GRAY, GRAY]] * 3
Nets = dict[str, list[Any]]


def ask(name: str, model: Any, pictures: np.ndarray) -> np.ndarray:
    """Where a network says the center is, in px."""
    return ask_map(model, pictures)[1] if name == "map" else ask_dense(model, pictures)


def ask_all(nets: Nets, pictures: np.ndarray) -> np.ndarray:
    """The answers of all six: (training, network, picture, 2)."""
    return np.stack([[ask(n, model, pictures) for n, model in zip(NAMES, kind)] for kind in nets.values()])


@torch.no_grad()
def names_of(name: str, model: Any, pictures: np.ndarray) -> np.ndarray:
    parts = [model.decode(model(x))[1] if name == "map" else model(x)[:, 2:].argmax(dim=1)
             for x in as_input(pictures).split(100)]
    return torch.cat(parts).numpy().reshape(-1)


def every(change: Any, pictures: np.ndarray, *more: Any) -> np.ndarray:
    return np.stack([change(p, i, *more) for i, p in enumerate(pictures)])


def ramp(data: dict[str, Any], nets: Nets, name: str, size: tuple[int, int]) -> None:
    """One picture under more and more of the same noise, and what all six networks answer."""
    clean, centers, _ = draw(COUNT, seed=SEED, shape_size_range=size)
    worst = every(with_noise, clean, float(STEPS[-1]))
    off = (ask_all(nets, worst) - centers).reshape(6, COUNT, 2)
    i = typical(off, clean, centers, MARKERS)[0]
    answers = ask_all(nets, np.stack([with_noise(clean[i], i, float(s)) for s in STEPS]))
    data |= {f"{name}_picture": clean[i], f"{name}_which": np.array(i), f"{name}_center": centers[i],
             f"{name}_answers": answers}
    print(name, "shown", i, "typical with the strongest noise, never saw it and trained on it",
          np.median(np.linalg.norm(off, axis=2), axis=1).round(2))
    far = np.linalg.norm(answers - centers[i], axis=3)
    print("  this picture, noise 0, 24 and 50", far[:, :, [0, 12, 25]].round(2).tolist())
    # how the two averages score this picture and all others, clean and with the strongest noise
    cover = covered(clean, centers)
    for kind, models in nets.items():
        found = [look(models[1], p) for p in (clean, worst)]
        data |= {f"{name}_{kind}_scores": np.stack([f["scores"][i] for f in found]),
                 f"{name}_{kind}_weights": np.stack([f["weights"][i] for f in found]),
                 f"{name}_{kind}_background": np.array([np.median(f["scores"][cover == 0]) for f in found]),
                 f"{name}_{kind}_shape": np.array([np.median(f["scores"][cover > 0.5]) for f in found]),
                 f"{name}_{kind}_votes_off": np.array([(f["weights"] * (cover == 0)).sum(axis=(1, 2)).mean()
                                                       for f in found])}
        print("  average,", kind, {k: data[f"{name}_{kind}_{k}"].round(3).tolist() for k in
                                   ("background", "shape", "votes_off")})
    data[f"{name}_map"] = ask_map(nets["clean"][2], worst[i:i + 1])[0][0].astype(np.float16)
    # the whole list that the dense layers get for this picture, as 128 lines, clean and with the strongest noise
    with torch.no_grad():
        lists = nets["clean"][0].features(as_input(np.stack([clean[i], worst[i]]))).reshape(2, 128, 256).numpy()
    data[f"{name}_lists"] = lists.astype(np.float16)


def textured(data: dict[str, Any], nets: Nets) -> None:
    """A shape in front of a texture."""
    plain, centers, _ = draw(COUNT, seed=SEED, shape_size_range=(64, 96), background_color_range=GRAY_RANGE)
    answers = ask_all(nets, every(with_texture, plain))
    off = np.linalg.norm(answers - centers, axis=3).reshape(6, COUNT)
    # without the pink of the average, which is too close to the gray that the texture replaces
    i = typical((answers - centers).reshape(6, COUNT, 2), plain, centers, MARKERS[[0, 2, 3]])[0]
    data |= {"texture_picture": plain[i], "texture_which": np.array(i), "texture_center": centers[i],
             "texture_answers": answers[:, :, i]}
    print("texture shown", i, off[:, i].round(2), "typical", np.median(off, axis=1).round(2))


def hollow(data: dict[str, Any], nets: Nets) -> None:
    """Hollow shapes, which none of the networks was trained on: places and names."""
    filled, centers, kinds = draw(COUNT, seed=SEED, shape_size_range=(64, 96))
    ringed, _, _ = draw(COUNT, seed=SEED, shape_size_range=(64, 96), shape_outline="thick")
    answers = ask_all(nets, ringed)
    names = np.stack([[names_of(n, model, ringed) for n, model in zip(NAMES, kind)] for kind in nets.values()])
    order = typical((answers - centers).reshape(6, COUNT, 2), filled, centers, MARKERS)
    which = [i for k in range(3) for i in [j for j in order if kinds[j] == k][:2]]
    data |= {"hollow_pictures": ringed[which], "hollow_centers": centers[which], "hollow_kinds": kinds[which],
             "hollow_answers": answers[:, :, which], "hollow_names": names[:, :, which],
             # how often each network says rectangle, circle, triangle
             "hollow_says": np.stack([[np.bincount(n, minlength=3) / COUNT for n in kind] for kind in names]),
             "hollow_right": (names == kinds).mean(axis=2)}
    ring = (ringed != ringed[:, :1, :1]).any(axis=-1).reshape(-1, 16, 16, 16, 16).any(axis=(2, 4))
    data["hollow_votes_on"] = np.array([(look(kind[1], ringed)["weights"] * ring).sum(axis=(1, 2)).mean()
                                        for kind in nets.values()])
    print("votes of the averages on cells with some outline", data["hollow_votes_on"].round(3))
    for k, kind in enumerate(nets):
        for j, n in enumerate(NAMES):
            print("hollow,", kind, n, "typical", round(typical_miss(answers[k, j], centers), 2), "names right",
                  data["hollow_right"][k, j].round(2), "says", data["hollow_says"][k, j])


def called(runs: list[Path]) -> None:
    """What every training calls hollow shapes of all sizes: the shares of rectangle, circle and triangle."""
    pictures = {f"{a}-{b}": draw(COUNT, seed=SEED, shape_size_range=(a, b), shape_outline="thick") for a, b in SIZES}
    rows = []
    for run in runs:
        model, cfg, *_ = _load_run(run)
        kind = "map" if cfg["task"] == "heatmap" else cfg.get("coord_head") or "dense"
        by_size = {}
        for size, (ringed, _, kinds) in pictures.items():
            names = names_of(kind, model.cpu().eval(), ringed)
            by_size[size] = {"says": (np.bincount(names, minlength=3) / COUNT).round(4).tolist(),
                             "right": round(float((names == kinds).mean()), 4)}
        rows.append({"run": run.name, "network": kind, "by_size": by_size})
        print(run.name, kind, {k: v["says"][2] for k, v in by_size.items()}, "say triangle")
    CALLED.write_text(json.dumps(rows, indent=1) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("clean", "rough"):
        p.add_argument(f"--{name}", type=Path, nargs=3, required=True, metavar=NAMES)
    p.add_argument("--every", type=Path, nargs="+", required=True)
    args = p.parse_args()
    nets = {kind: [_load_run(run)[0].cpu().eval() for run in getattr(args, kind)] for kind in ("clean", "rough")}
    data: dict[str, Any] = {"strengths": STEPS}
    ramp(data, nets, "small", (20, 40))
    ramp(data, nets, "normal", (64, 96))
    textured(data, nets)
    hollow(data, nets)
    # pictures like those of the second training: noise on all of them, a texture on half of them
    for name, options in (("solid", {}), ("gray", {"background_color_range": GRAY_RANGE})):
        data[f"training_{name}"] = draw(100, seed=12, **options)[0][:4]
    called(args.every)
    np.savez_compressed(OUT, **data)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
