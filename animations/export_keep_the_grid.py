"""Save what the average-position network of report 1 does, for keep_the_grid.py.

    python -m animations.export_keep_the_grid --average runs/<--coord-head average run> \\
        --without runs/<the same, trained without normalization> --map runs/<heatmap run> \\
        --steps runs/<the average run>/steps

``--steps`` is a folder with the network's weights along the way, named after the number of training steps:
00000.pth, 00001.pth and so on. Run ``export_coordinates_vs_map`` first: the circle that both videos follow is
in its file.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from animations.export_activations import feature_maps, to_uint8
from animations.export_coordinates_vs_map import OUT as FOLLOWED
from animations.export_coordinates_vs_map import typical
from data.annotations import ShapeType
from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts.eval_sweep import _load_run

OUT = Path("docs/reports/data/01_average.npz")
SEED = 99  # these images are shown, or counted for the video; the report's scores come from others
MARKERS = np.array([(255, 216, 77), (255, 255, 255), (217, 95, 181)])  # what is drawn over them
SIDES = np.arange(96, 241, 4)  # of a square that grows past half of the picture
STAGES = (0, 1, 2, 3, 5, 8, 12, 20, 40, 100, 300, 1000, 15000)  # training steps
KINDS = (ShapeType.RECTANGLE, ShapeType.CIRCLE, ShapeType.TRIANGLE)


def as_input(pictures: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(pictures).permute(0, 3, 1, 2).float() / 255


@torch.no_grad()
def look(model: Any, pictures: np.ndarray) -> dict[str, np.ndarray]:
    """The network's scores, their shares, and its answer in px."""
    found = []
    for x in as_input(pictures).split(100):
        scores = model.head.score(model.features(x).unflatten(1, (-1, 16, 16)))[:, 0]
        found.append((scores, scores.flatten(1).softmax(dim=1).view_as(scores), model(x)[:, :2] * 256))
    return dict(zip(("scores", "weights", "answer"), (torch.cat(v).numpy() for v in zip(*found))))


def draw(count: int, seed: int = SEED, **options: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generated images with one shape: the pictures, the centers in px, and the kinds of shape."""
    config = DatasetConfig.default_for_task("single").merged(options)
    batches = list(build_gpu_loader(config, batch_size=100, num_images=count, image_size=(256, 256), seed=seed,
                                    device=torch.device("cpu")))
    anns = [a[0] for _, batch in batches for a in batch]
    return (to_uint8(torch.cat([x for x, _ in batches])), np.array([a["center"] for a in anns]) * 256,
            np.array([a["shape"] for a in anns]))


def covered(pictures: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """How much of each of the 16x16 squares the shape covers, in plain images."""
    at = centers.astype(int)
    colors = pictures[np.arange(len(at)), at[:, 1], at[:, 0]]
    return (pictures == colors[:, None, None]).all(axis=-1).reshape(-1, 16, 16, 16, 16).mean(axis=(2, 4))


def push(model: Any, pictures: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """How the error (plain distance, in cells of 4 px) pushes the score of every cell; up is positive."""
    x, pushes = as_input(pictures), []
    for i in range(0, len(x), 100):
        scores = model.head.score(model.features(x[i:i + 100]).unflatten(1, (-1, 16, 16)))[:, 0]
        scores.retain_grad()
        shares = scores.flatten(1).softmax(dim=1).view_as(scores)
        places = model.head.place * 256
        answer = torch.stack([(shares.sum(dim=k) * places).sum(dim=1) for k in (1, 2)], dim=1)
        ((answer - torch.from_numpy(centers[i:i + 100]).float()) / 4).abs().mean(dim=1).sum().backward()
        pushes.append(-scores.grad)
    return torch.cat(pushes).numpy()


def learning(data: dict[str, Any], model: Any, steps: Path, shown: np.ndarray) -> None:
    """The network along the way: on the images shown, and over 300 others."""
    pictures, centers, _ = draw(300)
    on = covered(pictures, centers) > 0
    stages = [s for s in STAGES if (steps / f"{s:05d}.pth").exists()]
    seen, others = [], []
    for step in stages:
        model.load_state_dict(torch.load(steps / f"{step:05d}.pth", map_location="cpu"))
        if step == 0:
            pushed, middles, _ = draw(400, seed=5)
            cover, pushes = covered(pushed, middles), push(model, pushed, middles)
            data |= {"push_circle": push(model, shown[:1], data["circle_centers"])[0], "push_pictures": pushed[:10],
                     "push_centers": middles[:10], "push_first": pushes[:10],
                     "pushed_up": np.array([(pushes[cover > 0.5] > 0).mean(), (pushes[cover == 0] > 0).mean()])}
        seen.append(look(model, shown))
        found = look(model, pictures)
        others.append(((found["weights"] * on).sum(axis=(1, 2)).mean(),
                       np.median(np.linalg.norm(found["answer"] - centers, axis=1))))
    data |= {"stages": np.array(stages), "stage_weights": np.stack([s["weights"] for s in seen]).astype(np.float16),
             "stage_answer": np.stack([s["answer"] for s in seen]), "stage_on_shape": np.array(others)[:, 0],
             "stage_miss": np.array(others)[:, 1]}
    print("pushed up: on the shape, background", data["pushed_up"])
    for row in zip(stages, data["stage_on_shape"].round(3), data["stage_miss"].round(2)):
        print("step, share on the shape, typical miss:", *row)


def strange(data: dict[str, Any], average: Any, map_: Any) -> None:
    """A texture that neither network was trained on: the votes that fall far from the shape, and the map's peak."""
    pictures, centers, _ = draw(400, seed=31337, shape_size_range=(40, 96), background="texture")
    found = look(average, pictures)
    with torch.no_grad():
        outs = [map_(x) for x in as_input(pictures).split(100)]
    peaks = torch.cat([map_.decode(out)[0] for out in outs]).numpy().reshape(-1, 2)
    maps = torch.cat([torch.sigmoid(out.heatmap) for out in outs])[:, 0].numpy()
    place = average.head.place.numpy() * 256
    # beyond the corner of the largest shape
    far = np.maximum(abs(place[None, None, :] - centers[:, 0, None, None]),
                     abs(place[None, :, None] - centers[:, 1, None, None])) > 72
    near = np.where(far, 0, found["weights"])
    near /= near.sum(axis=(1, 2), keepdims=True)
    kept = np.stack([(near.sum(axis=1) * place).sum(axis=1), (near.sum(axis=2) * place).sum(axis=1)], axis=1)
    off = np.stack([found["answer"], kept, peaks]) - centers
    misses = np.linalg.norm(off, axis=-1)
    astray = (found["weights"] * far).sum(axis=(1, 2))
    print("texture: average, average without far votes, map", np.median(misses, axis=1), "far votes", astray.mean())
    i = typical(off, pictures, centers, MARKERS)[0]
    print("shown", i, misses[:, i], "far votes", astray[i])
    data |= {"strange_picture": pictures[i], "strange_center": centers[i], "strange_weights": found["weights"][i],
             "strange_far": far[i], "strange_answer": found["answer"][i], "strange_kept": kept[i],
             "strange_map": maps[i].astype(np.float16), "strange_peak": peaks[i]}


def from_further_away(pictures: np.ndarray) -> np.ndarray:
    """The pictures at half their size, in the middle of a canvas in the background color. A point at c in the
    picture is at c / 2 + 63.75 on the canvas, because positions count from the middle of the first pixel."""
    out = np.empty_like(pictures)
    small = pictures.reshape(len(pictures), 128, 2, 128, 2, 3).mean(axis=(2, 4)).round()
    for canvas, picture, half in zip(out, pictures, small):
        border = np.concatenate([picture[0], picture[-1], picture[:, 0], picture[:, -1]])
        colors, counts = np.unique(border, axis=0, return_counts=True)
        canvas[:] = colors[counts.argmax()]
        canvas[64:192, 64:192] = half
    return out


def very_large(data: dict[str, Any], average: Any) -> None:
    """Shapes far beyond the training sizes, as they are and seen from further away."""
    pictures, centers, _ = draw(600, seed=4711, shape_size_range=(200, 240), largest=0.95)
    away = from_further_away(pictures)
    near, far = look(average, pictures), look(average, away)
    off = np.stack([near["answer"], (far["answer"] - 63.75) * 2]) - centers
    misses = np.linalg.norm(off, axis=-1)
    i = typical(off, pictures, centers, MARKERS)[0]
    print("very large shapes: as they are, from further away: typical", np.median(misses, axis=1), "mean",
          misses.mean(axis=1), "worst", misses.max(axis=1), "shown", i, misses[:, i])
    data |= {"huge_picture": pictures[i], "huge_away": away[i], "huge_center": centers[i],
             "huge_weights": np.stack([near["weights"][i], far["weights"][i]]),
             "huge_answers": np.stack([near["answer"][i], far["answer"][i]]), "huge_miss": np.median(misses, axis=1)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("average", "without", "map", "steps"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = p.parse_args()
    nets: list[Any] = [_load_run(run)[0].cpu().eval() for run in (args.average, args.without, args.map)]
    average, without, map_ = nets
    followed = np.load(FOLLOWED)
    circle, center = followed["image"], followed["center"]
    color, background = circle[int(center[1]), int(center[0])], circle[0, 0]
    head = average.head
    data: dict[str, Any] = {
        "places": (head.place * 256).numpy(),  # what each column, and each row, counts for, in px
        # parameters of the shrinking steps, of the filter that scores the cells, and of the whole network
        "sizes": np.array([sum(q.numel() for q in part.parameters())
                           for part in (average.features, head.score, average)]),
        # copies, because learning() loads other weights into this network
        "filter": head.score.weight.detach().flatten().numpy().copy(),
        "filter_plus": head.score.bias.detach().numpy().copy(),
        "circle_centers": center[None], "by_hand": covered(circle[None], center[None])[0],
    }
    x = as_input(circle[None])
    with torch.no_grad():
        data["features"] = average.features(x)[0].view(-1, 16, 16).numpy().astype(np.float32)
        data |= {f"average_{k}": v for k, v in feature_maps(average.features[0], x[0], []).items()}
    data |= {f"circle_{k}": v[0] for k, v in look(average, circle[None]).items()}
    print("circle", data["circle_answer"], center)

    # one large shape of each kind: typical for both networks, among those that are easy to see
    pictures, centers, kinds = draw(600, shape_size_range=(96, 128))
    found = {"with": look(average, pictures), "without": look(without, pictures)}
    off = np.stack([f["answer"] for f in found.values()]) - centers
    misses = np.linalg.norm(off, axis=-1)
    order = typical(off, pictures, centers, MARKERS)
    which = [next(i for i in order if kinds[i] == kind.value) for kind in KINDS]
    data |= {"large_pictures": pictures[which], "large_centers": centers[which],
             "large_miss": np.median(misses, axis=1)}
    for name, f in found.items():
        data |= {f"large_{name}_{k}": v[which] for k, v in f.items()}
    print("large", which, misses[:, which].round(3), "typical", data["large_miss"])

    # the large circle again, with its two colors swapped
    big, (cx, cy) = pictures[which[1]], centers[which[1]].astype(int)
    shape = (big == big[cy, cx]).all(axis=-1)
    outside = big[~shape][0]
    swapped = np.stack([big, np.where(shape[..., None], outside, big[cy, cx]).astype(np.uint8)])
    data |= {"swap_pictures": swapped, "swap_with": look(average, swapped)["scores"],
             "swap_without": look(without, swapped)["scores"]}

    # a square in the middle that grows past half of the picture, in the colors of the circle
    squares = np.empty((len(SIDES), 256, 256, 3), np.uint8)
    squares[:] = background
    for square, side in zip(squares, SIDES):
        start = (256 - side) // 2
        square[start:start + side, start:start + side] = color
    data |= {"half_sides": SIDES, "half_weights": look(average, squares)["weights"].astype(np.float16)}

    strange(data, average, map_)
    very_large(data, average)
    learning(data, average, args.steps, np.stack([circle, *pictures[which]]))  # last: this changes the network
    np.savez_compressed(OUT, **data)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
