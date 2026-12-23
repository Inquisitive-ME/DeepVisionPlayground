"""Save what the average-position network of report 1 does, for keep_the_grid.py.

    python -m animations.export_keep_the_grid --average runs/<--coord-head average run> \\
        --without runs/<the same, trained without normalization> --map runs/<heatmap run> \\
        --dense runs/<--coord-head dense run> --larger runs/<average, trained on shapes up to 240 px> \\
        --second-look runs/<the same with --second-look> \\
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
from models.simple_center_net import seen_from_further_away
from scripts.eval_sweep import _load_run

OUT = Path("docs/reports/data/01_average.npz")
LARGE_SEED = 20270111  # of the report's test images for very large shapes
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


def ask_map(model: Any, pictures: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The map network's output maps, and the peaks it answers with, in px."""
    with torch.no_grad():
        outs = [model(x) for x in as_input(pictures).split(100)]
    return (torch.cat([torch.sigmoid(out.heatmap) for out in outs])[:, 0].numpy(),
            torch.cat([model.decode(out)[0] for out in outs]).numpy().reshape(-1, 2))


def ask_dense(model: Any, pictures: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return torch.cat([model(x)[:, :2] * 256 for x in as_input(pictures).split(100)]).numpy()


def noisy(data: dict[str, Any], average: Any, map_: Any) -> None:
    """The same images clean and with heavy noise: scores, votes and answers."""
    for name, size in (("noise", (64, 96)), ("noise_small", (20, 40))):
        clean, centers, _ = draw(400, seed=31337, shape_size_range=size)
        grain = np.random.default_rng(7).standard_normal(clean.shape, np.float32) * 50  # as the generator does it
        pictures = np.stack([clean, np.clip(clean + grain, 0, 255).astype(np.uint8)])
        found = [look(average, p) for p in pictures]
        maps, peaks = zip(*(ask_map(map_, p) for p in pictures))
        background = covered(clean, centers) == 0
        votes = [(f["weights"] * background).sum(axis=(1, 2)) for f in found]
        off = np.stack([found[1]["answer"], peaks[1]]) - centers
        without_noise = np.linalg.norm(found[0]["answer"] - centers, axis=1)
        i = typical(off, clean, centers, MARKERS)[0]
        at = np.stack(np.meshgrid(np.arange(64), np.arange(64)), axis=-1) * 4
        away = np.linalg.norm(at[None] - centers[:, None, None], axis=-1) > 24 + size[1] / 2
        data |= {
            f"{name}_pictures": pictures[:, i], f"{name}_center": centers[i], f"{name}_background": background[i],
            f"{name}_scores": np.stack([f["scores"][i] for f in found]),
            f"{name}_weights": np.stack([f["weights"][i] for f in found]),
            f"{name}_answers": np.stack([f["answer"][i] for f in found]), f"{name}_map": maps[1][i].astype(np.float16),
            f"{name}_peak": peaks[1][i],
            # over all images, clean and noisy: typical background score, votes off the shape, misses
            f"{name}_background_score": np.array([np.median(f["scores"][background]) for f in found]),
            f"{name}_shape_score": np.array([np.median(f["scores"][covered(clean, centers) > 0.5]) for f in found]),
            f"{name}_votes_off": np.array([v.mean() for v in votes]),
            f"{name}_miss": np.median(np.linalg.norm(off, axis=2), axis=1),
            f"{name}_clean_miss": np.median(without_noise),
            f"{name}_map_away": np.median(np.where(away, maps[1], 0).max(axis=(1, 2)))}
        print(name, "shown", i, "misses", np.linalg.norm(off[:, i], axis=1).round(2), "its votes off the shape",
              [v[i].round(3) for v in votes], *(f"{k} {data[f'{name}_{k}']}" for k in (
                  "background_score", "shape_score", "votes_off", "miss", "map_away")))


def hollow(data: dict[str, Any], average: Any, map_: Any, dense: Any) -> None:
    """The same large shapes filled and hollow: where the votes go, and what is left of the map's peak."""
    filled, centers, _ = draw(400, seed=31337, shape_size_range=(96, 128))
    ringed, _, _ = draw(400, seed=31337, shape_size_range=(96, 128), shape_outline="thick")
    found = look(average, ringed)
    (map_filled, _), (map_ringed, peaks) = ask_map(map_, filled), ask_map(map_, ringed)
    ring = (ringed != ringed[:, :1, :1]).any(axis=-1).reshape(-1, 16, 16, 16, 16).mean(axis=(2, 4))
    place, even = average.head.place.numpy() * 256, ring / ring.sum(axis=(1, 2), keepdims=True)
    middle = np.stack([(even.sum(axis=k) * place).sum(axis=1) for k in (1, 2)], axis=1)
    off = np.stack([found["answer"], peaks, ask_dense(dense, ringed), middle]) - centers
    hole = (ring == 0) & (covered(filled, centers) > 0)
    i = typical(off[:2], filled, centers, MARKERS)[0]
    x, y = np.round(centers / 4).astype(int).T
    data |= {
        "hollow_pictures": np.stack([filled[i], ringed[i]]), "hollow_center": centers[i],
        "hollow_scores": found["scores"][i], "hollow_weights": found["weights"][i], "hollow_answer": found["answer"][i],
        "hollow_maps": np.stack([map_filled[i], map_ringed[i]]).astype(np.float16),
        # over all images: misses of the average, the map, the dense layers, and the middle of a perfectly even ring;
        # the share of the votes on the ring; the typical score in the hole; the map at the center, filled and hollow
        "hollow_miss": np.median(np.linalg.norm(off, axis=2), axis=1),
        "hollow_votes_on": (found["weights"] * (ring > 0)).sum(axis=(1, 2)).mean(),
        "hollow_hole": np.median(found["scores"][hole]),
        "hollow_there": np.array([np.median(m[np.arange(len(m)), y, x]) for m in (map_filled, map_ringed)])}
    print("hollow shown", i, "misses", np.linalg.norm(off[:, i], axis=1).round(2), *(
        f"{k} {data[f'hollow_{k}']}" for k in ("miss", "votes_on", "hole", "there")))


def opening(data: dict[str, Any], average: Any, dense: Any) -> None:
    """Eight filled shapes of all sizes that both networks find, and what the dense layers say about the ring."""
    pictures, centers, _ = draw(600, seed=31337)
    off = np.stack([ask_dense(dense, pictures), look(average, pictures)["answer"]]) - centers
    which = typical(off, pictures, centers, MARKERS)[:8]
    data |= {"filled_pictures": pictures[which], "filled_centers": centers[which],
             "filled_dense": off[0, which] + centers[which], "ring_dense": ask_dense(dense, data["hollow_pictures"])}
    print("filled", which, np.linalg.norm(off[:, which], axis=2).round(2), "dense on the filled and the hollow one",
          np.linalg.norm(data["ring_dense"] - data["hollow_center"], axis=1))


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


def typical_miss(answers: np.ndarray, centers: np.ndarray) -> float:
    return float(np.median(np.linalg.norm(answers - centers, axis=-1)))


def very_large(data: dict[str, Any], average: Any, map_: Any, dense: Any, larger: Any, second: Any) -> None:
    """Shapes far beyond the usual training sizes: as they are, seen from further away, and the two other solutions."""
    table = []
    for size in ((64, 96), (200, 240)):  # the last one stays for what follows
        pictures, centers, _ = draw(2000, seed=LARGE_SEED, shape_size_range=size, largest=0.95)
        away = from_further_away(pictures)
        near, far = look(average, pictures), look(average, away)
        with torch.no_grad():
            looks = [second.both_looks(x) for x in as_input(pictures).split(100)]
        trust, close, distant = (torch.cat(v).numpy() for v in zip(*looks))
        both = trust[:, :1] * close[:, :2] + trust[:, 1:] * distant[:, :2]
        answers = near["answer"], (far["answer"] - 63.75) * 2, look_only(larger, pictures), both * 256
        table.append([typical_miss(a, centers) for a in answers])
        print(size, "as it was, always from further away, trained on larger, second look", np.round(table[-1], 3),
              "trust in the look from further away", np.median(trust[:, 1]))
    off = np.stack(answers[:2]) - centers
    i = typical(off, pictures, centers, MARKERS)[0]
    print("shown", i, np.linalg.norm(off[:, i], axis=1))
    data |= {"huge_picture": pictures[i], "huge_away": away[i], "huge_center": centers[i],
             "huge_weights": np.stack([near["weights"][i], far["weights"][i]]),
             "huge_answers": np.stack([near["answer"][i], far["answer"][i]]), "huge_miss": np.array(table)[1, :2],
             "huge_table": np.array(table)}
    others = [np.stack([f(pictures), (f(away) - 63.75) * 2]) - centers
              for f in (lambda p: ask_map(map_, p)[1], lambda p: ask_dense(dense, p))]
    data["huge_others"] = np.median(np.linalg.norm(others, axis=-1), axis=-1)  # map and dense, as above
    print("map and dense, as they are and from further away", data["huge_others"])
    data |= {f"decide_{k}": v for k, v in decide(second, pictures[i:i + 1]).items()}
    keep: list[list[int]] = []  # filled in by the first look, so that both looks show the same maps
    with torch.no_grad():
        maps = [feature_maps(second.features[0], as_input(p[i:i + 1])[0], keep) for p in (away, pictures)][::-1]
    data |= {f"look_{k}": np.stack([m[k][:4] for m in maps]) for k in maps[0]}
    sides = np.arange(24, 241, 4)
    grown = np.empty((len(sides), 256, 256, 3), np.uint8)
    grown[:] = data["circle_colors"][1]
    for square, side in zip(grown, sides):
        start = (256 - side) // 2
        square[start:start + side, start:start + side] = data["circle_colors"][0]
    found = decide(second, grown)
    data |= {"grow_sides": sides, "grow_trust": found["trust"], "grow_weights": found["weights"].astype(np.float16)}
    print("this image: scores of trust, trust, answers", data["decide_scores"], data["decide_trust"],
          data["decide_answers"], centers[i])


def look_only(model: Any, pictures: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return torch.cat([model(x)[:, :2] * 256 for x in as_input(pictures).split(100)]).numpy()


@torch.no_grad()
def decide(second: Any, pictures: np.ndarray) -> dict[str, np.ndarray]:
    """What the network with a second look sees, close and from further away, and how far it trusts each look."""
    x = as_input(pictures)
    trust, close, distant = second.both_looks(x)
    seen, weights = [], []
    for view in (x, seen_from_further_away(x)):
        features = second.features(view)
        scores = second.head.score(features.unflatten(1, (-1, 16, 16)))[:, 0]
        weights.append(scores.flatten(1).softmax(dim=1).view_as(scores))
        seen.append(second.head.look(features)[1])
    scores = torch.cat([second.trust(q) for q in seen], dim=1)
    assert torch.allclose(scores.softmax(dim=1), trust, atol=1e-5)
    return {"trust": trust.numpy(), "scores": scores.numpy(), "seen": torch.stack(seen, dim=1).numpy(),
            "weights": torch.stack(weights, dim=1).numpy(), "layer": second.trust.weight[0].numpy().copy(),
            "answers": torch.stack([close[:, :2], distant[:, :2]], dim=1).numpy() * 256}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("average", "without", "map", "dense", "larger", "second-look", "steps"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = p.parse_args()
    runs = args.average, args.without, args.map, args.dense, args.larger, args.second_look
    nets: list[Any] = [_load_run(run)[0].cpu().eval() for run in runs]
    average, without, map_, dense, larger, second = nets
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
        "circle_centers": center[None], "circle_colors": np.stack([color, background]),
        "by_hand": covered(circle[None], center[None])[0],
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

    noisy(data, average, map_)
    hollow(data, average, map_, dense)
    opening(data, average, dense)
    very_large(data, average, map_, dense, larger, second)
    learning(data, average, args.steps, np.stack([circle, *pictures[which]]))  # last: this changes the network
    np.savez_compressed(OUT, **data)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
