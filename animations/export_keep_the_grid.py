"""Save what the average-position network of report 1 does, and a map network next to it, for keep_the_grid.py.

    python -m animations.export_keep_the_grid --average runs/<--coord-head average run> \\
        --several runs/<multi_heatmap run>

Run ``export_coordinates_vs_map`` first: the image that both videos follow is in its file.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

from animations.export_activations import to_uint8
from animations.export_coordinates_vs_map import OUT as FOLLOWED
from animations.export_coordinates_vs_map import typical
from data.annotations import ShapeType
from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts.eval_sweep import _load_run

OUT = Path("docs/reports/data/01_average.npz")
SEED = 99  # these images are only shown, never scored
MARKERS = np.array([(255, 216, 77), (255, 255, 255), (244, 114, 48)])  # what is drawn over them
SIDES = np.arange(96, 241, 4)  # of a square that grows past half of the picture


class Average:
    """The network, with its scores and weights in reach."""

    def __init__(self, run: Path) -> None:
        self.model: Any = _load_run(run)[0].cpu().eval()

    @torch.no_grad()
    def look(self, pictures: np.ndarray) -> dict[str, np.ndarray]:
        x = torch.from_numpy(pictures).permute(0, 3, 1, 2).float() / 255
        head, found = self.model.head, []
        for batch in x.split(100):
            scores = head.score(self.model.features(batch).unflatten(1, (-1, head.grid, head.grid)))[:, 0]
            weights = scores.flatten(1).softmax(dim=1).view_as(scores)
            found.append((scores, weights, self.model(batch)[:, :2] * 256))
        return dict(zip(("scores", "weights", "answer"), (torch.cat(v).numpy() for v in zip(*found))))


def draw(count: int, **options: Any) -> tuple[np.ndarray, list[Any]]:
    config = DatasetConfig.default_for_task("single").merged(options)
    batches = list(build_gpu_loader(config, batch_size=100, num_images=count, image_size=(256, 256), seed=SEED,
                                    device=torch.device("cpu")))
    return to_uint8(torch.cat([x for x, _ in batches])), [a for _, anns in batches for a in anns]


def painted(shape: np.ndarray, color: np.ndarray, background: np.ndarray) -> np.ndarray:
    return np.where(shape[..., None], color, background).astype(np.uint8)


def cup() -> np.ndarray:
    """A cup with a handle, which no network here was trained on."""
    image = Image.new("L", (256, 256))
    pen = ImageDraw.Draw(image)
    pen.ellipse([120, 95, 205, 175], fill=1)
    pen.ellipse([138, 113, 187, 157], fill=0)
    pen.rectangle([60, 75, 150, 195], fill=1)
    return np.asarray(image) > 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--average", type=Path, required=True)
    p.add_argument("--several", type=Path, required=True, help="A map network trained on several shapes per image")
    args = p.parse_args()
    net, followed = Average(args.average), np.load(FOLLOWED)
    image, center = followed["image"], followed["center"]
    color, background = image[int(center[1]), int(center[0])], image[0, 0]
    parts = net.model.features, net.model.head.score, net.model
    data: dict[str, Any] = {
        "places": (net.model.head.place * 256).numpy(),  # what each column, and each row, counts for, in px
        # parameters of the shrinking steps, of the filter that scores the cells, and of the whole network
        "sizes": np.array([sum(q.numel() for q in part.parameters()) for part in parts]),
    }

    def keep(name: str, pictures: np.ndarray, **more: Any) -> dict[str, np.ndarray]:
        found = net.look(pictures)
        data.update({f"{name}_{k}": np.asarray(v) for k, v in {"pictures": pictures, **found, **more}.items()})
        return found

    found = keep("circle", image[None], centers=center[None])
    print("circle", found["answer"], center)

    # one large shape of each kind: the most typical miss among those that are easy to see
    pictures, anns = draw(600, shape_size_range=(96, 128))
    centers = np.array([a[0]["center"] for a in anns]) * 256
    order = typical((net.look(pictures)["answer"] - centers)[None], pictures, centers, MARKERS)
    which = [next(i for i in order if anns[i][0]["shape"] == kind.value)
             for kind in (ShapeType.RECTANGLE, ShapeType.CIRCLE, ShapeType.TRIANGLE)]
    found = keep("large", pictures[which], centers=centers[which])
    print("large", which, np.linalg.norm(found["answer"] - centers[which], axis=1).round(3))

    # the large circle again, with its two colors swapped
    big, (x, y) = pictures[which[1]], centers[which[1]].astype(int)
    shape = (big == big[y, x]).all(axis=-1)
    outside = big[~shape][0]
    found = keep("swap", np.stack([painted(shape, big[y, x], outside), painted(shape, outside, big[y, x])]))
    print("swap", found["answer"].round(2), "true", centers[which[1]])

    # a square in the middle that grows past half of the picture, in the colors of the followed image
    squares = np.zeros((len(SIDES), 256, 256), bool)
    for square, side in zip(squares, SIDES):
        start = (256 - side) // 2
        square[start:start + side, start:start + side] = True
    found = net.look(np.stack([painted(square, color, background) for square in squares]))
    data |= {"half_sides": SIDES, "half_weights": found["weights"].astype(np.float16), "half_answer": found["answer"]}
    on = [w[q.reshape(16, 16, 16, 16).mean(axis=(1, 3)) > 0.5].sum() for w, q in zip(found["weights"], squares)]
    print("half", [(int(s), round(100 * s * s / 65536), round(float(v), 2)) for s, v in zip(SIDES, on)][::3])

    handle = cup()
    rows, cols = np.nonzero(handle)
    found = keep("cup", painted(handle, color, background)[None], mass=[cols.mean() + 0.5, rows.mean() + 0.5],
                 body=[(60 + 151) / 2, (75 + 196) / 2])  # its center of mass, and the middle of the cup without handle
    print("cup", found["answer"], data["cup_mass"], data["cup_body"])

    # two shapes: the average's answer as far between them as it usually is, and the map network's miss typical too,
    # among the images where the answer is clearly on neither shape
    pictures, anns = draw(1000, shape_size_range=(40, 90), num_shapes_range=(2, 2), max_overlap=0.0,
                          rotate_shapes=False)
    pairs = np.array([[q["center"] for q in a] for a in anns]) * 256
    several: Any = _load_run(args.several)[0].cpu().eval()
    with torch.no_grad():
        outs = [several(x) for x in (torch.from_numpy(pictures).permute(0, 3, 1, 2).float() / 255).split(100)]
        peaks = torch.cat([several.decode(out, 2).centers_px for out in outs]).numpy()
        maps = torch.cat([torch.sigmoid(out.heatmap) for out in outs])[:, 0].numpy()
    answers = net.look(pictures)["answer"]
    empty = np.array([np.linalg.norm(np.argwhere((p != p[0, 0]).any(axis=-1))[:, ::-1] + 0.5 - a, axis=1).min()
                      for p, a in zip(pictures, answers)])  # px from the answer to the nearest shape
    far = np.linalg.norm(answers[:, None] - pairs, axis=2)
    between = far.min(axis=1) / np.linalg.norm(pairs[:, 0] - pairs[:, 1], axis=1)
    miss = np.linalg.norm(peaks[:, :, None] - pairs[:, None], axis=3).min(axis=2).mean(axis=1)
    colors = np.array([[q["color"] for q in a] for a in anns], float)
    ground = pictures[:, 0, 0].astype(float)
    clear = np.minimum(np.linalg.norm(colors - ground[:, None], axis=2).min(axis=1),
                       np.linalg.norm(colors[:, :, None] - MARKERS, axis=3).min(axis=(1, 2)))
    unusual = abs(np.log(between / np.median(between))) + abs(np.log(miss / np.median(miss)))
    good = (clear > 130) & (empty > 15)
    best = int(np.where(good, unusual, np.inf).argmin())
    found = keep("two", pictures[best:best + 1], centers=pairs[best], map=maps[best].astype(np.float16),
                 peaks=peaks[best])
    print("two", best, "answer", found["answer"], "centers", pairs[best], "peaks", peaks[best])
    print("between", between[best], "median", np.median(between), "chosen from", good.sum(),
          "px to a shape", empty[best], "on neither", (empty > 0.8).mean())

    np.savez_compressed(OUT, **data)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
