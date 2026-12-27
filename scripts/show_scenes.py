"""Look at what networks answer that find several shapes: a picture, and how many images are completely correct.

Completely correct means that every shape is found with its center at most 8 px off and the correct category, and that
nothing else is reported. Works for the tasks ``multi`` and ``multi_heatmap``. Several networks get the same images,
one row each, drawn like the ones the first network was tested on in training (``val`` in its settings).

    python -m scripts.show_scenes runs/<a> runs/<b>
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from PIL import Image, ImageDraw, ImageFont

from data.annotations import ShapeType
from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts.eval_multi import match
from scripts.eval_sweep import _load_run

if TYPE_CHECKING:
    from collections.abc import Sequence

CUTOFFS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)  # how sure an answer has to be
MOST_PX = 8.0
ZOOM = 2

Answer = tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # one image: centers in px, how sure, names


def is_right(answer: Answer, centers: torch.Tensor, names: Sequence[int], cutoff: float) -> bool:
    """Every shape found, with the correct name, and nothing else."""
    keep = answer[1] > cutoff
    found = match(answer[0][keep], centers, MOST_PX)
    return len(found) == len(names) and -1 not in found and all(
        names[shape] == int(name) for shape, name in zip(found, answer[2][keep]))


@torch.no_grad()
def answers_of(run_dir: Path, tested_on: DatasetConfig | None, num_images: int, seed: int) -> dict[str, Any]:
    """The images, the true centers and names, and what the network says."""
    loaded, cfg, defaults, device = _load_run(run_dir)
    model: Any = loaded
    if cfg["task"] not in ("multi", "multi_heatmap"):
        raise SystemExit(f"{run_dir.name} is a {cfg['task']} network, this needs one that finds several shapes")
    tested_on = tested_on or DatasetConfig.from_dict(cfg["val"])
    images, centers, names, answers = [], [], [], []
    loader = build_gpu_loader(
        tested_on, batch_size=50, num_images=num_images, image_size=defaults.image_size, seed=seed, device=device)
    for batch, labels in loader:
        out = model.decode(model(batch), max_objects=cfg["max_objects"])
        images.append(batch.cpu())
        answers += list(zip(out.centers_px.cpu(), out.scores.cpu(), out.class_ids.cpu()))
        centers += [torch.tensor([a["center"] for a in one]).reshape(-1, 2) * batch.shape[-1] for one in labels]
        names += [[int(a["shape"]) for a in one] for one in labels]
    return {"tested_on": tested_on, "images": torch.cat(images), "answers": answers, "centers": centers, "names": names,
            "all": list(zip(answers, centers, names))}


def mark(
    image: torch.Tensor, answer: Answer, centers: torch.Tensor, names: Sequence[int], cutoff: float,
) -> Image.Image:
    """White rings at the true centers, yellow crosses with a letter at the answers, and the result below."""
    height, width = image.shape[1:]
    pixels = (image.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    picture = Image.new("RGB", (width * ZOOM, height * ZOOM + 28), "white")
    picture.paste(Image.fromarray(pixels).resize((width * ZOOM, height * ZOOM), Image.Resampling.NEAREST))
    draw, font = ImageDraw.Draw(picture), ImageFont.load_default(size=18)
    for x, y in (centers * ZOOM).tolist():
        for color, thick in (("black", 5), ("white", 2)):
            draw.ellipse((x - 10, y - 10, x + 10, y + 10), outline=color, width=thick)
    keep = answer[1] > cutoff
    for (x, y), name in zip((answer[0][keep] * ZOOM).tolist(), answer[2][keep].tolist()):
        for color, thick in (("black", 6), ("yellow", 2)):
            draw.line((x - 8, y, x + 8, y), fill=color, width=thick)
            draw.line((x, y - 8, x, y + 8), fill=color, width=thick)
        letter = ShapeType(name).name[0]
        draw.text((x + 12, y - 12), letter, fill="yellow", font=font, stroke_width=2, stroke_fill="black")
    right = is_right(answer, centers, names, cutoff)
    result = f"{'completely correct' if right else 'NOT correct'} (shapes: {len(names)}, answers: {int(keep.sum())})"
    draw.text((4, height * ZOOM + 3), result, fill="black" if right else "red", font=font)
    return picture


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--show", type=int, default=5, help="how many images to put into the picture")
    p.add_argument("--num-images", type=int, default=2000, help="how many images to measure on")
    p.add_argument("--seed", type=int, default=5, help="another number draws other images")
    p.add_argument("--out", type=Path, default=Path("scenes.png"))
    args = p.parse_args()

    tested_on, rows, most = None, [], 0
    for run in args.run_dirs:
        other = answers_of(run, tested_on, 500, args.seed + 1000)  # how sure is sure enough? Chosen on other images
        cutoff = max((sum(is_right(z, xy, n, c) for z, xy, n in other["all"]), c) for c in CUTOFFS)[1]
        a = answers_of(run, other["tested_on"], args.num_images, args.seed)
        tested_on = a["tested_on"]
        right = [is_right(z, xy, n, cutoff) for z, xy, n in a["all"]]
        if not most:
            most = max(map(len, a["names"]))
            print(f"{'completely correct images':44s} {'all':>7s}"
                  + "".join(f"{f'with {n}':>9s}" for n in range(1, most + 1)))
        shares = [[r for r, names in zip(right, a["names"]) if len(names) == n] for n in range(1, most + 1)]
        print(f"{run.name:44s} {100 * sum(right) / len(right):6.1f}%"
              + "".join(f"{100 * sum(s) / max(len(s), 1):8.1f}%" for s in shares))
        # one image with each number of shapes, from the most to the fewest
        by_number = {n: [i for i, names in enumerate(a["names"]) if len(names) == n] for n in range(1, most + 1)}
        chosen = [by_number[most - k % most][k // most] for k in range(args.show)]
        rows.append([mark(a["images"][i], a["answers"][i], a["centers"][i], a["names"][i], cutoff) for i in chosen])
    width, height = rows[0][0].size
    picture = Image.new("RGB", (args.show * (width + 8), len(rows) * (height + 8)), "white")
    for r, row in enumerate(rows):
        for c, tile in enumerate(row):
            picture.paste(tile, (c * (width + 8), r * (height + 8)))
    picture.save(args.out)
    print(f"picture: {args.out}  (white rings: the true centers, yellow crosses: the answers, R, C or T: the shape)")


if __name__ == "__main__":
    main()
