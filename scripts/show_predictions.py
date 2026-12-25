"""Look at what a trained network answers: a picture of its predictions, and how far off they are on average.

Works for networks that look for one shape (``single`` and ``heatmap``). Several networks get the same images, one row
each. The images are drawn like the ones the first network was tested on in training (``val`` in its settings).

    python -m scripts.show_predictions runs/<a> runs/<b>
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from PIL import Image, ImageDraw, ImageFont

from data.annotations import ShapeType
from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts.eval_by_size import predict
from scripts.eval_sweep import _load_run

if TYPE_CHECKING:
    from collections.abc import Sequence

ZOOM = 2


def mark(image: torch.Tensor, true: Sequence[float], answer: Sequence[float], name: str, right: bool) -> Image.Image:
    """The image with a white ring at the true center, a yellow cross at the answer, and the name below it."""
    height, width = image.shape[1:]
    pixels = (image.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    picture = Image.new("RGB", (width * ZOOM, height * ZOOM + 28), "white")
    picture.paste(Image.fromarray(pixels).resize((width * ZOOM, height * ZOOM), Image.Resampling.NEAREST))
    draw = ImageDraw.Draw(picture)
    (tx, ty), (ax, ay) = ([v * ZOOM for v in point] for point in (true, answer))
    draw.line((tx, ty, ax, ay), fill="white", width=1)
    for color, thick in (("black", 5), ("white", 2)):
        draw.ellipse((tx - 9, ty - 9, tx + 9, ty + 9), outline=color, width=thick)
    for color, thick in (("black", 6), ("yellow", 2)):
        draw.line((ax - 8, ay, ax + 8, ay), fill=color, width=thick)
        draw.line((ax, ay - 8, ax, ay + 8), fill=color, width=thick)
    miss = ((true[0] - answer[0]) ** 2 + (true[1] - answer[1]) ** 2) ** 0.5
    draw.text((4, height * ZOOM + 3), f"{name.lower()}{'' if right else ' (wrong)'}, {miss:.1f} px off",
              fill="black" if right else "red", font=ImageFont.load_default(size=18))
    return picture


@torch.no_grad()
def answers_of(run_dir: Path, tested_on: DatasetConfig | None, num_images: int, seed: int) -> dict[str, Any]:
    """The images, the true centers and names, and what the network says."""
    model, cfg, defaults, device = _load_run(run_dir)
    if cfg["task"] not in ("single", "heatmap"):
        raise ValueError(f"{run_dir.name} is a {cfg['task']} network, this needs one that looks for a single shape")
    tested_on = tested_on or DatasetConfig.from_dict(cfg["val"])
    loader = build_gpu_loader(tested_on, batch_size=100, num_images=num_images, image_size=defaults.image_size,
                              seed=seed, device=device, reseed_each_epoch=True)
    images, true, answers, shapes, names = [], [], [], [], []
    for batch, labels in loader:
        centers, classes = predict(model, cfg["task"], batch)
        images.append(batch.cpu())
        answers.append(centers.cpu())
        names.append(classes.cpu())
        true.append(torch.tensor([a[0]["center"] for a in labels]) * defaults.image_size[0])
        shapes.append(torch.tensor([a[0]["shape"] for a in labels]))
    return {"tested_on": tested_on, "images": torch.cat(images), "true": torch.cat(true),
            "answers": torch.cat(answers), "shapes": torch.cat(shapes), "names": torch.cat(names)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--show", type=int, default=6, help="how many images to put into the picture")
    p.add_argument("--num-images", type=int, default=1000, help="how many images to measure on")
    p.add_argument("--seed", type=int, default=5, help="another number draws other images")
    p.add_argument("--out", type=Path, default=Path("predictions.png"))
    args = p.parse_args()

    tested_on, rows = None, []
    print(f"{'':44s} {'off on average':>14s} {'left half':>10s} {'right half':>10s} {'shapes right':>13s}")
    for run in args.run_dirs:
        a = answers_of(run, tested_on, max(args.num_images, args.show), args.seed)
        tested_on = a["tested_on"]
        miss, left = (a["true"] - a["answers"]).norm(dim=1), a["true"][:, 0] < a["images"].shape[-1] / 2
        shares = "".join(f" {miss[side].mean().item():7.1f} px" for side in (left, ~left))
        right = (a["names"] == a["shapes"]).float().mean().item()
        print(f"{run.name:44s} {miss.mean().item():11.1f} px{shares} {100 * right:12.1f}%")
        # evenly spread, from the shape furthest to the left to the one furthest to the right
        chosen = a["true"][:, 0].argsort()[torch.linspace(0, len(miss) - 1, args.show).round().long()].tolist()
        rows.append([mark(a["images"][i], a["true"][i].tolist(), a["answers"][i].tolist(),
                          ShapeType(int(a["names"][i])).name, bool(a["names"][i] == a["shapes"][i])) for i in chosen])
    width, height = rows[0][0].size
    picture = Image.new("RGB", (args.show * (width + 8), len(rows) * (height + 8)), "white")
    for r, row in enumerate(rows):
        for c, tile in enumerate(row):
            picture.paste(tile, (c * (width + 8), r * (height + 8)))
    picture.save(args.out)
    print(f"picture: {args.out}  (white ring: the true center, yellow cross: the answer)")


if __name__ == "__main__":
    main()
