"""What a few diverse images among many similar ones are worth.

    python -m scripts.similar_images --diverse 3000 --similar 97000
    python -m scripts.similar_images --diverse 1000 --similar 99000 --times-as-often 10 --lr 1e-2
    python -m scripts.similar_images --diverse 0 --similar 100000 --any-hue

In a *diverse* image, shape and background have random colors. In a *similar* one, the color gives the shape away:
reddish rectangles, greenish circles, bluish triangles. The averaging network of report 1 trains on both together, for
the same number of steps whatever the size of the set, and is scored on new images with random colors.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from data.annotations import ShapeType
from data.dataset_config import DatasetConfig, build_gpu_loader
from models.encoders import EncodeType
from models.simple_center_net import SimpleCenterNet
from models.types import ModelType
from utils.coord_loss import coord_loss

SIZE = (256, 256)
BATCH = 100
DIVERSE: dict[str, Any] = {}
SIMILAR: dict[str, Any] = {"color_tells_shape": 1.0}
STRONG, WEAK = (170, 255), (0, 85)
RARE = {  # both are missing among the similar images
    "blue rectangles": {"shape_types": ["RECTANGLE"], "shape_color_range": (WEAK, WEAK, STRONG)},
    "red circles": {"shape_types": ["CIRCLE"], "shape_color_range": (STRONG, WEAK, WEAK)},
}
Images = tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # as bytes, centers from 0 to 1, shapes


def draw(count: int, settings: dict[str, Any], seed: int, device: torch.device, into: torch.Tensor | None = None,
         ) -> Images:
    """The images stay in the computer's memory: 100,000 of them take 20 GB."""
    images = torch.empty(count, 3, *SIZE, dtype=torch.uint8) if into is None else into
    centers, shapes = [], []
    if count:
        config = DatasetConfig.default_for_task("single").merged(settings)
        loader = build_gpu_loader(config, batch_size=min(500, count), num_images=count, image_size=SIZE, seed=seed,
                                  device=device)
        at = 0
        for batch, labels in loader:
            batch = batch[:count - at]
            images[at:at + len(batch)] = (batch * 255).round().byte().cpu()
            at += len(batch)
            centers += [a[0]["center"] for a in labels[:len(batch)]]
            shapes += [int(a[0]["shape"]) for a in labels[:len(batch)]]
    return images, torch.tensor(centers, device=device).view(-1, 2), torch.tensor(shapes, device=device).long()


def any_hue(images: torch.Tensor) -> torch.Tensor:
    """Turn the color wheel of every image by a random amount. Brightness and saturation stay."""
    high, low = images.amax(1), images.amin(1)
    spread = high - low
    r, g, b = images.unbind(1)
    d = spread.clamp_min(1e-6)
    hue = torch.where(high == r, (g - b) / d, torch.where(high == g, 2 + (b - r) / d, 4 + (r - g) / d))
    hue = hue + 6 * torch.rand(len(images), 1, 1, device=images.device)
    k = torch.stack([(n + hue) % 6 for n in (5, 3, 1)], 1)
    return high[:, None] - spread[:, None] * torch.minimum(k, 4 - k).clamp(0, 1)


class Rounds:
    """Gives out numbers from ``first`` to ``first + count - 1``, all of them once in a new order, then again."""

    def __init__(self, first: int, count: int, device: torch.device) -> None:
        self.first, self.count, self.device = first, count, device
        self.left = torch.empty(0, dtype=torch.long, device=device)

    def take(self, n: int) -> torch.Tensor:
        while len(self.left) < n:
            again = self.first + torch.randperm(self.count, device=self.device)
            self.left = torch.cat([self.left, again])
        out, self.left = self.left[:n], self.left[n:]
        return out


def train(diverse: int, similar: int, times: float, hue: bool, steps: int, seed: int, device: torch.device,
          lr: float = 1e-3) -> SimpleCenterNet:
    images = torch.empty(diverse + similar, 3, *SIZE, dtype=torch.uint8)
    parts = (draw(diverse, DIVERSE, 1000 * seed + 1, device, images[:diverse]),
             draw(similar, SIMILAR, 1000 * seed + 18, device, images[diverse:]))
    centers, shapes = (torch.cat(p) for p in list(zip(*parts))[1:])
    torch.manual_seed(seed)
    model = SimpleCenterNet(len(ShapeType), EncodeType.simple_gn, ModelType.center_localization_and_class_id,
                            coord_head="average").to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    share = diverse * times / (diverse * times + similar)  # of every batch, on average
    from_diverse = torch.binomial(torch.full((steps,), float(BATCH)), torch.full((steps,), share)).long().tolist()
    pick_diverse, pick_similar = Rounds(0, diverse, device), Rounds(diverse, similar, device)
    for n in from_diverse:
        i = torch.cat([pick_diverse.take(n), pick_similar.take(BATCH - n)])
        batch = images[i.cpu()].to(device).float() / 255
        out = model(any_hue(batch) if hue else batch)
        loss = coord_loss("l1", out[:, :2], centers[i], SIZE) + F.cross_entropy(out[:, 2:], shapes[i])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return model


@torch.no_grad()
def score(model: SimpleCenterNet, device: torch.device, num_images: int = 3000) -> dict[str, float]:
    model.eval()
    found = {}
    for k, (name, settings) in enumerate({"all": DIVERSE, **RARE}.items()):
        images, centers, shapes = draw(num_images if name == "all" else num_images // 10, settings, 990001 + k, device)
        out = torch.cat([model(b.to(device).float() / 255) for b in images.split(500)])
        found[name] = round((out[:, 2:].argmax(1) == shapes).float().mean().item(), 4)
        if name == "all":
            found["mean_px"] = round(((out[:, :2] - centers) * SIZE[0]).norm(dim=1).mean().item(), 3)
    return found


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--diverse", type=int, required=True, help="Images with random colors")
    p.add_argument("--similar", type=int, required=True, help="Images whose color gives the shape away")
    p.add_argument("--times-as-often", type=float, default=1, help="Show every diverse image this many times as often")
    p.add_argument("--any-hue", action="store_true", help="Turn the color wheel of every image by a random amount")
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--lr", type=float, default=1e-3, help="Every set has its own best one, see the data of report 16")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for seed in args.seeds:
        model = train(args.diverse, args.similar, args.times_as_often, args.any_hue, args.steps, seed, device,
                      args.lr)
        results.append({"seed": seed, **score(model, device)})
        print(json.dumps(results[-1]), flush=True)
    if args.out:
        args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
