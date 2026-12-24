"""Train a small segmentation network on real driving images, from a list made by ``data.road_images``.

    python -m scripts.train_road docs/reports/data/road_v1.tsv --root ~/datasets/comma10k --run-dir runs/road_s1

The network sees images at half size. Its scores are enlarged to full size before they are compared with the
mask, in training and in testing: a mask made half as large would lose a tenth of the lane markings' score
before the training starts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from data.road_images import CLASSES, NO_CLASS, RoadLoader, padded, read_list
from models.seg_net import ShapeSegNet
from scripts.eval_segmentation import score_masks


class RoadNet(torch.nn.Module):
    """``ShapeSegNet`` for images of any size, answering ``enlarge`` times larger than what it sees."""

    def __init__(self, width: int, depth: int, stride: int, skip: bool, enlarge: int) -> None:
        super().__init__()
        self.net = ShapeSegNet(len(CLASSES) - 1, stride, width, depth, skip=skip)  # it adds one class itself
        self.multiple, self.stride, self.enlarge = 2 ** depth, stride, enlarge

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        h, w = images.shape[-2:]
        scores = self.net(padded(images, self.multiple))
        if self.stride * self.enlarge > 1:
            times = self.stride * self.enlarge
            scores = F.interpolate(scores, scale_factor=times, mode="bilinear", align_corners=False)
        return scores[..., :h * self.enlarge, :w * self.enlarge]

    @torch.no_grad()
    def decode(self, scores: torch.Tensor) -> torch.Tensor:
        return scores.argmax(dim=1)


def scores_on(loader: RoadLoader, model: RoadNet) -> dict[str, Any]:
    model.eval()
    result = score_masks(model, loader, tuple(CLASSES), thin=list(CLASSES).index("lane"))
    model.train()
    return result


def keep_answers(model: RoadNet, loader: RoadLoader, count: int, path: Path) -> None:
    """The class of every pixel for a few images spread over the tuning set, always the same ones."""
    chosen = torch.linspace(0, len(loader.lines) - 1, count).round().long().unique()
    with torch.no_grad():
        answers = [model.decode(model(loader.images[i:i + 1].to(loader.device).float() / 255)) for i in chosen.tolist()]
    np.savez_compressed(path, answers=torch.cat(answers).byte().cpu().numpy(),
                        images=[loader.lines[i].image for i in chosen.tolist()])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("list", type=Path)
    p.add_argument("--root", type=Path, required=True, help="Folder with imgs/ and masks/")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=30, help="Passes over the training images")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--stride", type=int, default=1, help="Network output: 1 = as fine as what it sees")
    p.add_argument("--skip", action="store_true", help="Pass fine detail from the encoder to the decoder")
    p.add_argument("--shrink", type=int, default=2, help="How many times smaller the network sees the images")
    p.add_argument("--lane-weight", type=float, default=1.0, help="How much more an error on a lane pixel counts")
    p.add_argument("--test", action="store_true",
                   help="Score the test images at the end. Only once nothing is left to choose")
    p.add_argument("--watch", type=int, default=0, metavar="N",
                   help="Score the tuning images after every pass, and keep the answers to N of them")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--limit", type=int, default=0, help="Use only the first N images of each split, for a quick try")
    args = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    lines = read_list(args.list)
    split = {name: [line for line in lines if line.split == name][:args.limit or None]
             for name in ("train", "tune", "test", "test_cars")}
    common: dict[str, Any] = {
        "root": args.root.expanduser(), "shrink": args.shrink, "full_masks": True, "device": device,
    }
    train = RoadLoader(split["train"], batch_size=args.batch_size, seed=args.seed, **common)
    tune = RoadLoader(split["tune"], batch_size=args.batch_size, **common)

    model = RoadNet(args.width, args.depth, args.stride, args.skip, args.shrink).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * len(train))
    weight = torch.tensor([args.lane_weight if name == "lane" else 1.0 for name in CLASSES], device=device)
    config = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "list_sha256": hashlib.sha256(args.list.read_bytes()).hexdigest(),
        "train_images": len(split["train"]), "params": sum(q.numel() for q in model.parameters()),
    }
    args.run_dir.mkdir(parents=True)
    (args.run_dir / "config.json").write_text(json.dumps(config, indent=1) + "\n")

    history: list[dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        started, total = time.time(), 0.0
        for images, _, masks in train:
            if torch.rand(()) < 0.5:
                images, masks = images.flip(-1), masks.flip(-1)
            loss = F.cross_entropy(model(images), masks, weight=weight, ignore_index=NO_CLASS)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += float(loss.detach())
        print(f"epoch {epoch}/{args.epochs} loss={total / len(train):.4f} dt={time.time() - started:.1f}s", flush=True)
        if args.watch:
            keep_answers(model, tune, args.watch, args.run_dir / f"watch_{epoch:03d}.npz")
        if args.watch or epoch % 5 == 0 or epoch == args.epochs:
            scores = scores_on(tune, model)
            by_class = "  ".join(f"{name} {iou:.3f}" for name, iou in scores["iou"].items())
            print(f"  tuning images: mIoU {scores['miou']:.4f}  {by_class}", flush=True)
            history.append({"epoch": epoch, "loss": total / len(train), **scores})
            (args.run_dir / "history.json").write_text(json.dumps(history, indent=1) + "\n")
            torch.save(model.state_dict(), args.run_dir / "model.pth")
            (args.run_dir / "results.json").write_text(json.dumps({"epoch": epoch, "tune": scores}, indent=1) + "\n")
    if args.test:
        results = {"epoch": args.epochs, "tune": scores}
        for name in ("test", "test_cars"):
            results[name] = scores_on(RoadLoader(split[name], batch_size=args.batch_size, **common), model)
        (args.run_dir / "results.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
