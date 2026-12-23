"""Train RF-DETR Nano with its default recipe, then write its detections on the test images.

    python -m benchmarks.shapes FOLDER --images 1000 --seed 1
    python -m benchmarks.train_rfdetr FOLDER --start pretrained --epochs 50 --seed 1

Everything is RF-DETR's default except the batch, which is 8 images accumulated twice for the
16 images per step its automatic batch size aims for, and how often it validates, which is at
most about 100 times so that a small training set does not spend its time validating.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from rfdetr import RFDETRNano

from benchmarks.score import save_detections
from benchmarks.shapes import NAMES, pick_device, test_batches


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path, help="Written by benchmarks.shapes")
    p.add_argument("--start", choices=("pretrained", "scratch"), required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--gpu-share", type=float, default=0.35, help="Most of the GPU's memory this may use")
    p.add_argument("--out", type=Path, default=Path("runs/benchmarks"))
    args = p.parse_args()
    device = pick_device(args.gpu_share)
    torch.manual_seed(args.seed)

    train, valid = (len(list((args.folder / split / "images").iterdir())) for split in ("train", "valid"))
    run = f"rfdetr_nano_{args.start}_{train + valid}_seed{args.seed}"
    model = RFDETRNano() if args.start == "pretrained" else RFDETRNano(pretrain_weights=None)
    start = time.time()
    model.train(
        dataset_dir=str(args.folder), epochs=args.epochs, seed=args.seed, batch_size=8, grad_accum_steps=2,
        eval_interval=max(1, args.epochs // 100), num_workers=8, output_dir=str(args.out / run), tensorboard=False,
    )
    seconds = time.time() - start
    print(f"{train * args.epochs / seconds:.0f} img/s, including validation")

    found: dict[str, list[torch.Tensor]] = {}
    for group, batch in test_batches(device):
        # antialias matches how RF-DETR resizes in training when albumentations is not installed.
        for r in model.predict(list(batch.images), threshold=0.0, antialias=True, include_source_image=False):
            rows = torch.column_stack([torch.from_numpy(x) for x in (r.xyxy, r.confidence, r.class_id)])
            found.setdefault(group, []).append(rows[rows[:, 5] < len(NAMES)])  # the last class means "nothing"
    save_detections(args.out / f"{run}.npz", {
        "model": "rfdetr_nano", "start": args.start, "images": train + valid, "seen": train * args.epochs,
        "seed": args.seed, "lr": 1e-4, "params": sum(w.numel() for w in model.model.model.parameters()),
        "train_seconds": round(seconds), "target": "box",
    }, found)


if __name__ == "__main__":
    main()
