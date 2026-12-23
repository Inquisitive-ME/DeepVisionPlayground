"""Train a torchvision model on this repo's shapes, then write its detections on the test images.

The detectors follow torchvision's own training recipes (references/detection), with the
learning rate scaled to the batch size as they instruct. The classifiers name the shape
but do not locate it. They are fine-tuned with AdamW and a cosine schedule, because
torchvision publishes no fine-tuning recipe, and see the whole 256 px image: the usual 224 px center crop
would cut off shapes near the edges.

    python -m benchmarks.train_torchvision mobilenet_v3_small --start pretrained \\
        --images 1000 --seen 100000 --seed 1

``--images`` is how many different images there are and ``--seen`` how many are shown in total. When
they are equal every image is new, as it is for this repo's own models.
"""
from __future__ import annotations

import argparse
import time
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torchvision.models import get_model
from torchvision.models.detection import _utils as detection_utils
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
from torchvision.transforms import v2
from torchvision.tv_tensors import BoundingBoxes

from benchmarks.score import save_detections
from benchmarks.shapes import IMAGE_SIZE, NAMES, Batch, pick_device, test_batches, training_batches

if TYPE_CHECKING:
    from collections.abc import Iterator

FASTER_RCNN, SSDLITE = "fasterrcnn_mobilenet_v3_large_320_fpn", "ssdlite320_mobilenet_v3_large"
CLASSIFIERS = ("mobilenet_v3_small", "efficientnet_b0")
IMAGENET = v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def build(name: str, pretrained: bool) -> nn.Module:
    """The model with its last layer resized to the three shapes (plus background, for detectors)."""
    if name in CLASSIFIERS:
        model = get_model(name, weights="DEFAULT" if pretrained else None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(NAMES))
        return model
    if not pretrained:
        return get_model(name, weights=None, weights_backbone=None, num_classes=len(NAMES) + 1)
    model = get_model(name, weights="DEFAULT")
    if name == FASTER_RCNN:
        old = model.roi_heads.box_predictor.cls_score
        model.roi_heads.box_predictor = FastRCNNPredictor(old.in_features, len(NAMES) + 1)
    else:
        model.head.classification_head = SSDLiteClassificationHead(
            detection_utils.retrieve_out_channels(model.backbone, (320, 320)),
            model.anchor_generator.num_anchors_per_location(), len(NAMES) + 1,
            partial(nn.BatchNorm2d, eps=0.001, momentum=0.03),
        )
    return model


def shown_batches(seed: int, images: int, seen: int, batch_size: int, device: torch.device) -> Iterator[Batch]:
    """``seen`` images in batches: all new if ``images`` allows it, else reshuffled passes over a fixed set."""
    if images >= seen:
        yield from training_batches(seed, seen, device, batch_size)
        return
    parts = [Batch((b.images * 255).round().byte().cpu(), *(t.cpu() for t in b[1:]))
             for b in training_batches(seed, images, device)]
    fixed = Batch(*(torch.cat(field) for field in zip(*parts)))
    order = torch.cat([torch.randperm(images) for _ in range(-(-seen // images))])[:seen]
    for index in order.split(batch_size):
        picked = Batch(*(field[index].to(device) for field in fixed))
        yield picked._replace(images=picked.images.float() / 255)


def flip_half(batch: Batch) -> Batch:
    """Mirror each image left to right half the time, with its box."""
    flip = torch.rand(len(batch.images), device=batch.images.device) < 0.5
    x0, y0, x1, y1 = batch.boxes.unbind(dim=1)
    mirrored = torch.stack([IMAGE_SIZE - x1, y0, IMAGE_SIZE - x0, y1], dim=1)
    return batch._replace(
        images=torch.where(flip[:, None, None, None], batch.images.flip(-1), batch.images),
        boxes=torch.where(flip[:, None], mirrored, batch.boxes),
    )


def detection_loss(model: nn.Module, batch: Batch, crop: v2.Transform | None) -> torch.Tensor:
    images, targets = [], []
    for image, box, label in zip(batch.images, batch.boxes, batch.classes):
        target: dict[str, Any] = {
            "boxes": BoundingBoxes(box[None], format="XYXY", canvas_size=(IMAGE_SIZE, IMAGE_SIZE)),
            "labels": label[None] + 1,  # 0 is background
        }
        if crop is not None:
            image, target = crop(image, target)
        images.append(image)
        targets.append(target)
    return torch.stack(list(model(images, targets).values())).sum()


@torch.no_grad()
def detect(model: nn.Module, name: str, images: torch.Tensor) -> list[torch.Tensor]:
    """(N, 6) rows of x0, y0, x1, y1, score, class for each image."""
    if name in CLASSIFIERS:
        scores = model(IMAGENET(images)).softmax(dim=1)
        nowhere = torch.full((len(NAMES), 4), torch.nan, device=images.device)
        classes = torch.arange(len(NAMES), device=images.device)
        return [torch.column_stack([nowhere, s, classes]) for s in scores]
    return [torch.column_stack([r["boxes"], r["scores"], r["labels"] - 1]) for r in model(list(images))]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", choices=(FASTER_RCNN, SSDLITE, *CLASSIFIERS))
    p.add_argument("--start", choices=("pretrained", "scratch"), required=True)
    p.add_argument("--images", type=int, required=True, help="Different training images")
    p.add_argument("--seen", type=int, required=True, help="Images shown in total, counting repeats")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--lr", type=float, help="Default: the recipe's, for this batch size")
    p.add_argument("--gpu-share", type=float, default=0.35, help="Most of the GPU's memory this may use")
    p.add_argument("--out", type=Path, default=Path("runs/benchmarks"))
    args = p.parse_args()
    device = pick_device(args.gpu_share)
    torch.manual_seed(args.seed)

    model = build(args.model, args.start == "pretrained").to(device).train()
    weights = [w for w in model.parameters() if w.requires_grad]
    crop = None
    optimizer: torch.optim.Optimizer
    if args.model in CLASSIFIERS:
        batch_size, lr = 64, args.lr or 1e-3
        optimizer = torch.optim.AdamW(weights, lr)
    elif args.model == FASTER_RCNN:
        batch_size, lr = 16, args.lr or 0.02            # 0.02 for 16 images
        optimizer = torch.optim.SGD(weights, lr, momentum=0.9, weight_decay=1e-4)
    else:
        batch_size, lr = 24, args.lr or 0.15 / 8        # 0.15 for 8 GPUs with 24 images each
        optimizer = torch.optim.SGD(weights, lr, momentum=0.9, weight_decay=4e-5)
        crop = v2.Compose([v2.RandomIoUCrop(), v2.SanitizeBoundingBoxes()])
    steps = -(-args.seen // batch_size)
    warmup = min(1000, steps // 10)
    main_schedule: torch.optim.lr_scheduler.LRScheduler
    if args.model == FASTER_RCNN:  # drops after 16 and 22 of 26 epochs
        main_schedule = torch.optim.lr_scheduler.MultiStepLR(optimizer, [steps * 16 // 26, steps * 22 // 26])
    else:
        main_schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    schedule = torch.optim.lr_scheduler.ChainedScheduler([
        torch.optim.lr_scheduler.LinearLR(optimizer, 0.001, total_iters=warmup), main_schedule,
    ])

    start = time.time()
    for step, batch in enumerate(shown_batches(args.seed, args.images, args.seen, batch_size, device), 1):
        batch = flip_half(batch)
        if args.model in CLASSIFIERS:
            loss = nn.functional.cross_entropy(model(IMAGENET(batch.images)), batch.classes)
        else:
            loss = detection_loss(model, batch, crop)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % max(1, steps // 20) == 0:
            print(f"step {step}/{steps}  loss {loss.item():.3f}  "
                  f"{step * batch_size / (time.time() - start):.0f} img/s", flush=True)
    seconds = time.time() - start

    model.eval()
    if args.model == FASTER_RCNN:  # answer for every image, however unsure
        model.rpn.score_thresh = model.roi_heads.score_thresh = 0.0  # type: ignore[union-attr]
    found: dict[str, list[torch.Tensor]] = {}
    for group, batch in test_batches(device):
        found.setdefault(group, []).extend(detect(model, args.model, batch.images))
    run = f"{args.model}_{args.start}_{args.images}_seed{args.seed}"
    save_detections(args.out / f"{run}.npz", {
        "model": args.model, "start": args.start, "images": args.images, "seen": args.seen, "seed": args.seed,
        "lr": lr, "params": sum(w.numel() for w in model.parameters()), "train_seconds": round(seconds),
        "target": "class" if args.model in CLASSIFIERS else "box",
    }, found)


if __name__ == "__main__":
    main()
