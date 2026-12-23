"""The images and labels every model in the comparison is trained and tested on.

Test images follow ``scripts.eval_by_size``, but use a seed set aside for this comparison, so
no model here was developed while looking at them. Training images are the stream this repo's
own models train on: with the same seed, a budget of N images is the
first N images one of our own models would see.

Pixel i covers i to i + 1 here, which is how COCO, YOLO, torchvision and RF-DETR read
coordinates. The generator instead puts pixel i at coordinate i, and rounds the boxes of
rotated shapes down, so boxes are measured from the drawn pixels rather than taken from it.

Write a folder that both YOLO and RF-DETR can read, with a fifth of the images (at most
1,000) held out for validation:

    python -m benchmarks.shapes OUT --images 1000 --seed 1
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import torch
from PIL import Image

from data.annotations import ShapeType
from data.dataset_config import DatasetConfig, build_gpu_loader
from scripts.eval_by_size import SIZES
from scripts.eval_by_size import TEST_SEED as DEVELOPMENT_SEED

if TYPE_CHECKING:
    from collections.abc import Iterator

NAMES = tuple(s.name.lower() for s in ShapeType)
IMAGE_SIZE = 256
TEST_SEED = 20261223  # never looked at before the comparison was run
TEST_IMAGES = 5000  # per size group
VAL_SEED = 1234     # scripts.run_training validates on this one


class Batch(NamedTuple):
    images: torch.Tensor     # (B, 3, H, W) in 0..1
    boxes: torch.Tensor      # (B, 4) x0, y0, x1, y1 in px, tight around the drawn pixels
    centroids: torch.Tensor  # (B, 2) in px, the center this repo's own models predict
    classes: torch.Tensor    # (B,) ShapeType values


def pick_device(gpu_share: float) -> torch.device:
    """The GPU, limited to this share of its memory so other jobs keep theirs, or the CPU if there is none."""
    if not torch.cuda.is_available():
        return torch.device("cpu")
    torch.cuda.set_per_process_memory_fraction(gpu_share)
    return torch.device("cuda")


def tight_boxes(drawn: torch.Tensor) -> torch.Tensor:
    """(B, 4) boxes around the True pixels of (B, H, W) masks."""
    edges = []
    for profile in (drawn.any(dim=1), drawn.any(dim=2)):  # columns, then rows
        on = profile.int()
        edges.append((on.argmax(dim=1), on.shape[1] - on.flip(1).argmax(dim=1)))
    (x0, x1), (y0, y1) = edges
    return torch.stack([x0, y0, x1, y1], dim=1).float()


def _generate(
    seed: int, num_images: int, batch_size: int, device: torch.device | str,
    sizes: tuple[int, int] | None = None,
) -> Iterator[tuple[Batch, list[tuple]]]:
    """Batches, each with one hashable description per image, for spotting repeats."""
    config = DatasetConfig.default_for_task("heatmap").merged({"shape_size_range": sizes})
    loader = build_gpu_loader(
        config, batch_size=min(batch_size, num_images), num_images=num_images, image_size=(IMAGE_SIZE, IMAGE_SIZE),
        seed=seed, device=device, with_masks=True,
    )
    left = num_images
    for images, anns, masks in loader:
        shapes = [a[0] for a in anns][:left]
        n = len(shapes)
        left -= n
        yield Batch(
            images[:n], tight_boxes(masks[:n] != len(ShapeType)),
            torch.tensor([s["center"] for s in shapes], device=images.device) * IMAGE_SIZE + 0.5,
            torch.tensor([s["shape"] for s in shapes], device=images.device),
        ), [(s["shape"], tuple(s["bbox"]), s["color"]) for s in shapes]


def test_batches(device: torch.device | str, batch_size: int = 100) -> Iterator[tuple[str, Batch]]:
    """(size group, batch) over all the test images, in order."""
    for lo, hi in SIZES:
        for batch, _ in _generate(TEST_SEED, TEST_IMAGES, batch_size, device, (lo, hi)):
            yield f"{lo}-{hi}", batch


def training_batches(
    seed: int, num_images: int, device: torch.device | str, batch_size: int = 100,
) -> Iterator[Batch]:
    """The first ``num_images`` training images for ``seed``. Refuses any that is also a test image."""
    if seed in (TEST_SEED, DEVELOPMENT_SEED, VAL_SEED):
        raise ValueError(f"seed {seed} is reserved for testing or validation")
    test = {key for sizes in SIZES for _, keys in _generate(TEST_SEED, TEST_IMAGES, 100, device, sizes) for key in keys}
    for batch, keys in _generate(seed, num_images, batch_size, device):
        if not test.isdisjoint(keys):
            raise ValueError(f"seed {seed} generates an image that is also in the test set")
        yield batch


def write_folder(out: Path, num_images: int, seed: int, device: torch.device | str) -> None:
    """Images and YOLO-format labels, laid out so that Ultralytics and RF-DETR both read them."""
    num_val = min(num_images // 5, 1000)
    for split in ("train", "valid"):
        for kind in ("images", "labels"):
            (out / split / kind).mkdir(parents=True)  # fails rather than mixing two datasets
    i, saves = 0, []
    with ThreadPoolExecutor() as pool:
        for batch in training_batches(seed, num_images, device):
            pixels = (batch.images * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            centers = (batch.boxes[:, :2] + batch.boxes[:, 2:]) / 2 / IMAGE_SIZE
            sizes = (batch.boxes[:, 2:] - batch.boxes[:, :2]) / IMAGE_SIZE
            labels = torch.cat([centers, sizes], dim=1).tolist()
            for array, label, shape in zip(pixels, labels, batch.classes.tolist()):
                folder = out / ("valid" if i >= num_images - num_val else "train")
                png = folder / "images" / f"{i:06d}.png"
                saves.append(pool.submit(Image.fromarray(array).save, png, compress_level=1))
                row = " ".join(f"{v:.8f}" for v in label)
                (folder / "labels" / f"{i:06d}.txt").write_text(f"{shape} {row}\n")
                i += 1
        for save in saves:
            save.result()  # a failed write raises here
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: train/images\nval: valid/images\nnc: {len(NAMES)}\nnames: {list(NAMES)}\n"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--images", type=int, required=True, help="Training and validation images together")
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    write_folder(args.out, args.images, args.seed, "cuda" if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":
    main()
