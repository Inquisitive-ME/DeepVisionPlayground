"""Real driving images with a class for every pixel: comma10k (https://github.com/commaai/comma10k, MIT).

Which images a training uses is a plain text list, one line per image, so that a change to the data is a
new list and every run can name the one it used::

    python -m data.road_images ~/datasets/comma10k --out docs/reports/data/road_v1.tsv

A list is never overwritten. A corrected mask gets a new file name, and the old one stays. The fingerprint
of each mask's classes shows if a file was changed behind a list's back; compressing it again does not count.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple, dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from collections.abc import Iterator

CLASSES = {"road": 0x402020, "lane": 0xFF0000, "undrivable": 0x808060, "movable": 0x00FF66, "my_car": 0xCC00FF}
NO_CLASS = 255  # a color that stands for nothing: in no loss and in no score


@dataclass(frozen=True)
class RoadImage:
    image: str
    mask: str
    split: str  # train, tune, test, test_cars or aside; see split_comma10k
    drive: str
    known: str  # outside of train: "drive" or "car" if train has images of the same one
    fingerprint: str
    note: str = ""  # what was changed since the last version, and why


def read_mask(path: Path) -> np.ndarray:
    """(H, W) class numbers in the order of ``CLASSES``."""
    colors = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if colors is None:
        raise FileNotFoundError(path)
    blue, green, red = np.moveaxis(colors.astype(np.int32), 2, 0)
    codes = red << 16 | green << 8 | blue
    classes = np.full(codes.shape, NO_CLASS, np.uint8)
    for number, code in enumerate(CLASSES.values()):
        classes[codes == code] = number
    return classes


def fingerprint(mask: np.ndarray) -> str:
    return hashlib.sha256(str(mask.shape).encode() + mask.tobytes()).hexdigest()[:16]


def by_lot(name: str) -> str:
    """A fixed random order: the same cars are drawn every time, on every computer."""
    return hashlib.sha256(name.encode()).hexdigest()


def drawn_cars(images: dict[str, list[str]], at_least: int, start: int = 0) -> tuple[list[str], int]:
    """Whole cars, by lot, until they hold enough images. Returns the images and where the next draw starts."""
    cars = sorted(images, key=by_lot)
    drawn: list[str] = []
    while len(drawn) < at_least and start < len(cars):
        drawn += images[cars[start]]
        start += 1
    return drawn, start


def split_comma10k(names: list[str], held_out: int = 1500, tune: int = 750) -> dict[str, str]:
    """``test`` is the official test set: names that end in 9. Nearly all of its cars are in training, too, so:

    - ``test_cars``: images of cars that are in no training. The honest test.
    - ``aside``: a third of the images of each of those cars. A training that includes them shows whether
      knowing the car helps, or whether these images are just easier or harder than the others.
    - ``tune``: other whole cars, for every choice we make."""
    splits = {name: "test" if name.endswith("9.png") else "train" for name in names}
    images: dict[str, list[str]] = {}
    for name in names:
        if splits[name] == "train":
            images.setdefault(car_of(drive_of(name)), []).append(name)
    unseen, start = drawn_cars(images, held_out)
    tuning, _ = drawn_cars(images, tune, start)
    splits.update(dict.fromkeys(tuning, "tune"))
    splits.update(dict.fromkeys(unseen, "test_cars"))
    for car in {car_of(drive_of(name)) for name in unseen}:
        mine = sorted(images[car], key=lambda name: (by_lot(drive_of(name)), name))
        tested = -(-2 * len(mine) // 3)
        for name in mine[tested:]:
            if drive_of(name) != drive_of(mine[tested - 1]):  # a drive that would be cut in two stays whole
                splits[name] = "aside"
    return splits


def drive_of(name: str) -> str:
    return "_".join(name.split("_")[1:3])


def car_of(drive: str) -> str:
    return drive.split("_")[0]


def list_comma10k(root: Path, **sizes: int) -> list[RoadImage]:
    """Every image of the original set."""
    names = sorted(p.name for p in (root / "masks").glob("*.png") if (root / "imgs" / p.name).exists())
    splits = split_comma10k(names, **sizes)
    drives = {drive_of(name) for name in names if splits[name] == "train"}
    cars = {car_of(drive) for drive in drives}

    def line(name: str) -> RoadImage:
        drive = drive_of(name)
        known = "drive" if drive in drives else "car" if car_of(drive) in cars else ""
        return RoadImage(f"imgs/{name}", f"masks/{name}", splits[name], drive,
                         "" if splits[name] == "train" else known,
                         fingerprint(read_mask(root / "masks" / name)))

    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(line, names))


def write_list(path: Path, images: list[RoadImage]) -> None:
    with path.open("x", newline="") as f:  # "x": never overwrite a version
        out = csv.writer(f, delimiter="\t", lineterminator="\n")
        out.writerow(field.name for field in fields(RoadImage))
        out.writerows(astuple(image) for image in images)


def read_list(path: Path) -> list[RoadImage]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return [RoadImage(row["image"], row["mask"], row["split"], row["drive"], row["known"], row["fingerprint"],
                      row["note"]) for row in rows]


class RoadLoader:
    """Batches of (images, list lines, class maps) on ``device``. Everything is kept in normal memory.

    Images are made ``shrink`` times smaller. Training class maps are, too, by the class that fills most of
    each pixel; for testing they stay at full size (``full_masks``), or a small image would hide what it lost.
    """

    def __init__(self, images: list[RoadImage], root: Path, *, batch_size: int, shrink: int = 2,
                 device: torch.device | str = "cpu", seed: int | None = None, full_masks: bool = False) -> None:
        self.lines, self.batch_size = images, batch_size
        self.order = None if seed is None else torch.Generator().manual_seed(seed)  # without a seed: in order

        def load(line: RoadImage) -> tuple[torch.Tensor, torch.Tensor]:
            mask = read_mask(root / line.mask)
            if fingerprint(mask) != line.fingerprint:
                raise ValueError(f"{line.mask} is not the mask this list was made with")
            pixels = cv2.imread(str(root / line.image), cv2.IMREAD_COLOR)
            if pixels is None:
                raise FileNotFoundError(root / line.image)
            size = (round(mask.shape[1] / shrink), round(mask.shape[0] / shrink))
            image = cv2.resize(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB), size, interpolation=cv2.INTER_AREA)
            if not full_masks:
                mask = shrunk_mask(mask, size)
            return torch.from_numpy(image).permute(2, 0, 1), torch.from_numpy(mask)

        with ThreadPoolExecutor(8) as pool:
            loaded = list(pool.map(load, images))
        self.images = torch.stack([image for image, _ in loaded])
        self.masks = torch.stack([mask for _, mask in loaded])
        self.device = torch.device(device)

    def __len__(self) -> int:
        return -(-len(self.lines) // self.batch_size)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, list[RoadImage], torch.Tensor]]:
        n = len(self.lines)
        order = torch.arange(n) if self.order is None else torch.randperm(n, generator=self.order)
        for chosen in order.split(self.batch_size):
            # Send bytes and convert there: as numbers they are 4 and 8 times as large.
            images, masks = self.images[chosen].to(self.device), self.masks[chosen].to(self.device)
            yield images.float() / 255, [self.lines[i] for i in chosen.tolist()], masks.long()


def shrunk_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The class that fills most of each new pixel; picking single pixels would tear thin lines apart.

    Lanes win a tie. Half a pixel is common for lines a few px wide, and would always go to the road."""
    lane = list(CLASSES).index("lane")
    kinds = [lane, *(k for k in range(len(CLASSES)) if k != lane), NO_CLASS]
    shares = [cv2.resize((mask == kind).astype(np.float32), size, interpolation=cv2.INTER_AREA) for kind in kinds]
    return np.array(kinds, np.uint8)[np.argmax(shares, axis=0)]


def padded(images: torch.Tensor, multiple: int = 64) -> torch.Tensor:
    """The networks need sides that are a multiple of 2 ** depth: repeat the last pixels to the right and below."""
    h, w = images.shape[-2:]
    return F.pad(images, (0, -w % multiple, 0, -h % multiple), mode="replicate")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, help="Folder with imgs/ and masks/")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    images = list_comma10k(args.root.expanduser())
    write_list(args.out, images)
    for split in ("train", "tune", "test", "test_cars", "aside"):
        mine = [i for i in images if i.split == split]
        print(f"{split:10} {len(mine):5} images, {len({car_of(i.drive) for i in mine}):4} cars, of these images "
              f"{sum(i.known == 'drive' for i in mine)} from a training drive, "
              f"{sum(i.known == 'car' for i in mine)} from another drive of a training car")


if __name__ == "__main__":
    main()
