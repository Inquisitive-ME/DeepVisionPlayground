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
    split: str  # train, tune (for every choice we make) or test (scored once the choices are made)
    drive: str
    shares_drive: int  # test images: 1 if images of the same drive are in train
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


def for_tuning(drive: str) -> bool:
    return int(hashlib.sha256(drive.encode()).hexdigest(), 16) % 20 == 0


def list_comma10k(root: Path) -> list[RoadImage]:
    """Every image of the original set. The official test images are those whose name ends in 9.

    About one drive in twenty of the others is for tuning, as a whole: neighboring images look alike."""
    names = sorted(p.name for p in (root / "masks").glob("*.png") if (root / "imgs" / p.name).exists())
    drives = {name: "_".join(name.split("_")[1:3]) for name in names}
    splits = {name: "test" if name.endswith("9.png") else "tune" if for_tuning(drives[name]) else "train"
              for name in names}
    training = {drives[name] for name in names if splits[name] == "train"}

    def line(name: str) -> RoadImage:
        return RoadImage(f"imgs/{name}", f"masks/{name}", splits[name], drives[name],
                         int(splits[name] == "test" and drives[name] in training),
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
    return [RoadImage(row["image"], row["mask"], row["split"], row["drive"], int(row["shares_drive"]),
                      row["fingerprint"], row["note"]) for row in rows]


class RoadLoader:
    """Batches of (images, list lines, class maps), from memory on ``device``.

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
        self.images = torch.stack([image for image, _ in loaded]).to(device)
        self.masks = torch.stack([mask for _, mask in loaded]).to(device)

    def __len__(self) -> int:
        return -(-len(self.lines) // self.batch_size)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, list[RoadImage], torch.Tensor]]:
        n = len(self.lines)
        order = torch.arange(n) if self.order is None else torch.randperm(n, generator=self.order)
        for chosen in order.split(self.batch_size):
            on = chosen.to(self.images.device)
            yield self.images[on].float() / 255, [self.lines[i] for i in chosen.tolist()], self.masks[on].long()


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
    counts = {split: sum(i.split == split for i in images) for split in ("train", "tune", "test")}
    print(counts, "test images from a training drive:", sum(i.shares_drive for i in images))


if __name__ == "__main__":
    main()
