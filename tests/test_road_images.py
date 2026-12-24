from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest
import torch

from data.road_images import (
    CLASSES,
    NO_CLASS,
    RoadLoader,
    car_of,
    drive_of,
    fingerprint,
    list_comma10k,
    padded,
    read_list,
    read_mask,
    shrunk_mask,
    split_comma10k,
    write_list,
)

if TYPE_CHECKING:
    from pathlib import Path

LANE = list(CLASSES).index("lane")
NAMES = ("0000_aa_2018-08-19--13-26-08_11_864.png", "0001_aa_2018-08-19--13-26-08_12_109.png",
         "0002_bb_2018-08-19--13-26-08_11_20.png", "0003_cc_2019-01-01--10-00-00_3_9.png")


def write_mask(path: Path, classes: np.ndarray, compression: int = 3) -> None:
    colors = np.zeros((*classes.shape, 3), np.uint8)
    for number, code in enumerate(CLASSES.values()):
        colors[classes == number] = (code & 255, code >> 8 & 255, code >> 16)  # OpenCV writes blue first
    cv2.imwrite(str(path), colors, [cv2.IMWRITE_PNG_COMPRESSION, compression])


@pytest.fixture
def root(tmp_path: Path) -> Path:
    for folder in ("imgs", "masks"):
        (tmp_path / folder).mkdir()
    for i, name in enumerate(NAMES):
        classes = np.zeros((40, 60), np.uint8)
        classes[:, 10 + 5 * i:14 + 5 * i] = LANE
        write_mask(tmp_path / "masks" / name, classes)
        cv2.imwrite(str(tmp_path / "imgs" / name), np.full((40, 60, 3), (0, 0, 50 * i), np.uint8))
    return tmp_path


def test_whole_cars_are_held_out_and_the_official_test_stays_as_it_is():
    names = [f"{i:04d}_car{i % 40}_day{i % 160}_0_{i}.png" for i in range(1600)]
    splits = split_comma10k(names, held_out=300, tune=150)
    of = {split: [n for n in names if splits[n] == split] for split in ("train", "tune", "test", "test_cars", "aside")}
    assert of["test"] == [n for n in names if n.endswith("9.png")]
    assert len(of["test_cars"] + of["aside"]) >= 300 and len(of["tune"]) >= 150
    assert 0.2 < len(of["aside"]) / len(of["test_cars"] + of["aside"]) < 0.4  # whole drives, so about a third
    cars = {split: {car_of(drive_of(n)) for n in images} for split, images in of.items()}
    assert cars["aside"] <= cars["test_cars"]
    assert not cars["test_cars"] & cars["tune"] and not (cars["test_cars"] | cars["tune"]) & cars["train"]
    assert not {drive_of(n) for n in of["aside"]} & {drive_of(n) for n in of["test_cars"]}
    assert splits == split_comma10k(names[::-1], held_out=300, tune=150)  # always the same draw


def test_the_list_says_what_training_already_knows(root: Path):
    images = list_comma10k(root, held_out=0, tune=0)
    assert [i.split for i in images] == ["train", "test", "train", "test"]
    assert [i.known for i in images] == ["", "drive", "", ""]


def test_a_list_survives_and_is_never_overwritten(root: Path):
    images = [replace(list_comma10k(root)[0], note="lane\tmarking added")]
    write_list(root / "v1.tsv", images)
    assert read_list(root / "v1.tsv") == images
    with pytest.raises(FileExistsError):
        write_list(root / "v1.tsv", images)


def test_a_changed_mask_is_noticed_but_not_a_recompressed_one(root: Path):
    images = list_comma10k(root)
    path = root / images[0].mask
    classes = read_mask(path)
    write_mask(path, classes, compression=0)
    RoadLoader(images, root, batch_size=2)
    classes[0, 0] = LANE
    write_mask(path, classes)
    assert fingerprint(read_mask(path)) != images[0].fingerprint
    with pytest.raises(ValueError, match="not the mask"):
        RoadLoader(images, root, batch_size=2)


def test_batches_are_half_size_and_test_masks_full_size(root: Path):
    images = list_comma10k(root)
    x, lines, masks = next(iter(RoadLoader(images, root, batch_size=3)))
    assert (x.shape, masks.shape, lines) == ((3, 3, 20, 30), (3, 20, 30), images[:3])
    assert torch.allclose(x[1, :, 0, 0], torch.tensor([50 / 255, 0, 0]))  # red comes first
    assert (masks == LANE).sum(dim=(1, 2)).tolist() == [40, 60, 40]  # 4 px wide becomes 2, or 3 if it starts halfway
    assert next(iter(RoadLoader(images, root, batch_size=3, full_masks=True)))[2].shape == (3, 40, 60)
    shuffled = RoadLoader(images, root, batch_size=4, seed=1)
    orders = [[line.image for line in next(iter(shuffled))[1]] for _ in range(5)]
    assert len({tuple(order) for order in orders}) > 1  # a new order every time


def test_other_colors_are_no_class_and_majority_decides(tmp_path: Path):
    cv2.imwrite(str(tmp_path / "odd.png"), np.full((4, 4, 3), 7, np.uint8))
    assert (read_mask(tmp_path / "odd.png") == NO_CLASS).all()
    mask = np.zeros((4, 4), np.uint8)
    mask[:2, :2] = [[LANE, LANE], [LANE, 0]]
    assert shrunk_mask(mask, (2, 2)).tolist() == [[LANE, 0], [0, 0]]


def test_padding_fills_up_to_what_the_networks_need():
    assert padded(torch.zeros(1, 3, 437, 582)).shape == (1, 3, 448, 640)
