"""Tests for the training driver's run-level guarantees: a seeded run is
repeatable, a seeded train set is still fresh every epoch, and model knobs that
the task would ignore are rejected."""
from __future__ import annotations

import json
import sys

import pytest
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from data.dataset_config import DatasetConfig, build_cpu_dataset
from data.synthetic_shapes_dataset import ShapeDataset, seed_worker
from scripts import run_training
from scripts.run_training import RunConfig, check_model_knobs_are_used, make_lr_schedule

ONE_SHAPE = DatasetConfig(num_shapes_range=(1, 1), shape_size_range=(8, 14))


def _train_set(seed: int) -> ShapeDataset:
    return build_cpu_dataset(
        ONE_SHAPE, num_images=6, image_size=(32, 32), seed=seed,
        transform=transforms.ToTensor(), reseed_each_epoch=False,
    )


@pytest.mark.parametrize("num_workers", [0, 2])
def test_seeded_train_set_is_fresh_each_epoch_but_repeatable(num_workers):
    def two_epochs() -> tuple[torch.Tensor, torch.Tensor]:
        torch.manual_seed(5)
        loader = DataLoader(
            _train_set(5), batch_size=3, collate_fn=ShapeDataset.collate_function,
            num_workers=num_workers, worker_init_fn=seed_worker,
            persistent_workers=num_workers > 0,
        )
        first, second = (torch.cat([b[0] for b in loader]) for _ in range(2))
        return first, second

    first, second = two_epochs()
    assert not any(torch.equal(a, b) for a, b in zip(first, second))
    first_again, second_again = two_epochs()
    assert torch.equal(first, first_again)
    assert torch.equal(second, second_again)


def test_seeded_train_set_does_not_contain_the_val_set():
    """Val image i is drawn from seed + i, so a train set doing the same would
    contain the val images whenever the two seed ranges overlap."""
    val = build_cpu_dataset(
        ONE_SHAPE, num_images=4, image_size=(32, 32), seed=7, transform=transforms.ToTensor(),
    )
    train = _train_set(5)
    train_images = [train[i][0] for i in range(6)]
    assert not any(torch.equal(val[i][0], t) for i in range(4) for t in train_images)


def _run(tmp_path, monkeypatch, name: str, seed: int) -> dict:
    cwd = tmp_path / name
    cwd.mkdir()
    monkeypatch.chdir(cwd)  # the driver writes to ./runs
    monkeypatch.setattr(sys, "argv", [
        "run_training", "--task", "heatmap", "--epochs", "2", "--image-size", "64",
        "--batch-size", "4", "--num-train-images", "8", "--num-val-images", "4",
        "--num-workers", "0", "--seed", str(seed),
    ])
    run_training.main()
    return json.loads(next(cwd.glob("runs/*/results.json")).read_text())["final_metrics"]


def test_same_seed_gives_the_same_run(tmp_path, monkeypatch):
    a = _run(tmp_path, monkeypatch, "a", seed=3)
    b = _run(tmp_path, monkeypatch, "b", seed=3)
    c = _run(tmp_path, monkeypatch, "c", seed=4)
    assert a == b
    assert a != c


@pytest.mark.parametrize("task", ["heatmap", "multi_heatmap", "segmentation", "instance_seg"])
def test_encoder_rejected_when_the_model_ignores_it(task):
    with pytest.raises(ValueError, match="encoder"):
        check_model_knobs_are_used(RunConfig(task=task, encoder="resnet18_spatial"))
    check_model_knobs_are_used(RunConfig(task=task))  # the default is fine
    with pytest.raises(ValueError, match="head_norm"):
        check_model_knobs_are_used(RunConfig(task=task, head_norm=True))


@pytest.mark.parametrize("task", ["single", "multi", "classification"])
def test_encoder_accepted_when_the_model_uses_it(task):
    check_model_knobs_are_used(RunConfig(task=task, encoder="resnet18"))
    with pytest.raises(ValueError, match="width/depth"):
        check_model_knobs_are_used(RunConfig(task=task, width=16))


def test_image_size_must_fit_the_depth():
    check_model_knobs_are_used(RunConfig(task="heatmap", image_size=128, depth=6))
    with pytest.raises(ValueError, match="multiple"):
        check_model_knobs_are_used(RunConfig(task="heatmap", image_size=96, depth=6))


def test_lr_decay():
    def rates(decay: str) -> list[float]:
        weight = torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.Adam([weight], lr=0.01)
        schedule = make_lr_schedule(optimizer, decay, steps=10)
        seen = []
        for _ in range(10):
            seen.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            schedule.step()
        return [*seen, optimizer.param_groups[0]["lr"]]

    assert rates("none") == [0.01] * 11
    cosine = rates("cosine")
    assert cosine[0] == 0.01
    assert cosine == sorted(cosine, reverse=True)
    assert cosine[5] == pytest.approx(0.005)
    assert cosine[-1] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="lr_decay"):
        make_lr_schedule(torch.optim.Adam([torch.zeros(1)]), "linear", steps=10)
