"""Tests for the training driver's run-level guarantees: a seeded run is
repeatable, a seeded train set is still fresh every epoch, and model knobs that
the task would ignore are rejected."""
from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING

import pytest
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from data.dataset_config import DatasetConfig, build_cpu_dataset
from data.synthetic_shapes_dataset import ShapeDataset, seed_worker
from scripts import run_training
from scripts.eval_sweep import _load_run
from scripts.run_training import (
    RunConfig,
    branch_sizes,
    check_model_knobs_are_used,
    make_lr_schedule,
)

if TYPE_CHECKING:
    from pathlib import Path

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


def _train(tmp_path, monkeypatch, name: str, seed: int, *extra: str) -> Path:
    cwd = tmp_path / name
    cwd.mkdir()
    monkeypatch.chdir(cwd)  # the driver writes to ./runs
    monkeypatch.setattr(sys, "argv", [
        "run_training", "--task", "heatmap", "--epochs", "2", "--image-size", "64",
        "--batch-size", "4", "--num-train-images", "8", "--num-val-images", "4",
        "--num-workers", "0", "--seed", str(seed), *extra,
    ])
    run_training.main()
    return next(cwd.glob("runs/*/"))


def _run(tmp_path, monkeypatch, name: str, seed: int) -> dict:
    run_dir = _train(tmp_path, monkeypatch, name, seed)
    return json.loads((run_dir / "results.json").read_text())["final_metrics"]


def test_same_seed_gives_the_same_run(tmp_path, monkeypatch):
    a = _run(tmp_path, monkeypatch, "a", seed=3)
    b = _run(tmp_path, monkeypatch, "b", seed=3)
    c = _run(tmp_path, monkeypatch, "c", seed=4)
    assert a == b
    assert a != c


def test_augment_changes_training_and_is_repeatable(tmp_path, monkeypatch):
    def weights(name: str, *extra: str) -> torch.Tensor:
        return torch.load(_train(tmp_path, monkeypatch, name, 3, *extra) / "model.pth")["heatmap_head.weight"]

    plain, a, b = weights("p"), weights("a", "--augment", "zoom,noise"), weights("b", "--augment", "zoom,noise")
    assert torch.equal(a, b)
    assert not torch.equal(plain, a)


@pytest.mark.parametrize("task", ["heatmap", "multi_heatmap", "segmentation", "instance_seg"])
def test_encoder_rejected_when_the_model_ignores_it(task):
    with pytest.raises(ValueError, match="encoder"):
        check_model_knobs_are_used(RunConfig(task=task, encoder="resnet18_spatial"))
    check_model_knobs_are_used(RunConfig(task=task))  # the default is fine
    with pytest.raises(ValueError, match="head_norm"):
        check_model_knobs_are_used(RunConfig(task=task, head_norm=True))
    with pytest.raises(ValueError, match="coord_head"):
        check_model_knobs_are_used(RunConfig(task=task, coord_loss="l1"))


@pytest.mark.parametrize("task", ["single", "multi", "classification"])
def test_encoder_accepted_when_the_model_uses_it(task):
    check_model_knobs_are_used(RunConfig(task=task, encoder="resnet18"))
    with pytest.raises(ValueError, match="width/depth/branches/skip"):
        check_model_knobs_are_used(RunConfig(task=task, width=16))
    with pytest.raises(ValueError, match="separable"):
        check_model_knobs_are_used(RunConfig(task=task, separable=True))


def test_the_surer_answer_rule_is_only_for_several_shapes():
    check_model_knobs_are_used(RunConfig(task="multi", conf_match_weight=0.1))
    with pytest.raises(ValueError, match="conf_match_weight"):
        check_model_knobs_are_used(RunConfig(task="single", conf_match_weight=0.1))


def test_image_size_must_fit_the_depth():
    check_model_knobs_are_used(RunConfig(task="heatmap", image_size=128, depth=6))
    with pytest.raises(ValueError, match="multiple"):
        check_model_knobs_are_used(RunConfig(task="heatmap", image_size=96, depth=6))


def test_joining_trained_models(tmp_path, monkeypatch):
    """Two trained models joined with frozen branches: only the joining layers may
    change, and the saved run must rebuild without the runs it started from."""
    parts = [
        _train(tmp_path, monkeypatch, f"part{d}", 1, "--width", "8", "--depth", str(d)) for d in (4, 5)
    ]
    runs = ",".join(map(str, parts))
    joined = _train(tmp_path, monkeypatch, "joined", 1, "--branch-runs", runs, "--freeze-branches")
    tuned = _train(tmp_path, monkeypatch, "tuned", 1, "--branch-runs", runs)

    def weights(run_dir: Path) -> dict[str, torch.Tensor]:
        return torch.load(run_dir / "model.pth", map_location="cpu")

    def branches_kept(run_dir: Path) -> bool:
        after = weights(run_dir)
        return all(
            torch.equal(v, after[f"encoder.branches.{i}.{k}"])
            for i, part in enumerate(parts) for k, v in weights(part).items()
            if k.startswith(("encoder.", "decoder."))
        )

    assert branches_kept(joined)
    assert not branches_kept(tuned)
    results = json.loads((joined / "results.json").read_text())
    assert results["n_trained_params"] == 390 < results["n_params"]
    assert results["config"]["branches"] == ["8x4", "8x5"]

    for part in parts:
        (part / "model.pth").unlink()
    model = _load_run(joined)[0]
    assert sum(p.numel() for p in model.parameters()) == results["n_params"]


@pytest.mark.parametrize("cfg, message", [
    (RunConfig(task="heatmap", branches=("8x4",), width=16), "width/depth"),
    (RunConfig(task="heatmap", branches=("8x4",), freeze_branches=True), "never learn"),
    (RunConfig(task="heatmap", branches=("8x4", "8x6"), image_size=96), "multiple"),
    (RunConfig(task="single", branches=("8x4",)), "no effect"),
])
def test_bad_branch_settings_are_rejected(cfg, message):
    with pytest.raises(ValueError, match=message):
        check_model_knobs_are_used(cfg)


def test_branch_sizes_are_parsed():
    assert branch_sizes(("8x4", "16x6")) == [(8, 4), (16, 6)]
    with pytest.raises(ValueError, match="WIDTHxDEPTH"):
        branch_sizes(("8-4",))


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


def test_norm_and_frozen_features_are_not_silently_ignored():
    with pytest.raises(ValueError, match="norm"):
        check_model_knobs_are_used(RunConfig(task="single", norm="position"))
    with pytest.raises(ValueError, match="freeze_features"):
        check_model_knobs_are_used(RunConfig(task="single", freeze_features=True))
