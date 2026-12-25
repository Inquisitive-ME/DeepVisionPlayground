"""Tests for the train-on / test-on study script."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from scripts import image_variations
from scripts.image_variations import score, summarize, sweep, write_configs
from scripts.run_training import check_augment, check_single_shape_tasks, load_run_config

STUDY = Path(__file__).parent.parent / "configs" / "image_variations.yaml"


def test_study_file_expands_to_valid_configs(tmp_path):
    study = yaml.safe_load(STUDY.read_text())
    write_configs(study, tmp_path, seeds=[1, 2])
    assert len(list(tmp_path.glob("*.yaml"))) == 2 * len(study["train_on"])
    for path in tmp_path.glob("*.yaml"):
        cfg = load_run_config(str(path))
        check_augment(cfg)
        check_single_shape_tasks(cfg)
    cfg = load_run_config(str(tmp_path / "warm_on_cool+invert_s2.yaml"))
    assert (cfg.seed, cfg.augment) == (2, ("invert",))
    assert cfg.train.shape_color_range == ((150, 255), (0, 140), (0, 90))
    assert cfg.train.background_color_range == ((0, 90), (0, 140), (150, 255))


def test_summary_separates_finding_from_naming():
    errors = torch.tensor([0.0, 1.0, 40.0, 50.0])
    shape = torch.tensor([0.0, 1.0, 2.0, 2.0])
    s = summarize(errors, shape, named=torch.tensor([0.0, 1.0, 0.0, 0.0]), named_there=shape)
    assert s["found"] == 0.5 and s["accuracy"] == 0.5 and s["accuracy_at_true_center"] == 1.0
    assert s["median_px"] == pytest.approx(1.0)
    assert s["named_as"] == [[1, 0, 0], [0, 1, 0], [2, 0, 0]]


class _KnowsWhiteShapes(torch.nn.Module):
    """Answers with the middle of the white pixels, and always "circle"."""

    def forward(self, images):
        return images

    def decode(self, images):
        ink = (images == 1).all(dim=1).float()
        ys, xs = torch.meshgrid(torch.arange(256.0), torch.arange(256.0), indexing="ij")
        total = ink.sum(dim=(1, 2))
        centers = torch.stack([(ink * xs).sum(dim=(1, 2)), (ink * ys).sum(dim=(1, 2))], dim=1) / total[:, None]
        return centers, torch.ones(len(images), dtype=torch.long)


def test_sweep_keeps_every_answer(monkeypatch):
    monkeypatch.setattr(image_variations, "load", lambda d: (_KnowsWhiteShapes(), {"task": "heatmap"}))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(image_variations.SWEEPS, "outlines", {
        **image_variations.SWEEPS["outlines"], "shape_color_range": ((255, 255),) * 3,
        "background_color_range": ((0, 0),) * 3})
    out = sweep("outlines", [Path("a"), Path("b")], num_images=100, test_seed=0)
    assert out["error_px"].shape == out["named"].shape == (100, 2)
    assert (out["named"] == 1).all()
    not_triangle = out["shape"] != 2
    assert (out["error_px"][not_triangle] < 1).all()
    hollow = out["stroke_px"] > 0
    assert (out["tint"] == 0).all()
    assert out["share_filled"][hollow].mean() < 0.8 and (out["share_filled"][~hollow] == 1).all()


@pytest.mark.parametrize("prepare", ["nothing", "clean and pose"])
def test_the_rule_is_scored_like_a_network(monkeypatch, prepare):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    study = {"test_on": {"plain": {}, "thin outline": {"shape_outline": "thin"}}}
    (result,) = score(study, [Path("runs/rule")], num_images=100, test_seed=0, prepare=prepare)
    assert (result["run"], result["prepare"]) == ("rule", prepare)
    for test in result["tests"].values():
        assert test["found"] > 0.98 and test["accuracy"] > 0.85
    assert len(result["tests"]["plain"]["by_size"]) == 4


def test_turned_shapes(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    out = sweep("angles", [Path("rule")], num_images=100, test_seed=0)
    assert np.bincount(out["shape"]).tolist() == [33, 33, 33]
    assert 0 <= out["angle"].min() and out["angle"].max() > 150
    assert out["error_px"].max() < 0.6 and (out["named"][:, 0] == out["shape"]).mean() > 0.95


def test_hybrids_have_every_pair_of_halves(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    out = sweep("hybrids", [Path("rule")], num_images=99, test_seed=0)
    assert np.bincount(3 * out["shape"] + out["bottom"]).tolist() == [11] * 9
    whole = out["shape"] == out["bottom"]
    assert (out["named"][whole, 0] == out["shape"][whole]).mean() > 0.9
    assert out["error_px"].max() < 0.6 and (out["angle"] == 0).all()
