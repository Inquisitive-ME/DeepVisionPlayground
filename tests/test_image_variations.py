"""Tests for the train-on / test-on study script."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from scripts.image_variations import summarize, write_configs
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
