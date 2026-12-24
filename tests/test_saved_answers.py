"""Answers saved during the training, to show how a network learns."""
from dataclasses import replace

import numpy as np
import pytest
import torch

import scripts.run_training as rt
from data.dataset_config import DatasetConfig
from models.encoders import EncodeType
from models.simple_center_net import SimpleCenterNet, box_sides
from models.types import ModelType
from utils.saved_answers import SavedAnswers, moments_of


def test_looks_often_at_the_start_and_always_at_the_end():
    moments = moments_of(1500, 30)
    assert moments[:4] == [0, 1, 2, 3] and moments[-1] == 1500
    assert len(moments) <= 31 and np.all(np.diff(np.diff(moments)[8:]) >= 0)
    assert moments_of(2, 30) == [0, 1, 2]


def test_saving_does_not_change_the_training(tmp_path, monkeypatch):
    monkeypatch.setattr(rt, "pick_device", lambda: torch.device("cpu"))
    one = DatasetConfig.default_for_task("single")
    cfg = rt.RunConfig(train=one, val=one, epochs=3, batch_size=4, num_train_images=8, num_val_images=4,
                       num_workers=0, seed=3, lr=1e-3)
    weights = []
    for moments in (0, 5):
        (tmp_path / str(moments)).mkdir()
        monkeypatch.chdir(tmp_path / str(moments))
        monkeypatch.setattr(rt, "parse_args", lambda m=moments: replace(cfg, save_answers=m))
        rt.main()
        [run] = (tmp_path / str(moments) / "runs").iterdir()
        weights.append(torch.load(run / "model.pth"))
    assert all(torch.equal(weights[0][k], weights[1][k]) for k in weights[0])
    saved = np.load(run / "answers.npz")
    assert saved["epochs"].tolist() == [0, 1, 2, 3]
    assert saved["answers"].shape == (4, 24, 5) and saved["images"].shape == (24, 3, 256, 256)
    assert not np.array_equal(saved["answers"][0], saved["answers"][-1])


@pytest.mark.parametrize("coord_head, box", [("dense", "size"), ("average", "sides")])
def test_boxes_are_saved_as_their_sides(tmp_path, coord_head, box):
    model = SimpleCenterNet(3, EncodeType.simple_gn, ModelType.center_localization_and_class_id,
                            coord_head=coord_head, box=box)
    images = torch.rand(2, 3, 256, 256)
    labels = [[{"center": (0.5, 0.5), "shape": 1, "box": (0.4, 0.4, 0.6, 0.6)}]] * 2
    saved = SavedAnswers(images, labels, epochs=1, count=2)
    saved.look(model, 0)
    saved.look(model, 7)  # not one of the moments
    saved.look(model, 1)
    saved.save(tmp_path / "a.npz")
    out = np.load(tmp_path / "a.npz")
    expected = box_sides(*model.eval().with_box(images)).detach().numpy()
    assert out["boxes"].shape == (2, 2, 4) and np.allclose(out["boxes"][1], expected, atol=1e-5)
    assert np.allclose(out["true_boxes"][0], (0.4, 0.4, 0.6, 0.6))
