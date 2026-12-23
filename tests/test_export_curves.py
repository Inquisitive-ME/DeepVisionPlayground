from __future__ import annotations

import json

import pytest

pytest.importorskip("tensorboard")
from torch.utils.tensorboard import SummaryWriter  # noqa: E402

from scripts.export_curves import curves  # noqa: E402


def test_each_point_is_the_mean_of_the_epochs_before_it(tmp_path):
    with SummaryWriter(str(tmp_path)) as log:
        for epoch in range(1, 8):
            log.add_scalar("m", float(epoch), epoch)
    (tmp_path / "config.json").write_text(json.dumps({"seed": 4, "train_set_size": 100}))

    out = curves(tmp_path, ("m",), every=3)

    assert (out["seed"], out["train_set_size"], out["lr_decay"]) == (4, 100, "none")
    assert out["epoch"] == [3, 6]  # the last, incomplete group is left out
    assert out["m"] == [2.0, 5.0]
