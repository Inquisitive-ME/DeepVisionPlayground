"""The examples that go with the videos: every file trains, also without a GPU, and the picture shows what it should."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import scripts.run_training as rt
from scripts import show_predictions

VIDEOS = Path(__file__).parent.parent / "videos"
EXAMPLES = sorted(VIDEOS.glob("*/*.yaml"))


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_every_example_trains_without_a_gpu(path, tmp_path, monkeypatch):
    monkeypatch.setattr(rt, "pick_device", lambda: torch.device("cpu"))
    monkeypatch.chdir(tmp_path)
    cfg = replace(rt.load_run_config(str(path)), epochs=1, num_train_images=4, num_val_images=4, batch_size=4)
    assert cfg.gpu_data
    monkeypatch.setattr(rt, "parse_args", lambda: cfg)
    rt.main()
    [run] = (tmp_path / "runs").iterdir()
    assert (run / "model.pth").exists()


def test_the_readme_of_every_video_uses_all_of_its_files():
    for folder in {p.parent for p in EXAMPLES}:
        text = (folder / "README.md").read_text()
        for path in folder.glob("*.yaml"):
            assert f"videos/{folder.name}/{path.name}" in text


def test_the_picture_marks_the_true_center_and_the_answer():
    image = torch.zeros(3, 64, 64)
    picture = np.asarray(
        show_predictions.mark(image, true=(16.0, 16.0), answer=(48.0, 16.0), name="circle", right=True))
    side = 64 * show_predictions.ZOOM
    assert picture.shape[1] == side
    at = {x: picture[side // 4 - 12:side // 4 + 12, x * show_predictions.ZOOM - 12:x * show_predictions.ZOOM + 12].max()
          for x in (16, 32, 48)}
    assert at[16] == 255 and at[48] > 200  # something bright at both places
    assert isinstance(Image.fromarray(picture), Image.Image)
