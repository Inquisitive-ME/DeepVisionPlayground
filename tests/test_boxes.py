import pytest
import torch

from data.dataset_config import DatasetConfig, build_gpu_loader
from models.encoders import EncodeType
from models.simple_center_net import SimpleCenterNet, box_sides
from models.types import ModelType
from scripts.eval_boxes import overlap


def _images(**changes):
    config = DatasetConfig.default_for_task("single").merged(changes)
    loader = build_gpu_loader(config, batch_size=150, num_images=150, image_size=(256, 256), seed=6, device="cpu")
    return next(iter(loader))


def test_labelled_boxes_fit_the_shapes_and_the_images_stay_the_same():
    plain, _ = _images()
    images, labels = _images(boxes=True)
    assert torch.equal(plain, images)
    for image, (label,) in zip(images, labels):
        rows, columns = torch.nonzero((image != image[:, :1, :1]).any(dim=0), as_tuple=True)
        drawn = [columns.min(), rows.min(), columns.max() + 1, rows.max() + 1]
        sides = [256 * s for s in label["box"]]
        # A sharp corner can be thinner than a pixel, so the drawn shape may end a little earlier.
        assert all(abs(float(d) - s) < 4 for d, s in zip(drawn, sides))
        assert label["center"] == pytest.approx([(sides[0] + sides[2]) / 512, (sides[1] + sides[3]) / 512])


def test_overlap():
    a = torch.tensor([[0.0, 0.0, 2.0, 2.0]] * 3)
    b = torch.tensor([[0.0, 0.0, 2.0, 2.0], [1.0, 0.0, 3.0, 2.0], [5.0, 5.0, 6.0, 6.0]])
    assert overlap(a, b).tolist() == pytest.approx([1, 1 / 3, 0])


@pytest.mark.parametrize("coord_head, box, new", [
    ("dense", "size", 514), ("average", "size", 258), ("average", "sides", 1032),
])
def test_a_box_adds_a_few_numbers_and_leaves_the_center_alone(coord_head, box, new):
    def network(**changes):
        return SimpleCenterNet(3, EncodeType.simple_gn, ModelType.center_localization_and_class_id,
                               coord_head=coord_head, **changes).eval()

    centers, boxes = network(), network(box=box)
    lacks, extra = boxes.load_state_dict(centers.state_dict(), strict=False)
    assert not extra and all(k.startswith("box.") for k in lacks)
    assert sum(p.numel() for p in boxes.parameters()) - sum(p.numel() for p in centers.parameters()) == new
    x = torch.rand(2, 3, 256, 256)
    answer, numbers = boxes.with_box(x)
    assert torch.equal(answer, centers(x)) and torch.equal(boxes(x), centers(x))
    assert box_sides(answer, numbers).shape == (2, 4)


def test_width_and_height_go_around_the_center():
    sides = box_sides(torch.tensor([[0.5, 0.4, 9.0, 9.0, 9.0]]), torch.tensor([[0.2, 0.4]]))
    assert sides[0].tolist() == pytest.approx([0.4, 0.2, 0.6, 0.6])


def test_sides_need_votes():
    with pytest.raises(ValueError, match="sides"):
        SimpleCenterNet(3, EncodeType.simple_gn, ModelType.center_localization_and_class_id, box="sides")
