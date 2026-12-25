import pytest
import torch

from data.dataset_config import DatasetConfig, build_gpu_loader
from models.encoders import EncodeType
from models.simple_center_net import AveragePosition, SimpleCenterNet
from models.types import ModelType
from scripts.odd_one_out import found_it

ODD = dict(odd_one_out=True, num_shapes_range=(3, 7), max_overlap=0.0, shape_size_range=(20, 50), rotate_shapes=False)


def _images(**changes):
    config = DatasetConfig.default_for_task("single").merged({**ODD, **changes})
    loader = build_gpu_loader(config, batch_size=400, num_images=400, image_size=(256, 256), seed=2, device="cpu")
    return next(iter(loader))


def test_only_the_first_shape_differs():
    _, annotations = _images()
    for shapes in annotations:
        first, *others = [s["shape"] for s in shapes]
        assert len(others) >= 2 and len(set(others)) == 1 and first != others[0]


def test_nothing_about_the_odd_shape_itself_gives_it_away():
    _, annotations = _images()
    odd = [shapes[0] for shapes in annotations]
    usual = [s for shapes in annotations for s in shapes[1:]]
    for value in (lambda s: s["shape"], lambda s: s["center"][0], lambda s: s["center"][1],
                  lambda s: (s["bbox"].x_max - s["bbox"].x_min) / 50, lambda s: sum(s["color"]) / 765):
        a, b = (torch.tensor([float(value(s)) for s in group]) for group in (odd, usual))
        assert abs(a.mean() - b.mean()) < 4 * (a.var() / len(a) + b.var() / len(b)).sqrt()


def test_found_means_nearest_to_the_odd_one():
    shapes = [{"center": (0.25, 0.25)}, {"center": (0.75, 0.75)}, {"center": (0.75, 0.25)}]
    answers = torch.tensor([[70.0, 60.0], [180.0, 190.0]])
    assert found_it(answers, [shapes, shapes], 256).tolist() == [True, False]


@pytest.mark.parametrize("encoder, coord_head, looks_further", [
    (EncodeType.simple_pn, "average", False), (EncodeType.simple_pn, "average_attention", True),
    (EncodeType.simple_vit, "average", True), (EncodeType.simple_vit_conv, "average", True),
    (EncodeType.simple_vit_patch8, "average", True),
])
def test_what_a_cell_knows_about_the_rest_of_the_image(encoder, coord_head, looks_further):
    """Does a change in the bottom right corner change the scores of the cells at the top left?"""
    torch.manual_seed(0)
    model = SimpleCenterNet(3, encoder, ModelType.center_localization_and_class_id, coord_head=coord_head).eval()
    seen: list[torch.Tensor] = []
    assert isinstance(model.head, AveragePosition)
    model.head.score.register_forward_hook(lambda module, inputs, output: seen.append(output))
    image = torch.rand(1, 3, 256, 256)
    changed = image.clone()
    changed[..., 128:, 128:] = 0
    assert model(image).shape == (1, 5)
    model(changed)
    assert torch.allclose(seen[0][..., :5, :5], seen[1][..., :5, :5], atol=1e-6) is not looks_further
