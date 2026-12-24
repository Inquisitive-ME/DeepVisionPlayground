"""Targets for several shapes are built for the whole batch at once. The result has to be the same as image by image."""
import torch

from scripts.run_training import build_targets_multi
from utils.heatmap_loss import multi_gaussian_target


def one_by_one(centers, height, width, stride, sigma=1.5):
    y, x = torch.arange(height).view(-1, 1).float(), torch.arange(width).view(1, -1).float()
    maps = []
    for image in centers:
        peaks = [torch.exp(-((x - (cx / stride).round()) ** 2 + (y - (cy / stride).round()) ** 2) / (2 * sigma ** 2))
                 for cx, cy in image]
        maps.append(torch.stack(peaks).amax(dim=0) if peaks else torch.zeros(height, width))
    return torch.stack(maps).unsqueeze(1)


def test_the_map_is_the_same_as_image_by_image():
    torch.manual_seed(0)
    centers = [torch.rand(n, 2) * 256 for n in (3, 0, 1, 30, 0)]
    assert torch.equal(multi_gaussian_target(centers, 64, 64, 4), one_by_one(centers, 64, 64, 4))


def test_a_batch_without_any_shape_gives_empty_maps():
    assert multi_gaussian_target([torch.zeros(0, 2)] * 3, 8, 8, 4).tolist() == torch.zeros(3, 1, 8, 8).tolist()


def test_every_image_keeps_its_own_shapes():
    def shape(x, name):
        return {"center": (x, 0.5), "shape": name, "bbox": (0, 0, 10 * (name + 1), 5)}
    images = [[shape(0.1, 0), shape(0.2, 1)], [], [shape(0.3, 2)]]
    centers, classes, sizes = build_targets_multi(images, torch.device("cpu"))
    assert [c.shape for c in centers] == [(2, 2), (0, 2), (1, 2)]
    assert [c.tolist() for c in classes] == [[0, 1], [], [2]]
    assert [s.tolist() for s in sizes] == [[10.0, 20.0], [], [30.0]]
    assert centers[2][0, 0].item() == torch.tensor(0.3).item()
    empty = build_targets_multi([[], []], torch.device("cpu"))
    assert [c.shape for c in empty[0]] == [(0, 2), (0, 2)]
