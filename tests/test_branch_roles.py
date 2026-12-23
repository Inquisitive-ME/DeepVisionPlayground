import torch

from models.center_heatmap_net import CenterHeatmapNet, HeatmapOutput
from scripts.branch_roles import average_features, images_of, name_reader, score, show_another_shape


def _model():
    torch.manual_seed(0)
    return CenterHeatmapNet(num_classes=3, stride=4, branches=((8, 4), (8, 5))).eval()


def _images(num=100):
    return images_of((20, 60), (64, 64), num, 5, torch.device("cpu"))


def test_silenced_branch_says_the_same_for_every_image():
    model = _model()
    averages = average_features(model, _images())
    assert [a.shape for a in averages] == [(8,), (8,)]
    seen = []
    keep = model.encoder.register_forward_hook(lambda _m, _in, out: seen.append(out))
    score(model, _images(), silenced=1, average=averages[1])
    keep.remove()
    first, second = seen[0][:, :8], seen[0][:, 8:]
    assert torch.allclose(second, averages[1].view(1, -1, 1, 1).expand_as(second))
    assert first.std(dim=0).max() > 0  # the other branch still reacts to the image


def test_silencing_is_undone_afterwards():
    model = _model()
    before = score(model, _images())
    score(model, _images(), silenced=0, average=average_features(model, _images())[0])
    assert score(model, _images()) == before


class _RightNameOnlyAtTheCenter(CenterHeatmapNet):
    """Points at the top left corner, and knows the name only where the shape really is."""

    def __init__(self, anns):
        super().__init__(num_classes=3, stride=4, width=8, depth=3)
        self.anns = anns

    def forward(self, x):
        out = super().forward(x)
        out.heatmap = torch.zeros_like(out.heatmap)
        out.heatmap[:, 0, 0, 0] = 1
        out.class_logits = torch.zeros_like(out.class_logits)
        for i, (shape,) in enumerate(self.anns):
            col, row = (int(c * 64 / 4 + 0.5) for c in shape["center"])
            out.class_logits[i, (shape["shape"] + 1) % 3] = 1
            out.class_logits[i, shape["shape"], min(row, 15), min(col, 15)] = 2
        return out


def test_names_are_also_read_at_the_true_center():
    (_, anns), = _images()
    result = score(_RightNameOnlyAtTheCenter(anns), _images())
    assert result["accuracy"] == 0
    assert result["accuracy_at_true_center"] == 1


class _Feature(torch.nn.Module):
    """One output channel per class, lit at the center of the shape (told apart by its color)."""

    def __init__(self, stride):
        super().__init__()
        self.stride = stride

    def forward(self, x):
        cells = torch.nn.functional.avg_pool2d(x, self.stride)
        return (cells == cells.amax(dim=(1, 2, 3), keepdim=True)).float()


def test_another_shape_for_one_branch_lands_in_the_same_place():
    """Two branches that each mark (class, place): the model takes the place from one, the name from the other."""
    model = CenterHeatmapNet(num_classes=3, stride=4, branches=((8, 4), (8, 4)))
    model.encoder.branches = torch.nn.ModuleList([_Feature(4), _Feature(4)])
    model.decoder = torch.nn.Identity()

    def forward(x):
        place, name = model.encoder(x).split(3, dim=1)
        offset = torch.full((len(x), 2, 16, 16), 0.5)
        return HeatmapOutput(place.sum(dim=1, keepdim=True), offset, name, stride=4)

    model.forward = forward  # type: ignore[method-assign]
    places = torch.tensor([[4, 7], [9, 3], [12, 12], [2, 8]])  # x, y in cells
    images = torch.zeros(4, 3, 64, 64)
    anns = []
    for i, ((x, y), shape) in enumerate(zip(places.tolist(), (0, 1, 2, 1))):
        images[i, shape, y * 4:y * 4 + 4, x * 4:x * 4 + 4] = 1
        anns.append([{"center": (x * 4 / 64, y * 4 / 64), "shape": shape}])

    names = show_another_shape(model, [(images, anns)], branch=1)
    assert names == {"median_px": 0.0, "named_as_this_branch_saw": 1.0, "named_as_the_others_saw": 0.0}
    place = show_another_shape(model, [(images, anns)], branch=0)
    assert place == {"median_px": 0.0, "named_as_this_branch_saw": 0.0, "named_as_the_others_saw": 1.0}


def test_name_reader_finds_names_that_are_there_and_none_that_are_not():
    torch.manual_seed(0)
    shapes = torch.randint(0, 3, (600,))
    told = torch.randn(600, 8)
    told[:, 5] += 20 * shapes
    untold = torch.randn(600, 8)
    assert (name_reader(told[:300], shapes[:300])(told[300:]) == shapes[300:]).float().mean() > 0.99
    assert (name_reader(untold[:300], shapes[:300])(untold[300:]) == shapes[300:]).float().mean() < 0.45
