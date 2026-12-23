import torch

from models.center_heatmap_net import CenterHeatmapNet
from scripts.branch_roles import average_features, images_of, score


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
