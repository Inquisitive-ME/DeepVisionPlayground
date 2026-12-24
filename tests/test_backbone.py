"""Tests for the shared width/depth backbone."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from models.backbone import Branches, SkipBackbone, build_backbone
from models.center_heatmap_net import CenterHeatmapNet
from models.instance_seg_net import InstanceSegNet
from models.multi_heatmap_net import MultiHeatmapNet
from models.seg_net import ShapeSegNet


@pytest.mark.parametrize("net, n_params", [
    (CenterHeatmapNet(3, stride=4), 405_414),
    (MultiHeatmapNet(3, stride=4), 405_414),
    (ShapeSegNet(3, stride=1), 438_244),
    (InstanceSegNet(3, stride=2), 421_895),
])
def test_default_size_is_the_original_network(net, n_params):
    assert sum(p.numel() for p in net.parameters()) == n_params


@pytest.mark.parametrize("width, depth, stride", [(4, 4, 4), (8, 3, 1), (32, 6, 4), (16, 2, 4)])
def test_output_is_at_the_requested_stride(width, depth, stride):
    encoder, decoder, channels = build_backbone(stride, width, depth)
    out = decoder(encoder(torch.randn(1, 3, 64, 64)))
    assert out.shape == (1, channels, 64 // stride, 64 // stride)


@pytest.mark.parametrize("depth", [3, 4, 5])
def test_depth_sets_how_far_a_pixel_sees(depth):
    """An output pixel sees between 2^(depth+1) and 2^(depth+2) px across."""
    encoder, decoder, _ = build_backbone(4, 4, depth)
    convs = nn.Sequential()
    for m in [*encoder.modules(), *decoder.modules()]:
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.ones_(m.weight)
            convs.append(m)
    x = torch.zeros(1, 3, 256, 256, requires_grad=True)
    convs(x)[0, 0, 32, 32].backward()
    assert x.grad is not None
    seen = int((x.grad[0].sum(dim=(0, 1)) > 0).sum())
    assert 2 ** (depth + 1) < seen < 2 ** (depth + 2)


def test_stride_cannot_exceed_the_encoder():
    with pytest.raises(ValueError, match="stride"):
        build_backbone(stride=16, depth=3)


COMBINED = [(8, 4), (8, 6)]


@pytest.mark.parametrize("net", [CenterHeatmapNet, MultiHeatmapNet, ShapeSegNet, InstanceSegNet])
def test_every_model_can_combine_branches(net):
    model = net(3, stride=4, branches=COMBINED)
    out = model(torch.randn(2, 3, 64, 64))
    maps = out if isinstance(out, torch.Tensor) else next(v for v in vars(out).values() if torch.is_tensor(v))
    assert maps.shape[-2:] == (16, 16)


def test_combined_size_is_its_branches_plus_a_small_joining_layer():
    def params(m: nn.Module) -> int:
        return sum(p.numel() for p in m.parameters())

    model = CenterHeatmapNet(3, stride=4, branches=COMBINED)
    branch_params = params(model.encoder)
    assert params(model) == 72_342
    assert params(model) - branch_params == 390


@pytest.mark.parametrize("stride, depth", [(4, 6), (2, 4), (8, 5)])
def test_skip_connections_carry_detail_past_the_deepest_layers(stride, depth):
    """With the deepest layer silenced, a plain model goes blind; one with skips still sees."""
    x = torch.randn(1, 3, 64, 64)
    model = CenterHeatmapNet(3, stride=stride, width=8, depth=depth, skip=True)
    assert model(x).heatmap.shape == (1, 1, 64 // stride, 64 // stride)

    backbone = model.encoder
    assert isinstance(backbone, SkipBackbone)
    first_step_up = next(backbone.up[0].children())
    assert isinstance(first_step_up, nn.ConvTranspose2d)
    nn.init.zeros_(first_step_up.weight)  # nothing gets up from the deepest layer
    with torch.no_grad():
        with_skips = model(x).heatmap
        for conv in backbone.skips:
            assert isinstance(conv, nn.Conv2d)
            nn.init.zeros_(conv.weight)
        without = model(x).heatmap
    assert with_skips.std() > 1e-3
    assert without.std() < 1e-6


def test_skip_needs_somewhere_to_connect():
    with pytest.raises(ValueError, match="stride"):
        build_backbone(stride=1, width=8, depth=4, skip=True)


def test_separable_layers_look_at_one_channel_at_a_time():
    plain = CenterHeatmapNet(3, stride=4, width=16, depth=6)
    model = CenterHeatmapNet(3, stride=4, width=16, depth=6, separable=True)
    x = torch.randn(1, 3, 128, 128)
    assert model(x).heatmap.shape == plain(x).heatmap.shape
    first, *rest = [m for m in model.modules() if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d))]
    assert first.groups == 1  # there is nothing to save on the three color channels
    assert all(m.groups == m.in_channels for m in rest if m.kernel_size != (1, 1))
    assert sum(p.numel() for p in plain.parameters()) == 184_086
    assert sum(p.numel() for p in model.parameters()) == 24_166


def test_separable_is_not_silently_dropped():
    for other in ({"skip": True}, {"branches": COMBINED}):
        with pytest.raises(ValueError, match="separable"):
            build_backbone(stride=4, separable=True, **other)


def test_split_jobs_names_from_the_first_branch_and_finds_from_the_second():
    model = CenterHeatmapNet(3, stride=4, branches=COMBINED, split_jobs=True)
    x = torch.randn(1, 3, 64, 64)
    before = model(x)
    assert isinstance(model.encoder, Branches)
    with torch.no_grad():
        for p in model.encoder.branches[0].parameters():
            p.zero_()
    after = model(x)
    assert torch.equal(after.heatmap, before.heatmap)
    assert torch.equal(after.offset, before.offset)
    assert not torch.allclose(after.class_logits, before.class_logits)
    with pytest.raises(ValueError, match="two branches"):
        CenterHeatmapNet(3, stride=4, split_jobs=True)


@pytest.mark.parametrize("norm, leaks", [("group", True), ("position", False), ("none", False)])
def test_only_group_norm_tells_a_cell_about_places_outside_its_window(norm, leaks):
    torch.manual_seed(0)
    model = CenterHeatmapNet(3, stride=4, width=8, depth=3, norm=norm).eval()
    x = torch.rand(1, 3, 256, 256)
    changed = x.clone()
    changed[..., 160:, 160:] = 0  # the window at depth 3 is about 23 px, so the top left cannot see this
    before, after = (model.decoder(model.encoder(i))[..., :24, :24] for i in (x, changed))
    assert torch.allclose(before, after, atol=1e-5) is not leaks


def test_another_norm_is_not_silently_dropped():
    with pytest.raises(ValueError, match="norm"):
        build_backbone(stride=4, skip=True, norm="position")
