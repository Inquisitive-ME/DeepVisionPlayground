"""Tests for model architectures and encoders."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from models.encoders import EncodeType, encoder
from models.multi_heatmap_net import MultiHeatmapNet
from models.multiple_center_predictor import AveragePositions, CenterPredictor
from models.simple_center_net import AveragePosition, SimpleCenterNet, seen_from_further_away
from models.types import ModelType


@pytest.mark.parametrize("encoder_type, expected_features", [
    (EncodeType.simple_gap, 128),
    (EncodeType.resnet18, 512),
    (EncodeType.resnet34, 512),
])
def test_encoder_output_shape(encoder_type, expected_features):
    model, sz = encoder(encoder_type)
    assert sz == expected_features
    out = model(torch.randn(1, 3, 64, 64))
    assert out.shape == (1, expected_features)


def test_simple_encoder_keeps_spatial_dims():
    """The simple encoder flattens at the end so it can plug into either
    SimpleCenterNet (which then no-op-flattens again) or CenterPredictor
    (which expects a 2-D tensor straight into its FC layers)."""
    model, sz = encoder(EncodeType.simple)
    assert sz == 128 * 16 * 16
    out = model(torch.randn(1, 3, 256, 256))
    assert out.shape == (1, 128 * 16 * 16)


def test_simple_center_net_output_shape_with_classes():
    model = SimpleCenterNet(
        num_classes=3,
        encoder_type=EncodeType.simple_gap,
        model_type=ModelType.center_localization_and_class_id,
    )
    out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 5)  # 2 centers + 3 class logits


def test_simple_center_net_centers_only_mode():
    model = SimpleCenterNet(
        num_classes=3,
        encoder_type=EncodeType.simple_gap,
        model_type=ModelType.center_localization,
    )
    out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 2)


def test_head_norm_stops_a_shift_from_silencing_the_hidden_layer():
    """Training pushed every hidden unit's input below zero, where ReLU outputs nothing."""
    x = torch.randn(4, 3, 64, 64)
    for head_norm in (False, True):
        model = SimpleCenterNet(
            num_classes=3, encoder_type=EncodeType.simple_gn,
            model_type=ModelType.center_localization_and_class_id, head_norm=head_norm,
        )
        assert isinstance(model.head, nn.Sequential)
        first = model.head[1]
        assert isinstance(first, torch.nn.Linear)
        torch.nn.init.constant_(first.bias, -1e4)
        hidden = model.head[:-1](model.features(x))
        assert bool((hidden > 0).any()) == head_norm


def test_center_predictor_confidence_in_unit_range():
    """Confidence is sigmoided (the loss BCEs it). Centers are raw — see
    the SimpleCenterNet sigmoid-revert commit for why; same logic here."""
    model = CenterPredictor(
        num_classes=3,
        model_type=ModelType.center_localization_and_class_id,
        encoder_type=EncodeType.simple_gap,
        max_objects=4,
    )
    out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 4, 6)  # (cx, cy, conf, 3 class logits)
    assert (out[..., 2] >= 0).all() and (out[..., 2] <= 1).all()


def test_center_predictor_with_hidden_dims():
    model = CenterPredictor(
        num_classes=3,
        model_type=ModelType.center_localization_and_class_id,
        encoder_type=EncodeType.simple_gap,
        max_objects=4,
        hidden_dims=[64, 64],
    )
    out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 4, 6)


@pytest.mark.parametrize("encoder_type, expected_features", [
    (EncodeType.simple_gn, 128 * 16 * 16),
    (EncodeType.simple_gn_gap, 128),
    (EncodeType.heatmap_body, 16 * 64 * 64),
])
def test_groupnorm_encoder_output_shape(encoder_type, expected_features):
    model, sz = encoder(encoder_type)
    assert sz == expected_features
    out = model(torch.randn(2, 3, 256, 256))
    assert out.shape == (2, expected_features)


def test_center_predictor_default_path_has_no_batchnorm():
    """The regression head + the default encoder must avoid BatchNorm, whose
    frozen eval stats bias distribution-shift measurements. GroupNorm is used
    instead (per-sample, mode-invariant)."""
    model = CenterPredictor(
        num_classes=3,
        model_type=ModelType.center_localization_and_class_id,
        encoder_type=EncodeType.simple_gn_gap,
        max_objects=4,
        hidden_dims=[64, 64],
    )
    assert not any(
        isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) for m in model.modules()
    )
    assert any(isinstance(m, nn.GroupNorm) for m in model.modules())


def test_center_predictor_eval_matches_train_mode():
    """With dropout neutralized, train- and eval-mode outputs must match — they
    would diverge with BatchNorm (batch stats vs frozen running stats)."""
    model = CenterPredictor(
        num_classes=3,
        model_type=ModelType.center_localization_and_class_id,
        encoder_type=EncodeType.simple_gn_gap,
        max_objects=4,
        hidden_dims=[64, 64],
    )
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
    x = torch.randn(2, 3, 64, 64)
    model.train()
    out_train = model(x)
    model.eval()
    out_eval = model(x)
    assert torch.allclose(out_train, out_eval, atol=1e-5)


@pytest.mark.parametrize("encoder_type, expected_features", [
    (EncodeType.simple, 128 * 16 * 16),
    (EncodeType.simple_gn, 128 * 16 * 16),
    (EncodeType.resnet18_spatial, 512 * 8 * 8),
])
@pytest.mark.parametrize("img", [64, 128, 256])
def test_spatial_encoder_is_size_agnostic(encoder_type, expected_features, img):
    """The spatial-flatten encoders pin their grid via AdaptiveAvgPool, so the
    flattened feature size is fixed at any input size (256px is the no-op case)."""
    model, sz = encoder(encoder_type)
    assert sz == expected_features
    out = model(torch.randn(1, 3, img, img))
    assert out.shape == (1, expected_features)


def test_simple_center_net_runs_at_non_256_input():
    # Previously the flatten head was hardcoded for 256px and crashed otherwise.
    model = SimpleCenterNet(
        num_classes=3,
        encoder_type=EncodeType.simple_gn,
        model_type=ModelType.center_localization_and_class_id,
    )
    out = model(torch.randn(2, 3, 128, 128))
    assert out.shape == (2, 5)


def test_unknown_model_type_raises():
    with pytest.raises(ValueError):
        SimpleCenterNet(
            num_classes=3,
            encoder_type=EncodeType.simple_gap,
            model_type="not_a_model_type",  # type: ignore[arg-type]
        )


def test_average_position_points_at_the_cell_that_scores_highest():
    head = AveragePosition(channels=2, grid=4, num_classes=3)
    with torch.no_grad():
        head.score.weight.copy_(torch.tensor([50.0, 0.0]).view(1, 2, 1, 1))  # score = first channel
        nn.init.zeros_(head.score.bias)  # type: ignore[arg-type]
        head.name.weight.copy_(torch.tensor([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0]]))  # second channel says "1"
        nn.init.zeros_(head.name.bias)
    features = torch.zeros(2, 2, 4, 4)
    features[0, :, 1, 3] = 1  # row 1, column 3
    features[1, 0, 2, 0] = features[1, 0, 2, 2] = 1  # a tie: the answer lies in between
    out = head(features.flatten(1))
    assert torch.allclose(out[0, :2], torch.tensor([3.5 / 4, 1.5 / 4]))
    assert torch.allclose(out[1, :2], torch.tensor([1.5 / 4, 2.5 / 4]))
    assert out[0, 2:].argmax() == 1


def test_each_output_averages_the_cells_its_own_filter_likes():
    head = AveragePositions(channels=2, outputs=2, answers=4, look_around=False)
    with torch.no_grad():
        head.score.weight.copy_(50 * torch.eye(2))  # output 0 likes channel 0, output 1 channel 1
        head.score.bias.zero_()
    features = torch.zeros(1, 2, 16, 16)
    features[0, 0, 2, 5] = 1  # row 2, column 5
    features[0, 1, 10, 3] = features[0, 1, 10, 5] = 1
    out = head(features.flatten(1))
    assert out.shape == (1, 2, 6)
    assert torch.allclose(out[0, 0, :2], torch.tensor([5.5, 2.5]) / 16)
    assert torch.allclose(out[0, 1, :2], torch.tensor([4.5, 10.5]) / 16)


def test_only_cells_that_look_around_can_tell_two_equal_shapes_apart():
    torch.manual_seed(0)
    features = torch.zeros(1, 8, 16, 16)
    features[0, :, 2, 2] = features[0, :, 12, 12] = 1
    alone = AveragePositions(8, outputs=1, answers=4, look_around=False)
    cells = features.flatten(2).transpose(1, 2)
    scores = alone.score(cells)[0, :, 0].view(16, 16)
    assert scores[2, 2] == scores[12, 12]
    around = AveragePositions(8, outputs=1, answers=4, look_around=True)
    around(features.flatten(1)).sum().backward()
    assert around.place_code.grad is not None and around.place_code.grad.abs().sum() > 0


@pytest.mark.parametrize("coord_head", ["average", "average_attention"])
def test_several_average_outputs_are_decoded_most_confident_first(coord_head):
    model = CenterPredictor(3, ModelType.center_localization_and_class_id, EncodeType.simple_gn, max_objects=4,
                            coord_head=coord_head)
    pred = model(torch.randn(2, 3, 128, 128))
    assert pred.shape == (2, 4, 6)
    out = model.decode(pred, max_objects=3)
    assert out.centers_px.shape == (2, 3, 2)
    assert (out.scores.diff(dim=1) <= 0).all()
    best = pred[0, pred[0, :, 2].argmax()]
    assert torch.allclose(out.centers_px[0, 0], best[:2] * 128)
    assert out.class_ids[0, 0] == best[3:].argmax()


@pytest.mark.parametrize("head", [{"hidden_dims": [256]}, {"coord_head": "average"}])
def test_heatmap_body_has_the_convolutions_of_the_heatmap_network(head):
    heatmap = MultiHeatmapNet(3, 4, width=16, depth=6)
    model = CenterPredictor(3, ModelType.center_localization_and_class_id, EncodeType.heatmap_body, max_objects=5,
                            **head)
    theirs = [p.shape for part in (heatmap.encoder, heatmap.decoder) for p in part.parameters()]
    assert [p.shape for p in model.backbone.parameters()] == theirs
    pred = model(torch.randn(2, 3, 256, 256))
    assert pred.shape == (2, 5, 6)
    if "coord_head" in head:  # an average of positions, so always inside the image
        assert (pred[..., :2] > 0).all() and (pred[..., :2] < 1).all()


def test_seen_from_further_away_is_half_as_large_on_the_background():
    image = torch.zeros(1, 3, 64, 64)
    image[:, 0] = 0.5  # background
    image[:, 1, 0:40, 8:48] = 1.0  # a shape that touches the border
    small = seen_from_further_away(image)
    assert small.shape == image.shape
    assert (small[:, 0] == 0.5).all()
    assert small[0, 1].sum() == image[0, 1].sum() / 4
    ys, xs = small[0, 1].nonzero(as_tuple=True)
    assert [v.item() for v in (ys.min(), ys.max(), xs.min(), xs.max())] == [16, 35, 20, 39]


def test_both_looks_agree_on_where_a_place_is():
    """A head that finds the brightest cell must answer the same up close and from further away."""
    model = SimpleCenterNet(3, EncodeType.simple_gn, ModelType.center_localization_and_class_id,
                            coord_head="average", second_look=True)

    class Brightness(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.adaptive_avg_pool2d(x.mean(dim=1, keepdim=True), 16).flatten(1)

    head = AveragePosition(channels=1, grid=16, num_classes=3)
    torch.nn.init.constant_(head.score.weight, 1000.0)
    model.features, model.head, model.trust = Brightness(), head, torch.nn.Linear(1, 1)
    image = torch.zeros(1, 3, 256, 256)
    image[..., 64:96, 160:192] = 1.0  # 2 x 2 cells up close, 1 cell from further away
    trust, near, far = model.both_looks(image)
    assert trust.sum().item() == pytest.approx(1)
    assert torch.allclose(near[0, :2] * 256, torch.tensor([176.0, 80.0]), atol=0.1)
    assert torch.allclose(far[0, :2] * 256, torch.tensor([176.5, 80.5]), atol=0.1)


@pytest.mark.parametrize("coord_head", ["dense", "average"])
def test_a_second_look_mixes_two_answers_of_the_same_network(coord_head):
    model = SimpleCenterNet(3, EncodeType.simple_gn, ModelType.center_localization_and_class_id,
                            head_norm=True, coord_head=coord_head, second_look=True).eval()
    images = torch.rand(2, 3, 256, 256)
    with torch.no_grad():
        trust, near, far = model.both_looks(images)
        assert torch.allclose(near, model.head(model.features(images)), atol=1e-5)
        assert torch.allclose(trust.sum(dim=1), torch.ones(2))
        assert torch.allclose(model(images), trust[:, :1] * near + trust[:, 1:] * far)
