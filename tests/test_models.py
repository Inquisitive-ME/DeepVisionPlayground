"""Tests for model architectures and encoders."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from models.encoders import EncodeType, encoder
from models.multiple_center_predictor import CenterPredictor
from models.simple_center_net import AveragePosition, SimpleCenterNet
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
