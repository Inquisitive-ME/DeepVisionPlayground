import torch

from scripts.similar_images import Rounds, any_hue, draw, score, train

CPU = torch.device("cpu")


def test_any_hue_keeps_brightness_and_saturation():
    images = torch.rand(8, 3, 16, 16)
    turned = any_hue(images)
    assert torch.allclose(turned.amax(1), images.amax(1), atol=1e-5)
    assert torch.allclose(turned.amin(1), images.amin(1), atol=1e-5)
    assert (turned - images).abs().mean() > 0.05


def test_every_image_is_shown_once_per_round():
    rounds = Rounds(10, 7, CPU)
    taken = torch.cat([rounds.take(3) for _ in range(7)])
    assert sorted(taken.tolist()) == sorted(3 * list(range(10, 17)))


def test_the_color_gives_similar_shapes_away():
    images, _, shapes = draw(30, {"color_tells_shape": 1.0, "shape_size_range": (60, 100)}, 1, CPU)
    assert images.shape == (30, 3, 256, 256) and set(shapes.tolist()) == {0, 1, 2}


def test_a_short_training_runs_with_and_without_diverse_images():
    for diverse, similar in ((10, 10), (0, 10)):
        found = score(train(diverse, similar, 2, True, 1, 1, CPU), CPU, num_images=20)
        assert 0 <= found["all"] <= 1 and found["mean_px"] > 0
