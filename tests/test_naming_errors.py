import torch

from scripts.naming_errors import area_and_contrast, by_bin


def test_area_and_contrast_of_a_drawn_square():
    image = torch.zeros(2, 3, 32, 32)
    image[0, 0, 5:15, 5:25] = 1.0  # 10 x 20 px, pure red on black
    image[1, :, 5:9, 5:9] = 100 / 255
    area, contrast = area_and_contrast(image)
    assert area.tolist() == [200, 16]
    assert torch.allclose(contrast, torch.tensor([255.0, 100 * 3 ** 0.5]))


def test_bins_count_misnamed_and_shown_per_true_name():
    values = torch.tensor([10, 10, 60, 60, 60])
    truth = torch.tensor([0, 1, 0, 0, 2])
    wrong = torch.tensor([True, False, True, False, False])
    bins = by_bin(values, (0, 50, 100), truth, wrong)
    assert bins == {
        "0-50": {"rectangle": [1, 1], "circle": [0, 1], "triangle": [0, 0]},
        "50-100": {"rectangle": [1, 2], "circle": [0, 0], "triangle": [0, 1]},
    }
