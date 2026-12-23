import pytest

from scripts.forecast_data import curve, forecast, gap_line


def test_a_gap_that_shrinks_as_a_power_law_is_extended_exactly():
    sizes = [1_000, 2_000, 5_000]
    trained = [0.4, 0.4, 0.4]
    new = [0.4 + 900 / n for n in sizes]
    slope, _ = gap_line(sizes, [b - a for a, b in zip(trained, new)])
    assert slope == pytest.approx(-1)
    assert forecast(sizes, trained, new, 10_000) == pytest.approx(0.49)
    assert forecast(sizes, trained, new, 1e12) == pytest.approx(0.4)  # what more data cannot remove


def test_curve_averages_seeds_and_leaves_out_unlimited_data():
    def run(size, trained, new):
        return {"config": {"train_set_size": size}, "memorization": {"trained_on": trained, "new": new}}

    unlimited = {"config": {"train_set_size": 0}, "memorization": {"new": 1}}
    runs = [run(100, 1, 3), run(100, 2, 5), run(50, 0, 9), unlimited]
    assert curve(runs, lambda m: m) == {50: (0, 9), 100: (1.5, 4)}
