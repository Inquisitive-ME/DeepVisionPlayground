"""Tests for the across-seed run summary."""
from __future__ import annotations

from scripts.summarize_runs import summarize


def _result(seed: int, width: int, acc: float) -> dict:
    return {
        "config": {"task": "heatmap", "seed": seed, "width": width, "train": {"rotate_shapes": True}},
        "n_params": width * 100,
        "final_metrics": {
            "single/accuracy": acc, "single/median_center_px": 2.0, "single/mean_center_px": 3.0,
        },
    }


def test_seeds_are_averaged_and_configs_kept_apart():
    header, wide, narrow = summarize([
        _result(1, 32, 0.98), _result(1, 8, 0.50), _result(2, 32, 1.00),
    ])
    # Only the setting that differs between rows is shown.
    assert header == ["width", "params", "seeds", "median_center_px", "mean_center_px", "accuracy"]
    assert wide == ["32", "3,200", "2", "2.000 ± 0.000", "3.000 ± 0.000", "0.990 ± 0.014"]
    assert narrow == ["8", "800", "1", "2.000", "3.000", "0.500"]


def test_metrics_can_be_chosen_and_missing_ones_are_blank():
    header, row = summarize([_result(1, 32, 0.9)], ("single/accuracy", "seg/miou"))
    assert header[-2:] == ["accuracy", "miou"]
    assert row[-2:] == ["0.900", "—"]
