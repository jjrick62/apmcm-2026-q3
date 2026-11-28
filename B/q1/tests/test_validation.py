import numpy as np

from B.q1.validate import metrics, select_fold


def test_held_out_heat_cannot_change_parameter_choice():
    losses = {"a": {"test": 0., "train1": 8., "train2": 6.},
              "b": {"test": 100., "train1": 2., "train2": 4.}}
    winner, _ = select_fold(losses, "test")
    assert winner == "b"
    losses["a"]["test"], losses["b"]["test"] = -1e12, 1e12
    assert select_fold(losses, "test")[0] == winner


def test_failed_reconstruction_keeps_denominator_visible():
    score = metrics(np.array([np.nan, 3.]), np.array([2., 5.]))
    assert score == {"targets": 2, "restored": 1, "coverage": .5, "mae": 2., "rmse": 2.}
    score = metrics(np.array([np.nan]), np.array([2.]))
    assert score["coverage"] == 0 and score["mae"] is None
