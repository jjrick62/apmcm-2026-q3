import copy

import numpy as np
import pytest

from B.q2.events.models import nested_compare


def _data():
    data = {}
    for heat, count in enumerate([7, 8, 9, 10, 11]):
        x = np.linspace(-1, 1, count) + heat / 10
        y = np.column_stack([3 + 4 * x, 1 - 2 * x])
        data[str(heat)] = {
            "y": y,
            "X": {
                "base": np.ones((count, 1)),
                "linear": np.column_stack([np.ones(count), x, 2 * x, np.full(count, .1)]),
                "power": np.column_stack([np.ones(count), x**4]),
            },
        }
    data["empty"] = {"y": np.empty((0, 2)), "X": {}}
    return data


def _candidates():
    return [
        {"id": "base", "families": ["baseline"]},
        {"id": "linear", "families": ["fixed", "free"], "d_ref": 8},
        {"id": "power", "families": ["fixed", "free"], "d_ref": 14},
    ]


def _fold(result, held="0", gas="CO2", family="fixed"):
    return next(row for row in result["folds"] if
                (row["held_out_heat_id"], row["gas"], row["family"]) == (held, gas, family))


def test_outer_labels_and_design_cannot_change_training_choices_or_statistics():
    data = _data()
    before = nested_compare(data, _candidates())
    edited = copy.deepcopy(data)
    edited["0"]["y"] += 2000
    edited["0"]["X"]["linear"][:, 1:] *= 87
    after = nested_compare(edited, _candidates())
    original = _fold(before)
    changed = _fold(after)
    assert original["selected_candidate_id"] == "linear"
    assert original["mae"] < 1e-12 < changed["mae"]
    for key in ("ridge", "coef_raw", "feature_mean", "feature_scale", "inner_best_mae"):
        assert original[key] == changed[key]
    for key in ("profiles", "inner"):
        assert [row for row in before[key] if row["held_out_heat_id"] == "0"] == [
            row for row in after[key] if row["held_out_heat_id"] == "0"
        ]
    profile = next(row for row in after["profiles"] if row["held_out_heat_id"] == "0"
                   and row["gas"] == "CO2" and row["family"] == "fixed")
    assert (profile["d_ref"], profile["ridge"]) == (8, 0)
    np.testing.assert_allclose(original["coef_raw"], [3, 2, 1, 0], atol=1e-12)
    assert original["feature_scale"][-1] == 1


def test_equal_heat_intercept_and_validation_mae_with_unbalanced_lengths():
    sizes = [1, 1, 5, 1, 40]
    values = [0, 2, 4, 8, 50]
    data = {
        str(heat): {"y": np.full((size, 2), value), "X": {"base": np.ones((size, 1))}}
        for heat, (size, value) in enumerate(zip(sizes, values))
    }
    result = nested_compare(data, _candidates()[:1], ridge_values=[1])
    fold = _fold(result, held="4", family="baseline")
    expected_inner = np.mean([abs(value - (sum(values[:4]) - value) / 3) for value in values[:4]])
    assert fold["coef_raw"] == [3.5]
    assert fold["mae"] == 46.5
    assert fold["inner_best_mae"] == pytest.approx(expected_inner)


def test_standardized_ridge_matches_independent_weighted_least_squares():
    data = _data()
    result = nested_compare(data, _candidates(), ridge_values=[0.7])
    fold = _fold(result)
    train = [data[heat] for heat in fold["train_heat_ids"]]
    design = np.vstack([item["X"]["linear"] for item in train])
    label = np.concatenate([item["y"][:, 0] for item in train])
    weights = np.concatenate([np.full(len(item["y"]), 1 / len(item["y"])) for item in train])
    mean = np.average(design, weights=weights, axis=0)
    mean[[0, 3]] = [0.0, 0.1]
    scale = np.sqrt(np.average((design - mean)**2, weights=weights, axis=0))
    scale[[0, 3]] = 1.0
    standardized = (design - mean) / scale
    ridge = np.diag([0.0, 0.7, 0.7, 0.7])
    standardized_coef = np.linalg.solve(
        standardized.T @ (weights[:, None] * standardized) + ridge,
        standardized.T @ (weights * label),
    )
    expected = standardized_coef / scale
    expected[0] -= mean @ expected
    np.testing.assert_allclose(fold["coef_raw"], expected, atol=1e-12)


def test_missing_design_does_not_change_fold_denominator_or_fall_back_after_selection():
    data = _data()
    data["0"]["X"]["linear"] = None
    result = nested_compare(data, _candidates())
    missing = _fold(result)
    assert missing["status"] == "unsupported_test_design"
    assert missing["selected_candidate_id"] == "linear"
    assert missing["coef_raw"] is not None and missing["mae"] is None
    assert not any(row["held_out_heat_id"] == "0" and row["family"] == "fixed"
                   for row in result["predictions"])
    supported = _fold(result, held="1")
    assert supported["selected_candidate_id"] == "power"
    assert supported["train_heat_ids"] == ["0", "2", "3", "4"]
    refused = [row for row in result["inner"] if row["held_out_heat_id"] == "1"
               and row["candidate_id"] == "linear"]
    assert refused and all(row["cv_loss"] is None for row in refused)
    assert all(row["status"] == "unsupported_training_design" and row["unsupported_heat_ids"] == ["0"]
               for row in refused)
    assert _fold(result, held="empty")["status"] == "no_events"
    too_few = {heat: data[heat] for heat in ("0", "1", "2", "3", "empty")}
    assert _fold(nested_compare(too_few, _candidates()))["status"] == "insufficient_training_heats"
