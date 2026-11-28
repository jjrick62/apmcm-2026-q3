import copy

import numpy as np
import pytest

from B.q2.events.audit import audit_result
from B.q2.events.models import nested_compare


def _result():
    records, targets, data = [], {}, {}
    for number in range(7):
        heat = f"H{number}"
        time = np.arange(15.0 + number)
        label = np.column_stack([3 + time / 2, 7 - time / 5])
        records.append({"heat_id": heat, "time_s": time, "gas": label})
        selected = np.arange(1, len(time), 2) if number < 6 else np.empty(0, dtype=int)
        targets[heat] = [
            {"raw_index": i, "observation_s": float(time[i]), "event_id": f"{heat}-event"}
            for i in selected
        ]
        count = len(selected)
        data[heat] = {
            "y": label[selected].copy(),
            "X": {
                "baseline": np.ones((count, 1)),
                "late": None if number == 0 else np.column_stack([np.ones(count), time[selected]]),
                "rank_deficient": np.column_stack([np.ones(count), time[selected]**2, 2 * time[selected]**2]),
                "never_supported": None,
            },
        }
    candidates = [
        {"id": "baseline", "families": ["baseline"]},
        {"id": "late", "families": ["fixed"]},
        {"id": "rank_deficient", "families": ["fixed"]},
        {"id": "never_supported", "families": ["free"]},
    ]
    ridges = [0, .8]
    prepared = {"targets": targets, "data": data, "candidates": candidates, "ridge_values": ridges}
    return records, prepared, nested_compare(data, candidates, ridge_values=ridges)


def test_independent_audit_rebuilds_pristine_predictions_and_support():
    records, prepared, result = _result()
    summary = audit_result(records, prepared, result)
    assert summary["all_passed"], summary
    assert summary["checked_fold_count"] == 7 * 2 * 3
    assert summary["raw_target_rows"] == sum(len(rows) for rows in prepared["targets"].values())
    assert summary["checked_prediction_rows"] == sum(
        len(row["prediction"]) for row in result["predictions"]
    )
    assert summary["independent_selected_inner_fits"] == 6 * 2 * 2 * 5
    assert summary["max_prediction_residual"] < 1e-12
    statuses = {row["status"] for row in result["folds"]}
    assert {"no_events", "unsupported_test_design", "no_supported_candidate", "ok"} <= statuses


@pytest.mark.parametrize(
    ("table", "field", "value", "reason"),
    [
        ("predictions", "prediction", [0], "saved prediction"),
        ("folds", "train_heat_ids", ["H0"], "invalid outer training heats"),
        ("folds", "mae", -1, "mae differs"),
        ("folds", "feature_scale", [99], "training scales"),
    ],
)
def test_audit_rejects_tampered_models_and_predictions(table, field, value, reason):
    records, prepared, result = _result()
    output = copy.deepcopy(result)
    output[table][0][field] = value
    summary = audit_result(records, prepared, output)
    assert not summary["all_passed"]
    assert reason in summary["failure_reason"]


def test_audit_checks_raw_labels_profiles_and_independent_inner_fits():
    records, prepared, result = _result()
    altered_targets = copy.deepcopy(prepared)
    altered_targets["targets"]["H0"][0]["observation_s"] += 0.3
    mismatch = audit_result(records, altered_targets, result)
    assert "raw time" in mismatch["failure_reason"]
    altered_targets = copy.deepcopy(prepared)
    altered_targets["data"]["H0"]["y"][0, 1] += 0.3
    mismatch = audit_result(records, altered_targets, result)
    assert "raw labels" in mismatch["failure_reason"]
    altered = copy.deepcopy(result)
    altered["profiles"].pop(0)
    mismatch = audit_result(records, prepared, altered)
    assert "near-optimal profile" in mismatch["failure_reason"]
    altered = copy.deepcopy(result)
    altered["folds"][0]["inner_best_mae"] += .5
    for table in ("inner", "profiles"):
        for row in altered[table]:
            if (row["held_out_heat_id"], row["gas"], row["family"]) == ("H0", "CO2", "baseline"):
                row["cv_loss"] += .5
    mismatch = audit_result(records, prepared, altered)
    assert "independent inner score" in mismatch["failure_reason"]
