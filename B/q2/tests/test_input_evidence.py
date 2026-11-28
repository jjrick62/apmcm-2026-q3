import json
from types import SimpleNamespace

import numpy as np
import pytest

from B.q2.input_evidence import audit_heat, audit_inputs


def heat(time, oxygen, co2=None, co=None, heat_id="test"):
    time = np.asarray(time)
    return SimpleNamespace(
        heat_id=heat_id,
        time_s=time,
        sequence=np.arange(1, time.size + 1),
        process=np.column_stack([
            oxygen, np.zeros(time.size) if co2 is None else co2,
            np.zeros(time.size) if co is None else co,
        ]),
    )


def test_quantized_hold_updates_use_actual_intervals():
    t = np.arange(0, 60, .5)
    oxygen = 10 * np.floor(t / 2)
    result = audit_heat(heat(t, oxygen))
    assert result["repeat_fraction_valid_adjacent_pairs"] > .7
    assert result["longest_hold_span_s"] == 1.5
    assert result["suspicious_oxygen_updates"] == []
    first, second, *_ = result["oxygen_updates"]
    assert first["update_interval_s"] is None
    assert second["update_interval_s"] == 2
    assert second["update_rate_m3_s"] == 5
    assert second["time_s"] not in second["support_times_s"]

    nonuniform = audit_heat(heat([0, .5, 1.5, 2., 3.5, 6.5], [0, 4, 4, 4, 34, 64]))
    assert [row["update_interval_s"] for row in nonuniform["oxygen_updates"]] == [None, 3, 3]
    assert nonuniform["oxygen_updates"][-1]["update_rate_m3_s"] == 10


def test_suspicious_update_preserves_raw_array_and_due_support():
    t = np.arange(0, 60, .5)
    item = heat(t, 10 * np.floor(t / 2) + 80 * (t >= 30))
    original = item.process.copy()
    result = audit_heat(item)
    candidate, = result["suspicious_oxygen_updates"]
    assert candidate["time_s"] == 30
    assert candidate["sequence"] == 61
    assert candidate["delta_q_m3"] == 90
    assert candidate["support_count"] >= 4
    assert candidate["rate_ratio"] == 9
    assert candidate["increment_ratio"] == 9
    assert candidate == result["top_oxygen_increments"][0]
    np.testing.assert_array_equal(item.process, original)


def test_illegal_points_and_rollbacks_interrupt_interval_support():
    result = audit_heat(heat(np.arange(12), [0, 1, 2, 1, 3, np.nan, 4, 5, -1, 6, 7, 8]))
    assert [row["index"] for row in result["oxygen_rollbacks"]] == [3]
    assert [row["kind"] for row in result["illegal_observations"]["oxygen"]] == ["nonfinite", "negative"]
    rows = {row["index"]: row for row in result["oxygen_updates"]}
    assert rows[4]["update_interval_s"] is None
    assert rows[7]["update_interval_s"] is None
    assert rows[10]["update_interval_s"] is None
    json.dumps(result, allow_nan=False)


def test_joint_drop_has_independent_flanks_and_never_a_direction_anchor():
    t = np.arange(0, 20, .5)
    item = heat(t, 2 * t + 50 * (t >= 10), 10 * (t < 10), 20 * (t < 10))
    result = audit_heat(item, {"time_s": t, "flow": 3 * np.ones_like(t)})
    row, = result["joint_gas_drops"]
    assert row["time_s"] == 10
    assert row["delta_q_m3"] == 51
    assert row["delta_co2_m3_s"] == -10
    assert row["delta_co_m3_s"] == -20
    assert row["before_interval_s"] == [5.5, 9.5]
    assert row["after_interval_s"] == [10, 14]
    assert row["before_flow_m3_s"] == row["after_flow_m3_s"] == 2
    assert row["reconstructed_flow_m3_s"] == 3
    assert row["direction_anchor"] is False


def test_boundaries_not_extrapolated_or_padded_into_flanks_and_contrasts():
    t = np.arange(0, 35, .5)
    item = heat(t, 2 * t + 3 * np.maximum(0, t - 17), 10 * (t < 1), 20 * (t < 1))
    result = audit_heat(item)
    row, = result["joint_gas_drops"]
    assert row["before_flow_m3_s"] is None
    assert row["after_flow_m3_s"] == 2
    for contrast in result["oxygen_contrasts"]:
        peak, = contrast["full_positive"]
        assert peak["time_s"] == 17
        assert peak["left_mean_flow_m3_s"] == pytest.approx(2)
        assert peak["right_mean_flow_m3_s"] == pytest.approx(5)
        assert t[0] <= peak["input_interval_s"][0] <= peak["input_interval_s"][1] <= t[-1]
        assert contrast["valid_center_count"] == len(t) - 4 * contrast["half_width_s"]


def test_flow_coverage_requires_observed_sustained_interval_and_matching_times():
    t = np.arange(0, 35, .5)
    heats = [heat(t, t, heat_id=name) for name in ("stationary", "change")]
    flows = [{"flow": 5.0 * np.ones_like(t)}, {"flow": np.where((10 <= t) & (t <= 14), 9, 5)}]
    result = audit_inputs(heats, flows)
    row, = [row for row in result["flow_overlap"] if row["progress"] is None and row["threshold_m3_s"] == 8]
    assert row["heats_with_sustained_high_episodes"] == ["change"]
    episode, = result["heats"][1]["flow_support"]["full"]["thresholds"][1]["episodes"]
    assert episode["span_s"] == 4
    with pytest.raises(ValueError, match="match raw sample times"):
        audit_heat(heats[0], {"flow": t, "time_s": t + .5})
    json.dumps(result, allow_nan=False)
