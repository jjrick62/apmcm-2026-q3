import numpy as np
import pytest

from B.q2.events.descriptive import VALIDATION, describe
from B.q2.events.experiment import CONFIG, read_json
from B.q2.events.prepare import prepare_records


@pytest.fixture
def local_event():
    cfg = read_json(CONFIG) | {
        "delays_ref_s": [0, 10, 20, 30],
        "betas": [0, 0.5],
        "response_s": [0, 5, 15],
    }
    time = np.arange(0.0, 250.5, 0.5)
    oxygen = 10 + 3 * time + 4 * np.maximum(time - 60, 0)
    prepared = prepare_records([{
        "heat_id": "test", "time_s": time, "oxygen_m3": oxygen,
        "gas": np.zeros((len(time), 2)),
    }], cfg)
    targets = prepared["targets"]["test"]
    event_time = targets[0]["event_time_s"]
    relative = (np.array([row["observation_s"] for row in targets]) - event_time) / 60
    return prepared, cfg, relative


def test_description_recovers_local_response_and_leaves_labels_intact(local_event):
    prepared, cfg, relative = local_event
    data = prepared["data"]["test"]
    z = data["X"]["d20_b0_T15"][:, -1]
    data["y"][:] = np.column_stack([5 + 3 * relative + 2 * z, 11 - relative - z])
    original = data["y"].copy()
    designs = {candidate_id: design.copy() for candidate_id, design in data["X"].items()}
    rows, profiles = describe(prepared, cfg)
    assert {row["gas"] for row in rows} == {"CO2", "CO"}
    assert len(profiles) == 2
    for row in rows:
        assert row["target_rows"] == len(relative)
        assert row["best_candidate_id"] == "d20_b0_T15"
        assert row["conditional_arrival_delay_s"] == pytest.approx(20)
        assert (row["near_delay_low_s"], row["near_delay_high_s"]) == (20, 20)
        assert not row["delay_boundary_touched"]
        assert row["local_mae"] < 1e-12 < row["background_mae"]
        assert row["local_rmse"] < 1e-12
        assert row["physical_delay_s"] is None
        assert row["validation"] == VALIDATION
    np.testing.assert_array_equal(data["y"], original)
    for candidate_id, design in designs.items():
        np.testing.assert_array_equal(data["X"][candidate_id], design)


def test_background_only_keeps_all_parameters_and_reaches_both_delay_boundaries(local_event):
    prepared, cfg, relative = local_event
    prepared["data"]["test"]["y"][:] = np.column_stack([5 + 3 * relative, 7 - relative])
    rows, profiles = describe(prepared, cfg)
    candidates = {row["id"] for row in prepared["candidates"] if row["kind"] == "response"}
    for row in rows:
        assert row["delay_boundary_touched"]
        assert (row["near_delay_low_s"], row["near_delay_high_s"]) == (0, 30)
        assert row["near_parameter_count"] == len(candidates)
        assert {fit["candidate_id"] for fit in profiles if fit["gas"] == row["gas"]} == candidates


def test_nonconstant_flow_uses_integrated_arrival_time(local_event):
    prepared, cfg, relative = local_event
    data = prepared["data"]["test"]
    z = data["X"]["d10_b0.5_T5"][:, -1]
    data["y"][:] = np.column_stack([5 + 3 * relative + 2 * z, 11 - relative - z])
    rows, _ = describe(prepared, cfg)
    row = rows[0]
    assert row["best_candidate_id"] == "d10_b0.5_T5"
    arrival_delay = row["conditional_arrival_delay_s"]
    journey = np.linspace(row["event_time_s"], row["event_time_s"] + arrival_delay, 1001)
    live_flow = prepared["flows"]["test"](journey, derivative=1)
    speed = 1 + 0.5 * (live_flow / cfg["q_ref_m3_s"] - 1)
    integral = np.mean((speed[:-1] + speed[1:]) / 2) * arrival_delay
    assert integral == pytest.approx(10, abs=1e-5)
    constant_flow_delay = 10 / (1 + 0.5 * (row["q_after_m3_s"] / cfg["q_ref_m3_s"] - 1))
    assert abs(constant_flow_delay - arrival_delay) > 0.1
