import numpy as np
import pytest

from B.q2.events.detection import detect_events
from B.q2.events.synthetic import make_dataset


TIME = np.arange(0.0, 150.5, 0.5)


def cumulative(time, steps=()):
    oxygen = 4 * time
    for at, change in steps:
        oxygen += change * np.maximum(time - at, 0)
    return oxygen


def accepted(rows):
    return [row for row in rows if row["accepted"]]


@pytest.mark.parametrize("change", [3, -3])
def test_step_recovered_with_correct_sign_and_flow_levels(change):
    oxygen = cumulative(TIME, [(50, change)])
    events = accepted(detect_events(TIME, oxygen, heat_id="test"))
    assert len(events) == 1
    event = events[0]
    assert event["heat_id"] == "test"
    assert event["event_time_s"] == pytest.approx(50, abs=0.5)
    assert event["event_time_low_s"] <= 50 <= event["event_time_high_s"]
    assert event["sign"] == np.sign(change)
    assert event["flow_before_m3_s"] == pytest.approx(4)
    assert event["flow_after_m3_s"] == pytest.approx(4 + change)
    assert event["progress"] == pytest.approx(200 / oxygen[-1])
    assert event["event_q_increment_m3"] == pytest.approx(200)


def test_ramp_center_and_sustained_change_detected():
    flow = 4 + 3 * np.clip((TIME - 46) / 8, 0, 1)
    oxygen = np.r_[0, np.cumsum(0.25 * (flow[:-1] + flow[1:]))]
    event, = accepted(detect_events(TIME, oxygen))
    assert event["event_time_s"] == pytest.approx(50, abs=0.5)
    assert event["delta_flow_m3_s"] == pytest.approx(3)


def test_held_quantized_updates_distinguish_step_from_refresh():
    held_time = 2 * np.floor(TIME / 2)
    oxygen = np.floor(cumulative(held_time, [(50, 3)]))
    event, = accepted(detect_events(TIME, oxygen))
    assert event["event_time_s"] == pytest.approx(50, abs=2)
    assert event["event_time_low_s"] <= 50 <= event["event_time_high_s"]
    assert event["delta_flow_m3_s"] == pytest.approx(3)
    assert not detect_events(TIME, cumulative(held_time))


def test_constant_flow_and_flat_cumulative_have_no_events():
    assert not detect_events(TIME, cumulative(TIME))
    assert not detect_events(TIME, np.full_like(TIME, 5))


@pytest.mark.parametrize("pattern", [[2.5, 3.5, 2.0, 4.0], [1.0, 4.0, 1.5, 3.5, 2.0]])
def test_irregular_held_quantized_updates_do_not_block_a_sustained_step(pattern):
    intervals = np.tile(pattern, 20)
    update_times = np.r_[0.0, np.cumsum(intervals)]
    held_time = update_times[np.searchsorted(update_times, TIME, side="right") - 1]
    levels = np.floor(cumulative(held_time))
    assert not accepted(detect_events(TIME, levels))
    oxygen = np.floor(cumulative(held_time, [(48, 4)]))
    event, = accepted(detect_events(TIME, oxygen))
    assert event["event_time_s"] == pytest.approx(48, abs=4)


@pytest.mark.parametrize("persistent", [True, False])
def test_suspicious_persistent_update_or_isolated_spike_is_retained_and_rejected(persistent):
    oxygen = cumulative(TIME)
    selected = (TIME >= 50) if persistent else (TIME == 50)
    oxygen[selected] += 60
    events = detect_events(TIME, oxygen)
    assert events
    assert not accepted(events)
    assert any(row["reason"] == "suspect_oxygen_update" for row in events)


def test_separated_events_preserve_both_signs():
    oxygen = cumulative(TIME, [(50, 3), (95, -2)])
    events = accepted(detect_events(TIME, oxygen))
    assert [row["event_time_s"] for row in events] == pytest.approx([50, 95], abs=0.5)
    assert [row["sign"] for row in events] == [1, -1]


def test_distinct_peaks_nearby_do_not_merge_into_single_event():
    oxygen = cumulative(TIME, [(50, 4), (58, 4)])
    events = detect_events(TIME, oxygen)
    positive = [row for row in events if row["sign"] > 0 and row["source_scale_s"] == 4]
    assert [row["event_time_s"] for row in positive] == pytest.approx([50, 58], abs=0.5)
    assert not accepted(events)


@pytest.mark.parametrize("at", [5, 145])
def test_boundary_candidate_is_recorded_without_accepting_truncated_support(at):
    events = detect_events(TIME, cumulative(TIME, [(at, 6)]))
    assert events
    assert not accepted(events)
    assert any(row["reason"] == "insufficient_boundary_support" for row in events)


def test_missing_flank_does_not_create_interpolated_support():
    oxygen = cumulative(TIME, [(50, 3)])
    oxygen[(TIME >= 61) & (TIME <= 65)] = np.nan
    events = detect_events(TIME, oxygen)
    assert events
    assert not accepted(events)


@pytest.mark.parametrize("seed", [7301, 7302, 7303])
@pytest.mark.parametrize("scenario", ["fixed", "held_jump", "weak_excitation"])
def test_independent_generator_recovers_only_sustained_oxygen_changes(seed, scenario):
    heat, = make_dataset(seed, scenario, n_heats=1)
    events = accepted(detect_events(heat["time_s"], heat["oxygen_m3"]))
    if scenario == "weak_excitation":
        assert not events
        return
    truth = [row["source_time_s"] for row in heat["truth"]["events"]
             if row["kind"] == "oxygen_change"]
    assert [row["event_time_s"] for row in events] == pytest.approx(truth, abs=8)
