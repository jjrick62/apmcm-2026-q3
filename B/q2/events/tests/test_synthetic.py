import numpy as np
import pytest

from B.q2.events.synthetic import SCENARIOS, make_dataset


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_public_data_have_reproducible_held_records_and_spaced_oxygen_events(scenario):
    heat, other = make_dataset(793, scenario, n_heats=2)
    repeated = make_dataset(793, scenario, n_heats=1)[0]
    time = heat["time_s"]
    assert time[0] == 0.0
    assert 780 < time[-1] < 820
    np.testing.assert_array_equal(np.diff(time), 0.5)
    assert heat["heat_id"] != other["heat_id"]
    assert heat["gas"].shape == (len(time), 2)
    assert np.isfinite(heat["gas"]).all() and np.all(heat["gas"] > 0)
    assert np.all(np.diff(heat["oxygen_m3"]) >= 0)
    assert heat["oxygen_m3"][0] > 0
    for key in ("time_s", "oxygen_m3", "gas"):
        np.testing.assert_array_equal(heat[key], repeated[key])
    for values, hold in zip([heat["oxygen_m3"], *heat["gas"].T], (3, 2, 3)):
        np.testing.assert_array_equal(values, np.repeat(values[::hold], hold)[:len(time)])
    for item in (heat, other):
        changes = [e for e in item["truth"]["events"] if e["kind"] == "oxygen_change"]
        assert len(changes) in (2, 3)
        assert np.min(np.diff([e["source_time_s"] for e in changes])) >= 140
        assert np.all((item["truth"]["flow_true_m3_s"] >= 3) & (item["truth"]["flow_true_m3_s"] <= 9))


@pytest.mark.parametrize("scenario, delay", [("fixed", 20.0), ("leading", -20.0), ("zero_delay", 0.0)])
def test_signed_constant_transport_is_separate_from_gas_response(scenario, delay):
    heat = make_dataset(3083, scenario, n_heats=1)[0]
    truth = heat["truth"]
    assert truth["positive_transport"] == (delay > 0)
    assert truth["response_s"][0] < truth["response_s"][1]
    for event in truth["events"]:
        assert event["delay_s"] == pytest.approx(delay)
        assert event["arrival_time_s"] == pytest.approx(event["source_time_s"] + delay)
    event = truth["events"][0]
    arrival = event["arrival_time_s"]
    # After arrival, a single oxygen step contributes the closed-form response
    # Δq(1 - exp(-t/T)). Small nuisance flows and smooth background give a
    # bounded deviation from that ideal over this short interval.
    t = heat["time_s"]
    pre = np.flatnonzero(t <= arrival)[-1]
    after = np.flatnonzero(t <= arrival + 18)[-1]
    step = event["flow_after_m3_s"] - event["flow_before_m3_s"]
    expected = step * np.asarray(truth["gain"]) * (
        1 - np.exp(-(t[after] - arrival) / np.asarray(truth["response_s"]))
    )
    observed = truth["gas_true_m3_s"][after] - truth["gas_true_m3_s"][pre]
    np.testing.assert_allclose(observed, expected, atol=0.18)


@pytest.mark.parametrize("scenario,beta", [("flow", 0.75), ("reverse_flow", -0.20)])
def test_flow_dependent_delay_integrates_speed_over_the_trip(scenario, beta):
    heats = make_dataset(4101, scenario, n_heats=2)
    delays = []
    for heat in heats:
        truth = heat["truth"]
        assert truth["d_ref_s"] == 30.0
        assert truth["beta"] == beta
        for event in truth["events"]:
            delays.append(event["delay_s"])
            speed = 1 + beta * (event["flow_after_m3_s"] / 5 - 1)
            # Post-event flow can vary by up to 0.12 m³/s around the first level.
            budget_error = abs(speed * event["delay_s"] - 30.0)
            assert budget_error <= abs(beta) * 0.12 / 5 * event["delay_s"]
    assert np.ptp(delays) > (10 if beta > 0 else 2)


def test_no_transport_controls_and_weak_excitation_have_distinct_truth():
    for scenario in ("independent", "shared_stage", "held_jump"):
        truth = make_dataset(28, scenario, n_heats=1)[0]["truth"]
        assert truth["d_ref_s"] is None and not truth["positive_transport"]
        assert all(event["delay_s"] is None for event in truth["events"])
    weak_truth = make_dataset(28, "weak_excitation", n_heats=1)[0]["truth"]
    assert weak_truth["positive_transport"]
    assert np.ptp(weak_truth["flow_true_m3_s"]) < 0.25


def test_meter_jump_persists_in_oxygen_and_aligns_with_gas_artifact():
    heat = make_dataset(173, "held_jump", n_heats=1)[0]
    truth = heat["truth"]
    event, = [e for e in truth["events"] if e["kind"] == "meter_jump"]
    i = np.searchsorted(heat["time_s"], event["source_time_s"])
    assert event["flow_before_m3_s"] == event["flow_after_m3_s"]
    for j in (i, i + 3, i + 150):
        assert heat["oxygen_m3"][j] - truth["cumulative_true_m3"][j] == pytest.approx(
            event["oxygen_jump_m3"], abs=0.025,
        )
    assert heat["oxygen_m3"][i - 3] == pytest.approx(truth["cumulative_true_m3"][i - 3], abs=0.025)
    np.testing.assert_allclose(heat["gas"][i] - heat["gas"][i - 1], event["gas_jump_m3_s"], atol=0.35)
