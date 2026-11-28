import inspect

import numpy as np
import pytest
from scipy.integrate import quad

from B.q2.events.response import centered_fir_features, event_response
from B.q2.robust import IntegralFlow


def _flow(q0=8, slope=0):
    time = np.arange(121, dtype=float)
    oxygen = 150 + q0 * time + slope * time**2 / 2
    return IntegralFlow(time, oxygen, knot_s=120, penalty=0)


@pytest.mark.parametrize("delay", [0, 7, -20])
@pytest.mark.parametrize("tau", [0, 4])
def test_step_arrival_and_first_order_response(delay, tau):
    event = 32
    arrival = event + delay
    time = np.array([0, arrival - 2, arrival - 0.001, arrival, arrival + 3, 90])
    result = event_response(time, _flow(), event, 5, delay, 0, tau)
    elapsed = np.maximum(time - arrival, 0.0)
    forcing = np.where(time >= arrival, 3.0, 0.0)
    expected = forcing if tau == 0 else -3 * np.expm1(-elapsed / tau)
    np.testing.assert_allclose(result["forcing"], forcing, atol=1e-12)
    np.testing.assert_allclose(result["z"], expected, atol=1e-12)
    np.testing.assert_array_equal(result["arrived"], time >= arrival)
    assert result["valid"].all()
    assert result["arrival_time_s"] == arrival
    assert result["z"][2] == 0


@pytest.mark.parametrize("beta", [-0.4, 0.75])
def test_variable_flow_clock_and_integration_converge(beta):
    flow = _flow(2, 0.07)
    time = np.array([4, 23, 35, 49, 73, 90, 120])
    event, baseline, delay, tau = 23, 2.3, 9, 11
    linear = 1 + beta * (2 / 5 - 1)
    quadratic = beta * 0.07 / 10

    def clock(t):
        return linear * t + quadratic * t**2

    def inverse(value):
        return 2 * value / (linear + np.sqrt(linear**2 + 4 * quadratic * value))

    arrival = inverse(clock(event) + delay)

    def convolution(t):
        if t <= arrival:
            return 0.0
        return quad(
            lambda u: np.exp((u - t) / tau) / tau * (2 + 0.07 * inverse(clock(u) - delay) - baseline),
            arrival, t,
        )[0]

    coarse = event_response(time, flow, event, baseline, delay, beta, tau)
    fine = event_response(time, flow, event, baseline, delay, beta, tau, max_step_s=0.125)
    np.testing.assert_allclose(coarse["arrival_time_s"], arrival)
    arrived = time >= arrival
    source = coarse["input_time_s"][arrived]
    np.testing.assert_allclose(clock(time[arrived]) - clock(source), delay)
    assert np.all(np.diff(source) > 0)
    exact = np.array([convolution(t) for t in time])
    assert np.max(np.abs(coarse["z"] - exact)) < 3e-5
    assert np.max(np.abs(fine["z"] - exact)) < np.max(np.abs(coarse["z"] - exact)) / 8


def test_record_boundaries_and_missing_history():
    flow = _flow()
    forward = event_response([-3, 0, 105, 120, 121], flow, 10, 5, 3, 0, 0)
    np.testing.assert_array_equal(forward["valid"], [False, True, True, True, False])
    assert np.isnan(forward["z"][0])
    assert forward["z"][1] == 0
    assert np.isnan(forward["input_time_s"][[0, 1, 4]]).all()
    reverse = event_response([0, 100, 101, 120], flow, 30, 5, -20, 0, 3)
    np.testing.assert_array_equal(reverse["valid"], [True, True, False, False])
    assert reverse["input_time_s"][1] == 120
    assert np.isnan(reverse["z"][2:]).all()
    missing = event_response([0, 10], flow, 8, 5, -20, 0, 3)
    assert not missing["valid"].any()
    beyond_record = event_response([110, 120, 125], flow, 115, 5, 15, 0.5, 3)
    assert np.isnan(beyond_record["arrival_time_s"])
    assert beyond_record["metadata"]["arrival_after_record"]
    np.testing.assert_array_equal(beyond_record["valid"], [True, True, False])
    shifted = event_response([0, 4, 124, 125], flow, 20, 5, 3, 0.5, 3, source_shift_s=4)
    np.testing.assert_array_equal(shifted["valid"], [False, True, True, False])


def test_global_oxygen_clock_shift_and_event_relocation():
    flow = _flow(4, 0.05)
    time = np.arange(10.0, 81)
    arguments = (flow, 25, 5, 6, 0.3, 2)
    reference = event_response(time, *arguments)
    translated = event_response(time + 4, *arguments, source_shift_s=4)
    for key in ("z", "input_time_s", "lag_s"):
        np.testing.assert_allclose(reference[key], translated[key])
    assert translated["arrival_time_s"] == pytest.approx(reference["arrival_time_s"] + 4)
    later_event = event_response(time, flow, 29, 5, 6, 0.3, 2)
    assert later_event["arrival_time_s"] > reference["arrival_time_s"]
    assert not np.allclose(later_event["z"], reference["z"])


def test_clock_validation_and_oxygen_only_fir():
    flow = _flow()
    times = [10, 31, 32, 35, 36]
    assert not {"gas", "gas_history"} & inspect.signature(event_response).parameters.keys()
    features = centered_fir_features(times, flow, 32, 5, [0, 4])
    np.testing.assert_allclose(features, [[0, 0], [0, 0], [3, 0], [3, 0], [3, 3]])
    with pytest.raises(ValueError, match="speed"):
        event_response(times, _flow(0), 32, 0, 4, 1, 0)
    with pytest.raises(ValueError, match="direction diagnostic"):
        event_response(times, flow, 32, 5, -4, 0.5, 0)
    with pytest.raises(ValueError, match="strictly increasing"):
        event_response(times[::-1], flow, 32, 5, 4, 0.5, 0)
    with pytest.raises(ValueError, match="nonnegative lags"):
        centered_fir_features(times, flow, 32, 5, [-4, 0])
