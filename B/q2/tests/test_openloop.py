import numpy as np
import pytest

from B.q2.openloop import (TransportClock, design_matrix, fit_equal_heat,
                           make_features, predict_equal_heat)
from B.q2.robust import IntegralFlow


def _flow(q0, q1, duration=20, start=0):
    elapsed = np.arange(0, duration + .5, .5)
    oxygen = 125 + q0 * elapsed + (q1 - q0) * elapsed**2 / (2 * duration)
    return IntegralFlow(start + elapsed, oxygen, knot_s=duration, penalty=0)


@pytest.mark.parametrize("beta", [-.25, 0, .5, 1])
def test_constant_flow_clock_and_positive_delay(beta):
    flow = _flow(10, 10, start=2)
    clock = TransportClock(flow, beta)
    speed = 1 + beta
    np.testing.assert_allclose(clock.evaluate([2, 7, 22]), speed * np.array([0, 5, 20]))
    np.testing.assert_allclose(clock.speed([2, 7, 22]), speed)
    np.testing.assert_allclose(clock.inverse(speed * np.array([0, 5, 20])), [2, 7, 22])
    result = make_features(flow.time, flow, 5, beta, 0)
    m = result["clock_support"]
    np.testing.assert_allclose(result["effective_delay_s"][m], 5 / speed)
    np.testing.assert_allclose(result["input_t_s"][m] + 5 / speed, flow.time[m])
    assert np.isnan(result["input_t_s"][~m]).all()
    assert np.isnan(result["input_flow"][~m]).all()
    np.testing.assert_allclose(result["response"], 10)


@pytest.mark.parametrize("q0,q1", [(1, 11), (11, 1)])
def test_varying_flow_clock_matches_independent_quadratic(q0, q1):
    flow = _flow(q0, q1)
    time = np.linspace(0, 20, 41)
    beta = .5
    expected = .5 * time + .1 * (q0 * time + (q1 - q0) * time**2 / 40)
    clock = TransportClock(flow, beta)
    np.testing.assert_allclose(clock.evaluate(time), expected)
    np.testing.assert_allclose(clock.inverse(expected[1:-1]), time[1:-1])
    assert np.all(np.diff(clock.evaluate(time)) > 0)
    assert np.isnan(clock.evaluate([-1, 21])).all()
    assert np.isnan(clock.speed([-1, 21])).all()
    assert np.isnan(clock.inverse([-1, clock.evaluate(20) + 1])).all()
    result = make_features(time, flow, 4, beta, 0)
    supported = result["clock_support"]
    source = result["input_t_s"][supported]
    expected_source = .5 * source + .1 * (q0 * source + (q1 - q0) * source**2 / 40)
    np.testing.assert_allclose(expected[supported] - expected_source, 4)


def test_zero_and_negative_clock_speeds_are_rejected():
    with pytest.raises(ValueError, match="speed"):
        TransportClock(_flow(0, 0), 1)
    with pytest.raises(ValueError, match="speed"):
        TransportClock(_flow(1, 30), -.25)


def test_ramp_response_matches_exact_analytic_solution():
    flow = _flow(2, 8)
    time = flow.time
    response_s = 3
    result = make_features(time, flow, 0, 0, response_s)
    expected = 2 + .3 * (time - response_s * (1 - np.exp(-time / response_s)))
    np.testing.assert_allclose(result["response"], expected)
    assert result["clock_support"].all()


def test_step_response_after_sampled_transition_and_initial_assumption():
    flow = _flow(5, 5)
    time = flow.time
    response_s = 2
    result = make_features(time, flow, 4, 0, response_s, "zero")
    # With sampled linear forcing, the sharp step occupies the interval
    # from 3.5 to 4 s. After that interval the input is exactly constant.
    at_step = 10 * (.5 - response_s * (1 - np.exp(-.5 / response_s)))
    expected = 5 + (at_step - 5) * np.exp(-(time[time >= 4] - 4) / response_s)
    np.testing.assert_allclose(result["response"][time < 4], 0)
    np.testing.assert_allclose(result["response"][time >= 4], expected)
    assert not result["clock_support"][time < 4].any()
    assert result["metadata"]["prehistory_assumption"] == "zero flow"
    direct = make_features(time, flow, 4, 0, 0, "zero")
    np.testing.assert_array_equal(direct["response"], direct["forcing_flow"])


def test_negative_delay_has_missing_future_and_features_ignore_gas_values():
    flow = _flow(2, 8)
    time = flow.time
    flow.gas = np.zeros(time.shape)
    original = make_features(time, flow, -3, 0, 4)
    flow.gas[:] = 1e9
    changed = make_features(time, flow, -3, 0, 4)
    m = time <= 17
    np.testing.assert_array_equal(original["clock_support"], m)
    np.testing.assert_array_equal(original["input_t_s"][m], time[m] + 3)
    np.testing.assert_array_equal(original["effective_delay_s"][m], -3)
    assert np.isfinite(original["response"][m]).all()
    for key in ("input_t_s", "input_flow", "forcing_flow", "response"):
        assert np.isnan(original[key][~m]).all()
        np.testing.assert_array_equal(original[key], changed[key])
    with pytest.raises(ValueError, match="domain"):
        make_features(np.r_[time, 21], flow, -3, 0, 4)


def _regression_rows(heat_id, time, oxygen, response, y):
    return {"heat_id": heat_id, "time_s": time, "oxygen_progress_m3": oxygen,
            "response": response, "y": y}


def test_equal_heat_weights_and_frozen_training_ids():
    time = np.array([0., 1., 2.])
    long_time = np.tile(time, 10)
    short = _regression_rows("A", time, time, np.full(3, np.nan), np.zeros(3))
    long = _regression_rows("B", long_time, long_time, np.full(30, np.nan), np.full(30, 10.))
    fit = fit_equal_heat([short, long], "time", 0, include_input=False)
    assert fit["train_heat_ids"] == ["A", "B"]
    np.testing.assert_allclose(predict_equal_heat(fit, short), 5)
    np.testing.assert_allclose(predict_equal_heat(fit, long), 5)
    assert np.all(design_matrix(time, time, time, 0)[:, 3] == 0)


@pytest.mark.parametrize("nuisance", ["time", "oxygen"])
def test_lstsq_recovers_independent_coefficients_without_clipping(nuisance):
    time = np.arange(0., 600., 5.)
    oxygen = 300 * np.log1p(time / 25)
    response = np.sin(time / 19)
    u = time / 600 if nuisance == "time" else oxygen / 1000
    coeff = [-2., 3., -4., 1., -2.5]
    y = -2 + 3*u - 4*u**2 + np.exp(-time/15) - 2.5*response
    rows = _regression_rows("training", time, oxygen, response, y)
    fit = fit_equal_heat([rows], nuisance, 15)
    np.testing.assert_allclose(fit["coefficients"], coeff)
    predictions = predict_equal_heat(fit, rows)
    assert np.min(predictions) < 0
    np.testing.assert_allclose(predictions, y, atol=1e-12)
