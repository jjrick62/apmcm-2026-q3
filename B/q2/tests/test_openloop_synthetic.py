import numpy as np
import pytest

from B.q2.openloop_synthetic import SCENARIOS, _input_times, _integrate, synthetic_heat


def test_seed_repeats_the_complete_observed_heat_and_changes_the_events():
    heat, truth = synthetic_heat(17, "flow")
    repeated, repeated_truth = synthetic_heat(17, "flow")
    other, other_truth = synthetic_heat(18, "flow")
    np.testing.assert_array_equal(heat.process, repeated.process)
    np.testing.assert_array_equal(truth["q_true"], repeated_truth["q_true"])
    np.testing.assert_array_equal(truth["true_input_t_s"], repeated_truth["true_input_t_s"])
    assert heat.heat_id != other.heat_id
    q = truth["q_true"]
    assert np.ptp(q) > 6.0
    assert np.count_nonzero(np.diff(q > 6.0)) >= 8
    assert not np.array_equal(q > 6.0, other_truth["q_true"] > 6.0)
    assert truth["initial_z"]["CO2"] != truth["initial_z"]["CO"]


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_quantized_oxygen_and_gas_refresh_are_observed_on_half_second_grid(scenario):
    heat, truth = synthetic_heat(91, scenario, duration_s=120)
    q, co2, co = heat.process.T
    assert q[0] == 2.0
    assert np.isfinite(heat.process).all()
    assert np.min(heat.process) >= 0
    assert np.all(np.diff(q) >= 0)
    np.testing.assert_array_equal(heat.time_s, 0.5 * (heat.sequence - 1))
    np.testing.assert_allclose(q / 0.01, np.rint(q / 0.01))
    index = heat.sequence - 1
    np.testing.assert_array_equal(q, q[index - index % 3])
    assert np.all(np.diff(q[::3]) > 0)
    for gas, values in zip(("CO2", "CO"), (co2, co)):
        refresh = index - index % truth["gas_hold_samples"][gas]
        np.testing.assert_array_equal(values, values[refresh])
        np.testing.assert_array_equal(truth["gas_sample_time_s"][gas], heat.time_s[refresh])
        assert np.max(np.abs(values - truth["gas_true"][gas][refresh])) <= (
            truth["gas_noise_uniform_half_width_m3_s"][gas] + 1e-12
        )
    if scenario == "all_zero":
        assert np.all(co2 == 0) and np.all(co == 0)
    else:
        assert not np.array_equal(co2, co)


@pytest.mark.parametrize("scenario,sign", [("fixed", 1), ("flow", 1), ("reverse_flow", 1),
                                            ("leading", -1), ("zero_delay", 0)])
def test_transport_sign_no_foldback_and_refresh_age(scenario, sign):
    heat, truth = synthetic_heat(23, scenario)
    source = truth["true_input_t_s"]
    delay = truth["true_effective_delay_s"]
    assert truth["identifiable"]
    assert truth["positive_transport"] == (sign > 0)
    assert np.all(np.diff(source) > 0)
    np.testing.assert_allclose(np.sign(np.round(delay, 10)), sign)
    np.testing.assert_allclose(source + delay, heat.time_s)
    if scenario == "flow":
        assert np.ptp(delay) > 18
    if scenario == "reverse_flow":
        assert np.ptp(delay) > 7
    if scenario in ("flow", "reverse_flow"):
        correlation = np.corrcoef(truth["q_true"], delay)[0, 1]
        assert np.sign(correlation) == -np.sign(truth["beta"])
    for gas, sample_t in truth["gas_sample_time_s"].items():
        held_delay = truth["held_true_effective_delay_s"][gas]
        held_source = truth["held_true_input_t_s"][gas]
        np.testing.assert_allclose(held_source + held_delay, sample_t)
        np.testing.assert_allclose(heat.time_s - held_source, held_delay + heat.time_s - sample_t)


@pytest.mark.parametrize("scenario", ["independent", "shared_stage", "all_zero"])
def test_controls_have_no_known_oxygen_transport(scenario):
    _, truth = synthetic_heat(19, scenario)
    assert not truth["identifiable"]
    assert not truth["positive_transport"]
    assert not truth["flow_dependent"]
    for field in ("d_ref", "beta", "true_input_t_s", "true_effective_delay_s"):
        assert truth[field] is None
    assert all(value is None for value in truth["held_true_input_t_s"].values())
    assert all(value is None for value in truth["held_true_effective_delay_s"].values())
    if scenario == "shared_stage":
        stage = (truth["cumulative_q_true_m3"] - truth["initial_q_m3"]) / truth["stage_volume_scale_m3"]
        for gas, coefficients in truth["stage_coefficients"].items():
            np.testing.assert_allclose(truth["gas_true"][gas], np.polynomial.polynomial.polyval(stage, coefficients))


def test_fine_step_volume_and_constant_flow_clock_have_analytic_units():
    time_s = np.arange(801) / 10
    flow_m3_s = np.full_like(time_s, 8.0)
    np.testing.assert_allclose(_integrate(time_s, flow_m3_s), 8 * time_s)
    for d_ref in (-20.0, 0.0, 25.0):
        for beta in (-0.2, 0.0, 0.75):
            target_s = time_s[350:550]
            source_s = _input_times(time_s, flow_m3_s, target_s, d_ref, beta)
            np.testing.assert_allclose(target_s - source_s, d_ref / (1 + beta * (8 / 5 - 1)), atol=1e-10)
    assert np.isnan(_input_times(time_s, flow_m3_s, [0.0], 1.0, 0.0)[0])


@pytest.mark.parametrize("bad_flow", [-1.0, np.nan, np.inf])
def test_invalid_flow_cannot_enter_transport_clock(bad_flow):
    with pytest.raises(ValueError, match="flow must be finite and nonnegative"):
        _input_times(np.array([0.0, 1.0]), np.array([5.0, bad_flow]), [0.5], 0.0, 0.75)
