"""Independent physical/numerical checks, not copied estimator outputs."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
from B.q2.identification.model import VolumeClock, filter_forcing, make_window
from B.q2.identification.synthetic import generate, as_record
from B.q2.identification.data import settings
from B.q2.identification.fit import Fitter


def test_constant_flow_delay_and_boundaries():
    clock = VolumeClock([0, 200], [5, 5])
    left, right = clock.pair(np.array([10., 40., 100.]), 100.)
    assert np.isnan(left[0])
    np.testing.assert_allclose(left[1:], [20, 80], atol=1e-10)
    np.testing.assert_allclose(left[1:], right[1:])
    np.testing.assert_array_equal(clock.pair(np.array([0., 10.]), 0)[0], [0, 10])
    assert np.isnan(clock.inverse_bounds(np.array([-1., 1001.]))[0]).all()


def test_variable_flow_inverse_against_independent_integral_root():
    knots, rates = np.array([0., 20., 80., 200.]), np.array([3., 9., 4., 7.])
    clock = VolumeClock(knots, rates)
    for t in (80., 100., 170.):
        expected = brentq(lambda a: quad(lambda r: np.interp(r, knots, rates), a, t,
                                         points=[v for v in knots if a < v < t])[0] - 90., 0, t)
        actual = clock.pair(np.array([t]), 90.)[0][0]
        assert abs(actual - expected) < 1e-8


def test_plateau_inverse_is_interval_not_a_fake_point():
    clock = VolumeClock([0, 10, 20, 30, 40], [5, 0, 0, 0, 5])
    left, right = clock.inverse_bounds(np.array([25.]))
    np.testing.assert_allclose([left[0], right[0]], [10., 30.])


@pytest.mark.parametrize("response", [0., .1, 5., 30.])
def test_filter_against_ode_with_linear_forcing(response):
    time = np.arange(0, 30.01, .5)
    force = np.column_stack([2 + .3*time, 10 - .2*time])
    actual = filter_forcing(time, force, response)
    if response == 0:
        np.testing.assert_allclose(actual, force)
    else:
        expected = solve_ivp(lambda t, y: (np.array([2 + .3*t, 10 - .2*t]) - y)/response,
                             [0,30], [0., 0.], t_eval=time, rtol=1e-10, atol=1e-11).y.T
        np.testing.assert_allclose(actual, expected, atol=2e-8)


def test_independent_generator_step_convergence():
    knots = np.arange(0., 601., 10)
    rates = 6 + 2*np.sin(knots/13)
    first = generate(knots,rates,180.,15.,"CO2",123,step=.1)
    second = generate(knots,rates,180.,15.,"CO2",123,step=.05)
    assert np.max(abs(first['y'] - second['y'])) < .002
    assert np.max(abs(first['truth_tau'] - second['truth_tau'])) < .002


def test_joint_fit_recovers_independent_known_theta_and_T():
    cfg = settings()
    cfg.update(refine_starts=2, target_end_guard_s=60)
    clock = VolumeClock(np.arange(0., 601., 10), 6 + 2.6*np.sin(np.arange(0.,601.,10)/13))
    generated = generate(clock.knots,clock.rates,180.,15.,"CO2",412)
    record = as_record('known',clock,generated)
    window = make_window(record,6.,clock.volumes[-1],cfg)
    best,_ = Fitter(window,cfg).fit(record.observed[window.indices],'dynamic')
    assert abs(best['theta_m3'] - 180.) < 5
    assert abs(best['T_s'] - 15.) < 2


def test_common_window_independent_of_gas_values_and_trial_theta():
    cfg = settings()
    clock = VolumeClock([0, 600],[5,5])
    generated = generate(clock.knots,clock.rates,100.,15.,'CO',81)
    record = as_record('held-out',clock,generated)
    a = make_window(record,5.,3000.,cfg)
    record.observed[:] = 1e7
    b = make_window(record,5.,3000.,cfg)
    np.testing.assert_array_equal(a.indices,b.indices)
    np.testing.assert_array_equal(a.score,b.score)
    assert a.status == b.status == 'scored'


def test_optimizer_out_of_bounds_probe_cannot_become_a_negative_clock():
    cfg = settings()
    clock = VolumeClock([0, 600], [5,5])
    generated = generate(clock.knots,clock.rates,100.,15.,'CO2',812)
    record = as_record('boundaries',clock,generated)
    window = make_window(record,5.,3000.,cfg)
    fitter = Fitter(window,cfg)
    y = record.observed[window.indices]
    assert fitter.bounded_loss(y,'dynamic',[-1.,15.],[(0.,60.),(.05,60.)]) > 1e90
    # A floating point excursion below zero has the same physical zero delay.
    np.testing.assert_allclose(
        fitter.bounded_loss(y,'dynamic',[-1e-15,15.],[(0.,60.),(.05,60.)]),
        fitter.evaluate(y,'dynamic',0.,15.)['mse'])
