"""Unit tests for delay_model.py; run with python -m unittest discover."""
from __future__ import annotations

import unittest

import numpy as np

try:
    from .delay_model import DelayParameters, OxygenClock, first_order_response
except ImportError:  # direct discovery from src/q2
    from delay_model import DelayParameters, OxygenClock, first_order_response


class OxygenClockTests(unittest.TestCase):
    def test_constant_flow_limits(self):
        time = np.arange(0.0, 100.5, 0.5)
        q = np.full_like(time, 4.0)
        for gamma in (0.0, 0.3, 1.0, 1.7):
            clock = OxygenClock(time, q, q_ref_m3_s=5.0, gamma=gamma)
            expected = 20.0 * (4.0 / 5.0) ** (-gamma)
            self.assertAlmostEqual(clock.constant_flow_delay(4.0, 20.0), expected, places=12)
            source = clock.source_time(np.array([80.0]), 20.0)[0]
            self.assertAlmostEqual(80.0 - source, expected, places=10)

    def test_gamma_zero_is_fixed_even_at_zero_flow(self):
        time = np.array([0.0, 5.0, 10.0, 20.0])
        clock = OxygenClock(time, [2.0, 0.0, 0.0, 3.0], gamma=0.0)
        np.testing.assert_allclose(clock.integral(time), time)
        left, right = clock.inverse_bounds(clock.integral(time) - 5.0)
        np.testing.assert_allclose(left[1:], time[1:] - 5.0)
        np.testing.assert_allclose(right[1:], time[1:] - 5.0)
        self.assertTrue(np.isnan(left[0]) and np.isnan(right[0]))

    def test_piecewise_linear_integral_and_inverse(self):
        time = np.array([0.0, 2.0, 5.0, 8.0, 12.0])
        flow = np.array([1.0, 3.0, 2.0, 4.0, 0.5])
        for gamma in (0.0, 0.2, 1.0, 1.8):
            clock = OxygenClock(time, flow, gamma=gamma)
            targets = np.linspace(0.0, clock.cumulative[-1], 101)
            left, right = clock.inverse_bounds(targets)
            np.testing.assert_allclose(clock.integral(left), targets, rtol=2e-11, atol=2e-11)
            np.testing.assert_allclose(clock.integral(right), targets, rtol=2e-11, atol=2e-11)
            np.testing.assert_allclose(left, right, rtol=0.0, atol=1e-10)

    def test_zero_flow_plateau_is_explicit(self):
        time = np.array([0.0, 2.0, 6.0, 10.0])
        flow = np.array([1.0, 1.0, 0.0, 0.0])
        clock = OxygenClock(time, flow, gamma=1.0)
        left, right = clock.inverse_bounds(np.array([0.8, 0.4, 0.9]))
        self.assertAlmostEqual(left[0], 6.0)
        self.assertAlmostEqual(right[0], 10.0)
        self.assertAlmostEqual(left[1], 2.0)
        self.assertAlmostEqual(right[1], 2.0)
        self.assertTrue(np.isnan(left[2]))

    def test_q_ref_reparameterization_preserves_source_mapping(self):
        time = np.arange(0.0, 120.0, 3.0)
        flow = 4.0 + np.sin(time / 17.0) + 0.2 * np.cos(time / 3.0)
        gamma, tau5 = 0.65, 31.0
        a = OxygenClock(time, flow, q_ref_m3_s=5.0, gamma=gamma)
        b = OxygenClock(time, flow, q_ref_m3_s=7.0, gamma=gamma)
        tau7 = tau5 * (5.0 / 7.0) ** gamma
        grid = np.arange(80.0, 110.0, 0.5)
        np.testing.assert_allclose(a.source_time(grid, tau5), b.source_time(grid, tau7),
                                   rtol=2e-10, atol=2e-10)

    def test_delay_is_causal_and_monotone_in_constant_flow(self):
        clock = OxygenClock([0.0, 100.0], [5.0, 5.0], gamma=0.8)
        q = np.array([2.0, 3.0, 4.0, 5.0, 7.0])
        delay = clock.constant_flow_delay(q, 25.0)
        self.assertTrue(np.all(np.diff(delay) < 0))
        self.assertTrue(np.all(delay > 0))
        self.assertTrue(np.isnan(clock.source_time(20.0, 25.0)))

    def test_parameter_validation(self):
        for kwargs in ({"tau_ref_s": -1.0, "gamma": 0.0},
                       {"tau_ref_s": 1.0, "gamma": -0.1},
                       {"tau_ref_s": 1.0, "gamma": 0.0, "response_s": -1.0}):
            with self.assertRaises(ValueError):
                DelayParameters(**kwargs).validate()


class ResponseTests(unittest.TestCase):
    def test_zero_response(self):
        time = np.arange(0.0, 4.0, 0.5)
        forcing = np.sin(time)
        np.testing.assert_array_equal(first_order_response(time, forcing, 0.0, initial=9.0), forcing)

    def test_constant_forcing_analytic(self):
        time = np.arange(0.0, 50.0, 0.5)
        actual = first_order_response(time, np.ones_like(time) * 3.0, 7.0, initial=1.0)
        expected = 3.0 + (1.0 - 3.0) * np.exp(-time / 7.0)
        np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)

    def test_ramp_forcing_analytic(self):
        time = np.arange(0.0, 50.0, 0.5)
        slope, tau = 0.2, 6.0
        actual = first_order_response(time, slope * time, tau, initial=0.0)
        expected = slope * (time - tau * (1.0 - np.exp(-time / tau)))
        np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-13)

    def test_small_response_is_stable(self):
        time = np.arange(0.0, 2.0, 0.5)
        actual = first_order_response(time, time, 1e-9, initial=0.0)
        self.assertTrue(np.isfinite(actual).all())


if __name__ == "__main__":
    unittest.main()
