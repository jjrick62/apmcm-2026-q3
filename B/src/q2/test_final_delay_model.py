"""Smoke tests for the delivered Q2DelayModel API."""
from __future__ import annotations

import unittest

import numpy as np

try:
    from .final_delay_model import Q2DelayModel
except ImportError:
    from final_delay_model import Q2DelayModel


class FinalModelTests(unittest.TestCase):
    def test_constant_flow_and_mapping(self):
        model = Q2DelayModel(theta_m3=150.0)
        self.assertEqual(model.constant_flow_delay(5.0), 30.0)
        time = np.arange(0.0, 100.0, 0.5)
        flow = np.full_like(time, 5.0)
        source = model.source_time(np.array([80.0]), time, flow)
        self.assertAlmostEqual(source[0], 50.0, places=10)
        self.assertTrue(np.isnan(model.source_time(np.array([20.0]), time, flow)[0]))

    def test_event_uses_actual_flow_shape(self):
        model = Q2DelayModel(theta_m3=150.0)
        delay = model.event_delay([0.0, 50.0, 100.0], [2.0, 6.0, 6.0], 50.0)
        self.assertAlmostEqual(delay, 25.0, places=10)


if __name__ == "__main__":
    unittest.main()
