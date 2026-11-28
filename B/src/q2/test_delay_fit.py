"""Known-truth and direction-control tests for event delay identification."""
from __future__ import annotations

import unittest

import numpy as np

try:
    from .delay_fit import evaluate_event, fit_delay
    from .delay_model import DelayParameters
    from .delay_synthetic import controlled_profiles, generate_event
except ImportError:
    from delay_fit import evaluate_event, fit_delay
    from delay_model import DelayParameters
    from delay_synthetic import controlled_profiles, generate_event


class KnownTruthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generated = []
        for j, (knots, flow) in enumerate(controlled_profiles()):
            for k, onset in enumerate((100.0, 200.0)):
                before = float(np.interp(onset - 5.0, knots, flow))
                cls.generated.append(generate_event(
                    knots, flow, onset, before, 25.0, 0.65, 9.0,
                    event_id=f"H{j}-E{k}", heat_id=f"H{j}", gain=1.8,
                    noise_s=0.01, seed=100 + 10 * j + k, post_s=80.0,
                ))
        cls.events = [row["event"] for row in cls.generated]

    def test_exact_event_arrival_at_known_parameters(self):
        parameters = DelayParameters(25.0, 0.65, 9.0)
        for row in self.generated:
            result = evaluate_event(row["event"], parameters)
            self.assertAlmostEqual(result["arrival_s"], row["truth_arrival_s"], delta=0.15)
            self.assertGreater(result["shape_score"], 0.98)

    def test_free_gamma_recovers_known_truth(self):
        fit = fit_delay(self.events, family="free", refine_starts=2, maxiter=100)
        p = fit["parameters"]
        self.assertAlmostEqual(p.tau_ref_s, 25.0, delta=4.0)
        self.assertAlmostEqual(p.gamma, 0.65, delta=0.35)
        self.assertAlmostEqual(p.response_s, 9.0, delta=4.0)
        fixed = fit_delay(self.events, family="fixed", refine_starts=1, maxiter=80)
        self.assertLess(fit["loss"], fixed["loss"])

    def test_independent_channel_does_not_get_strong_shape_score(self):
        knots, flow = controlled_profiles()[0]
        onset = 100.0
        before = float(np.interp(onset - 5.0, knots, flow))
        row = generate_event(knots, flow, onset, before, 25.0, 0.65, 9.0,
                             mechanism="independent", noise_s=0.01, post_s=80.0)
        fit = fit_delay([row["event"]], family="free", refine_starts=1, maxiter=60)
        self.assertLess(fit["shape_score_mean"], 0.85)
        # Compare against a known-truth event on exactly the same input shape.
        positive = generate_event(knots, flow, onset, before, 25.0, 0.65, 9.0,
                                  noise_s=0.01, post_s=80.0)
        positive_score = evaluate_event(positive["event"], DelayParameters(25.0, 0.65, 9.0))["shape_score"]
        self.assertGreater(positive_score, fit["shape_score_mean"] + 0.1)


if __name__ == "__main__":
    unittest.main()
