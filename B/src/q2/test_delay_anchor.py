"""Recovery tests for two-stage arrival-law identification."""
from __future__ import annotations

import unittest

import numpy as np

try:
    from .delay_anchor import fit_arrival_law, predicted_arrival_delay
    from .delay_synthetic import controlled_profiles, generate_event
except ImportError:
    from delay_anchor import fit_arrival_law, predicted_arrival_delay
    from delay_synthetic import controlled_profiles, generate_event


class ArrivalLawTests(unittest.TestCase):
    def test_recovers_known_law_from_exact_event_anchors(self):
        generated = []
        for j, (knots, flow) in enumerate(controlled_profiles()):
            for k, onset in enumerate((100.0, 200.0)):
                before = float(np.interp(onset - 5.0, knots, flow))
                generated.append(generate_event(knots, flow, onset, before, 28.0, .7, 8.0,
                                                event_id=f"H{j}-{k}", heat_id=f"H{j}",
                                                noise_s=0.0, post_s=80.0))
        events = [row["event"] for row in generated]
        labels = [row["truth_delay_s"] for row in generated]
        fit = fit_arrival_law(events, labels, family="free")
        self.assertAlmostEqual(fit["parameters"].tau_ref_s, 28.0, delta=0.1)
        self.assertAlmostEqual(fit["parameters"].gamma, .7, delta=0.05)
        self.assertLess(fit["mae_s"], 0.1)
        for event, label in zip(events, labels):
            self.assertAlmostEqual(predicted_arrival_delay(event, 28.0, .7), label, delta=0.1)


if __name__ == "__main__":
    unittest.main()
