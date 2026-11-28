"""Final Q2 cumulative-oxygen transport-delay model.

Operational equation: integral from source time r to output time t of q(u) du
= theta_m3.  At constant q, tau(q)=theta_m3/q.  Theta is estimated only from
sharp, response-supported training events; broad/slow responses are out of the
validated onset-model scope.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from .delay_anchor import fit_arrival_law, predicted_arrival_delay
    from .delay_model import OxygenClock
except ImportError:
    from delay_anchor import fit_arrival_law, predicted_arrival_delay
    from delay_model import OxygenClock


@dataclass(frozen=True)
class Q2DelayModel:
    theta_m3: float = 151.12672712624894
    q_ref_m3_s: float = 5.0

    def __post_init__(self):
        if not np.isfinite(self.theta_m3) or self.theta_m3 <= 0:
            raise ValueError("theta_m3 must be finite and positive")
        if not np.isfinite(self.q_ref_m3_s) or self.q_ref_m3_s <= 0:
            raise ValueError("q_ref_m3_s must be finite and positive")

    @property
    def tau_ref_s(self):
        return self.theta_m3 / self.q_ref_m3_s

    def clock(self, knot_time_s, knot_flow_m3_s):
        return OxygenClock(knot_time_s, knot_flow_m3_s,
                           q_ref_m3_s=self.q_ref_m3_s, gamma=1.0)

    def constant_flow_delay(self, flow_m3_s):
        """Analytic tau(q)=theta/q for a constant positive oxygen flow."""
        q = np.asarray(flow_m3_s, dtype=float)
        if np.any(~np.isfinite(q)) or np.any(q <= 0):
            raise ValueError("flow_m3_s must be finite and positive")
        answer = self.theta_m3 / q
        return answer.item() if q.ndim == 0 else answer

    def source_time(self, output_time_s, knot_time_s, knot_flow_m3_s, endpoint="latest"):
        """Causal source-time mapping; NaN means insufficient oxygen history."""
        clock = self.clock(knot_time_s, knot_flow_m3_s)
        return clock.source_time(output_time_s, self.tau_ref_s, endpoint=endpoint)

    def event_delay(self, knot_time_s, knot_flow_m3_s, event_time_s):
        """Predict first arrival after an event using its actual later O2 profile."""
        clock = self.clock(knot_time_s, knot_flow_m3_s)
        target = clock.integral(event_time_s) + self.tau_ref_s
        left, right = clock.inverse_bounds(np.array([target]))
        if endpoint_not_finite(right[0]):
            return float("nan")
        return float(right[0] - event_time_s)

    def delay_bounds(self, output_time_s, knot_time_s, knot_flow_m3_s):
        """Delay interval; endpoints differ only over zero-flow clock plateaus."""
        clock = self.clock(knot_time_s, knot_flow_m3_s)
        return clock.delay_bounds(output_time_s, self.tau_ref_s)

    def to_dict(self):
        return {
            "schema": "q2-cumulative-oxygen-delay-v1",
            "theta_m3": self.theta_m3,
            "q_ref_m3_s": self.q_ref_m3_s,
            "tau_ref_s": self.tau_ref_s,
            "gamma": 1.0,
            "equation": "integral_[r(t)]^t q(u) du = theta_m3",
            "constant_flow_equation": "tau(q) = theta_m3 / q",
            "causality": "source_time uses only oxygen history up to output time",
        }

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
                              encoding="utf-8")

    @classmethod
    def fit(cls, events, labels_s):
        """Fit from training events only, using the frozen volume-clock family."""
        fit = fit_arrival_law(events, labels_s, family="volume")
        return cls(theta_m3=fit["parameters"].tau_ref_s * 5.0), fit


def endpoint_not_finite(value):
    return not bool(np.isfinite(value))
