"""Generalized oxygen-clock delay and exact first-order off-gas response.

The model defines a transport clock by

    S(t) = integral (q(u) / q_ref)**gamma du,       S(r(t)) = S(t) - tau_ref.

gamma=0 is a fixed delay and gamma=1 is the cumulative-oxygen-volume model.
No future observations are used.  Zero-flow intervals are retained explicitly;
when their inverse is non-unique, both endpoints are returned rather than
silently selecting a fictitious arrival time.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter


@dataclass(frozen=True)
class DelayParameters:
    """Reference delay in seconds, dimensionless clock exponent, response in s."""

    tau_ref_s: float
    gamma: float
    response_s: float = 0.0

    def validate(self) -> None:
        if not np.isfinite(self.tau_ref_s) or self.tau_ref_s < 0:
            raise ValueError("tau_ref_s must be finite and nonnegative")
        if not np.isfinite(self.gamma) or self.gamma < 0:
            raise ValueError("gamma must be finite and nonnegative")
        if not np.isfinite(self.response_s) or self.response_s < 0:
            raise ValueError("response_s must be finite and nonnegative")


class OxygenClock:
    """Exact clock integral/inverse for nonnegative piecewise-linear oxygen flow.

    Parameters
    ----------
    time_s : increasing knot times in seconds
    flow_m3_s : oxygen flow at the knots, in m3/s
    q_ref_m3_s : fixed scale in m3/s; it changes parameterization, not predictions
    gamma : nonnegative generalized-clock exponent
    """

    def __init__(self, time_s, flow_m3_s, q_ref_m3_s=5.0, gamma=1.0):
        self.time = np.asarray(time_s, dtype=float)
        self.flow_knots = np.asarray(flow_m3_s, dtype=float)
        self.q_ref = float(q_ref_m3_s)
        self.gamma = float(gamma)
        if (self.time.ndim != 1 or len(self.time) < 2 or
                self.flow_knots.shape != self.time.shape or
                not np.isfinite(self.time).all() or
                not np.isfinite(self.flow_knots).all() or
                np.any(np.diff(self.time) <= 0) or
                np.any(self.flow_knots < 0)):
            raise ValueError("Need finite increasing times and nonnegative flows")
        if not np.isfinite(self.q_ref) or self.q_ref <= 0:
            raise ValueError("q_ref_m3_s must be finite and positive")
        if not np.isfinite(self.gamma) or self.gamma < 0:
            raise ValueError("gamma must be finite and nonnegative")
        self.width = np.diff(self.time)
        self.slope = np.diff(self.flow_knots) / self.width
        normalized = self.flow_knots / self.q_ref
        self._power = np.power(normalized, self.gamma + 1.0)
        increments = np.empty(len(self.width), dtype=float)
        for i, (a, b, h) in enumerate(zip(normalized[:-1], normalized[1:], self.width)):
            slope = (b - a) / h
            if abs(slope) < 1e-14:
                increments[i] = h * a**self.gamma
            elif self.gamma == 0:
                increments[i] = h
            else:
                # Integral of (a+slope*u)**gamma, robust near equal endpoints.
                increments[i] = (b**(self.gamma + 1.0) - a**(self.gamma + 1.0)) / (
                    slope * (self.gamma + 1.0))
        if not np.isfinite(increments).all() or np.any(increments < -1e-10):
            raise ValueError("Clock integral is not finite and nonnegative")
        self.cumulative = np.r_[0.0, np.cumsum(np.maximum(increments, 0.0))]

    def _locate(self, time_s):
        t = np.asarray(time_s, dtype=float)
        scalar = t.ndim == 0
        t = np.atleast_1d(t)
        i = np.clip(np.searchsorted(self.time, t, side="right") - 1,
                    0, len(self.width) - 1)
        valid = np.isfinite(t) & (t >= self.time[0]) & (t <= self.time[-1])
        return t, i, t - self.time[i], valid, scalar

    @staticmethod
    def _return(value, scalar):
        return value[0] if scalar else value

    def flow(self, time_s):
        t, i, elapsed, valid, scalar = self._locate(time_s)
        answer = np.where(valid, self.flow_knots[i] + self.slope[i] * elapsed, np.nan)
        return self._return(answer, scalar)

    def integral(self, time_s):
        """Clock value S(t)-S(t0), in seconds; outside support is NaN."""
        t, i, elapsed, valid, scalar = self._locate(time_s)
        a = self.flow_knots[i] / self.q_ref
        slope = self.slope[i] / self.q_ref
        if self.gamma == 0:
            local = elapsed.copy()
        else:
            local = np.empty_like(elapsed)
            constant = np.abs(slope) < 1e-14
            local[constant] = elapsed[constant] * a[constant]**self.gamma
            varying = ~constant
            # q_ref / slope converts normalized flow back to elapsed time.
            local[varying] = ((a[varying] + slope[varying] * elapsed[varying])**(
                self.gamma + 1.0) - a[varying]**(self.gamma + 1.0)) / (
                    slope[varying] * (self.gamma + 1.0))
        answer = np.where(valid, self.cumulative[i] + local, np.nan)
        return self._return(answer, scalar)

    def inverse_bounds(self, clock_value_s):
        """Earliest/latest physical times attaining each clock value.

        Exact zero-clock plateaus produce a non-unique inverse.  Both endpoints
        are returned so that downstream support and causality checks are explicit.
        """
        value = np.asarray(clock_value_s, dtype=float)
        scalar = value.ndim == 0
        value = np.atleast_1d(value)
        valid = np.isfinite(value) & (value >= 0) & (value <= self.cumulative[-1])
        safe = np.where(valid, value, 0.0)
        i = np.clip(np.searchsorted(self.cumulative, safe, side="right") - 1,
                    0, len(self.width) - 1)
        remaining = np.maximum(safe - self.cumulative[i], 0.0)
        a = self.flow_knots[i] / self.q_ref
        slope = self.slope[i] / self.q_ref
        elapsed = np.zeros_like(safe)
        constant = np.abs(slope) < 1e-14
        if self.gamma == 0:
            elapsed[:] = remaining
        else:
            speed = a**self.gamma
            positive_constant = constant & (speed > 0)
            elapsed[positive_constant] = remaining[positive_constant] / speed[positive_constant]
            varying = ~constant
            if np.any(varying):
                target_power = a[varying]**(self.gamma + 1.0) + (
                    slope[varying] * (self.gamma + 1.0) * remaining[varying])
                target = np.power(np.maximum(target_power, 0.0), 1.0 / (self.gamma + 1.0))
                elapsed[varying] = (target - a[varying]) / slope[varying]
        point = self.time[i] + np.clip(elapsed, 0.0, self.width[i])
        left, right = point.copy(), point.copy()
        # A whole zero-flow segment has zero speed only when gamma>0.
        for k in np.flatnonzero(self.cumulative[1:] - self.cumulative[:-1] <= 1e-12):
            equal = np.isclose(safe, self.cumulative[k], rtol=0.0, atol=1e-10)
            left = np.where(equal, np.minimum(left, self.time[k]), left)
            right = np.where(equal, np.maximum(right, self.time[k + 1]), right)
        left, right = np.where(valid, left, np.nan), np.where(valid, right, np.nan)
        return self._return(left, scalar), self._return(right, scalar)

    def source_time(self, output_time_s, tau_ref_s, endpoint="latest"):
        """Map analyzer/output time back to oxygen/input time.

        endpoint='earliest' or 'latest' matters only across zero-flow plateaus.
        Undefined history remains NaN; it must not be silently extrapolated.
        """
        if not np.isfinite(tau_ref_s) or tau_ref_s < 0:
            raise ValueError("tau_ref_s must be finite and nonnegative")
        t = np.asarray(output_time_s, dtype=float)
        target = self.integral(t) - tau_ref_s
        left, right = self.inverse_bounds(target)
        if endpoint == "earliest":
            return left
        if endpoint == "latest":
            return right
        raise ValueError("endpoint must be 'earliest' or 'latest'")

    def delay_bounds(self, output_time_s, tau_ref_s):
        t = np.asarray(output_time_s, dtype=float)
        left, right = self.inverse_bounds(self.integral(t) - tau_ref_s)
        return t - right, t - left

    def constant_flow_delay(self, flow_m3_s, tau_ref_s):
        """tau(q)=tau_ref*(q/q_ref)**(-gamma), for constant positive flow."""
        if not np.isfinite(tau_ref_s) or tau_ref_s < 0:
            raise ValueError("tau_ref_s must be finite and nonnegative")
        q = np.asarray(flow_m3_s, dtype=float)
        if np.any(~np.isfinite(q)) or np.any(q <= 0):
            raise ValueError("Constant-flow delay requires finite positive flow")
        answer = tau_ref_s * (q / self.q_ref)**(-self.gamma)
        return answer.item() if q.ndim == 0 else answer


def first_order_response(time_s, forcing, response_s, initial=0.0):
    """Exact ODE solution for piecewise-linear forcing on a uniform grid.

    Solves T*y' + y = u.  T=0 returns u.  The homogeneous initial-state term is
    included, unlike a zero-initialized digital filter.
    """
    time = np.asarray(time_s, dtype=float)
    values = np.asarray(forcing, dtype=float)
    if time.ndim != 1 or len(time) < 2 or values.shape[0] != len(time):
        raise ValueError("Invalid response shapes")
    if not np.isfinite(time).all() or not np.isfinite(values).all():
        raise ValueError("Response inputs must be finite")
    if not np.isfinite(response_s) or response_s < 0:
        raise ValueError("response_s must be finite and nonnegative")
    if response_s == 0:
        return values.copy()
    step = np.diff(time)
    if step[0] <= 0 or not np.allclose(step, step[0], rtol=1e-10, atol=1e-10):
        raise ValueError("Need a uniform increasing time grid")
    ratio = step[0] / response_s
    decay = np.exp(-ratio)
    gain = -np.expm1(-ratio)
    ramp = (ratio / 2 - ratio**2 / 6 + ratio**3 / 24
            if ratio < 1e-4 else 1 - gain / ratio)
    feed = np.zeros_like(values)
    feed[1:] = (gain - ramp) * values[:-1] + ramp * values[1:]
    answer = lfilter([1.0], [1.0, -decay], feed, axis=0)
    return answer + initial * decay ** np.arange(len(time))


def transport_forcing(clock: OxygenClock, output_time_s, tau_ref_s, endpoint="latest"):
    """Causal delayed oxygen forcing; NaN marks insufficient observed history."""
    source = clock.source_time(output_time_s, tau_ref_s, endpoint=endpoint)
    return clock.flow(source), source
