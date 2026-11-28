"""Cumulative-volume inverse and linear-forcing first-order output simulation."""

from dataclasses import dataclass
import numpy as np
from scipy.signal import lfilter


class VolumeClock:
    """Analytic integral/inverse of nonnegative, piecewise-linear oxygen flow."""

    def __init__(self, knots, rates):
        self.knots = np.asarray(knots, float)
        self.rates = np.asarray(rates, float)
        if (self.knots.ndim != 1 or len(self.knots) < 2 or
                self.rates.shape != self.knots.shape or
                not np.isfinite(self.knots).all() or not np.isfinite(self.rates).all() or
                np.any(np.diff(self.knots) <= 0) or np.any(self.rates < 0)):
            raise ValueError("Need finite increasing times and nonnegative flow")
        self.width = np.diff(self.knots)
        self.slopes = np.diff(self.rates) / self.width
        self.volumes = np.r_[0., np.cumsum(self.width *
                                          (self.rates[:-1] + self.rates[1:]) / 2)]

    def _location(self, t):
        t = np.asarray(t, float)
        i = np.clip(np.searchsorted(self.knots, t, side="right") - 1,
                    0, len(self.width) - 1)
        valid = (t >= self.knots[0]) & (t <= self.knots[-1]) & np.isfinite(t)
        return t, i, t - self.knots[i], valid

    def volume(self, t):
        t, i, d, valid = self._location(t)
        v = self.volumes[i] + d * (self.rates[i] + self.slopes[i] * d / 2)
        return np.where(valid, v, np.nan)

    def flow(self, t):
        t, i, d, valid = self._location(t)
        return np.where(valid, self.rates[i] + self.slopes[i] * d, np.nan)

    def inverse_bounds(self, v):
        v = np.asarray(v, float)
        valid = np.isfinite(v) & (v >= 0) & (v <= self.volumes[-1])
        safe = np.where(valid, v, 0.)
        i = np.clip(np.searchsorted(self.volumes, safe, side="right") - 1,
                    0, len(self.width) - 1)
        dv = np.maximum(safe - self.volumes[i], 0.)
        root = np.sqrt(np.maximum(self.rates[i] ** 2 + 2 * self.slopes[i] * dv, 0))
        denominator = self.rates[i] + root
        elapsed = np.divide(2 * dv, denominator, out=np.zeros_like(dv),
                            where=denominator > 1e-14)
        point = self.knots[i] + elapsed
        left = point.copy()
        right = point.copy()
        # Exact duplicate cumulative knots represent a nonunique plateau inverse.
        for k in np.flatnonzero(np.diff(self.volumes) == 0):
            equal = np.isclose(safe, self.volumes[k], rtol=0, atol=1e-10)
            left = np.where(equal, np.minimum(left, self.knots[k]), left)
            right = np.where(equal, np.maximum(right, self.knots[k + 1]), right)
        return np.where(valid, left, np.nan), np.where(valid, right, np.nan)

    def pair(self, time, theta):
        time = np.asarray(time, float)
        if theta < 0 or not np.isfinite(theta):
            raise ValueError("theta must be finite and nonnegative")
        if theta == 0:
            return time.copy(), time.copy()
        return self.inverse_bounds(self.volume(time) - theta)


def filter_forcing(time, forcing, response_s):
    """Exact ODE integration for straight-line forcing on a uniform time grid.

    Each column starts at zero. The separately fitted homogeneous response
    exp(-(t-t0)/T) supplies the initial output state.
    """
    time, forcing = np.asarray(time, float), np.asarray(forcing, float)
    if time.ndim != 1 or len(time) < 2 or forcing.shape[0] != len(time):
        raise ValueError("Invalid simulation shapes")
    if response_s < 0 or not np.isfinite(response_s):
        raise ValueError("T must be finite and nonnegative")
    if not np.isfinite(forcing).all():
        raise ValueError("Undefined forcing; no extrapolation allowed")
    if response_s == 0:
        return forcing.copy()
    step = np.diff(time)
    if not np.allclose(step, step[0], rtol=1e-10, atol=1e-10) or step[0] <= 0:
        raise ValueError("Need uniform increasing simulation time")
    ratio = step[0] / response_s
    decay = np.exp(-ratio)
    gain = -np.expm1(-ratio)
    ramp = (ratio / 2 - ratio**2 / 6 + ratio**3 / 24
            if ratio < 1e-4 else 1 - gain / ratio)
    feed = np.zeros_like(forcing)
    feed[1:] = (gain - ramp) * forcing[:-1] + ramp * forcing[1:]
    return lfilter([1.], [1., -decay], feed, axis=0)


@dataclass
class Record:
    heat_id: str
    clock: VolumeClock
    time: np.ndarray
    observed: np.ndarray
    eligible: np.ndarray


@dataclass
class Window:
    record: Record
    time: np.ndarray
    score: np.ndarray
    indices: np.ndarray
    coverage: float
    status: str
    q_ref: float
    v_ref: float


def make_window(record, q_ref, v_ref, cfg):
    """Fix support from oxygen/time only, before fitting any candidate."""
    clock = record.clock
    theta_max = q_ref * cfg["maximum_delay_ref_s"]
    lower, upper = clock.inverse_bounds(np.array([theta_max]))
    if not np.isfinite(upper[0]):
        return Window(record, np.array([]), np.array([], int), np.array([], int),
                      0., "insufficient_oxygen_history", q_ref, v_ref)
    step = cfg["simulation_step_s"]
    start = np.ceil(max(upper[0], clock.knots[0] + cfg["maximum_delay_ref_s"]) / step) * step
    end = np.floor((record.time[-1] - cfg["target_end_guard_s"]) / step) * step
    time = np.arange(start, end + step / 2, step)
    nominal = np.arange(cfg["target_start_s"], record.time[-1] -
                        cfg["target_end_guard_s"] + 1e-8, cfg["target_stride_s"])
    idx = np.searchsorted(record.time, nominal)
    good = (nominal >= start) & (idx < len(record.time))
    idx = np.clip(idx, 0, len(record.time) - 1)
    good &= np.isclose(record.time[idx], nominal) & record.eligible[idx]
    # All continuous theta candidates must have a unique inverse at score times.
    v = clock.volume(nominal)
    for k in np.flatnonzero(np.diff(clock.volumes) == 0):
        good &= ~((v >= clock.volumes[k]) & (v - theta_max <= clock.volumes[k]))
    coverage = float(good.mean()) if len(good) else 0.
    score = np.rint((nominal[good] - start) / step).astype(int)
    status = "scored" if coverage >= cfg["minimum_coverage"] and len(score) else "insufficient_coverage"
    return Window(record, time, score, idx[good], coverage, status, q_ref, v_ref)


def design(window, delay, response_s, family="dynamic", degree=2):
    """Linear coefficients: K, beta0..beta_degree, initial output state."""
    time, clock = window.time, window.record.clock
    if len(time) < 2:
        raise ValueError("Empty simulation window")
    if family == "dynamic":
        before, after = clock.pair(time, window.q_ref * delay)
        paired = after
        # At a zero-flow plateau both endpoints have the same zero forcing.
        q = clock.flow(paired)
        if np.any(~np.isfinite(before)):
            raise ValueError("Clock has no input history")
    else:
        paired = time - delay if family in ("fixed", "signed") else time
        q = clock.flow(paired)
    x = clock.volume(time) / window.v_ref
    columns = [x**k for k in range(degree + 1)]
    labels = [f"beta{k}" for k in range(degree + 1)]
    if family != "background":
        columns.insert(0, q)
        labels.insert(0, "K")
    raw = np.column_stack(columns)
    filtered = filter_forcing(time, raw, response_s)
    if response_s > 0:
        filtered = np.column_stack([filtered, np.exp(-(time - time[0]) / response_s)])
        labels.append("initial_output")
    return filtered[window.score], labels


def linear_fit(x, y):
    scale = np.linalg.norm(x, axis=0)
    observable = scale > 1e-10
    if not observable.any():
        raise ValueError("No observable coefficient")
    normed = x[:, observable] / scale[observable]
    coef, _, rank, singular = np.linalg.lstsq(normed, y, rcond=1e-10)
    answer = np.zeros(x.shape[1])
    answer[observable] = coef / scale[observable]
    condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else float("inf")
    return answer, int(rank), int(observable.sum()), condition
