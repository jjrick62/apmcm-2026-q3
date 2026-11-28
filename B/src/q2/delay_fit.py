"""Variable-projection identification of a shared delay from isolated O2 events.

Each event has a free linear local background and a nonnegative physical gain.
Only delay/response parameters are shared.  Thus the objective measures response
shape, not whole-heat trend agreement.  Test-event nuisance coefficients do not
enter parameter selection; this is a timing/shape validation, not a claim of
cold-heat absolute gas prediction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

try:
    from .delay_model import DelayParameters, OxygenClock, first_order_response
except ImportError:
    from delay_model import DelayParameters, OxygenClock, first_order_response


@dataclass
class EventWindow:
    event_id: str
    heat_id: str
    event_time_s: float
    q_before_m3_s: float
    clock: OxygenClock
    time_s: np.ndarray
    observed: np.ndarray

    def __post_init__(self):
        self.time_s = np.asarray(self.time_s, dtype=float)
        self.observed = np.asarray(self.observed, dtype=float)
        if (self.time_s.ndim != 1 or len(self.time_s) < 8 or
                self.observed.shape != self.time_s.shape or
                not np.isfinite(self.time_s).all() or
                not np.isfinite(self.observed).all() or
                np.any(np.diff(self.time_s) <= 0)):
            raise ValueError(f"Invalid event window: {self.event_id}")
        step = np.diff(self.time_s)
        if not np.allclose(step, step[0], rtol=1e-10, atol=1e-10):
            raise ValueError("Event windows require a uniform time grid")

    @property
    def relative_s(self):
        return self.time_s - self.event_time_s

    def baseline(self):
        relative = self.relative_s
        scale = max(np.ptp(relative), 1.0)
        return np.column_stack((np.ones(len(relative)), relative / scale))


def make_event_window(event_id, heat_id, event_time_s, q_before_m3_s,
                      clock: OxygenClock, time_s, observed,
                      pre_s=32.0, post_s=120.0, stride_s=1.0):
    """Extract support using oxygen/time only; no gas-based event selection."""
    time_s, observed = np.asarray(time_s, float), np.asarray(observed, float)
    target = np.arange(event_time_s - pre_s, event_time_s + post_s + 0.1 * stride_s, stride_s)
    indices = np.rint((target - time_s[0]) / np.median(np.diff(time_s))).astype(int)
    if indices.min() < 0 or indices.max() >= len(time_s):
        raise ValueError(f"Incomplete event support: {event_id}")
    if not np.allclose(time_s[indices], target, atol=1e-8):
        raise ValueError("Observed time grid does not match requested event grid")
    values = observed[indices]
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite gas data in event support: {event_id}")
    return EventWindow(event_id, heat_id, float(event_time_s), float(q_before_m3_s),
                       clock, target, values)


def event_forcing(event: EventWindow, tau_ref_s, gamma):
    """Transported event perturbation; it is exactly zero before arrival."""
    if gamma != event.clock.gamma:
        clock = OxygenClock(event.clock.time, event.clock.flow_knots,
                            q_ref_m3_s=event.clock.q_ref, gamma=gamma)
    else:
        clock = event.clock
    event_clock = clock.integral(event.event_time_s)
    left, right = clock.inverse_bounds(np.array([event_clock + tau_ref_s]))
    if not np.isfinite(right[0]):
        return None
    arrival = float(right[0])
    forcing = np.zeros(len(event.time_s), dtype=float)
    after = event.time_s >= arrival
    if np.any(after):
        source = clock.source_time(event.time_s[after], tau_ref_s)
        if not np.isfinite(source).all():
            return None
        # Roundoff can place the first source an epsilon before the event.
        source = np.maximum(source, event.event_time_s)
        forcing[after] = clock.flow(source) - event.q_before_m3_s
    return forcing, arrival, clock


def _nonnegative_gain_fit(background, template, target):
    """Project out nuisance background, then constrain physical gain K>=0."""
    qb, _ = np.linalg.qr(background)
    y = target - qb @ (qb.T @ target)
    z = template - qb @ (qb.T @ template)
    zz = float(z @ z)
    gain = max(0.0, float(z @ y) / zz) if zz > 1e-14 else 0.0
    nuisance = np.linalg.lstsq(background, target - gain * template, rcond=None)[0]
    fitted = gain * template + background @ nuisance
    residual = target - fitted
    return residual, fitted, gain, nuisance


def evaluate_event(event: EventWindow, parameters: DelayParameters):
    transported = event_forcing(event, parameters.tau_ref_s, parameters.gamma)
    if transported is None:
        return None
    forcing, arrival, _ = transported
    template = first_order_response(event.time_s, forcing, parameters.response_s, initial=0.0)
    background = event.baseline()
    residual, fitted, gain, nuisance = _nonnegative_gain_fit(background, template, event.observed)
    baseline_residual, _, _, _ = _nonnegative_gain_fit(
        background, np.zeros_like(template), event.observed)
    denominator = float(baseline_residual @ baseline_residual)
    sse = float(residual @ residual)
    return {
        "event_id": event.event_id,
        "heat_id": event.heat_id,
        "loss": sse / denominator if denominator > 1e-14 else 1.0,
        "shape_score": 1.0 - sse / denominator if denominator > 1e-14 else 0.0,
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "gain": gain,
        "background_coef": nuisance,
        "arrival_s": arrival,
        "event_delay_s": arrival - event.event_time_s,
        "prediction": fitted,
        "template": template,
        "at_post_boundary": bool(arrival >= event.time_s[-1] - 1e-8),
    }


def _objective(events: Iterable[EventWindow], tau_ref_s, gamma, response_s):
    parameters = DelayParameters(float(tau_ref_s), float(gamma), float(response_s))
    losses = []
    for event in events:
        result = evaluate_event(event, parameters)
        if result is None:
            return float("inf")
        losses.append(result["loss"])
    return float(np.mean(losses)) if losses else float("inf")


def fit_delay(events, family="free", tau_bounds=(0.0, 60.0),
              response_bounds=(0.0, 60.0), gamma_bounds=(0.0, 2.0),
              seed=20261127, refine_starts=4, maxiter=160):
    """Fit shared parameters with equal event weight and deterministic multistart.

    family='fixed' imposes gamma=0; 'volume' imposes gamma=1 (old model);
    'zero' imposes tau=gamma=0; 'free' estimates gamma in [0, 2].
    """
    events = list(events)
    if not events:
        raise ValueError("At least one event is required")
    if family not in ("free", "fixed", "volume", "zero"):
        raise ValueError("Unknown delay family")
    tau_values = np.arange(tau_bounds[0], tau_bounds[1] + 0.1, 5.0)
    response_values = np.unique(np.clip([0, 2, 5, 10, 20, 35, 60], *response_bounds))
    if family == "free":
        gamma_values = np.unique(np.clip([0, .25, .5, .75, 1, 1.5, 2], *gamma_bounds))
    else:
        gamma_values = [0.0 if family in ("fixed", "zero") else 1.0]
    if family == "zero":
        tau_values = [0.0]
    coarse = []
    for tau in tau_values:
        for gamma in gamma_values:
            for response in response_values:
                loss = _objective(events, tau, gamma, response)
                if np.isfinite(loss):
                    coarse.append((loss, float(tau), float(gamma), float(response)))
    if not coarse:
        raise RuntimeError("No candidate has complete event support")
    coarse.sort(key=lambda row: row[0])

    if family in ("fixed", "volume"):
        def unpack(x):
            return float(x[0]), gamma_values[0], float(x[1])
        bounds = [tau_bounds, response_bounds]
        dimension = 2
    elif family == "zero":
        def unpack(x):
            return 0.0, 0.0, float(x[0])
        bounds = [response_bounds]
        dimension = 1
    else:
        def unpack(x):
            return float(x[0]), float(x[1]), float(x[2])
        bounds = [tau_bounds, gamma_bounds, response_bounds]
        dimension = 3

    def objective_vector(x):
        tau, gamma, response = unpack(x)
        return _objective(events, tau, gamma, response)

    starts = []
    for row in coarse:
        x = np.array(([row[1], row[3]] if dimension == 2 else
                      [row[3]] if dimension == 1 else [row[1], row[2], row[3]]), float)
        if not any(np.allclose(x, old) for old in starts):
            starts.append(x)
        if len(starts) >= refine_starts:
            break
    if family == "free":
        # Explicitly seed the two nested physical boundaries.  Otherwise a
        # free fit can occasionally miss the sharper fixed/volume optimum and
        # report the logically impossible result "free worse than restricted".
        for boundary_gamma in (0.0, 1.0):
            boundary = min((row for row in coarse if row[2] == boundary_gamma),
                           key=lambda row: row[0], default=None)
            if boundary is not None:
                starts.append(np.array([boundary[1], boundary[2], boundary[3]], float))
    refined = []
    for x0 in starts:
        result = minimize(objective_vector, x0, method="Powell", bounds=bounds,
                          options={"maxiter": maxiter, "xtol": 1e-5, "ftol": 1e-9})
        x = np.array(result.x if np.ndim(result.x) else [result.x], float)
        refined.append((float(result.fun), x))
    refined.extend((row[0], np.array(([row[1], row[3]] if dimension == 2 else
                                      [row[3]] if dimension == 1 else
                                      [row[1], row[2], row[3]]), float)) for row in coarse[:refine_starts])
    loss, best = min(refined, key=lambda item: item[0])
    tau, gamma, response = unpack(best)
    parameters = DelayParameters(tau, gamma, response)
    details = [evaluate_event(event, parameters) for event in events]
    return {
        "family": family,
        "parameters": parameters,
        "loss": loss,
        "shape_score_mean": float(np.mean([row["shape_score"] for row in details])),
        "shape_score_median": float(np.median([row["shape_score"] for row in details])),
        "details": details,
        "coarse_best": coarse[0],
        "seed": seed,
        "n_events": len(events),
        "n_heats": len(set(event.heat_id for event in events)),
    }


def leave_one_heat_out(events, families=("zero", "fixed", "volume", "free"), **fit_options):
    """Held-heat shape validation; no held-heat delay parameter is estimated."""
    rows, fits = [], {}
    heat_ids = sorted(set(event.heat_id for event in events))
    for held in heat_ids:
        train = [event for event in events if event.heat_id != held]
        test = [event for event in events if event.heat_id == held]
        for family in families:
            fit = fit_delay(train, family=family, **fit_options)
            fits[(held, family)] = fit
            for event in test:
                result = evaluate_event(event, fit["parameters"])
                if result is None:
                    continue
                rows.append({
                    "held_out_heat_id": held,
                    "event_id": event.event_id,
                    "family": family,
                    "tau_ref_s": fit["parameters"].tau_ref_s,
                    "gamma": fit["parameters"].gamma,
                    "response_s": fit["parameters"].response_s,
                    "shape_score": result["shape_score"],
                    "rmse": result["rmse"],
                    "event_delay_s": result["event_delay_s"],
                    "gain": result["gain"],
                    "at_post_boundary": result["at_post_boundary"],
                })
    return rows, fits


def parameter_profile(events, family, center: DelayParameters, tau_values,
                      gamma_values=None, response_values=None):
    """Profile loss on a fixed grid for near-optimal-set sensitivity analysis."""
    gamma_values = [center.gamma] if gamma_values is None else gamma_values
    response_values = [center.response_s] if response_values is None else response_values
    rows = []
    for tau in tau_values:
        for gamma in gamma_values:
            for response in response_values:
                rows.append({"tau_ref_s": float(tau), "gamma": float(gamma),
                             "response_s": float(response),
                             "loss": _objective(events, tau, gamma, response)})
    return rows
