"""Robust flow-clock fitting to independently localized event arrival times."""
from __future__ import annotations

import numpy as np
from scipy.optimize import differential_evolution, minimize

try:
    from .delay_model import DelayParameters, OxygenClock
except ImportError:
    from delay_model import DelayParameters, OxygenClock


def predicted_arrival_delay(event, tau_ref_s, gamma):
    clock = (event.clock if gamma == event.clock.gamma else
             OxygenClock(event.clock.time, event.clock.flow_knots,
                         q_ref_m3_s=event.clock.q_ref, gamma=gamma))
    target = clock.integral(event.event_time_s) + tau_ref_s
    _, right = clock.inverse_bounds(np.array([target]))
    return float(right[0] - event.event_time_s) if np.isfinite(right[0]) else np.nan


def fit_arrival_law(events, labels_s, family="free", tau_bounds=(0.0, 120.0),
                    gamma_bounds=(0.0, 2.0), huber_scale_s=8.0, seed=20261127):
    """Fit tau_ref/gamma with heat-balanced soft-L1 residuals.

    labels_s come from a separate per-event detector; no shared output-response
    time constant is used here.  This avoids tau/T compensation in curve fitting.
    """
    events = list(events)
    labels = np.asarray(labels_s, float)
    if len(events) != len(labels) or not len(events) or not np.isfinite(labels).all():
        raise ValueError("Need one finite arrival label per event")
    if family not in ("fixed", "volume", "free"):
        raise ValueError("family must be fixed, volume or free")
    heat_ids = np.array([event.heat_id for event in events])
    weights = np.array([1.0 / np.sqrt(np.sum(heat_ids == heat)) for heat in heat_ids])
    gamma_fixed = 0.0 if family == "fixed" else 1.0 if family == "volume" else None

    def unpack(x):
        return float(x[0]), float(gamma_fixed if gamma_fixed is not None else x[1])

    def residuals(x):
        tau, gamma = unpack(x)
        prediction = np.array([predicted_arrival_delay(event, tau, gamma) for event in events])
        if not np.isfinite(prediction).all():
            return np.full(len(events), 1e4)
        return (prediction - labels) * weights

    bounds = [tau_bounds] if gamma_fixed is not None else [tau_bounds, gamma_bounds]
    result = differential_evolution(lambda x: np.sum(2 * huber_scale_s**2 * (
        np.sqrt(1 + (residuals(x) / huber_scale_s)**2) - 1)), bounds,
        seed=seed, popsize=12, maxiter=120, tol=1e-9, polish=True, workers=1)
    x = np.atleast_1d(result.x)
    tau, gamma = unpack(x)
    prediction = np.array([predicted_arrival_delay(event, tau, gamma) for event in events])
    error = prediction - labels
    per_heat_mae = [float(np.mean(np.abs(error[heat_ids == heat]))) for heat in sorted(set(heat_ids))]
    return {
        "family": family,
        "parameters": DelayParameters(tau, gamma, response_s=np.nan),
        "prediction_s": prediction,
        "error_s": error,
        "mae_s": float(np.mean(np.abs(error))),
        "rmse_s": float(np.sqrt(np.mean(error**2))),
        "median_absolute_error_s": float(np.median(np.abs(error))),
        "macro_heat_mae_s": float(np.mean(per_heat_mae)),
        "within_10s_fraction": float(np.mean(np.abs(error) <= 10)),
        "optimizer_success": bool(result.success),
        "seed": seed,
        "huber_scale_s": huber_scale_s,
    }


def leave_one_heat_out_arrival(events, labels_s, families=("fixed", "volume", "free"), **options):
    events, labels = list(events), np.asarray(labels_s, float)
    rows, fits = [], {}
    for held in sorted(set(event.heat_id for event in events)):
        train_indices = [i for i, event in enumerate(events) if event.heat_id != held]
        test_indices = [i for i, event in enumerate(events) if event.heat_id == held]
        for family in families:
            fit = fit_arrival_law([events[i] for i in train_indices], labels[train_indices],
                                  family=family, **options)
            fits[(held, family)] = fit
            p = fit["parameters"]
            for i in test_indices:
                prediction = predicted_arrival_delay(events[i], p.tau_ref_s, p.gamma)
                rows.append({
                    "held_out_heat_id": held, "event_id": events[i].event_id,
                    "family": family, "tau_ref_s": p.tau_ref_s, "gamma": p.gamma,
                    "observed_delay_s": labels[i], "predicted_delay_s": prediction,
                    "error_s": prediction - labels[i],
                })
    return rows, fits
