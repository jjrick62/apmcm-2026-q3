"""Official-cache loading and integral-constrained oxygen-flow reconstruction."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "processed" / "raw"


def integral_constrained_flow(time_s, oxygen_m3, knot_s=8.0, penalty=1.0):
    """Nonnegative piecewise-linear q whose integral fits cumulative oxygen.

    This is an offline second-question reconstruction, not a causal Q3 feature.
    Raw XLSB values remain unchanged.  The endpoint is rescaled to the observed
    total, following the previously audited eight-second reconstruction.
    """
    time = np.asarray(time_s, float)
    oxygen = np.asarray(oxygen_m3, float)
    if (time.ndim != 1 or oxygen.shape != time.shape or len(time) < 2 or
            not np.isfinite(time).all() or not np.isfinite(oxygen).all() or
            np.any(np.diff(time) <= 0) or np.any(np.diff(oxygen) < -1e-10)):
        raise ValueError("Need finite monotone time and cumulative oxygen")
    intervals = max(1, int(np.ceil((time[-1] - time[0]) / knot_s)))
    knots = np.linspace(time[0], time[-1], intervals + 1)
    count = len(knots)

    def integrated_basis(query):
        x = np.asarray(query, float).ravel()[:, None]
        grid = knots[None, :]
        left = np.concatenate([knots[:1], knots[:-1]])[None, :]
        h_left = np.concatenate([[1.0], np.diff(knots)])[None, :]
        u_left = np.clip(x, left, grid) - left
        rising = u_left**2 / (2 * h_left)
        rising[:, 0] = 0.0
        right = np.concatenate([knots[1:], knots[-1:]])[None, :]
        h_right = np.concatenate([np.diff(knots), [1.0]])[None, :]
        u_right = np.clip(x, grid, right) - grid
        falling = u_right - u_right**2 / (2 * h_right)
        falling[:, count - 1] = 0.0
        return rising + falling

    design = integrated_basis(time)
    target = oxygen - oxygen[0]
    regularizer = np.diff(np.eye(count), n=2, axis=0)
    augmented = np.vstack([design, np.sqrt(penalty) * regularizer])
    coefficients = nnls(augmented, np.r_[target, np.zeros(len(regularizer))])[0]
    endpoint = integrated_basis([time[-1]])[0] @ coefficients
    if target[-1] > 0 and endpoint <= 1e-14:
        coefficients = np.ones(count)
        endpoint = integrated_basis([time[-1]])[0] @ coefficients
    coefficients *= target[-1] / endpoint if endpoint > 0 else 0.0
    fitted = oxygen[0] + design @ coefficients
    residual = oxygen - fitted
    metadata = {
        "knot_s": float(knot_s), "penalty": float(penalty),
        "residual_rmse_m3": float(np.sqrt(np.mean(residual**2))),
        "residual_max_abs_m3": float(np.max(np.abs(residual))),
        "mode": "offline_not_a_real_time_feature",
    }
    return knots, coefficients, metadata


def load_heat(heat_id, knot_s=8.0):
    path = RAW / f"{heat_id}.npz"
    with np.load(path, allow_pickle=False) as data:
        time = data["time_s"].copy()
        process = data["process"].copy()
    knots, rates, metadata = integral_constrained_flow(time, process[:, 0], knot_s=knot_s)
    return {
        "heat_id": heat_id, "time_s": time, "process": process,
        "knots": knots, "rates": rates, "flow_metadata": metadata,
        "carbon_out": process[:, 1] + process[:, 2],
    }
