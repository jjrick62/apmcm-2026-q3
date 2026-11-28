"""Independent per-event arrival and rise-time localization."""
from __future__ import annotations

import numpy as np

DEFAULT_LAGS_S = np.arange(0.0, 90.0 + 0.1, 1.0)
DEFAULT_SPREADS_S = np.arange(0.0, 60.0 + 0.1, 5.0)


def best_signed_response(relative_s, observed, lags_s=DEFAULT_LAGS_S,
                         spreads_s=DEFAULT_SPREADS_S, expected_sign=0):
    """Fit an onset-plus-exponential template after removing a local line.

    Returns lag, spread, shape score and gain sign independently for one event.
    expected_sign=+1/-1 imposes the physical direction of the oxygen change.
    No shared delay or response parameter is used.
    """
    relative = np.asarray(relative_s, float)
    values = np.asarray(observed, float)
    if (relative.ndim != 1 or values.shape != relative.shape or len(relative) < 8 or
            not np.isfinite(relative).all() or not np.isfinite(values).all()):
        raise ValueError("Invalid event response data")
    baseline = np.column_stack((np.ones(len(relative)), relative / max(np.ptp(relative), 1)))
    qb, _ = np.linalg.qr(baseline)
    yr = values - qb @ (qb.T @ values)
    denominator = float(yr @ yr)
    best = {"lag_s": None, "spread_s": None, "shape_score": 0.0, "gain_sign": 0}
    if denominator <= 1e-14:
        return best
    for lag in lags_s:
        since = relative - lag
        for spread in spreads_s:
            template = ((since >= 0).astype(float) if spread == 0 else
                        -np.expm1(-np.maximum(since, 0) / spread))
            if expected_sign:
                template = template * expected_sign
            zr = template - qb @ (qb.T @ template)
            norm = float(zr @ zr)
            if norm <= 1e-14:
                continue
            gain = float(zr @ yr) / norm
            if expected_sign and gain < 0:
                continue
            score = (zr @ yr) ** 2 / (denominator * norm)
            if score > best["shape_score"]:
                best = {"lag_s": float(lag), "spread_s": float(spread),
                        "shape_score": float(score), "gain_sign": int(np.sign(gain))}
    return best


def identifiable_sharp_response(result, score_min=.75, spread_range=(2, 15),
                                lag_range=(5, 80)):
    """Frozen primary quality gate for transport-onset labels."""
    return bool(result["lag_s"] is not None and
                result["shape_score"] >= score_min and
                spread_range[0] <= result["spread_s"] <= spread_range[1] and
                lag_range[0] <= result["lag_s"] <= lag_range[1])
