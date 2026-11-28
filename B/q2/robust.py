"""Auditable short-block cleaning and integral-constrained oxygen flow.

Every reconstruction in this module is OFFLINE.  In particular, IntegralFlow
uses the whole heat and must not be used as a real-time prediction feature.
"""

import numpy as np
from scipy.optimize import nnls

from .core import CHANNELS, ContinuousSignal, detect, excel_column, finite_number, runs


def _as_series(time, values):
    t = np.asarray(time, dtype=float)
    v = np.asarray(values, dtype=float)
    if t.ndim != 1 or v.shape != t.shape or len(t) < 2:
        raise ValueError("time and values must be equally sized one-dimensional series")
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("time must be finite and strictly increasing")
    return t, v


def detect_blocks(time, values, cleaning, cumulative=False):
    """Detect isolated errors and bounded, same-sign departures with a return.

    A block is at most three samples and 1.5 seconds long.  Confirmation needs
    two or more trusted observations on each side, compatible flank levels,
    and sharp entry/exit jumps.  Smooth extrema therefore remain candidates
    at most, not automatic repairs.  A genuine short transient can satisfy
    the same geometric criteria and remains intrinsically ambiguous.
    """
    t, v = _as_series(time, values)
    candidate, bad = detect(t, v, cleaning, cumulative=cumulative)
    finite = np.isfinite(v)
    # Reconfirm every finite isolated proposal against multi-point flanks;
    # the original narrow rule alone can mistake a sampled smooth peak.
    bad[finite & (v >= 0)] = False
    if not finite.any():
        return candidate, bad
    fill = np.where(finite, v, np.nanmedian(v[finite]))
    if cumulative:
        updates = np.diff(v)
        positive = updates[np.isfinite(updates) & (updates > 0)]
        typical_update = float(np.median(positive)) if len(positive) else 0.05
        floor = max(1e-6, 0.1 * typical_update)
    else:
        differences = np.diff(fill)
        difference_scale = 1.4826 * np.median(np.abs(differences-np.median(differences))) / np.sqrt(2)
        floor = max(0.05, 0.01 * np.ptp(fill), difference_scale)
    flank_n = 3
    multiplier = float(cleaning.get("mad_threshold", 6))

    for start in range(2, len(t) - 2):
        for length in range(1, 4):
            stop = start + length
            if stop + 2 > len(t) or t[stop - 1] - t[start] > 1.5 + 1e-12:
                continue
            block = np.arange(start, stop)
            left = np.arange(max(0, start - flank_n), start)
            right = np.arange(stop, min(len(t), stop + flank_n))
            if len(left) < 2 or len(right) < 2:
                continue
            if not finite[block].all() or np.any(v[block] < 0):
                continue
            x0, x1 = v[start - 1], v[stop]
            # Values wholly inside the bracket cannot be sharp return outliers.
            # This cheap test avoids all flank medians for ordinary updates.
            if np.all(v[block] >= min(x0, x1)) and np.all(v[block] <= max(x0, x1)):
                continue
            trusted = np.r_[left, right]
            if not finite[trusted].all() or np.any(v[trusted] < 0) or np.any(bad[trusted]):
                continue
            # Candidate flanks are evidence for review, not trusted support.
            if np.any(candidate[trusted]):
                continue
            if cumulative and (x0 > x1 + 1e-10 or
                               np.any(np.diff(v[left]) < -1e-10) or
                               np.any(np.diff(v[right]) < -1e-10)):
                continue

            baseline = x0 + (x1-x0) * (t[block]-t[start-1]) / (t[stop]-t[start-1])
            flank_baseline = x0 + (x1-x0) * (t[trusted]-t[start-1]) / (t[stop]-t[start-1])
            detrended = v[trusted]-flank_baseline
            residual = v[block]-baseline
            departure = np.min(np.abs(residual))
            scatter = np.median(np.abs(detrended-np.median(detrended)))
            threshold = multiplier * max(floor, 1.4826 * scatter)
            if departure <= threshold or not (np.all(residual > 0) or np.all(residual < 0)):
                continue

            sign = 1.0 if np.all(residual > 0) else -1.0
            if not cumulative:
                level_tolerance = max(multiplier * floor, 0.2 * departure)
                if abs(x1-x0) > level_tolerance:
                    continue
            else:
                # Normal held/quantized updates lie inside the monotone bracket.
                if sign > 0 and not np.all(v[block] > max(x0, x1) + threshold):
                    continue
                if sign < 0 and not np.all(v[block] < min(x0, x1) - threshold):
                    continue

            candidate[block] = True
            # Entry/exit must be abrupt relative to the outer flank slopes,
            # not merely large relative to the immediately adjacent samples.
            entry = sign * ((v[start] - x0) - (v[start - 1] - v[start - 2]))
            exit_jump = sign * ((v[stop - 1] - v[stop]) - (v[stop + 1] - v[stop]))
            sharp = min(entry, exit_jump) >= 0.6 * departure
            flat_departure = np.ptp(residual) <= max(multiplier * floor, 0.8 * departure)
            if sharp and flat_departure:
                bad[block] = True
    return candidate, bad


class IntegralFlow:
    """Nonnegative continuous q represented by degree-1 hat B-splines.

    The fitted cumulative curve is Q(0) plus the analytic integral of q.
    Coefficients are fitted by NNLS with second-difference regularization and
    then rescaled to match the observed endpoint volume exactly.  Smoothing Q
    changes fitted node values; ``residuals`` stores raw minus fitted Q.
    """

    def __init__(self, time, oxygen, knot_s=16.0, penalty=1.0):
        self.time, raw = _as_series(time, oxygen)
        if not np.isfinite(raw).all():
            raise ValueError("IntegralFlow requires finite oxygen observations without unresolved gaps")
        if np.any(np.diff(raw) < -1e-10):
            raise ValueError("Unresolved cumulative rollback/reset; IntegralFlow refused")
        if knot_s <= 0 or penalty < 0:
            raise ValueError("knot_s must be positive and penalty nonnegative")
        self.oxygen = raw.copy()
        self.knot_s = float(knot_s)
        self.penalty = float(penalty)
        duration = self.time[-1] - self.time[0]
        intervals = max(1, int(np.ceil(duration / self.knot_s)))
        self.knots = np.linspace(self.time[0], self.time[-1], intervals + 1)
        design = self._basis_integrals(self.time)
        target = raw - raw[0]
        regularizer = np.diff(np.eye(len(self.knots)), n=2, axis=0)
        augmented = np.vstack([design, np.sqrt(self.penalty) * regularizer])
        augmented_target = np.r_[target, np.zeros(len(regularizer))]
        unscaled = nnls(augmented, augmented_target)[0]

        endpoint_basis = self._basis_integrals(np.array([self.time[-1]]))[0]
        unscaled_volume = float(endpoint_basis @ unscaled)
        target_volume = float(target[-1])
        if target_volume > 0 and unscaled_volume <= 1e-14:
            # A strongly regularized fit can collapse to zero.  A uniform
            # nonnegative profile preserves the known volume without impulses.
            unscaled = np.ones(len(self.knots))
            unscaled_volume = float(endpoint_basis @ unscaled)
        self.endpoint_scale = target_volume / unscaled_volume if unscaled_volume > 0 else 0.0
        self.coefficients = unscaled * self.endpoint_scale
        fitted = self(self.time)
        self.residuals = raw - fitted
        self.metadata = {
            "mode": "offline_not_a_real_time_feature",
            "q_units": "m3/s",
            "Q_units": "m3",
            "knot_s": self.knot_s,
            "penalty": self.penalty,
            "endpoint_scale": float(self.endpoint_scale),
            "unscaled_endpoint_volume_m3": unscaled_volume,
            "target_endpoint_volume_m3": target_volume,
            "residual_definition": "raw cumulative oxygen minus fitted cumulative Q",
            "residual_rmse_m3": float(np.sqrt(np.mean(self.residuals ** 2))),
            "residual_max_abs_m3": float(np.max(np.abs(self.residuals))),
            "raw_node_values_preserved": False,
            "Q0_fixed_m3": float(raw[0]),
        }

    def _inside(self, query):
        q = np.asarray(query, dtype=float)
        return q, (q >= self.time[0]) & (q <= self.time[-1])

    def _basis(self, query):
        q = np.asarray(query, dtype=float)
        result = np.zeros(q.shape + (len(self.knots),))
        flat = q.ravel()
        values = result.reshape((-1, len(self.knots)))
        h = np.diff(self.knots)
        valid = (flat >= self.knots[0]) & (flat <= self.knots[-1])
        rows = np.flatnonzero(valid)
        j = np.searchsorted(self.knots, flat[rows], side="right") - 1
        j = np.clip(j, 0, len(h) - 1)
        u = (flat[rows] - self.knots[j]) / h[j]
        values[rows, j] = 1 - u
        values[rows, j + 1] = u
        return result

    def _basis_integrals(self, query):
        q = np.asarray(query, dtype=float)
        x = q.ravel()[:, None]
        knots = self.knots[None, :]
        count = len(self.knots)
        left = np.concatenate([self.knots[:1], self.knots[:-1]])[None, :]
        h_left = np.concatenate([[1.0], np.diff(self.knots)])[None, :]
        u_left = np.clip(x, left, knots) - left
        rising = u_left * u_left / (2 * h_left)
        rising[:, 0] = 0
        right = np.concatenate([self.knots[1:], self.knots[-1:]])[None, :]
        h_right = np.concatenate([np.diff(self.knots), [1.0]])[None, :]
        u_right = np.clip(x, knots, right) - knots
        falling = u_right - u_right * u_right / (2 * h_right)
        falling[:, count - 1] = 0
        return (rising + falling).reshape(q.shape + (count,))

    def __call__(self, query, derivative=0):
        if derivative not in (0, 1):
            raise ValueError("derivative must be 0 (cumulative Q) or 1 (flow q)")
        q, inside = self._inside(query)
        result = np.full(q.shape, np.nan)
        if not inside.any():
            return result
        if derivative == 0:
            values = self.oxygen[0] + self._basis_integrals(q[inside]) @ self.coefficients
        else:
            values = self._basis(q[inside]) @ self.coefficients
        result[inside] = values
        return result


def _support_indices(good, i):
    left = good[good < i]
    right = good[good > i]
    if not len(left) or not len(right):
        return [], None, None
    supports = list(left[-2:]) + list(right[:2])
    return supports, left[-1], right[0]


def _linear_preferred(t, values, bad, initial, i, left, right):
    """Compare linear and PCHIP by leaving out nearby trusted observations."""
    good = np.flatnonzero(~bad & np.isfinite(values))
    nearby = good[(good >= max(0, left - 1)) & (good <= right + 1)]
    linear_errors, pchip_errors = [], []
    for j in nearby:
        reduced = good[good != j]
        before = reduced[reduced < j]
        after = reduced[reduced > j]
        if not len(before) or not len(after):
            continue
        a, b = before[-1], after[0]
        linear = values[a] + (values[b] - values[a]) * (t[j] - t[a]) / (t[b] - t[a])
        trial_bad = bad.copy()
        trial_bad[j] = True
        try:
            pchip = ContinuousSignal(t, values, trial_bad,
                                     max(2.0, t[b] - t[a]))(np.array([t[j]]))[0]
        except ValueError:
            continue
        if np.isfinite(pchip):
            linear_errors.append(abs(linear - values[j]))
            pchip_errors.append(abs(pchip - values[j]))
    return bool(linear_errors and np.mean(linear_errors) <= np.mean(pchip_errors))


def _source_cell(heat, channel, i):
    return f"{excel_column(2049 + channel)}{int(heat.sequence[i]) + 1}"


def robust_signals(heat, cleaning, knot_s=16):
    """Clean all three channels and construct three offline continuous models."""
    t = np.asarray(heat.time_s, dtype=float)
    raw = np.asarray(heat.process, dtype=float)
    if raw.ndim != 2 or raw.shape != (len(t), 3):
        raise ValueError("heat.process must have shape (len(time_s), 3)")
    clean = raw.copy()
    candidates, bad_columns, repairs = [], [], []
    gas_models = []

    for k, name in enumerate(CHANNELS):
        candidate, bad = detect_blocks(t, raw[:, k], cleaning, cumulative=k == 0)
        candidates.append(candidate)
        bad_columns.append(bad)
        good = np.flatnonzero(~bad & np.isfinite(raw[:, k]))
        initial = None
        if k:
            initial = ContinuousSignal(t, raw[:, k], bad, cleaning["max_gap_s"])

        block_lengths = {i: stop - start for start, stop in runs(bad) for i in range(start, stop)}
        for i in np.flatnonzero(bad):
            supports, left, right = _support_indices(good, i)
            value = np.nan
            method = "unresolved"
            if left is not None and t[right] - t[left] <= cleaning["max_gap_s"] + 1e-12:
                linear = raw[left, k] + (raw[right, k] - raw[left, k]) * (t[i] - t[left]) / (t[right] - t[left])
                if k == 0:
                    if raw[left, k] <= raw[right, k] + 1e-10:
                        value = linear
                        method = "offline_short_linear"
                else:
                    pchip = initial(np.array([t[i]]))[0]
                    if np.isfinite(pchip):
                        if _linear_preferred(t, raw[:, k], bad, initial, i, left, right):
                            value, method = linear, "offline_short_linear_preferred_by_flank_error"
                        else:
                            value, method = pchip, "offline_segmented_pchip_preferred_by_flank_error"
            clean[i, k] = value
            illegal = not np.isfinite(raw[i, k]) or raw[i, k] < 0
            reason = "illegal" if illegal else (
                "bounded_same_sign_return_block" if block_lengths[i] > 1 else "isolated_return_spike")
            repairs.append({
                "channel": name,
                "index": int(i),
                "time_s": float(t[i]),
                "source_cell": _source_cell(heat, k, i),
                "raw": finite_number(raw[i, k]),
                "value": finite_number(value),
                "reason": reason,
                "ambiguity": "short genuine transients remain ambiguous",
                "repaired": bool(np.isfinite(value)),
                "method": method,
                "support_indices": [int(j) for j in supports],
                "support_times_s": [float(t[j]) for j in supports],
                "support_cells": [_source_cell(heat, k, j) for j in supports],
            })
        if k:
            unresolved = bad & ~np.isfinite(clean[:, k])
            clean[unresolved, k] = np.nan
            gas_models.append(ContinuousSignal(t, clean[:, k], unresolved,
                                               cleaning["max_gap_s"]))

    bad = np.column_stack(bad_columns)
    if not np.isfinite(clean[:, 0]).all():
        raise ValueError("Unresolved oxygen gap; whole-domain IntegralFlow refused")
    if np.any(np.diff(clean[:, 0]) < -1e-10):
        raise ValueError("Unresolved cumulative rollback/reset; whole-domain IntegralFlow refused")
    oxygen_model = IntegralFlow(t, clean[:, 0], knot_s=knot_s)
    signals = [oxygen_model] + gas_models
    repaired = bad & np.isfinite(clean)
    influence = bad.copy()
    for k in range(3):
        good = np.flatnonzero(~bad[:, k])
        for i in np.flatnonzero(bad[:, k]):
            pos = np.searchsorted(good, i)
            lo = good[max(0, pos - 2)] if pos else 0
            hi = good[min(len(good) - 1, pos + 1)] if len(good) else len(t) - 1
            influence[lo:hi + 1, k] = True
    return {
        "raw": raw.copy(),
        "clean_observations": clean,
        "candidates": np.column_stack(candidates),
        "bad": bad,
        "repaired": repaired,
        "influence": influence,
        "signals": signals,
        "flow": oxygen_model(t, derivative=1),
        "repairs": repairs,
        "time_s": t.copy(),
        "heat_id": heat.heat_id,
    }
