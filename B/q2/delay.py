"""Positive-lag, common-support detrended correlations with explicit rejection.

Peak support intervals are NOT confidence intervals. Both signs are examined and
the maximum across signs/lags is used in null calibration, never silently assumed
to be a physical transport delay.
"""

import numpy as np
from scipy.signal import detrend, find_peaks
from numpy.lib.stride_tricks import sliding_window_view


def score_curve(q, gas, indices, max_steps, min_support=0.95):
    indices = np.asarray(indices)
    # Every candidate lag gets exactly the same input anchors.
    response = np.column_stack([gas[indices+k] for k in range(max_steps+1)])
    valid = np.isfinite(q[indices]) & np.isfinite(response).all(axis=1)
    curve = np.full(max_steps+1, np.nan)
    if valid.mean() < min_support or valid.sum() < 8:
        return curve, int(valid.sum()), "missing_support"
    x = q[indices][valid]
    y = response[valid]
    # Fit trend against actual positions, not compressed indices after masking.
    clock = indices[valid].astype(float)
    design = np.column_stack([np.ones(len(clock)), clock-clock.mean()])
    x = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    y = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    denom = np.sqrt(np.sum(x*x) * np.sum(y*y, axis=0))
    np.divide(x @ y, denom, out=curve, where=denom > 1e-12)
    return curve, int(valid.sum()), None


def peaks(curve, cfg, threshold=None):
    if not np.isfinite(curve).any():
        return [{"sign": sign, "status": "constant_or_missing"} for sign in (1, -1)]
    result = []
    threshold = cfg["min_correlation"] if threshold is None else threshold
    for sign in (1, -1):
        values = sign * curve
        best = int(np.nanargmax(values))
        score = float(values[best])
        near = values >= score - 0.05
        # Connected near-peak component; retain distant near peaks separately.
        left, right = best, best
        while left > 0 and near[left-1]:
            left -= 1
        while right < len(values)-1 and near[right+1]:
            right += 1
        maxima = find_peaks(np.nan_to_num(values, nan=-2))[0]
        outside = maxima[np.abs(maxima-best)*cfg["delay_step_s"] > cfg["max_peak_width_s"]]
        second = float(np.max(values[outside])) if len(outside) else None
        width = (right-left)*cfg["delay_step_s"]
        if best in (0, len(values)-1):
            status = "boundary_peak"
        elif score < threshold:
            status = "weak_peak"
        elif width > cfg["max_peak_width_s"]:
            status = "wide_peak"
        elif second is not None and score-second < cfg["min_peak_separation"]:
            status = "multiple_peaks"
        else:
            status = "candidate"
        result.append({"sign": sign, "status": status, "tau_s": best*cfg["delay_step_s"],
                       "correlation": float(curve[best]), "peak_score": score,
                       "peak_interval_low_s": left*cfg["delay_step_s"],
                       "peak_interval_high_s": right*cfg["delay_step_s"],
                       "peak_width_s": width, "second_peak_score": second,
                       "interval_type": "correlation_drop_0.05_not_CI"})
    return result


def event_check(q, gas, indices, tau_steps, span_steps=8):
    """Independent turn-location diagnostic; no gas amplitude fitted here."""
    x = q[indices]
    y = gas[indices+tau_steps]
    if not np.isfinite(x).all() or not np.isfinite(y).all() or len(x) <= 2*span_steps+1:
        return {"event_count": 0, "matched_events": 0, "event_median_offset_s": None}
    kernel = np.ones(span_steps)/span_steps
    dx = np.gradient(np.convolve(x, kernel, mode="same"))
    dy = np.gradient(np.convolve(y, kernel, mode="same"))
    dx[:span_steps] = dx[-span_steps:] = 0
    dy[:span_steps] = dy[-span_steps:] = 0
    ex = find_peaks(np.abs(dx), prominence=max(0.02, np.std(dx)), distance=span_steps)[0]
    ey = find_peaks(np.abs(dy), prominence=max(0.02, np.std(dy)), distance=span_steps)[0]
    distances = [np.min(np.abs(ey-i))*0.5 for i in ex] if len(ey) else []
    return {"event_count": len(ex), "matched_events": int(np.sum(np.asarray(distances) <= 4)),
            "event_median_offset_s": float(np.median(distances)) if distances else None}


def scan(processed, cfg, q_kind="offline", window_s=None, max_s=None, thresholds=None, exclude_repairs=False):
    q = getattr(processed, "q_" + q_kind)
    t, gases = processed.time, processed.clean[:,1:]
    dt = cfg["delay_step_s"]
    max_s = cfg["delay_max_s"] if max_s is None else max_s
    max_steps = int(round(max_s/dt))
    rows, curves = [], []
    windows = cfg["windows_s"] if window_s is None else [window_s]
    for w in windows:
        n = int(round(w/dt))+1
        stride = int(round(w/2/dt))
        for start in range(0, max(0, len(t)-n-max_steps+1), stride):
            indices = np.arange(start, start+n)
            x = q[indices]
            for k, name in enumerate(("CO2", "CO")):
                gas = gases[:,k].copy()
                qi = q.copy()
                if exclude_repairs:
                    affected_q = processed.influence[:,0].copy()
                    radius = int(np.ceil(processed.span_s/dt))
                    affected_q = np.convolve(affected_q.astype(int), np.ones(2*radius+1), mode="same") > 0
                    qi[affected_q] = np.nan
                    gas[processed.influence[:,k+1]] = np.nan
                curve, count, missing = score_curve(qi, gas, indices, max_steps, cfg["min_support"])
                curves.append(curve)
                base = {"heat_id": processed.heat_id, "gas": name, "q_kind": q_kind,
                        "window_s": w, "start_s": float(t[start]), "end_s": float(t[start+n-1]),
                        "representative_flow_m3_s": float(np.nanmedian(x)) if np.isfinite(x).any() else None,
                        "q_std": float(np.nanstd(x)) if np.isfinite(x).any() else None,
                        "flow_cv": float(np.nanstd(x)/max(np.nanmean(x), 1e-9)) if np.isfinite(x).any() else None,
                        "input_changes": int(np.sum(np.abs(np.diff(x))>0.05)),
                        "response_changes": int(np.sum(np.abs(np.diff(gas[start:start+n+max_steps]))>0.05)),
                        "repair_fraction": float(processed.influence[start:start+n+max_steps].any(axis=1).mean()),
                        "valid_n": count, "grid_points": max_steps+1, "curve_id": len(curves)-1,
                        "search_max_s": max_s, "mode": "causal" if q_kind == "causal" else "offline",
                        "stage": ("early" if (t[start]+w/2)/t[-1]<1/3 else "late" if (t[start]+w/2)/t[-1]>=2/3 else "middle")}
                reason = missing
                if np.ptp(gas[np.isfinite(gas)]) < 1e-9:
                    reason = "constant_channel"
                elif np.nanstd(x) < cfg["min_q_std"] or np.nanstd(gas[start:start+n+max_steps]) < cfg["min_g_std"]:
                    reason = "low_excitation"
                elif base["input_changes"] < cfg["min_changes"] or base["response_changes"] < cfg["min_changes"]:
                    reason = "few_changes"
                elif base["repair_fraction"] > cfg["max_repair_fraction"] and not exclude_repairs:
                    reason = "excess_repairs"
                threshold = thresholds.get(str(w), cfg["min_correlation"]) if thresholds else None
                for peak in peaks(curve, cfg, threshold):
                    row = base | peak
                    if reason:
                        row["status"] = reason
                    if row["status"] == "candidate":
                        row.update(event_check(qi, gas, indices, int(round(row["tau_s"]/dt))))
                        if row["matched_events"] < 2 or row["event_median_offset_s"] > 4:
                            row["status"] = "event_disagreement"
                    row["eligible_for_flow_model"] = row["status"] == "candidate" and row["flow_cv"] <= cfg["max_flow_cv"]
                    rows.append(row)
    return rows, np.asarray(curves)


def whole_heat(processed, cfg, kind="offline", max_s=None):
    q = getattr(processed, "q_"+kind)
    limit = cfg["delay_max_s"] if max_s is None else max_s
    nlag = int(limit/cfg["delay_step_s"])
    indices = np.arange(0, len(q)-nlag)
    result, curves = [], []
    for k, gas in enumerate(("CO2", "CO")):
        curve, n, reason = score_curve(q, processed.clean[:,k+1], indices, nlag, cfg["min_support"])
        curves.append(curve)
        for peak in peaks(curve, cfg):
            result.append({"heat_id": processed.heat_id, "gas": gas, "q_kind": kind,
                           "valid_n": n, "search_max_s": limit, **peak,
                           "status": reason or peak["status"], "interpretation": "descriptive_full_heat_exploration"})
    return result, np.asarray(curves)
