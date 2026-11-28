"""Conservative repairs, segmented PCHIP, physical units and flow availability.

All reconstruction is OFFLINE. causal_flow alone consumes unmodified history.
Unresolved gaps invalidate cumulative totals after the first gap.
"""

from dataclasses import dataclass
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import median_filter
from scipy.stats import spearmanr

CHANNELS = ("oxygen_m3", "co2_m3_s", "co_m3_s")


def excel_column(number):
    result = ""
    while number:
        number, remainder = divmod(number - 1, 26)
        result = chr(65 + remainder) + result
    return result


def runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def finite_number(x):
    return float(x) if np.isfinite(x) else None


def correlation(x, y):
    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() < 3 or np.ptp(x[good]) < 1e-10 or np.ptp(y[good]) < 1e-10:
        return None
    return float(spearmanr(x[good], y[good]).statistic)


def detect(time, values, config, cumulative=False):
    """MAD proposes candidates; only a sharp isolated return is auto removed.

    A step or a persistent plateau is never confirmed by this rule. Cumulative
    isolated mistakes additionally need bracketing monotone neighbours.
    """
    dt = np.median(np.diff(time))
    radius = max(2, int(round(config["half_window_s"] / dt)))
    finite = np.isfinite(values)
    illegal = ~finite | (values < 0)
    fill = np.where(finite, values, np.nanmedian(values) if finite.any() else 0)
    med = median_filter(fill, 2 * radius + 1, mode="nearest")
    mad = 1.4826 * median_filter(np.abs(fill - med), 2 * radius + 1, mode="nearest")
    # The global floor avoids treating quantization and smooth extrema as errors.
    floor = max(0.05, 0.01 * np.ptp(fill))
    threshold = config["mad_threshold"] * np.maximum(mad, floor)
    candidate = np.abs(fill - med) > threshold
    confirmed = illegal.copy()
    for i in np.flatnonzero(candidate):
        if i == 0 or i == len(values) - 1 or not finite[i-1:i+2].all():
            continue
        left, v, right = values[i-1:i+2]
        return_jump = (v-left) * (right-v) < 0
        neighbour_agreement = abs(right-left) <= max(3 * floor, 0.2 * abs(v-(left+right)/2))
        if return_jump and neighbour_agreement:
            if not cumulative or left <= right:
                confirmed[i] = True
    return candidate, confirmed


class ContinuousSignal:
    """PCHIP on trusted nodes, no extrapolation and no bridge of long gaps."""

    def __init__(self, time, values, bad, max_gap_s, cumulative=False):
        self.time = np.asarray(time)
        self.values = np.asarray(values)
        self.bad = np.asarray(bad)
        good = ~bad & np.isfinite(values)
        ti, vi = time[good], values[good]
        if cumulative and np.any(np.diff(vi) < -1e-10):
            raise ValueError("Unresolved cumulative rollback/reset: segment and diagnose, do not impose an offset")
        indices = np.flatnonzero(good)
        breaks = np.flatnonzero((np.diff(ti) > max_gap_s) & (np.diff(indices) > 1)) + 1
        self.segments = []
        for selection in np.split(np.arange(len(ti)), breaks):
            if len(selection) >= 2:
                ts, vs = ti[selection], vi[selection]
                self.segments.append((ts[0], ts[-1], PchipInterpolator(ts, vs, extrapolate=False)))

    def __call__(self, query, derivative=0):
        q = np.asarray(query, dtype=float)
        result = np.full(q.shape, np.nan)
        for start, end, pp in self.segments:
            mask = (q >= start) & (q <= end)
            result[mask] = pp(q[mask], nu=derivative)
        return result

    def integral(self, query):
        q = np.asarray(query, dtype=float)
        result = np.full(q.shape, np.nan)
        # Absolute totals only exist when all support from record start exists.
        if self.segments and self.segments[0][0] == self.time[0]:
            start, end, pp = self.segments[0]
            mask = (q >= start) & (q <= end)
            anti = pp.antiderivative()
            result[mask] = anti(q[mask]) - anti(start)
        return result


def causal_flow(time, oxygen, span_s):
    """Backward finite volume, no interpolation or future nodes; cold start NaN.

    A nonfinite point or a rollback anywhere in the history invalidates the span.
    """
    q = np.full(len(time), np.nan)
    support_start = np.full(len(time), np.nan)
    for i, t in enumerate(time):
        j = np.searchsorted(time, t - span_s, side="left")
        if j >= i or time[j] > t - span_s + 1e-9:
            continue
        past = oxygen[j:i+1]
        if np.isfinite(past).all() and np.all(np.diff(past) >= 0):
            q[i] = (oxygen[i] - oxygen[j]) / (t - time[j])
            support_start[i] = time[j]
    return q, support_start


def offline_flow(signal, time, span_s):
    return (signal(time + span_s / 2) - signal(time - span_s / 2)) / span_s


@dataclass
class Processed:
    heat_id: str
    time: np.ndarray
    raw: np.ndarray
    clean: np.ndarray
    signals: list
    candidates: np.ndarray
    bad: np.ndarray
    repaired: np.ndarray
    influence: np.ndarray
    q_raw: np.ndarray
    q_display: np.ndarray
    q_offline: np.ndarray
    q_causal: np.ndarray
    causal_start: np.ndarray
    emissions: np.ndarray
    repairs: list
    span_s: float


def process(heat, cleaning, span_s):
    t, raw = heat.time_s, heat.process
    candidates, bad, signals, repair_records = [], [], [], []
    for k, name in enumerate(CHANNELS):
        candidate, confirmed = detect(t, raw[:, k], cleaning, cumulative=k == 0)
        signal = ContinuousSignal(t, raw[:, k], confirmed, cleaning["max_gap_s"], cumulative=k == 0)
        reconstructed = signal(t)
        valid = np.flatnonzero(~confirmed)
        for i in np.flatnonzero(confirmed):
            left = valid[valid < i]
            right = valid[valid > i]
            supports = []
            if len(left) and len(right):
                supports = list(left[-2:]) + list(right[:2])
            repair_records.append({
                "channel": name, "index": int(i), "time_s": float(t[i]),
                "source_cell": f"{excel_column(2049+k)}{int(heat.sequence[i])+1}",
                "raw": finite_number(raw[i, k]), "value": finite_number(reconstructed[i]),
                "reason": "illegal" if not np.isfinite(raw[i,k]) or raw[i,k] < 0 else "isolated_return_spike",
                "repaired": bool(np.isfinite(reconstructed[i])), "method": "offline_segmented_pchip",
                "support_indices": [int(j) for j in supports],
                "support_times_s": [float(t[j]) for j in supports],
            })
        candidates.append(candidate)
        bad.append(confirmed)
        signals.append(signal)
    bad = np.column_stack(bad)
    clean = np.column_stack([s(t) for s in signals])
    influence = bad.copy()
    # PCHIP coefficients on adjacent intervals can depend on two good neighbours.
    for k in range(3):
        good = np.flatnonzero(~bad[:, k])
        for i in np.flatnonzero(bad[:, k]):
            pos = np.searchsorted(good, i)
            left = good[max(0, pos-2)] if pos else 0
            right = good[min(len(good)-1, pos+1)] if len(good) else len(t)-1
            influence[left:right+1, k] = True
    qcausal, causal_start = causal_flow(t, raw[:,0], span_s)
    return Processed(heat.heat_id, t, raw.copy(), clean, signals,
                     np.column_stack(candidates), bad, bad & np.isfinite(clean), influence,
                     np.r_[np.nan, np.diff(clean[:,0])/np.diff(t)], signals[0](t, 1),
                     offline_flow(signals[0], t, span_s), qcausal, causal_start,
                     np.column_stack([s.integral(t) for s in signals[1:]]), repair_records, span_s)
