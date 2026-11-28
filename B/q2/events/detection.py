"""Retrospective oxygen-only candidates from raw cumulative volume (m³)."""

import numpy as np
from scipy.signal import find_peaks

from B.q2.input_evidence import _updates


DEFAULT_CONFIG = {
    "scales_s": (4.0, 8.0, 16.0),
    "minimum_change_m3_s": 1.0,  # Same minimum as the third-round input audit.
    "minimum_scales": 2,
    "merge_radius_s": 4.0,
    "transition_guard_s": 4.0,
    "flank_block_s": 4.0,
    "flank_update_snap_s": 4.0,
    "stability_floor_m3_s": 0.75,
    "stability_fraction": 0.25,
    "max_support_s": 40.0,
    "max_sample_gap_s": 1.0,
    "update_half_window_s": 16.0,
    "minimum_support_updates": 4,
    "suspicious_rate_ratio": 3.0,
}


def _settings(config):
    unknown = set(config or ()) - DEFAULT_CONFIG.keys()
    if unknown:
        raise ValueError(f"Unknown oxygen event settings: {sorted(unknown)}")
    cfg = DEFAULT_CONFIG | (config or {})
    scales = tuple(float(scale) for scale in cfg["scales_s"])
    if not scales or tuple(sorted(set(scales))) != scales:
        raise ValueError("scales_s must be positive and strictly increasing")
    if not 1 <= cfg["minimum_scales"] <= len(scales):
        raise ValueError("minimum_scales must be within scales_s")
    positive = [value for key, value in cfg.items() if key != "scales_s"]
    if not all(np.isfinite(value) and value > 0 for value in (*scales, *positive)):
        raise ValueError("Event settings must be positive and finite")
    if cfg["max_support_s"] < 2 * cfg["flank_block_s"]:
        raise ValueError("max_support_s must fit two flank blocks")
    cfg["scales_s"] = scales
    return cfg


def _slope(t, oxygen, begin, end, breaks):
    """Use interpolated endpoints only when all bracketing Q is observed."""
    left = np.searchsorted(t, begin, side="right") - 1
    right = np.searchsorted(t, end, side="left")
    valid = (left >= 0) & (right < len(t))
    left = np.clip(left, 0, len(t) - 1)
    right = np.clip(right, 0, len(t) - 1)
    valid &= breaks[left] == breaks[right]
    difference = np.interp(end, t, oxygen) - np.interp(begin, t, oxygen)
    return np.where(valid, difference / (end - begin), np.nan)


def _peak_score(t, contrast, width):
    """Average contrast over the shortest scale, within each observed run."""
    valid = np.isfinite(contrast)
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
    score = np.full_like(contrast, np.nan)
    for start, stop in edges:
        centers = t[start:stop]
        lo = np.searchsorted(centers, centers - width / 2, side="left")
        hi = np.searchsorted(centers, centers + width / 2, side="right")
        prefix = np.r_[0, np.cumsum(contrast[start:stop])]
        score[start:stop] = (prefix[hi] - prefix[lo]) / (hi - lo)
    return score


def _peak_groups(t, oxygen, breaks, cfg):
    groups = []
    for scale in cfg["scales_s"]:
        before = _slope(t, oxygen, t - scale, t, breaks)
        after = _slope(t, oxygen, t, t + scale, breaks)
        contrast = after - before
        score = _peak_score(t, contrast, cfg["scales_s"][0])
        for sign in (-1, 1):
            strength = np.where(np.isfinite(score), np.round(sign * score, 10), -np.inf)
            peaks = find_peaks(np.r_[-np.inf, strength, -np.inf],
                               height=cfg["minimum_change_m3_s"])[0] - 1
            retained = []
            for index in sorted(peaks, key=lambda index: -strength[index]):
                if any(abs(t[index] - t[other]) <= cfg["merge_radius_s"] for other in retained):
                    continue
                retained.append(index)
                eligible = [
                    group for group in groups
                    if group["sign"] == sign and scale not in group["peaks"]
                    and all(abs(t[index] - t[other[0]]) <= cfg["merge_radius_s"]
                            for other in group["peaks"].values())
                ]
                if eligible:
                    group = min(eligible, key=lambda item: abs(t[index] - t[item["index"]]))
                else:
                    group = {"sign": sign, "index": index, "peaks": {}}
                    groups.append(group)
                group["peaks"][scale] = (
                    index, float(contrast[index]), float(before[index]), float(after[index]),
                    float(score[index]),
                )
    return sorted(groups, key=lambda group: group["index"])


def _flank(t, oxygen, breaks, updates, center, direction, stop, cfg):
    start = center + direction * cfg["transition_guard_s"]
    block = cfg["flank_block_s"]
    count = int(min(cfg["max_support_s"], direction * (stop - start)) // block)
    edges = start + direction * np.arange(max(0, count) + 1) * block
    begin = np.minimum(edges[:-1], edges[1:])
    end = np.maximum(edges[:-1], edges[1:])
    rates = _slope(t, oxygen, begin, end, breaks)
    if not updates.size:
        return rates
    # On held Q the physical interval behind each observed increment spans
    # two refresh times. Align nearby endpoints backward to those times to
    # avoid comparing two aliases of one stationary flow. Preserve the raw
    # flank when times cannot be matched, particularly during zero flow.
    left = np.searchsorted(updates, begin, side="right") - 1
    right = np.searchsorted(updates, end, side="right") - 1
    matches = np.flatnonzero(
        (left >= 0) & (right > left) & np.isfinite(rates)
        & (begin - updates[np.maximum(left, 0)] <= cfg["flank_update_snap_s"])
        & (end - updates[np.maximum(right, 0)] <= cfg["flank_update_snap_s"])
    )
    matched = _slope(t, oxygen, updates[left[matches]], updates[right[matches]], breaks)
    rates[matches] = matched
    return rates


def _support(rates, level, tolerance, block):
    supported = np.isfinite(rates) & (np.abs(rates - level) <= tolerance)
    failures = np.flatnonzero(~supported)
    return float((failures[0] if failures.size else len(rates)) * block)


def _adjacent_scale_support(peaks, cfg):
    count = cfg["minimum_scales"]
    scales = cfg["scales_s"]
    return any(all(scale in peaks for scale in scales[start:start + count])
               for start in range(len(scales) - count + 1))


def _measure_event(t, oxygen, breaks, updates, suspect, group, neighbors, cfg):
    index = group["index"]
    center = t[index]
    sign, peaks = group["sign"], group["peaks"]
    peak_times = [t[peak[0]] for peak in peaks.values()]
    before = _flank(t, oxygen, breaks, updates, center, -1, neighbors[0], cfg)
    after = _flank(t, oxygen, breaks, updates, center, 1, neighbors[1], cfg)
    levels = [float(np.mean(rates[:2])) if len(rates) >= 2 else np.nan
              for rates in (before, after)]
    delta = levels[1] - levels[0]
    tolerance = max(cfg["stability_floor_m3_s"], cfg["stability_fraction"] * abs(delta))
    block = cfg["flank_block_s"]
    support = [_support(rates, level, tolerance, block)
               for rates, level in zip((before, after), levels)]
    # Check every raw observation in the strongest participating contrast and
    # the two independent flank blocks. A jump can create both signs of peak.
    evidence_radius = max(max(peaks) + cfg["merge_radius_s"],
                          cfg["transition_guard_s"] + 2 * block)
    nearby = suspect[np.abs(suspect - center) <= evidence_radius]
    half_width = cfg["scales_s"][0] / 2
    peak_low = max(t[0], min(peak_times) - half_width)
    peak_high = min(t[-1], max(peak_times) + half_width)
    previous_updates = updates[updates <= peak_low]
    next_updates = updates[updates >= peak_high]
    low = previous_updates[-1] if previous_updates.size else peak_low
    high = next_updates[0] if next_updates.size else peak_high
    minimum_flank = cfg["transition_guard_s"] + 2 * block
    if nearby.size:
        reason = "suspect_oxygen_update"
    elif min(center - t[0], t[-1] - center) < minimum_flank:
        reason = "insufficient_boundary_support"
    elif min(center - neighbors[0], neighbors[1] - center) < minimum_flank:
        reason = "overlapping_events"
    elif not _adjacent_scale_support(peaks, cfg):
        reason = "insufficient_cross_scale_support"
    elif not np.isfinite(delta) or min(support) < 2 * block:
        reason = "unstable_or_missing_flanks"
    elif sign * delta < cfg["minimum_change_m3_s"]:
        reason = "no_sustained_flow_change"
    else:
        reason = "accepted"
    return {
        "event_time_s": float(center),
        "event_time_low_s": float(low),
        "event_time_high_s": float(high),
        "accepted": reason == "accepted",
        "reason": reason,
        "sign": sign,
        "flow_before_m3_s": levels[0] if np.isfinite(levels[0]) else None,
        "flow_after_m3_s": levels[1] if np.isfinite(levels[1]) else None,
        "delta_flow_m3_s": delta if np.isfinite(delta) else None,
        "support_before_s": support[0],
        "support_after_s": support[1],
        "input_history_available_s": float(center - t[0]),
        "input_tail_available_s": float(t[-1] - center),
        "source_scale_s": min(peaks),
        "scale_peak_times_s": {scale: float(t[peak[0]]) for scale, peak in peaks.items()},
        "scale_contrasts_m3_s": {scale: peak[1] for scale, peak in peaks.items()},
        "scale_before_m3_s": {scale: peak[2] for scale, peak in peaks.items()},
        "scale_after_m3_s": {scale: peak[3] for scale, peak in peaks.items()},
        "scale_peak_score_m3_s": {scale: peak[4] for scale, peak in peaks.items()},
        "suspect_update_nearby": bool(nearby.size),
        "suspect_update_times_s": nearby.tolist(),
    }


def detect_events(time_s, Q, config=None, heat_id=""):
    """Return retained and rejected candidates, ordered by oxygen event time.

    Peak scores average each raw-Q contrast over the shortest scale to
    suppress sample-and-hold phase aliases. Levels use two nominal blocks
    outside the transition guard. Nearby
    endpoints may snap back to observed Q updates for flank rate estimation.
    Support durations count consecutive stable nominal blocks, bounded by
    neighboring sustained candidates. Time bounds span each peak's averaging
    window and bracketing Q updates. Progress is an offline descriptive
    ratio using final Q.
    """
    cfg = _settings(config)
    t = np.asarray(time_s, dtype=float)
    oxygen = np.asarray(Q, dtype=float)
    if t.ndim != 1 or t.shape != oxygen.shape or len(t) < 2:
        raise ValueError("time_s and Q must be aligned one-dimensional arrays")
    dt = np.diff(t)
    if not np.isfinite(t).all() or np.any(dt <= 0):
        raise ValueError("time_s must be finite and strictly increasing")
    invalid = ~np.isfinite(oxygen) | (oxygen < 0)
    breaks = np.r_[0, np.cumsum(invalid[:-1] | invalid[1:] | (dt > cfg["max_sample_gap_s"]))]
    updates, rollbacks = _updates(t, np.arange(len(t)), oxygen, cfg)
    update_times = np.array([row["time_s"] for row in updates])
    suspect = np.array([row["time_s"] for row in updates
                        if row["status"] == "suspicious_accumulated_update"]
                       + [row["time_s"] for row in rollbacks])
    groups = _peak_groups(t, oxygen, breaks, cfg)
    domain = (t[0], t[-1])
    # Transient aliases from held Q can have multi-scale contrast but no
    # stable flow change. They remain in the inventory and cannot make an
    # independently sustained event fail its isolation check.
    preliminary = [
        _measure_event(t, oxygen, breaks, update_times, suspect, group, domain, cfg)
        for group in groups
    ]
    independent = [group for group, row in zip(groups, preliminary) if row["accepted"]]
    results = []
    total = oxygen[-1] - oxygen[0]
    for number, (group, row) in enumerate(zip(groups, preliminary), 1):
        index = group["index"]
        previous = [other["index"] for other in independent if other["index"] < index]
        following = [other["index"] for other in independent if other["index"] > index]
        neighbors = (t[max(previous, default=0)], t[min(following, default=len(t) - 1)])
        if row["accepted"]:
            row = _measure_event(t, oxygen, breaks, update_times, suspect, group, neighbors, cfg)
        row["previous_candidate_distance_s"] = float(t[index] - t[max(previous)]) if previous else None
        row["next_candidate_distance_s"] = float(t[min(following)] - t[index]) if following else None
        increment = float(oxygen[index] - oxygen[0]) if not invalid[[0, index]].any() else None
        row.update({
            "event_id": f"{heat_id or 'event'}-{number:03d}",
            "heat_id": str(heat_id),
            "event_q_increment_m3": increment,
            "progress": (increment / float(total)
                         if increment is not None and np.isfinite(total) and total > 0 else None),
        })
        results.append(row)
    return results
