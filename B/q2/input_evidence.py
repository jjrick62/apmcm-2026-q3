"""Read-only audit of oxygen updates, gas markers and flow coverage."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from B.q2.common import heats
from B.q2.robust import robust_signals


DEFAULT_CONFIG = {
    "update_half_window_s": 16.0,
    "minimum_support_updates": 4,
    "suspicious_rate_ratio": 3.0,
    "top_increment_count": 5,
    "joint_co2_drop_m3_s": 5.0,
    "joint_co_drop_m3_s": 10.0,
    "flank_duration_s": 4.0,
    "contrast_scales_s": (4.0, 8.0, 16.0),
    "contrast_early_duration_s": 120.0,
    "contrast_separation_s": 16.0,
    "contrast_threshold_m3_s": 1.0,
    "gas_median_window_s": 10.5,
    "gas_anchor_fraction": 0.10,
    "gas_anchor_hold_s": 10.0,
    "progress_edges": (0, .1, .2, .4, .6, .8, .9, 1),
    "flow_thresholds_m3_s": (7.0, 8.0),
    "flow_episode_minimum_s": 4.0,
}


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def _settings(config):
    unknown = set(config or ()) - DEFAULT_CONFIG.keys()
    if unknown:
        raise ValueError(f"Unknown input audit settings: {sorted(unknown)}")
    settings = {**DEFAULT_CONFIG, **(config or {})}
    return {key: list(value) if isinstance(value, tuple) else value
            for key, value in settings.items()}


def _location(t, sequence, i):
    return {"index": int(i), "sequence": int(sequence[i]), "time_s": float(t[i])}


def _updates(t, sequence, oxygen, cfg):
    rows, rollbacks = [], []
    previous = None
    for i in range(1, t.size):
        if not np.isfinite(oxygen[i - 1:i + 1]).all() or min(oxygen[i - 1:i + 1]) < 0:
            previous = None
            continue
        delta = float(oxygen[i] - oxygen[i - 1])
        if delta == 0:
            continue
        if delta < 0:
            rollbacks.append({**_location(t, sequence, i), "delta_q_m3": delta})
            previous = None
            continue
        dt = float(t[i] - t[previous]) if previous is not None else None
        rows.append({
            **_location(t, sequence, i),
            "delta_q_m3": delta,
            "previous_update_time_s": float(t[previous]) if previous is not None else None,
            "update_interval_s": dt,
            "update_rate_m3_s": delta / dt if dt is not None else None,
        })
        previous = i

    timed = [row for row in rows if row["update_rate_m3_s"] is not None]
    for row in rows:
        time = row["time_s"]
        support = [other for other in timed
                   if 0 < abs(time - other["time_s"]) <= cfg["update_half_window_s"]]
        enough = (row["update_rate_m3_s"] is not None
                  and len(support) >= cfg["minimum_support_updates"])
        median_rate = float(np.median([other["update_rate_m3_s"] for other in support])) if enough else None
        median_delta = float(np.median([other["delta_q_m3"] for other in support])) if enough else None
        ratio = row["update_rate_m3_s"] / median_rate if median_rate is not None else None
        row.update({
            "support_count": len(support),
            "support_times_s": [other["time_s"] for other in support],
            "local_median_rate_m3_s": median_rate,
            "local_median_delta_m3": median_delta,
            "rate_ratio": ratio,
            "increment_ratio": row["delta_q_m3"] / median_delta if median_delta is not None else None,
            "status": ("unresolved_update_interval" if row["update_interval_s"] is None
                       else "insufficient_local_support" if ratio is None
                       else "suspicious_accumulated_update" if ratio > cfg["suspicious_rate_ratio"]
                       else "within_local_rate_threshold"),
        })
    return rows, rollbacks


def _interp(t, y, points):
    return np.interp(points, t, y, left=np.nan, right=np.nan)


def _flank(t, q, start, end):
    values = _interp(t, q, [start, end])
    internal = q[(t > start) & (t < end)]
    if (not np.isfinite(values).all() or not np.isfinite(internal).all()
            or np.any(np.diff(np.r_[values[0], internal, values[1]]) < 0)
            or np.any(np.r_[values, internal] < 0)):
        return None
    return float((values[1] - values[0]) / (end - start))


def _gas_drops(t, sequence, oxygen, co2, co, flow, updates, cfg):
    by_index = {row["index"]: row for row in updates}
    window = cfg["flank_duration_s"]
    with np.errstate(invalid="ignore"):
        valid = (np.isfinite(co2[1:]) & np.isfinite(co2[:-1])
                 & np.isfinite(co[1:]) & np.isfinite(co[:-1]))
        indexes = 1 + np.flatnonzero(valid & (np.diff(co2) < -cfg["joint_co2_drop_m3_s"])
                                     & (np.diff(co) < -cfg["joint_co_drop_m3_s"]))
    rows = []
    for i in indexes:
        delta = oxygen[i] - oxygen[i - 1]
        rows.append({
            **_location(t, sequence, i),
            "previous_sample_time_s": float(t[i - 1]),
            "delta_co2_m3_s": float(co2[i] - co2[i - 1]),
            "delta_co_m3_s": float(co[i] - co[i - 1]),
            "delta_q_m3": float(delta) if np.isfinite(delta) else None,
            "oxygen_update": by_index.get(i),
            "before_flow_m3_s": _flank(t, oxygen, t[i - 1] - window, t[i - 1]),
            "after_flow_m3_s": _flank(t, oxygen, t[i], t[i] + window),
            "before_interval_s": [float(t[i - 1] - window), float(t[i - 1])],
            "after_interval_s": [float(t[i]), float(t[i] + window)],
            "reconstructed_flow_m3_s": float(flow[i]) if flow is not None and np.isfinite(flow[i]) else None,
            "direction_anchor": False,
        })
    return rows


def _contrasts(t, sequence, q, cfg):
    results = []
    for h in cfg["contrast_scales_s"]:
        before = _interp(t, q, t - h)
        after = _interp(t, q, t + h)
        contrast = (after - 2 * q + before) / h
        invalid = ~np.isfinite(q) | (q < 0)
        invalid[1:] |= np.diff(q) < 0
        for bad_t in t[invalid]:
            contrast[(t - h <= bad_t) & (bad_t <= t + h)] = np.nan

        def peaks(indexes, sign):
            selected = []
            for i in sorted(indexes, key=lambda i: (-sign * contrast[i], i)):
                if all(abs(t[i] - t[j]) >= cfg["contrast_separation_s"] for j in selected):
                    selected.append(i)
            return [
                {**_location(t, sequence, i),
                 "contrast_m3_s": float(contrast[i]),
                 "input_interval_s": [float(t[i] - h), float(t[i] + h)],
                 "left_mean_flow_m3_s": float((q[i] - before[i]) / h),
                 "right_mean_flow_m3_s": float((after[i] - q[i]) / h)}
                for i in selected
            ]

        result = {
            "half_width_s": h,
            "valid_center_count": int(np.isfinite(contrast).sum()),
            "nominal_early_interval_s": [float(t[0]), float(t[0] + cfg["contrast_early_duration_s"])],
        }
        for label, sign in (("positive", 1), ("negative", -1)):
            candidate, _ = find_peaks(sign * contrast)
            qualifying = [i for i in candidate if sign * contrast[i] > cfg["contrast_threshold_m3_s"]]
            result[f"full_{label}"] = peaks(qualifying, sign)
            result[f"early_{label}"] = peaks(
                [i for i in qualifying if t[i] <= t[0] + cfg["contrast_early_duration_s"]], sign)
        results.append(result)
    return results


def _gas_anchor(t, gas, cfg):
    if not np.isfinite(gas).all():
        return {"status": "nonfinite_gas"}
    half_width = cfg["gas_median_window_s"] / 2
    # End windows use only available observations.
    starts = np.searchsorted(t, t - half_width, side="left")
    stops = np.searchsorted(t, t + half_width, side="right")
    smooth = np.array([np.median(gas[start:stop]) for start, stop in zip(starts, stops)])
    amplitude = float(smooth.max() - smooth[0])
    level = float(smooth[0] + cfg["gas_anchor_fraction"] * amplitude)
    result = {"initial_m3_s": float(smooth[0]), "maximum_m3_s": float(smooth.max()),
              "threshold_m3_s": level, "peak_time_s": float(t[np.argmax(smooth)])}
    if amplitude <= 0:
        return {**result, "status": "no_rise"}
    for start, end in _runs(smooth >= level):
        if t[end - 1] - t[start] >= cfg["gas_anchor_hold_s"]:
            return {**result, "status": "observed", "time_s": float(t[start])}
    return {**result, "status": "insufficient_sustained_observations"}


def _flow_support(t, q, flow, cfg):
    if flow is None:
        return None
    finite = np.isfinite(flow)
    progress_valid = np.isfinite(q).all() and q[-1] > q[0] and np.all(np.diff(q) >= 0)
    progress = (q - q[0]) / (q[-1] - q[0]) if progress_valid else np.full_like(q, np.nan)

    def support(mask):
        count = int(mask.sum())
        bins = []
        for threshold in cfg["flow_thresholds_m3_s"]:
            high = mask & (flow > threshold)
            episodes = [
                {"start_s": float(t[start]), "end_s": float(t[end - 1]),
                 "span_s": float(t[end - 1] - t[start]), "sample_count": int(end - start)}
                for start, end in _runs(high)
                if t[end - 1] - t[start] >= cfg["flow_episode_minimum_s"]
            ]
            bins.append({"threshold_m3_s": threshold, "sample_count": int(high.sum()),
                         "sample_fraction": float(high.sum() / count) if count else None,
                         "episodes": episodes})
        return {"sample_count": count, "median_flow_m3_s": float(np.median(flow[mask])) if count else None,
                "thresholds": bins}

    sections = []
    edges = cfg["progress_edges"]
    for index, (left, right) in enumerate(zip(edges, edges[1:])):
        right_mask = progress <= right if index == len(edges) - 2 else progress < right
        sections.append({"progress": [left, right], **support(finite & (progress >= left) & right_mask)})
    deciles = np.linspace(.1, .9, 9)
    if progress_valid:
        crossings = np.searchsorted(progress, deciles, side="left")
        crossing_times = t[crossings - 1] + (deciles - progress[crossings - 1]) * (
            t[crossings] - t[crossings - 1]) / (progress[crossings] - progress[crossings - 1])
    return {"full": support(finite), "by_progress": sections,
            "normalized_progress_deciles": ((crossing_times - t[0]) / (t[-1] - t[0])).tolist()
            if progress_valid else None}


def audit_heat(heat, processed=None, config=None):
    """Return audit evidence from stored observations without modifying them.

    A supplied processed mapping may provide the aligned reconstructed flow
    under 'q_m3_s' or 'flow'. The audit itself is offline and descriptive.
    """
    cfg = _settings(config)
    t = np.asarray(heat.time_s, dtype=float)
    raw = np.asarray(heat.process, dtype=float)
    sequence = np.asarray(getattr(heat, "sequence", None)
                          if getattr(heat, "sequence", None) is not None
                          else np.arange(1, t.size + 1))
    if (t.ndim != 1 or t.size < 2 or raw.shape != (t.size, 3) or sequence.shape != t.shape
            or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)):
        raise ValueError("Expected aligned increasing times, sequence IDs, and three process columns")
    oxygen, co2, co = raw.T
    flow = None
    if processed is not None:
        candidate = processed.get("q_m3_s", processed.get("flow"))
        if candidate is not None:
            flow = np.asarray(candidate, dtype=float)
            if flow.shape != t.shape or ("time_s" in processed and not np.array_equal(t, processed["time_s"])):
                raise ValueError("Reconstructed flow must match raw sample times")
    updates, rollbacks = _updates(t, sequence, oxygen, cfg)
    finite_pairs = np.isfinite(oxygen[1:]) & np.isfinite(oxygen[:-1])
    repeated = finite_pairs & (oxygen[1:] == oxygen[:-1])
    longest_hold = max((float(t[end] - t[start]) for start, end in _runs(repeated)), default=0.0)
    illegal = {}
    for channel, values in zip(("oxygen", "co2", "co"), raw.T):
        illegal[channel] = [
            {**_location(t, sequence, i), "kind": "negative" if np.isfinite(values[i]) else "nonfinite",
             "value": float(values[i]) if np.isfinite(values[i]) else None}
            for i in np.flatnonzero(~np.isfinite(values) | (values < 0))
        ]
    return {
        "heat_id": str(heat.heat_id),
        "duration_s": float(t[-1] - t[0]),
        "q_increment_total_m3": float(oxygen[-1] - oxygen[0]) if np.isfinite(oxygen[[0, -1]]).all() else None,
        "repeat_fraction_valid_adjacent_pairs": float(repeated.sum() / finite_pairs.sum()) if finite_pairs.any() else None,
        "longest_hold_span_s": longest_hold,
        "top_oxygen_increments": sorted(updates, key=lambda row: -row["delta_q_m3"])[:cfg["top_increment_count"]],
        "oxygen_updates": updates,
        "suspicious_oxygen_updates": [row for row in updates if row["status"] == "suspicious_accumulated_update"],
        "oxygen_rollbacks": rollbacks,
        "illegal_observations": illegal,
        "joint_gas_drops": _gas_drops(t, sequence, oxygen, co2, co, flow, updates, cfg),
        "oxygen_contrasts": _contrasts(t, sequence, oxygen, cfg),
        "descriptive_gas_anchors": {"co2": _gas_anchor(t, co2, cfg), "co": _gas_anchor(t, co, cfg)},
        "flow_support": _flow_support(t, oxygen, flow, cfg),
    }


def audit_inputs(heats, processed_list=None, config=None):
    """Audit aligned heats and summarize the furnace overlap by flow and progress."""
    cfg = _settings(config)
    items = list(heats)
    processed = [None] * len(items) if processed_list is None else list(processed_list)
    if len(items) != len(processed):
        raise ValueError("Need one optional processed mapping per heat")
    results = [audit_heat(heat, p, cfg) for heat, p in zip(items, processed)]
    with_flow = [row for row in results if row["flow_support"] is not None]
    overlap = []
    for i, threshold in enumerate(cfg["flow_thresholds_m3_s"]):
        for stage in range(len(cfg["progress_edges"])):
            progress = None if stage == 0 else cfg["progress_edges"][stage - 1:stage + 1]
            support = {}
            for row in with_flow:
                item = row["flow_support"]
                section = item["full"] if stage == 0 else item["by_progress"][stage - 1]
                high = section["thresholds"][i]
                support[row["heat_id"]] = {
                    "above_samples": high["sample_count"],
                    "at_or_below_samples": section["sample_count"] - high["sample_count"],
                    "sustained_episode_count": len(high["episodes"]),
                }
            overlap.append({
                "threshold_m3_s": threshold, "progress": progress, "per_heat": support,
                "heats_with_any_high_samples": [name for name, value in support.items() if value["above_samples"]],
                "heats_with_sustained_high_episodes": [name for name, value in support.items()
                                                       if value["sustained_episode_count"]],
                "heats_with_both_flow_levels": [name for name, value in support.items()
                                               if value["above_samples"] and value["at_or_below_samples"]],
            })
    return {
        "schema": 1,
        "mode": "offline_input_evidence_no_repair",
        "units": {"time": "s", "oxygen": "m3", "flow_and_contrast": "m3/s",
                  "ratios_and_progress": "dimensionless", "sequence": "source record number"},
        "config": cfg,
        "interpretation": {
            "updates": "Positive adjacent changes; rates use elapsed time since the preceding positive update.",
            "holds": "Elapsed time between first and last equal samples, excluding the next update.",
            "support": "Other timed positive updates within the neighborhood, excluding the candidate itself.",
            "gas_anchors": "Descriptive median-smoothed onset and peak times; median windows truncate at record ends.",
            "contrast": "Offline difference of consecutive window mean flows; its right window uses later samples.",
            "joint_drops": "Coincident recorded transitions require review before physical timing interpretation.",
        },
        "update_status_counts": dict(Counter(update["status"] for row in results for update in row["oxygen_updates"])),
        "heats": results,
        "flow_overlap": overlap,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    all_heats = heats()
    cfg = json.loads(Path(__file__).with_name("optimized_config.json").read_text(encoding="utf-8"))
    processed = [robust_signals(heat, cfg["cleaning"], knot_s=8)
                 for heat in all_heats]
    evidence = audit_inputs(all_heats, processed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
