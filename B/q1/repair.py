"""Repair only excluded nodes, with local original-observation provenance."""

import numpy as np
import warnings
from scipy.interpolate import PchipInterpolator

from .outliers import Quality


def runs(mask):
    indices = np.flatnonzero(mask)
    return np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1) if len(indices) else []


def fill_line(coords, observed, missing, max_span, cubic):
    estimates = []
    support_valid = np.isfinite(observed)
    support_indices = np.flatnonzero(support_valid)
    for gap in runs(missing):
        left = support_indices[support_indices < gap[0]]
        right = support_indices[support_indices > gap[-1]]
        if not len(left) or not len(right):
            continue
        if coords[right[0]] - coords[left[-1]] > max_span + 1e-9:
            continue
        if cubic and len(left) >= 2 and len(right) >= 2:
            support = np.r_[left[-2:], right[:2]]
            values = PchipInterpolator(coords[support], observed[support],
                                        extrapolate=False)(coords[gap])
            method = "pchip"
        else:
            support = np.array([left[-1], right[0]])
            values = np.interp(coords[gap], coords[support], observed[support])
            method = "linear"
        for index, value in zip(gap, values):
            estimates.append((int(index), float(value), method, support.tolist()))
    return estimates


def repair(x, time, wavelength, quality, config, method="M1"):
    flags = quality.copy()
    bad = (flags & (int(Quality.INVALID) | int(Quality.OUTLIER))) != 0
    result = np.where(bad, np.nan, x).copy()
    # Capped nodes and synthetic repairs are never used as new support observations.
    observed = np.where(bad | ((flags & int(Quality.CEILING)) != 0), np.nan, x)
    records = []
    persistent = np.zeros(x.shape, dtype=bool)
    feature_estimates = []
    if method in ("M1", "M2", "M3"):
        # A narrow feature supported by adjacent times must not be replaced by
        # the neighbouring continuum merely because wavelength-first is selected.
        for i, j in np.argwhere(bad):
            ti = np.flatnonzero((np.abs(time-time[i]) <= config["time_half_window_s"])
                                & (np.arange(len(time)) != i))
            wi = np.flatnonzero(np.abs(wavelength-wavelength[j]) <= config["wavelength_half_window_nm"])
            if len(ti) < config["min_neighbors"] or len(wi) < config["min_neighbors"]+1:
                continue
            neighbors = wi[wi != j]
            block = observed[np.ix_(ti, neighbors)]
            enough = np.isfinite(block).sum(axis=1) >= config["min_neighbors"]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                backgrounds = np.nanmedian(block, axis=1)
            paired = (enough & np.isfinite(observed[ti, j]) & np.isfinite(backgrounds)
                      & (backgrounds > config["scale_floor"]))
            if paired.sum() < config["min_neighbors"]:
                continue
            # Pair center and background within each frame before pooling time.
            # Normalisation removes common brightness changes, including when
            # capped/invalid observations remove different temporal samples.
            ratios = observed[ti[paired], j]/backgrounds[paired]
            near = (block[paired]/backgrounds[paired, None]).ravel()
            near = near[np.isfinite(near)]
            median = np.median(near)
            scale = max(1.4826*np.median(np.abs(near-median)),
                        config["scale_floor"]/np.median(backgrounds[paired]),
                        config["relative_floor"]*max(abs(median), 1))
            if abs(np.median(ratios)-median) <= config["threshold"]*scale:
                continue
            persistent[i, j] = True
            current = observed[i, neighbors]
            current = current[np.isfinite(current)]
            if len(current) < config["min_neighbors"]:
                continue
            current_background = float(np.median(current))
            if current_background <= config["scale_floor"]:
                continue
            local_indices = np.sort(np.r_[ti[paired], i])
            center = int(np.flatnonzero(local_indices == i)[0])
            local_ratios = np.full(len(local_indices), np.nan)
            local_ratios[np.searchsorted(local_indices, ti[paired])] = ratios
            missing = np.zeros(len(local_indices), dtype=bool)
            missing[center] = True
            estimates = fill_line(time[local_indices], local_ratios, missing,
                                  config["max_time_gap_s"], True)
            if estimates:
                _, ratio, interpolation, support = estimates[0]
                feature_estimates.append((int(i), int(j), ratio*current_background,
                                          interpolation, local_indices[support].tolist(),
                                          current_background, neighbors.tolist(), ratio))
        flags[persistent] |= int(Quality.PERSISTENT_FEATURE)

    def insert(i, j, value, interpolation, supports, axis, **extra):
        result[i, j] = value
        flags[i, j] |= int(Quality.REPAIRED_TIME) if axis == "time" else int(Quality.REPAIRED_WAVELENGTH)
        records.append({"row_index": i, "column_index": j + 1,
                        "excel_row": i + 2, "excel_column": j + 2,
                        "time_s": float(time[i]), "wavelength_nm": float(wavelength[j]),
                        "original": float(x[i, j]) if np.isfinite(x[i, j]) else None,
                        "repaired": value, "axis": axis, "interpolation": interpolation,
                        "support_indices": supports, **extra})

    order = config.get("repair_order", "time_first") if method in ("M1", "M2", "M3") else "time_first"
    if order not in ("time_first", "wavelength_first"):
        raise ValueError(f"Unknown repair order {order}")
    axes = ("time", "wavelength") if order == "time_first" else ("wavelength", "time")
    # Interpolate a relative feature, then restore current-frame brightness.
    # Insufficient paired or current support remains explicitly unresolved.
    for i, j, value, interpolation, support, background, neighbors, ratio in feature_estimates:
        insert(i, j, value, "contrast_"+interpolation, support, "time",
               feature_background=background, background_indices=neighbors,
               interpolated_ratio=ratio)
    for axis in axes:
        remaining = bad & ~np.isfinite(result)
        remaining &= ~persistent
        if axis == "time":
            for j in np.flatnonzero(remaining.any(axis=0)):
                for i, value, interpolation, support in fill_line(
                        time, observed[:, j], remaining[:, j], config["max_time_gap_s"], method in ("M1", "M2", "M3")):
                    insert(i, int(j), value, interpolation, support, "time")
        else:
            for i in np.flatnonzero(remaining.any(axis=1)):
                for j, value, interpolation, support in fill_line(
                        wavelength, observed[i], remaining[i], config["max_wavelength_gap_nm"],
                        method in ("M1", "M2", "M3")):
                    insert(int(i), j, value, interpolation, support, "wavelength")
    flags[bad & ~np.isfinite(result)] |= int(Quality.UNRESOLVED)
    if method == "M3" and config.get("extended_repair", True):
        from .extended_repair import extend_repair
        return extend_repair(x, time, wavelength, result, flags, records, config)
    return result, flags, records
