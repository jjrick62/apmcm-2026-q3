"""Bounded extra support for missing nodes; never use synthetic values as evidence."""

import warnings

import numpy as np

from .outliers import Quality


def extend_repair(x, time, wavelength, result, flags, records, config):
    from .repair import fill_line
    bad = (flags & int(Quality.INVALID | Quality.OUTLIER)) != 0
    observed = np.where(bad | ((flags & int(Quality.CEILING)) != 0), np.nan, x)
    for i, j in np.argwhere(bad & ~np.isfinite(result)):
        neighbors = np.flatnonzero((np.abs(wavelength-wavelength[j]) <= config.get("extended_wave_nm", 4.))
                                   & (np.arange(len(wavelength)) != j))
        current_indices = neighbors[np.isfinite(observed[i, neighbors])]
        if len(current_indices) < config["min_neighbors"]:
            continue
        background = float(np.median(observed[i, current_indices]))
        if background <= config["scale_floor"]:
            continue
        ti = np.flatnonzero((np.abs(time-time[i]) <= config.get("extended_time_s", 4.))
                            & (np.arange(len(time)) != i))
        if len(ti) < config["min_neighbors"]:
            continue
        block = observed[np.ix_(ti, neighbors)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            bg = np.nanmedian(block, axis=1)
        valid = (np.isfinite(observed[ti, j]) & np.isfinite(bg) & (bg > config["scale_floor"])
                 & (np.isfinite(block).sum(axis=1) >= config["min_neighbors"]))
        source = ti[valid]
        ratios = observed[source, j]/bg[valid]
        if len(source) < config["min_neighbors"]:
            continue
        center = float(np.median(ratios))
        dispersion = float(np.median(np.abs(ratios-center))/max(abs(center), 1e-12))
        if dispersion > config.get("max_ratio_dispersion", .25):
            continue
        local = np.sort(np.r_[source, i])
        values = np.full(len(local), np.nan)
        values[np.searchsorted(local, source)] = ratios
        mask = local == i
        estimates = fill_line(time[local], values, mask, config.get("extended_max_gap_s", 4.), True)
        one_sided = False
        if estimates:
            _, ratio, interpolation, support = estimates[0]
            support = local[support].tolist()
        elif ((time[i] < time[source[0]] or time[i] > time[source[-1]])
              and np.min(np.abs(time[source]-time[i])) <= config.get("boundary_distance_s", 1.5)):
            nearest = np.argsort(np.abs(time[source]-time[i]))[:4]
            ratio = float(np.median(ratios[nearest]))
            support = source[nearest].tolist()
            interpolation = "one_sided_median"
            one_sided = True
        else:
            continue
        estimate = float(ratio*background)
        if not np.isfinite(estimate) or not 0 <= estimate <= config["ceiling"]:
            continue
        result[i, j] = estimate
        flags[i, j] &= np.uint16(65535 ^ int(Quality.UNRESOLVED))
        flags[i, j] |= int(Quality.REPAIRED_TIME | Quality.EXTENDED_SUPPORT)
        if one_sided:
            flags[i, j] |= int(Quality.ONE_SIDED)
        records.append({"row_index": int(i), "column_index": int(j+1),
                        "excel_row": int(i+2), "excel_column": int(j+2),
                        "time_s": float(time[i]), "wavelength_nm": float(wavelength[j]),
                        "original": float(x[i, j]) if np.isfinite(x[i, j]) else None,
                        "repaired": estimate, "axis": "time",
                        "interpolation": "extended_contrast_"+interpolation,
                        "support_indices": support, "feature_background": background,
                        "background_indices": current_indices.tolist(),
                        "interpolated_ratio": float(ratio), "ratio_dispersion": dispersion,
                        "one_sided": one_sided})
    return result, flags, records
