"""Conservative two-direction detection; structured candidates remain observations."""

from enum import IntFlag
import warnings

import numpy as np
from scipy.ndimage import label, find_objects


class Quality(IntFlag):
    INVALID = 1
    OUTLIER = 2
    CEILING = 4
    STRUCTURE = 8
    DUPLICATE = 16
    REPAIRED_TIME = 32
    REPAIRED_WAVELENGTH = 64
    UNRESOLVED = 128
    INSUFFICIENT = 256
    OUTSIDE = 512
    PERSISTENT_FEATURE = 1024
    EXTENDED_SUPPORT = 2048
    ONE_SIDED = 4096


def robust_score(values, neighbors, config):
    count = np.isfinite(neighbors).sum(axis=-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        center = np.nanmedian(neighbors, axis=-1)
        mad = np.nanmedian(np.abs(neighbors - center[..., None]), axis=-1)
    scale = np.maximum(1.4826 * mad,
                       np.maximum(config["scale_floor"],
                                  config["relative_floor"] * np.maximum(np.abs(center), 1)))
    score = np.abs(values - center) / scale
    score[count < config["min_neighbors"]] = np.nan
    return score


def neighbor_indices(coords, half_width):
    size = max(np.searchsorted(coords, coords + half_width, side="right")
               - np.searchsorted(coords, coords - half_width, side="left"))
    indices = np.zeros((len(coords), size), dtype=int)
    valid = np.zeros_like(indices, dtype=bool)
    for j, value in enumerate(coords):
        neighbors = np.flatnonzero((np.abs(coords - value) <= half_width)
                                   & (np.arange(len(coords)) != j))
        indices[j, :len(neighbors)] = neighbors
        valid[j, :len(neighbors)] = True
    return indices, valid


def directional_scores(x, time, wavelength, excluded, config):
    indices, valid = neighbor_indices(wavelength, config["wavelength_half_window_nm"])
    time_score = np.full_like(x, np.nan)
    wave_score = np.full_like(x, np.nan)
    half = config["time_half_window_s"]
    max_time_count = max(np.searchsorted(time, time + half, side="right")
                         - np.searchsorted(time, time - half, side="left"))
    temporal_indices = np.zeros((len(time), max_time_count), dtype=int)
    temporal_valid = np.zeros_like(temporal_indices, dtype=bool)
    for i, t in enumerate(time):
        js = np.flatnonzero((np.abs(time - t) <= half) & (np.arange(len(time)) != i))
        temporal_indices[i, :len(js)] = js
        temporal_valid[i, :len(js)] = True
    observed = np.where(excluded, np.nan, x)
    for start in range(0, len(x), config["chunk_rows"]):
        stop = min(start + config["chunk_rows"], len(x))
        temporal = observed[temporal_indices[start:stop]].transpose(0, 2, 1).copy()
        temporal = np.where(temporal_valid[start:stop, None, :], temporal, np.nan)
        time_score[start:stop] = robust_score(x[start:stop], temporal, config)
        spectral = observed[start:stop, indices]
        spectral = np.where(valid[None, :, :], spectral, np.nan)
        wave_score[start:stop] = robust_score(x[start:stop], spectral, config)
    return time_score, wave_score


def detect(x, time, wavelength, config, method="M1"):
    quality = np.zeros(x.shape, dtype=np.uint16)
    invalid = ~np.isfinite(x) | (x < 0)
    ceiling = x == config["ceiling"]
    quality[invalid] |= int(Quality.INVALID)
    quality[ceiling] |= int(Quality.CEILING)
    same = np.flatnonzero(np.all(x[:, 1:] == x[:, :-1], axis=0))
    for j in same:
        quality[:, j:j + 2] |= int(Quality.DUPLICATE)
    outliers = np.zeros_like(x, dtype=bool)
    structure = np.zeros_like(x, dtype=bool)
    rounds = []
    if method == "B0":
        return quality, {"new_outliers_per_pass": [], "structure_candidates": 0}
    for _ in range(config["passes"]):
        zt, zw = directional_scores(x, time, wavelength,
                                    invalid | ceiling | outliers, config)
        # A broad temporal jump is a review candidate, not an automatic deletion.
        structure_threshold = config.get("structure_threshold", config["threshold"])
        broad_rows = np.mean(zt > structure_threshold, axis=1) > .25
        structure[broad_rows] = True
        rule = config.get("detector_rule", "dual") if method == "M3" else "dual"
        if rule == "balanced":
            candidates = ((np.maximum(zt, zw) > config["threshold"])
                          & (np.minimum(zt, zw) > config["threshold"]*config.get("weak_fraction", .5)))
        elif rule == "dual":
            candidates = zt > config["threshold"]
            if method != "B1":
                candidates &= zw > config["threshold"]
        else:
            raise ValueError(f"Unknown detector rule {rule}")
        candidates &= ~(invalid | ceiling | outliers | structure)
        labels, _ = label(candidates, structure=np.ones((3, 3)))
        for number, box in enumerate(find_objects(labels), 1):
            if box is None:
                continue
            component = labels[box] == number
            if component.sum() > config["max_component_size"] or any(
                    sl.stop - sl.start > 3 for sl in box):
                structure[box] |= component
        candidates &= ~structure
        rounds.append(int(candidates.sum()))
        outliers |= candidates
        quality[~np.isfinite(zt) | ~np.isfinite(zw)] |= int(Quality.INSUFFICIENT)
        if not candidates.any():
            break
    quality[outliers] |= int(Quality.OUTLIER)
    quality[structure] |= int(Quality.STRUCTURE)
    return quality, {"new_outliers_per_pass": rounds,
                     "structure_candidates": int(structure.sum())}
