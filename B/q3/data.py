"""Official Q3 records with causal inputs and masked analyser targets."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from B.q1.io import ROOT, Heat, discover, load_heat, read_config
from B.q1.outliers import neighbor_indices, robust_score
from B.q2.core import detect as detect_process_outliers
from B.q2.core import runs

SAMPLE_INTERVAL = 0.5
OXYGEN_WINDOWS = (4, 8, 16)
GAS_PERIODS = (0.5, 5.0)
GAS_SLOPE_SPAN = 4.0
SPECTRAL_POINTS = 2048
CORRECTED_FIRST_SHA256 = "8c73aaefadb9c8d8c3f83b193d9b4583dcfdfb239446c69b7eacd4120820783c"
SPECTRAL_CONFIG = read_config(ROOT / "B/q1/config.json")
PROCESS_CONFIG = read_config(ROOT / "B/q2/config.json")["cleaning"]


@dataclass
class Record:
    """Arrays share the heat's sequence-derived time axis in seconds.

    Spectral auxiliary columns are log1p of the observed wavelength integral
    and the fraction of grid points supported by this frame's valid channels.
    Oxygen columns are cumulative volume, rate, rate change and window quality.
    Gas outputs always order the channels as CO and CO₂.
    """

    name: str
    time: np.ndarray
    wavelength: np.ndarray
    spectra: np.ndarray
    spectral_aux: np.ndarray
    oxygen: dict[int, np.ndarray]
    gas: np.ndarray
    history: dict[float, np.ndarray]
    source_sha256: str
    source_wavelength_range: tuple[float, float]


def _spectral_exclusions(time, wavelength, intensity):
    """Apply the Q1 dual-direction rule with strictly past temporal neighbors."""
    config = SPECTRAL_CONFIG
    invalid = ~np.isfinite(intensity) | (intensity < 0) | (intensity >= config["ceiling"])
    observed = np.where(invalid, np.nan, intensity)
    starts = np.searchsorted(time, time - config["time_half_window_s"])
    rows = np.arange(len(time))
    past_count = max(int((rows - starts).max(initial=0)), config["min_neighbors"])
    past = rows[:, None] - np.arange(1, past_count + 1)
    in_window = past >= starts[:, None]
    past = np.maximum(0, past)
    wave_indices, wave_valid = neighbor_indices(wavelength, config["wavelength_half_window_nm"])
    threshold = config["threshold"]
    for start in range(0, len(time), config["chunk_rows"]):
        stop = start + config["chunk_rows"]
        window = observed[past[start:stop]].transpose(0, 2, 1)
        window = np.where(in_window[start:stop, None, :], window, np.nan)
        time_candidates = robust_score(observed[start:stop], window, config) > threshold
        for row in np.flatnonzero(time_candidates.any(axis=1)):
            candidate = time_candidates[row]
            if candidate.mean() > 0.25:
                continue
            values = observed[start + row]
            spatial = np.where(wave_valid[candidate], values[wave_indices[candidate]], np.nan)
            candidate[candidate] = robust_score(values[candidate], spatial, config) > threshold
            for left, right in runs(candidate):
                if right - left <= 3:
                    invalid[start + row, left:right] = True
    return invalid


def _spectral_features(time, native, intensity, wavelength):
    config = SPECTRAL_CONFIG
    excluded = _spectral_exclusions(time, native, intensity)
    spectra = np.empty((len(time), len(wavelength)), np.float32)
    auxiliary = np.empty((len(time), 2), np.float32)
    previous = np.zeros(len(wavelength))
    previous_time = np.full(len(wavelength), -np.inf)
    right = np.minimum(np.searchsorted(native, wavelength), len(native) - 1)
    left = np.where(native[right] == wavelength, right, np.maximum(right - 1, 0))
    widths = np.diff(wavelength)
    for i, stamp in enumerate(time):
        values = intensity[i]
        good = ~excluded[i]
        observed = good[left] & good[right]
        if good.all():
            frame = np.interp(wavelength, native, values)
            supported = observed
        else:
            points = native[good]
            frame = np.full(len(wavelength), np.nan)
            supported = np.zeros(len(wavelength), dtype=bool)
            if len(points):
                frame = np.interp(wavelength, points, values[good], left=np.nan, right=np.nan)
                high = np.minimum(np.searchsorted(points, wavelength), len(points) - 1)
                low = np.where(points[high] == wavelength, high, np.maximum(high - 1, 0))
                supported = np.isfinite(frame) & (points[high] - points[low]
                                                 <= config["max_wavelength_gap_nm"])
        previous[supported] = frame[supported]
        previous_time[supported] = stamp
        recent = (stamp - previous_time) <= config["max_time_gap_s"]
        spectra[i] = np.log1p(np.where(recent, previous, 0.0))
        observed_intervals = observed[1:] & observed[:-1]
        integral = 0.5 * np.sum((frame[1:] + frame[:-1])[observed_intervals]
                                * widths[observed_intervals])
        auxiliary[i] = np.log1p(integral), observed.mean()
    return spectra, auxiliary


def _oxygen_features(time, volume, span):
    """Estimate a trailing Theil–Sen slope in m³/s and its change in m³/s².

    Quality is the window's finite nonnegative fraction when accepted readings
    are nondecreasing. A rollback or insufficient support yields quality zero.
    """
    indices = np.searchsorted(time, time - span, side="right") - 1
    cumulative = np.where(np.isfinite(volume) & (volume >= 0), volume, np.nan)
    result = np.full((len(time), 4), np.nan, dtype=np.float32)
    result[:, 0] = cumulative
    result[:, 3] = 0.0
    for i in np.flatnonzero(indices >= 0):
        j = indices[i]
        usable = np.isfinite(cumulative[j:i + 1])
        past_time = time[j:i + 1][usable]
        past_volume = cumulative[j:i + 1][usable]
        if len(past_time) < 3 or np.diff(past_time).max() > PROCESS_CONFIG["max_gap_s"]:
            continue
        if (time[i] - past_time[-1] > PROCESS_CONFIG["max_gap_s"]
                or past_time[0] - time[j] > PROCESS_CONFIG["max_gap_s"]):
            continue
        left, right = np.triu_indices(len(past_time), k=1)
        slopes = (past_volume[right] - past_volume[left]) / (past_time[right] - past_time[left])
        result[i, 1] = max(0.0, float(np.median(slopes)))
        result[i, 3] = float(usable.mean()) if np.all(np.diff(past_volume) >= 0) else 0.0
        if np.isfinite(result[j, 1]):
            result[i, 2] = (result[i, 1] - result[j, 1]) / (time[i] - time[j])
    return result


def _history_features(time, gas, period):
    """CO/CO₂ values, slopes, availability and ages from scheduled observations."""
    acquired = np.isclose(np.remainder(time, period), 0.0, rtol=0, atol=1e-9)
    history = np.full((len(time), 8), np.nan, dtype=np.float32)
    history[:, 4:6] = 0.0
    for k in range(gas.shape[1]):
        sample = np.flatnonzero(acquired & np.isfinite(gas[:, k]) & (gas[:, k] >= 0))
        stamps = time[sample]
        latest = np.searchsorted(stamps, time, side="right") - 1
        available = latest >= 0
        sample_rows = sample[latest[available]]
        history[available, k] = gas[sample_rows, k]
        history[available, k + 4] = 1.0
        history[available, k + 6] = time[available] - time[sample_rows]
        earlier = np.searchsorted(stamps, stamps - GAS_SLOPE_SPAN, side="right") - 1
        has_slope = np.zeros(len(time), dtype=bool)
        has_slope[available] = earlier[latest[available]] >= 0
        current_rows = sample[latest[has_slope]]
        older_rows = sample[earlier[latest[has_slope]]]
        history[has_slope, k + 2] = ((gas[current_rows, k] - gas[older_rows, k])
                                    / (time[current_rows] - time[older_rows]))
    return history


def make_record(heat: Heat, wavelength: np.ndarray) -> Record:
    """Build features from a heat or its prefix using a fixed instrument grid.

    Only target labels use the offline Q2 isolated-return mask. Gas history
    uses raw observations passing validity checks available upon acquisition.
    """
    time = np.asarray(heat.time_s, dtype=np.float64)
    spectra, auxiliary = _spectral_features(time, heat.wavelength_nm, heat.intensity, wavelength)
    volume = heat.process[:, 0]
    gas = heat.process[:, [2, 1]]
    targets = gas.astype(np.float32)
    for k in range(targets.shape[1]):
        if len(time) >= 2:
            _, invalid = detect_process_outliers(time, gas[:, k], PROCESS_CONFIG)
        else:
            invalid = ~np.isfinite(gas[:, k]) | (gas[:, k] < 0)
        targets[invalid, k] = np.nan
    return Record(
        name=heat.heat_id,
        time=time,
        wavelength=wavelength,
        spectra=spectra,
        spectral_aux=auxiliary,
        oxygen={span: _oxygen_features(time, volume, span) for span in OXYGEN_WINDOWS},
        gas=targets,
        history={period: _history_features(time, gas, period) for period in GAS_PERIODS},
        source_sha256=heat.metadata["source_sha256"],
        source_wavelength_range=(float(heat.wavelength_nm[0]), float(heat.wavelength_nm[-1])),
    )


def load_records(data_dir: str | Path | None = None) -> list[Record]:
    """Read all ten official attachments in attachment order via the Q1 parser."""
    source = ROOT / "B/Data" if data_dir is None else Path(data_dir)
    cache = ROOT / "B/output/q1/raw"
    heats = [load_heat(path, {"sample_interval_s": SAMPLE_INTERVAL}, cache)
             for _, _, path in discover(source)]
    first = heats[0]
    if (first.heat_id != "6B03205" or first.metadata["source_sha256"] != CORRECTED_FIRST_SHA256
            or not np.any(first.process[:, 1:3] > 0, axis=0).all()):
        raise ValueError("Attachment 1 must be the corrected 6B03205 workbook with both gas channels")
    lower = max(heat.wavelength_nm[0] for heat in heats)
    upper = min(heat.wavelength_nm[-1] for heat in heats)
    if lower >= upper:
        raise ValueError("The official wavelength grids have no common coverage")
    wavelength = np.linspace(lower, upper, SPECTRAL_POINTS, dtype=np.float64)
    return [make_record(heat, wavelength) for heat in heats]
