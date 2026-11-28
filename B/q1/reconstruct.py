"""Continuous evaluation on native rectilinear coordinates, including support masks."""

import numpy as np
from scipy.interpolate import PchipInterpolator

from .outliers import Quality


class ContinuousSpectrum:
    def __init__(self, time, wavelength, values, quality=None, method="linear"):
        self.time = np.asarray(time)
        self.wavelength = np.asarray(wavelength)
        self.values = np.asarray(values)
        self.quality = np.zeros(values.shape, dtype=np.uint16) if quality is None else quality
        self.method = method
        if (values.shape != (len(time), len(wavelength)) or len(time) < 2
                or len(wavelength) < 2 or not np.all(np.diff(time) > 0)
                or not np.all(np.diff(wavelength) > 0)):
            raise ValueError("Increasing coordinates and a matching 2D grid are required")
        self.complete_columns = np.all(np.isfinite(values), axis=0)
        self.time_pchip = None
        if method == "pchip" and self.complete_columns.all():
            self.time_pchip = PchipInterpolator(time, values[:, self.complete_columns],
                                               axis=0, extrapolate=False)
        if method not in ("linear", "pchip"):
            raise ValueError(f"Unknown interpolation method {method}")

    def evaluate(self, time_s, wavelength_nm):
        t, w = np.broadcast_arrays(np.asarray(time_s, dtype=float),
                                    np.asarray(wavelength_nm, dtype=float))
        shape = t.shape
        tf, wf = t.ravel(), w.ravel()
        inside = (np.isfinite(tf) & np.isfinite(wf) & (tf >= self.time[0])
                  & (tf <= self.time[-1]) & (wf >= self.wavelength[0])
                  & (wf <= self.wavelength[-1]))
        i = np.clip(np.searchsorted(self.time, tf, side="right") - 1, 0, len(self.time) - 2)
        j = np.clip(np.searchsorted(self.wavelength, wf, side="right") - 1,
                    0, len(self.wavelength) - 2)
        u = (tf - self.time[i]) / (self.time[i + 1] - self.time[i])
        v = (wf - self.wavelength[j]) / (self.wavelength[j + 1] - self.wavelength[j])
        result = np.zeros_like(tf)
        flags = np.zeros(tf.shape, dtype=np.uint16)
        supported = inside.copy()
        for di, dj, weight in ((0, 0, (1-u)*(1-v)), (1, 0, u*(1-v)),
                               (0, 1, (1-u)*v), (1, 1, u*v)):
            value = self.values[i + di, j + dj]
            active = np.abs(weight) > 1e-14
            supported &= ~active | np.isfinite(value)
            result += np.where(active & np.isfinite(value), weight * np.nan_to_num(value), 0)
            flags |= np.where(active, self.quality[i + di, j + dj], 0).astype(np.uint16)
        if self.method == "pchip" and self.complete_columns.all():
            # A grid containing holes uses the same linear model everywhere.
            # Mixing temporal PCHIP and linear subregions can create value jumps.
            for value in np.unique(tf[supported]):
                sel = supported & (tf == value)
                y = np.full(len(self.wavelength), np.nan)
                if self.time_pchip is not None:
                    y[self.complete_columns] = self.time_pchip(value)
                for segment in _finite_segments(y):
                    if len(segment) < 2:
                        continue
                    query = sel & (wf >= self.wavelength[segment[0]]) & (wf <= self.wavelength[segment[-1]])
                    if query.any():
                        result[query] = PchipInterpolator(self.wavelength[segment], y[segment],
                                                          extrapolate=False)(wf[query])
        result[~supported] = np.nan
        flags[inside & ~supported] |= int(Quality.UNRESOLVED)
        flags[~inside] |= int(Quality.OUTSIDE)
        return result.reshape(shape), flags.reshape(shape)


def _finite_segments(values):
    indices = np.flatnonzero(np.isfinite(values))
    return np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1) if len(indices) else []
