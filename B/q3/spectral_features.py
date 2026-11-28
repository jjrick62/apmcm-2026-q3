"""Per-frame optical proxies on an instrument's wavelength axis."""

import numpy as np


FEATURES = (
    "blue_350_450", "blue_350_380", "blue_380_410", "blue_410_450", "green_480_550",
    "red_650_720", "nir_780_850", "nir_900_980", "blue_to_red", "nir_color",
    "mn_403_excess", "fe_374_excess", "fe_438_excess", "total_brightness", "observed_fraction",
)


def physical_features(wavelength, log_spectra, auxiliary):
    """Measure optical proxies without temporally pooling or assigning chemical labels."""
    intensity = np.expm1(log_spectra)

    def band(lo, hi):
        mask = (wavelength >= lo) & (wavelength <= hi)
        if not mask.any():
            raise ValueError(f"Missing support for {lo:g}–{hi:g} nm")
        return intensity[:, mask].mean(axis=1)

    def excess(lo, hi):
        background = (band(lo - 1.8, lo - 0.4) + band(hi + 0.4, hi + 1.8)) / 2
        return np.log1p(band(lo, hi)) - np.log1p(background)

    blue, red = np.log1p(band(350, 450)), np.log1p(band(650, 720))
    near, far = np.log1p(band(780, 850)), np.log1p(band(900, 980))
    return np.column_stack((blue, np.log1p(band(350, 380)), np.log1p(band(380, 410)),
                            np.log1p(band(410, 450)), np.log1p(band(480, 550)), red, near, far,
                            blue - red, far - near, excess(402.65, 403.85), excess(374.1, 375.0),
                            excess(437.9, 438.8), auxiliary)).astype(np.float32)
