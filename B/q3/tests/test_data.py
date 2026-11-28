import numpy as np

from B.q1.io import Heat
from B.q3.data import make_record
from B.q3.train import strict_history


def test_online_features_equal_features_from_record_prefix():
    time = np.arange(80) * .5
    wavelength = np.linspace(341, 1023, 2047)
    grid = np.linspace(341, 1023, 2048)
    intensity = np.tile(1000 + 300 * np.sin(wavelength / 22), (len(time), 1))
    intensity[15, 200] = 40000
    process = np.stack([4 * time, 3 + .1 * time, 10 + .2 * time], axis=1)
    process[20, 1] = np.nan
    process[38, 0] -= 20

    def record(length):
        heat = Heat("synthetic", np.arange(1, 1+length), time[:length], wavelength,
                    intensity[:length], process[:length], {"source_sha256": "synthetic"})
        return make_record(heat, grid)

    whole = record(80)
    prefix = record(41)
    np.testing.assert_array_equal(whole.spectra[:41], prefix.spectra)
    np.testing.assert_array_equal(whole.spectral_aux[:41], prefix.spectral_aux)
    for span in (4, 8, 16):
        np.testing.assert_array_equal(whole.oxygen[span][:41], prefix.oxygen[span])
        np.testing.assert_allclose(prefix.oxygen[span][int(span / .5):, 1], 4)
    for period in (.5, 5):
        np.testing.assert_array_equal(whole.history[period][:41], prefix.history[period])


def test_history_excludes_target_measurement_at_zero_lead():
    history = np.zeros((3, 8), dtype=np.float32)
    history[:, 0] = [1, 2, 3]
    history[:, 4:6] = 1
    past = strict_history(history)
    assert np.isnan(past[0, 0])
    np.testing.assert_array_equal(past[1:, 0], [1, 2])
    np.testing.assert_array_equal(past[1:, 6], [.5, .5])
