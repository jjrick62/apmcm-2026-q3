import numpy as np

from B.q1.io import Heat, ROOT, read_config
from B.q1.outliers import Quality
from B.q1.repair import repair
from B.q1.validate import patch, hidden_mask


def test_wavelength_repair_uses_same_frame_without_changing_observations():
    config = {**read_config(ROOT/"B/q1/config.json"), "repair_order": "wavelength_first"}
    time = np.arange(30)*.5
    wave = np.arange(50)*.3+400
    true = np.tile(1000+np.arange(50)*10., (30, 1))
    true[15] *= 8
    shown = true.copy()
    shown[15, 25] = np.nan
    quality = np.zeros(shown.shape, dtype=np.uint16)
    quality[15, 25] = int(Quality.INVALID)
    values, flags, records = repair(shown, time, wave, quality, config)
    np.testing.assert_allclose(values, true)
    assert flags[15, 25] & int(Quality.REPAIRED_WAVELENGTH)
    assert records[0]["axis"] == "wavelength"


def test_confirmation_pool_excludes_previous_targets():
    config = read_config(ROOT/"B/q1/config.json")
    x = np.full((400, 500), 1000.)
    heat = Heat("test", np.arange(1, 401), np.arange(400)*.5,
                np.arange(500)*.3+400, x, np.zeros((400, 3)), {})
    piece, _, info = patch(heat, config, 2031, False)
    old = {(info["source_row_start"]+40, info["source_column_start"]+60)}
    piece, pool, info = patch(heat, config, 2031, False, old)
    assert not pool[40, 60]
    mask = hidden_mask(piece.intensity.shape, pool, 2031, "removed_row")
    assert not (mask & pool)[40, 60]


def test_persistent_narrow_feature_not_replaced_by_continuum():
    config = {**read_config(ROOT/"B/q1/config.json"), "repair_order": "wavelength_first"}
    time = np.arange(30)*.5
    wave = np.arange(50)*.3+400
    x = np.full((30, 50), 700.)
    x[:, 25] = 2300.
    x[15, 25] = 2200.
    q = np.zeros(x.shape, dtype=np.uint16)
    q[15, 25] = int(Quality.OUTLIER)
    values, quality, records = repair(x, time, wave, q, config)
    assert values[15, 25] == 2300
    assert quality[15, 25] & int(Quality.PERSISTENT_FEATURE)
    assert records[0]["axis"] == "time"
    assert np.array_equal(values[:, 24], x[:, 24])


def test_persistent_feature_tracks_current_frame_brightness():
    config = {**read_config(ROOT/"B/q1/config.json"), "repair_order": "wavelength_first"}
    time = np.arange(30)*.5
    wave = np.arange(50)*.3+400
    x = np.full((30, 50), 700.)
    x[:, 25] = 2300.
    x[15] *= 20
    expected = x[15, 25]
    x[15, 25] = expected*.8
    q = np.zeros(x.shape, dtype=np.uint16)
    q[15, 25] = int(Quality.OUTLIER)
    values, flags, _ = repair(x, time, wave, q, config)
    np.testing.assert_allclose(values[15, 25], expected, rtol=1e-12)
    assert flags[15, 25] & int(Quality.PERSISTENT_FEATURE)


def test_missing_bright_frames_do_not_create_a_false_absolute_profile():
    config = {**read_config(ROOT/"B/q1/config.json"), "repair_order": "wavelength_first"}
    time = np.arange(30)*.5
    wave = np.arange(50)*.3+400
    brightness = np.full(30, 3000.)
    brightness[[11, 19]] = 60000.
    brightness[15] = 50000.
    x = np.tile(brightness[:, None], (1, 50))
    x[:, 25] *= 1.03
    expected = x[15, 25]
    x[15, 25] = expected*.98
    x[[11, 19], 25] = np.nan
    q = np.zeros(x.shape, dtype=np.uint16)
    q[15, 25] = int(Quality.OUTLIER)
    q[[11, 19], 25] = int(Quality.INVALID)
    values, _, _ = repair(x, time, wave, q, config)
    np.testing.assert_allclose(values[15, 25], expected, rtol=1e-12)
