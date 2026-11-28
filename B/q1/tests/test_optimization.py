import numpy as np

from B.q1.io import ROOT, read_config
from B.q1.outliers import Quality, detect
from B.q1.repair import repair


def test_extended_block_recovery_tracks_current_brightness_and_preserves_observations():
    config = {**read_config(ROOT/'B/q1/config.json'), 'repair_order': 'wavelength_first'}
    time, wave = np.arange(40)*.5, 400+np.arange(60)*.3
    truth = np.full((40, 60), 1000.)
    truth[20] *= 20
    truth[:, 30] *= 1.5
    shown = truth.copy()
    shown[18:23, 28:33] = np.nan
    q = np.zeros(shown.shape, dtype=np.uint16)
    q[~np.isfinite(shown)] = int(Quality.INVALID)
    old, _, _ = repair(shown, time, wave, q.copy(), config, 'M1')
    assert np.isnan(old[20, 30])
    new, flags, _ = repair(shown, time, wave, q.copy(), config, 'M3')
    np.testing.assert_allclose(new[18:23, 28:33], truth[18:23, 28:33])
    np.testing.assert_array_equal(new[np.isfinite(shown)], shown[np.isfinite(shown)])
    assert flags[20, 30] & int(Quality.EXTENDED_SUPPORT)
    assert not flags[20, 30] & int(Quality.UNRESOLVED)


def test_boundary_estimates_are_marked_and_long_unsupported_gaps_are_rejected():
    config = read_config(ROOT/'B/q1/config.json')
    time, wave = np.arange(40)*.5, 400+np.arange(60)*.3
    shown = np.full((40, 60), 1000.)
    shown[:3, :3] = np.nan
    shown[10:30, 20:40] = np.nan
    shown[4, 45] = 65535
    q = np.zeros(shown.shape, dtype=np.uint16)
    q[~np.isfinite(shown)] = int(Quality.INVALID)
    q[4, 45] = int(Quality.CEILING)
    new, flags, _ = repair(shown, time, wave, q, config, 'M3')
    np.testing.assert_allclose(new[:3, :3], 1000)
    assert np.all(flags[:3, :3] & int(Quality.ONE_SIDED))
    assert np.isnan(new[20, 30])
    assert new[4, 45] == 65535


def test_balanced_detector_retains_persistent_line_and_broad_frame_change():
    config = {**read_config(ROOT/'B/q1/config.json'), 'threshold': 4.,
              'detector_rule': 'balanced', 'weak_fraction': .5}
    time, wave = np.arange(40)*.5, 400+np.arange(60)*.3
    x = np.full((40, 60), 1000.)
    x[:, 30] = 3000
    x[20] *= 8
    x[10, 15] = 10000
    q, _ = detect(x, time, wave, config, 'M3')
    assert q[10, 15] & int(Quality.OUTLIER)
    assert not np.any(q[:, 30] & int(Quality.OUTLIER))
    assert not np.any(q[20] & int(Quality.OUTLIER))
    assert np.all(q[20] & int(Quality.STRUCTURE))


def test_balanced_rule_recovers_spike_with_moderate_spectral_contrast():
    config = {**read_config(ROOT/'B/q1/config.json'), 'threshold': 4.,
              'detector_rule': 'balanced', 'weak_fraction': .5}
    time, wave = np.arange(40)*.5, 400+np.arange(60)*.3
    x = np.tile(1000+np.arange(60)*50., (40, 1))
    x[10, 30] = 3100
    baseline, _ = detect(x, time, wave, config, 'M1')
    balanced, _ = detect(x, time, wave, config, 'M3')
    assert not baseline[10, 30] & int(Quality.OUTLIER)
    assert balanced[10, 30] & int(Quality.OUTLIER)


def test_stricter_local_threshold_keeps_moderate_whole_frame_review():
    config = {**read_config(ROOT/'B/q1/config.json'), 'threshold': 6.,
              'detector_rule': 'balanced', 'weak_fraction': .5, 'structure_threshold': 4.}
    time, wave = np.arange(40)*.5, 400+np.arange(60)*.3
    x = np.tile((1000+100*(-1.)**np.arange(40))[:, None], (1, 60))
    x[20] = 1750
    coupled = {k: v for k, v in config.items() if k != 'structure_threshold'}
    old, _ = detect(x, time, wave, coupled, 'M3')
    q, _ = detect(x, time, wave, config, 'M3')
    assert not np.any(old[20] & int(Quality.STRUCTURE))
    assert np.all(q[20] & int(Quality.STRUCTURE))
    assert not np.any(q[20] & int(Quality.OUTLIER))
