from types import SimpleNamespace

import numpy as np

from B.q3.lead_ablation import aligned_indices, history_at_cadence


def test_volume_alignment_is_unchanged_when_future_oxygen_is_removed():
    oxygen = np.column_stack((np.repeat(np.arange(50), 2), np.ones(100)))
    issue = np.array([40, 56, 70])
    record = SimpleNamespace(oxygen={4: oxygen})
    aligned = aligned_indices(record, issue, 10, "volume", 24)
    for index, stamp in zip(issue, aligned, strict=True):
        prefix = SimpleNamespace(oxygen={4: oxygen[:index + 1]})
        assert aligned_indices(prefix, np.array([index]), 10, "volume", 24)[0] == stamp
        assert stamp <= index
    np.testing.assert_array_equal(aligned_indices(record, issue, 10, "fixed", 20), issue - 20)
    np.testing.assert_array_equal(aligned_indices(record, issue, 30, "fixed", 20), issue)


def test_sparse_history_uses_acquired_values_and_actual_age():
    time = np.arange(121) * 0.5
    acquired = np.zeros((len(time), 8))
    acquired[:, :2] = time[:, None]
    acquired[60, 6:8] = 0.5
    record = SimpleNamespace(time=time, history={0.5: acquired}, gas=np.full((len(time), 2), np.nan))
    sparse = history_at_cadence(record, 30.0)
    np.testing.assert_array_equal(sparse[[0, 60, 119, 120], 0], [0, 0, 0, 60])
    np.testing.assert_array_equal(sparse[[0, 60, 119, 120], 6], [0, 30, 59.5, 0])
