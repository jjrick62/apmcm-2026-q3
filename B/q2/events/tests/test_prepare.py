"""Keep event selection independent of gas and score common original targets."""
import json
from pathlib import Path

import numpy as np

from B.q2.events.prepare import prepare_records


def _settings():
    cfg = json.loads((Path(__file__).parents[1]/'config.json').read_text())
    return cfg | {'window_before_s': 16, 'window_after_s': 60,
                  'response_s': [0, 15], 'delays_ref_s': [0, 20], 'betas': [0, .5],
                  'fir_lags_s': [0, 10, 20]}


def _record():
    t = np.arange(0, 240.5, .5)
    q = np.where(t < 80, 3., np.where(t < 130, 7., 4.))
    oxygen = np.r_[5., 5.+np.cumsum(q[:-1])*.5]
    return {'heat_id': 'toy', 'time_s': t, 'oxygen_m3': oxygen,
            'gas': np.column_stack([10+t*.01, 25+t*.02])}


def test_gas_changes_cannot_change_events_or_designs():
    record = _record()
    first = prepare_records([record], _settings())
    changed = record | {'gas': record['gas']*7+123}
    second = prepare_records([changed], _settings())
    assert first['events'] == second['events']
    assert first['targets'] == second['targets']
    for key, design in first['data']['toy']['X'].items():
        np.testing.assert_array_equal(design, second['data']['toy']['X'][key])
    assert not np.array_equal(first['data']['toy']['y'], second['data']['toy']['y'])


def test_overlapping_windows_use_unique_original_indices_for_every_model():
    record = _record()
    prepared = prepare_records([record], _settings())
    targets = prepared['targets']['toy']
    assert len({t['event_id'] for t in targets}) == 2
    indices = [t['raw_index'] for t in targets]
    assert len(indices) == len(set(indices))
    assert all(record['time_s'][row['raw_index']] == row['observation_s'] for row in targets)
    np.testing.assert_array_equal(prepared['data']['toy']['y'], record['gas'][indices])
    for design in prepared['data']['toy']['X'].values():
        assert design is None or design.shape[0] == len(targets)


def test_no_event_heat_is_not_silently_removed():
    record = _record()
    record['oxygen_m3'] = 5+record['time_s']*4
    prepared = prepare_records([record], _settings())
    assert prepared['data']['toy']['y'].shape == (0, 2)
    assert prepared['coverage'][0]['status'] == 'no_accepted_events'
