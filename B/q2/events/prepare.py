"""Fixed oxygen-only event selection and common raw-label designs."""
import numpy as np

from B.q1.io import ROOT, discover, load_heat
from B.q2.robust import IntegralFlow
from .detection import detect_events
from .response import event_response, centered_fir_features


def real_records():
    records = []
    for _, heat_id, path in discover(ROOT/'B/Data'):
        heat = load_heat(path, {'sample_interval_s': .5}, ROOT/'B/output/q1/raw')
        records.append({'heat_id': heat_id, 'time_s': heat.time_s,
                        'oxygen_m3': heat.process[:, 0], 'gas': heat.process[:, 1:]})
    return records


def candidate_grid(cfg, signed=False):
    candidates = []
    if signed:
        values = [(delay, 0, response) for delay in cfg['signed_delays_s']
                  for response in cfg['response_s']]
    else:
        candidates.append({'id': 'baseline', 'families': ['baseline'],
                           'd_ref': None, 'beta': None, 'response_s': None, 'kind': 'background'})
        values = [(delay, beta, response) for delay in cfg['delays_ref_s']
                  for beta in cfg['betas'] for response in cfg['response_s']
                  if delay > 0 or beta == 0]
    for delay, beta, response in values:
        if signed:
            families = (['signed_forward'] if delay > 0 else ['signed_backward'] if delay < 0
                        else ['signed_forward', 'signed_backward'])
        else:
            families = ['clock_free']
            if beta >= 0:
                families.append('clock_nonincreasing')
            if beta == 0:
                families.append('fixed')
                if delay == 0:
                    families.append('zero')
        candidates.append({'id': f'd{delay:g}_b{beta:g}_T{response:g}', 'families': families,
                           'd_ref': delay, 'beta': beta, 'response_s': response, 'kind': 'response'})
    if not signed:
        candidates.append({'id': 'fir', 'families': ['fir'], 'kind': 'fir',
                           'd_ref': None, 'beta': None, 'response_s': None})
    return candidates


def _background(event, observations, nuisance):
    # The end-of-record normalized progress is not an explanatory variable.
    u = (event['event_q_increment_m3']/1000 if nuisance == 'oxygen'
         else event['event_time_s']/600)
    relative = (observations-event['event_time_s'])/60
    return np.column_stack([np.ones(len(observations)), np.full(len(observations), u),
                            np.full(len(observations), u*u),
                            np.full(len(observations), event['flow_before_m3_s']/5),
                            relative, relative*u])


def prepare_records(records, cfg, *, signed=False, nuisance='oxygen', knot_s=None, source_shift_s=0):
    """Use the same raw target indices for every hypothesis within each heat.

    Full-window admission, event detection and overlap ownership use oxygen
    and timestamps only. Overlapping target timestamps belong to the closest
    event, then the larger oxygen change. No gas level sets a window or mask.
    """
    if nuisance not in ('oxygen', 'time'):
        raise ValueError('unknown background')
    candidates = candidate_grid(cfg, signed)
    data, targets, coverages, all_events, flows = {}, {}, [], [], {}
    for record in records:
        heat = record['heat_id']
        time = np.asarray(record['time_s'], float)
        oxygen = np.asarray(record['oxygen_m3'], float)
        gas = np.asarray(record['gas'], float)
        if gas.shape != (len(time), 2) or not np.isfinite(gas).all():
            raise ValueError('Raw finite gas labels must be aligned Nx2; do not drop labels per model')
        events = detect_events(time, oxygen, cfg['detector'], heat)
        after = cfg['signed_window_after_s'] if signed else cfg['window_after_s']
        admitted = []
        for event in events:
            full = (event['event_time_s']-cfg['window_before_s']-cfg['timing_margin_s'] >= time[0]
                    and event['event_time_s']+cfg['window_after_s']+cfg['timing_margin_s'] <= time[-1])
            row = {**event, 'full_target_window': bool(full), 'used_for_model': bool(event['accepted'] and full)}
            all_events.append(row)
            if row['used_for_model']:
                admitted.append(row)
        ownership = {}
        for event in admitted:
            observations = event['event_time_s']+np.arange(-cfg['window_before_s'], after+.001,
                                                          cfg['target_stride_s'])
            indices = np.searchsorted(time, observations)
            if (indices >= len(time)).any() or not np.allclose(time[indices], observations, rtol=0, atol=1e-8):
                raise ValueError('Scoring must use original sample times')
            for index in indices:
                priority = (abs(time[index]-event['event_time_s']), -abs(event['delta_flow_m3_s']),
                            event['event_time_s'])
                if index not in ownership or priority < ownership[index][0]:
                    ownership[index] = (priority, event)
        rows = [{'raw_index': int(index), 'observation_s': float(time[index]),
                 'event_id': event['event_id'], 'event_time_s': event['event_time_s'],
                 'event_q_increment_m3': event['event_q_increment_m3'],
                 'flow_before_m3_s': event['flow_before_m3_s'],
                 'flow_after_m3_s': event['flow_after_m3_s']}
                for index, (_, event) in sorted(ownership.items())]
        targets[heat] = rows
        indices = np.array([row['raw_index'] for row in rows], dtype=int)
        data[heat] = {'y': gas[indices], 'X': {}}
        coverages.append({'heat_id': heat, 'candidate_events': len(events),
                          'accepted_events': sum(e['accepted'] for e in events),
                          'complete_window_events': len(admitted), 'target_rows': len(rows),
                          'status': ('scored_window_available' if len(rows) else
                                     'no_accepted_events' if not admitted and not any(e['accepted'] for e in events)
                                     else 'no_complete_window'),
                          'nominal_event_rows': len(admitted)*(int((after+cfg['window_before_s'])/cfg['target_stride_s'])+1),
                          'raw_rows': len(time), 'gas_labels_modified': False})
        if not rows:
            continue
        flow = IntegralFlow(time, oxygen, knot_s=knot_s or cfg['oxygen_knot_s'], penalty=cfg['oxygen_penalty'])
        flows[heat] = flow
        event_by_id = {e['event_id']: e for e in admitted}
        event_ids = np.array([r['event_id'] for r in rows])
        observations = time[indices]
        background = np.empty((len(rows), 6))
        groups = []
        for event_id in sorted(event_by_id):
            mask = event_ids == event_id
            event = event_by_id[event_id]
            if mask.any():
                background[mask] = _background(event, observations[mask], nuisance)
                groups.append((mask, event))
        for candidate in candidates:
            if candidate['kind'] == 'background':
                design = background.copy()
            else:
                width = len(cfg['fir_lags_s']) if candidate['kind'] == 'fir' else 1
                forcing = np.empty((len(rows), width))
                try:
                    for mask, event in groups:
                        args = (observations[mask], flow, event['event_time_s'], event['flow_before_m3_s'])
                        if candidate['kind'] == 'fir':
                            if source_shift_s:
                                # Apply exactly the same source-clock shift to every FIR column.
                                columns = [event_response(*args, lag, 0, 0, source_shift_s=source_shift_s)['forcing']
                                           for lag in cfg['fir_lags_s']]
                                z = np.column_stack(columns)
                            else:
                                z = centered_fir_features(*args, cfg['fir_lags_s'])
                            forcing[mask] = z
                        else:
                            forcing[mask, 0] = event_response(*args, candidate['d_ref'], candidate['beta'],
                                candidate['response_s'], cfg['q_ref_m3_s'], source_shift_s)['z']
                    design = np.column_stack([background, forcing])
                    if not np.isfinite(design).all():
                        design = None
                except ValueError:
                    design = None
            data[heat]['X'][candidate['id']] = design
    return {'data': data, 'targets': targets, 'coverage': coverages, 'events': all_events,
            'candidates': candidates, 'flows': flows, 'nuisance': nuisance,
            'profile_relative_loss': cfg['profile_relative_loss'], 'ridge_values': cfg['ridge_values'],
            'signed': signed, 'source_shift_s': source_shift_s, 'knot_s': knot_s or cfg['oxygen_knot_s']}
