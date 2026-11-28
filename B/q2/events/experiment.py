"""Frozen, nested event-response comparisons and independent controls for Q2."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from B.q1.io import ROOT, discover, hash_file, write_json
from B.q2.common import csv_write
from .audit import audit_result
from .models import nested_compare
from .prepare import prepare_records, real_records
from .response import event_response
from .synthetic import make_dataset

SOURCE = Path(__file__).parent
CONFIG = SOURCE/'config.json'
REPORT = ROOT/'B/reports/q2/events'
OUT = ROOT/'B/output/q2_events'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def fingerprint(cfg):
    paths = [SOURCE/name for name in ['__init__.py', 'config.json', 'detection.py', 'response.py',
             'models.py', 'audit.py', 'prepare.py', 'synthetic.py', 'experiment.py']]
    paths += [ROOT/'B/q2'/name for name in ['robust.py', 'core.py', 'openloop.py', 'input_evidence.py']]
    paths += [ROOT/'B/q1/io.py', ROOT/'B/q2/common.py', ROOT/'B/q2/config.json']
    from .detection import DEFAULT_CONFIG
    return {'config': cfg, 'detector_defaults': DEFAULT_CONFIG,
            'code_sha256': {p.relative_to(ROOT).as_posix(): hash_file(p) for p in paths},
            'inputs': {h: hash_file(p) for _, h, p in discover(ROOT/'B/Data')},
            'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(),
            'scope': 'Offline event-window reanalysis of existing ten heats; no device-clock or pipe calibration.'}


def check_frozen(cfg):
    frozen, current = read_json(REPORT/'development_manifest.json'), fingerprint(cfg)
    for key in ['config', 'detector_defaults', 'code_sha256', 'inputs']:
        if frozen[key] != json.loads(json.dumps(current[key])):
            raise RuntimeError(f'Frozen {key} changed; repeat development')


def _csv(path, rows):
    csv_write(path, [{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else v
                      for k, v in row.items()} for row in rows])


def evaluate(records, cfg, **settings):
    prepared = prepare_records(records, cfg, **settings)
    result = nested_compare(prepared['data'], prepared['candidates'], cfg['ridge_values'],
                            cfg['profile_relative_loss'])
    return prepared, result


def _folds(result, gas, family):
    return {r['held_out_heat_id']: r for r in result['folds']
            if r['gas'] == gas and r['family'] == family and r['status'] == 'ok'}


def _steady(candidate, q, cfg):
    if candidate.get('d_ref') is None or candidate.get('beta') is None:
        return None
    speed = 1+candidate['beta']*(q/cfg['q_ref_m3_s']-1)
    return candidate['d_ref']/speed if speed > 1e-8 else None


def assessment(prepared, result, signed, cfg):
    specs = {r['id']: r for r in prepared['candidates']}
    events = [e for e in prepared['events'] if e['used_for_model']]
    reliability = cfg['reliability']
    families = list(dict.fromkeys(r['family'] for r in result['folds']))
    output = []
    for gas in ['CO2', 'CO']:
        models = []
        for family in families:
            rows = list(_folds(result, gas, family).values())
            models.append({'family': family, 'valid_heats': len(rows),
                **{metric: float(np.mean([r[metric] for r in rows])) if rows else None
                   for metric in ['mae', 'rmse', 'negative_fraction']}})
        base = _folds(result, gas, 'baseline')
        fixed = _folds(result, gas, 'fixed')
        free = _folds(result, gas, 'clock_free')
        common = sorted(base.keys() & fixed.keys() & free.keys())
        no_gain = fixed_gain = None
        improved = beta_fraction = delay_fraction = 0.
        boundary = False
        widths = []
        if common:
            losses = {name: float(np.mean([rows[h]['mae'] for h in common]))
                      for name, rows in [('baseline', base), ('fixed', fixed), ('free', free)]}
            no_gain = 1-losses['free']/max(losses['baseline'], 1e-12)
            fixed_gain = 1-losses['free']/max(losses['fixed'], 1e-12)
            improved = np.mean([free[h]['mae'] < base[h]['mae'] for h in common])
            chosen = [specs[free[h]['selected_candidate_id']] for h in common]
            beta_fraction = np.mean([s['beta'] > 0 for s in chosen])
            delay_fraction = np.mean([s['d_ref'] > 0 for s in chosen])
            for held in common:
                near = [row for row in result['profiles'] if row['held_out_heat_id'] == held
                        and row['gas'] == gas and row['family'] == 'clock_free']
                boundary |= any(row['d_ref'] in [0, max(cfg['delays_ref_s'])] for row in near)
                q_values = [e['flow_after_m3_s'] for e in events if e['heat_id'] != held]
                for q in q_values:
                    delays = [_steady(row, q, cfg) for row in near]
                    delays = [value for value in delays if value is not None]
                    if delays:
                        widths.append(max(delays)-min(delays))
        forward, backward = _folds(signed, gas, 'signed_forward'), _folds(signed, gas, 'signed_backward')
        veto = [h for h in sorted(forward.keys() & backward.keys())
                if backward[h]['mae'] < (1-reliability['direction_veto_gain'])*forward[h]['mae']]
        points = []
        near = [row for row in result['profiles'] if row['gas'] == gas and row['family'] == 'clock_free'
                and row['held_out_heat_id'] in common]
        for q in cfg['report_flows_m3_s']:
            supported = [e for e in events if abs(e['flow_after_m3_s']-q) <= cfg['flow_support_radius_m3_s']]
            delays = [_steady(row, q, cfg) for row in near]
            delays = [d for d in delays if d is not None]
            best_values = [_steady(specs[free[h]['selected_candidate_id']], q, cfg) for h in common]
            best_values = [d for d in best_values if d is not None]
            points.append({'flow_m3_s': q, 'event_count': len(supported),
                'heat_count': len({e['heat_id'] for e in supported}),
                'lag_low_s': min(delays) if delays else None, 'lag_high_s': max(delays) if delays else None,
                'conditional_median_s': float(np.median(best_values)) if best_values else None})
        matched = set()
        for first, second in combinations(events, 2):
            if (first['heat_id'] == second['heat_id']
                and abs(first['flow_after_m3_s']-second['flow_after_m3_s']) >= cfg['matched_event_minimum_flow_difference_m3_s']
                and abs(first['progress']-second['progress']) <= cfg['matched_event_maximum_progress_difference']):
                matched.add(first['heat_id'])
        profile_width = max(widths) if widths else None
        variable = any(np.ptp(prepared['data'][h]['y'][:, ['CO2', 'CO'].index(gas)]) > 1e-8 for h in common)
        effective = bool(len(common) >= reliability['minimum_valid_heats'] and variable
            and no_gain >= reliability['minimum_no_input_gain']
            and improved >= reliability['minimum_improved_fraction']
            and delay_fraction >= reliability['minimum_positive_delay_fraction']
            and profile_width is not None and profile_width <= reliability['maximum_profile_width_s']
            and not boundary and not veto)
        decreasing = bool(effective and fixed_gain >= reliability['minimum_fixed_gain']
            and beta_fraction >= reliability['minimum_positive_beta_fraction']
            and sum(p['heat_count'] >= 3 for p in points) >= reliability['minimum_supported_flow_points']
            and len(matched) >= reliability['minimum_matched_heats'])
        output.append({'gas': gas, 'models': models, 'valid_heats': len(common),
            'improvement_vs_baseline': no_gain, 'improvement_vs_fixed': fixed_gain,
            'improved_fraction': float(improved), 'positive_beta_fraction': float(beta_fraction),
            'positive_delay_fraction': float(delay_fraction), 'profile_width_s': profile_width,
            'profile_touches_delay_boundary': bool(boundary), 'direction_veto_heats': veto,
            'supported_flow_points': points, 'matched_heat_count': len(matched),
            'effective_supported': effective, 'decreasing_supported': decreasing})
    return output


def prediction_rows(prepared, result, cfg):
    specs = {c['id']: c for c in prepared['candidates']}
    events = {e['event_id']: e for e in prepared['events']}
    rows = []
    for fit in result['predictions']:
        heat, gas = fit['held_out_heat_id'], fit['gas']
        source = prepared['targets'][heat]
        candidate = specs[fit['selected_candidate_id']]
        clocks = {}
        if candidate['kind'] == 'response':
            for event_id in sorted({t['event_id'] for t in source}):
                event = events[event_id]
                times = np.array([t['observation_s'] for t in source if t['event_id'] == event_id])
                response = event_response(times, prepared['flows'][heat], event['event_time_s'],
                    event['flow_before_m3_s'], candidate['d_ref'], candidate['beta'], candidate['response_s'],
                    cfg['q_ref_m3_s'], prepared['source_shift_s'])
                clocks.update({(event_id, float(t)): (float(response['input_time_s'][i]), float(response['lag_s'][i]))
                               for i, t in enumerate(times)})
        for i, target in enumerate(source):
            times = clocks.get((target['event_id'], target['observation_s']), (None, None))
            rows.append({'heat_id': heat, **target, 'gas': gas, 'family': fit['family'],
                'raw_label': float(prepared['data'][heat]['y'][i, ['CO2', 'CO'].index(gas)]),
                'prediction': fit['prediction'][i], 'selected_candidate_id': fit['selected_candidate_id'],
                'input_time_s': times[0] if times[0] is not None and np.isfinite(times[0]) else None,
                'lag_s': times[1] if times[1] is not None and np.isfinite(times[1]) else None})
    return rows


def save_suite(phase, name, prepared, result, cfg, records):
    folder, raw = REPORT/phase, OUT/phase
    folder.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    write_json(folder/f'{name}_folds.json', result['folds'])
    _csv(folder/f'{name}_folds.csv', result['folds'])
    _csv(raw/f'{name}_inner.csv', result['inner'])
    _csv(raw/f'{name}_profiles.csv', result['profiles'])
    _csv(raw/f'{name}_predictions.csv', prediction_rows(prepared, result, cfg))
    audit = audit_result(records, prepared, result)
    if not audit['all_passed']:
        raise RuntimeError(audit)
    write_json(folder/f'{name}_audit.json', audit)
    return audit


def _control_errors(records, prepared, result, gas, cfg):
    fits = _folds(result, gas, 'clock_free')
    specs = {c['id']: c for c in prepared['candidates']}
    record_by_id = {r['heat_id']: r for r in records}
    lag_errors, arrival_errors, response_errors = [], [], []
    for event in prepared['events']:
        heat = event['heat_id']
        if not event['used_for_model'] or heat not in fits:
            continue
        truth = record_by_id[heat]['truth']
        matches = [e for e in truth['events'] if e['kind'] == 'oxygen_change'
                   and abs(e['source_time_s']-event['event_time_s']) <= 8 and e['arrival_time_s'] is not None]
        if not matches:
            continue
        actual = min(matches, key=lambda e: abs(e['source_time_s']-event['event_time_s']))
        candidate = specs[fits[heat]['selected_candidate_id']]
        response = event_response(np.array([event['event_time_s']]), prepared['flows'][heat],
            event['event_time_s'], event['flow_before_m3_s'], candidate['d_ref'], candidate['beta'],
            candidate['response_s'], cfg['q_ref_m3_s'])
        arrival = response['arrival_time_s']
        if np.isfinite(arrival):
            lag_errors.append(abs(arrival-event['event_time_s']-actual['delay_s']))
            arrival_errors.append(abs(arrival-actual['arrival_time_s']))
            response_errors.append(abs(candidate['response_s']-truth['response_s'][['CO2', 'CO'].index(gas)]))
    return {key: float(np.median(values)) if values else None for key, values in
            [('median_delay_error_s', lag_errors), ('median_arrival_error_s', arrival_errors),
             ('response_error_s', response_errors)]}


def synthetic_gate(rows, cfg):
    gates = {}
    positive = ['fixed', 'flow', 'reverse_flow']
    for gas in ['CO2', 'CO']:
        selected = [r for r in rows if r['gas'] == gas]
        positives = [r for r in selected if r['scenario'] in positive]
        negatives = [r for r in selected if r['scenario'] not in positive]
        accepted = [r for r in positives if r['effective_supported']]
        within = sum(r['median_arrival_error_s'] is not None and
                     r['median_arrival_error_s'] <= cfg['reliability']['known_delay_tolerance_s'] for r in accepted)
        fixed = [r for r in selected if r['scenario'] == 'fixed']
        reverse = [r for r in selected if r['scenario'] == 'reverse_flow']
        gate = {'positive_accepted': len(accepted), 'positive_total': len(positives),
                'within_tolerance': int(within),
                'negative_accepted': sum(r['effective_supported'] for r in negatives), 'negative_total': len(negatives),
                'false_decreasing_fixed': sum(r['decreasing_supported'] for r in fixed),
                'false_decreasing_reverse': sum(r['decreasing_supported'] for r in reverse)}
        rule = cfg['reliability']
        gate['passed'] = bool(positives and negatives and
            len(accepted)/len(positives) >= rule['minimum_positive_acceptance']
            and within/max(1, len(accepted)) >= rule['minimum_positive_acceptance']
            and gate['negative_accepted']/len(negatives) <= rule['maximum_negative_acceptance']
            and gate['false_decreasing_fixed']/max(1, len(fixed)) <= rule['maximum_false_decreasing']
            and gate['false_decreasing_reverse']/max(1, len(reverse)) <= rule['maximum_false_decreasing'])
        gates[gas] = gate
    return {'by_gas': gates, 'passed': all(g['passed'] for g in gates.values())}


def run_controls(cfg, phase):
    seeds = cfg['confirmation_seeds'] if phase == 'confirmation' else cfg['development_seeds'][:1] if phase == 'pilot' else cfg['development_seeds']
    rows = []
    for seed in seeds:
        for scenario in cfg['scenarios']:
            records = make_dataset(seed, scenario, cfg['synthetic_heats'])
            prepared, fitted = evaluate(records, cfg)
            _, signed = evaluate(records, cfg, signed=True)
            for row in assessment(prepared, fitted, signed, cfg):
                rows.append({'seed': seed, 'scenario': scenario, **row,
                    'accepted_events': sum(e['accepted'] for e in prepared['events']),
                    'scored_events': sum(e['used_for_model'] for e in prepared['events']),
                    **_control_errors(records, prepared, fitted, row['gas'], cfg)})
            _csv(REPORT/phase/'synthetic_summary.csv', rows)
            write_json(OUT/phase/f'synthetic_{seed}_{scenario}_folds.json', fitted['folds'])
            print(f'{phase} {seed} {scenario}: '+str([(r['gas'], r['effective_supported'], r['median_arrival_error_s']) for r in rows[-2:]]), flush=True)
    gate = synthetic_gate(rows, cfg)
    write_json(REPORT/phase/'synthetic_gate.json', gate)
    return rows, gate


def run_real(cfg, phase, controls=None):
    records = real_records()
    prepared, result = evaluate(records, cfg)
    signed_prepared, signed = evaluate(records, cfg, signed=True)
    if phase in ['confirmation', 'verify']:
        reference = read_json(REPORT/'development/main_folds.json')
        if reference != result['folds']:
            raise RuntimeError('Real fold models differ from frozen development')
    audits = {name: save_suite(phase, name, p, fitted, cfg, records)
              for name, p, fitted in [('main', prepared, result), ('signed', signed_prepared, signed)]}
    _csv(REPORT/phase/'events.csv', prepared['events'])
    _csv(REPORT/phase/'coverage.csv', prepared['coverage'])
    real = assessment(prepared, result, signed, cfg)
    if controls is not None:
        for row in real:
            row['real_data_gate_without_controls'] = {'effective': row['effective_supported'], 'decreasing': row['decreasing_supported']}
            row['controlled_gate_passed'] = controls['by_gas'][row['gas']]['passed']
            row['effective_supported'] &= row['controlled_gate_passed']
            row['decreasing_supported'] &= row['controlled_gate_passed']
    summary = {'real': real, 'coverage': prepared['coverage'], 'synthetic_gate': controls,
               'event_reason_counts': dict(Counter(e['reason'] for e in prepared['events'])),
               'mode': 'offline event-window reanalysis',
               'unmodeled': ['unknown acquisition-clock offset', 'pipe geometry/volume', 'unknown operating-event labels'],
               'audits': audits}
    write_json(REPORT/phase/'summary.json', summary)
    if phase == 'development':
        sensitivity = []
        settings = [('time_background', {'nuisance': 'time'}), ('oxygen_knot16', {'knot_s': 16}),
                    ('input_shift_minus4', {'source_shift_s': -4}), ('input_shift_plus4', {'source_shift_s': 4})]
        for name, options in settings:
            other, fitted = evaluate(records, cfg, **options)
            # Direction diagnostics are unchanged references; primary status remains separate.
            for row in assessment(other, fitted, signed, cfg):
                sensitivity.append({'case': name, **row})
            save_suite(phase, name, other, fitted, cfg, records)
        for omitted in ['6C02057', '6C02058', '6C02059']:
            subset = [r for r in records if r['heat_id'] != omitted]
            other, fitted = evaluate(subset, cfg)
            _, other_signed = evaluate(subset, cfg, signed=True)
            for row in assessment(other, fitted, other_signed, cfg):
                sensitivity.append({'case': f'omit_{omitted}', **row})
            save_suite(phase, f'omit_{omitted}', other, fitted, cfg, subset)
        write_json(REPORT/phase/'sensitivity.json', sensitivity)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', required=True, choices=['pilot', 'development', 'confirmation', 'verify'])
    args = parser.parse_args()
    cfg = read_json(CONFIG)
    started = time.perf_counter()
    if args.phase == 'pilot':
        _, gate = run_controls(cfg, 'pilot')
        print(json.dumps(gate), flush=True)
        return
    if args.phase != 'development':
        check_frozen(cfg)
    if args.phase == 'verify':
        summary = run_real(cfg, 'verify')
        write_json(REPORT/'verification.json', {'manifest': fingerprint(cfg), 'all_passed': True,
            'real_fold_models_equal_development': True, 'audits': summary['audits'],
            'elapsed_s': time.perf_counter()-started})
    else:
        _, gate = run_controls(cfg, args.phase)
        summary = run_real(cfg, args.phase, gate)
        write_json(REPORT/f'{args.phase}_manifest.json', fingerprint(cfg))
        print(json.dumps({'phase': args.phase, 'controls': gate, 'real':
              [(r['gas'], r['effective_supported'], r['decreasing_supported']) for r in summary['real']]}), flush=True)
    print(f'{args.phase} completed in {time.perf_counter()-started:.1f}s', flush=True)


if __name__ == '__main__':
    main()
