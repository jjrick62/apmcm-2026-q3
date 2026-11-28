"""Independent integral reconstruction of saved input/output time pairs."""
import argparse
import csv
import json

import numpy as np

from B.q1.io import write_json
from B.q2.robust import IntegralFlow
from .experiment import CONFIG, OUT, REPORT, read_json, check_frozen
from .prepare import real_records, candidate_grid


def _area(query, knots, coefficients):
    """Integrate piecewise linear rates directly without TransportClock."""
    if not knots[0] <= query <= knots[-1]:
        raise AssertionError('Saved clock pair is outside the oxygen record')
    width = np.diff(knots)
    complete = np.r_[0., np.cumsum(width*(coefficients[:-1]+coefficients[1:])/2)]
    interval = min(np.searchsorted(knots, query, side='right')-1, len(width)-1)
    elapsed = query-knots[interval]
    return complete[interval]+coefficients[interval]*elapsed+(
        coefficients[interval+1]-coefficients[interval])*elapsed**2/(2*width[interval])


def verify(phase='confirmation'):
    cfg = read_json(CONFIG)
    check_frozen(cfg)
    flows = {r['heat_id']: IntegralFlow(r['time_s'], r['oxygen_m3'],
             knot_s=cfg['oxygen_knot_s'], penalty=cfg['oxygen_penalty']) for r in real_records()}
    rows_checked, max_error = 0, 0.
    by_suite = {}
    for suite, signed in [('main', False), ('signed', True)]:
        specs = {s['id']: s for s in candidate_grid(cfg, signed=signed)}
        count = 0
        with (OUT/phase/f'{suite}_predictions.csv').open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                if row['input_time_s'] == '':
                    continue
                candidate = specs[row['selected_candidate_id']]
                if candidate['kind'] != 'response':
                    raise AssertionError('A nonparametric model must not claim one input time')
                s, t = float(row['observation_s']), float(row['input_time_s'])
                flow = flows[row['heat_id']]
                beta, delay = candidate['beta'], candidate['d_ref']
                difference = _area(s, flow.knots, flow.coefficients)-_area(t, flow.knots, flow.coefficients)
                reconstructed = (1-beta)*(s-t)+beta*difference/cfg['q_ref_m3_s']
                error = abs(reconstructed-delay)
                max_error = max(max_error, error)
                if error > 1e-7 or abs(s-t-float(row['lag_s'])) > 1e-8:
                    raise AssertionError('Saved pair does not satisfy the integral time definition')
                if delay >= 0 and s < t-1e-9:
                    raise AssertionError('Positive-delay fit uses a future oxygen input')
                count += 1
        rows_checked += count
        by_suite[suite] = count
    result = {'phase': phase, 'all_passed': True, 'clock_rows_checked': rows_checked,
              'rows_by_suite': by_suite, 'maximum_absolute_clock_residual_reference_s': max_error,
              'method': 'Direct trapezoid area plus quadratic interval integral; no TransportClock calls.'}
    write_json(REPORT/f'clock_verification_{phase}.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['development', 'confirmation', 'verify'], default='confirmation')
    print(json.dumps(verify(parser.parse_args().phase)))
