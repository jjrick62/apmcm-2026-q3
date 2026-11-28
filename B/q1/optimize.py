"""Frozen development choices and paired confirmation for Q1 weaknesses.

Run development first, inspect/freeze its artifacts, then run confirmation.
The baseline outputs are read-only; raw caches are shared, never copied.
"""
from dataclasses import replace
import argparse
import json
import time

import numpy as np

from .io import ROOT, discover, load_heat, read_config, write_json
from .outliers import detect
from .pipeline import progress, reconstruct_heat, runtime_manifest
from .reconstruct import ContinuousSpectrum
from .validate import (detection_metrics, hidden_mask, inject, integrity_check,
                       metrics, patch, select_fold, write_csv)

DEST = ROOT/'B/output/q1_optimization_v2'
DEV_SEEDS = list(range(2110, 2115))
CONFIRM_SEEDS = list(range(2120, 2125))
KINDS = ['points', 'time1', 'time3', 'time5', 'wave1', 'wave3', 'wave5',
         'block3', 'block5', 'edge', 'removed_row', 'removed_column']


def configurations():
    # The original development winner is explicit and independent of ignored outputs.
    base = {**read_config(ROOT/'B/q1/config.json'), 'threshold': 4.,
            'repair_order': 'wavelength_first', 'surface_method': 'linear'}
    expanded = {**base, 'method': 'M3', 'detector_rule': 'dual', 'structure_threshold': 4.,
                'extended_repair': True, 'extended_wave_nm': 4.,
                'extended_time_s': 4., 'extended_max_gap_s': 4.,
                'boundary_distance_s': 1.5, 'max_ratio_dispersion': .25}
    return {'baseline': base,
            'pchip': {**base, 'surface_method': 'pchip'},
            'support': expanded,
            'support_pchip': {**expanded, 'surface_method': 'pchip'},
            'balanced4': {**expanded, 'surface_method': 'pchip',
                          'detector_rule': 'balanced', 'weak_fraction': .5},
            'balanced6': {**expanded, 'surface_method': 'pchip', 'threshold': 6.,
                          'detector_rule': 'balanced', 'weak_fraction': .5}}


def exclusion_ledger():
    # Includes the baseline's last confirmation; fixed in Git for fresh checkouts.
    return read_config(ROOT/'B/q1/optimization_exclusions.json')


def case(piece, trusted, info, configs, kind):
    mask = hidden_mask(piece.intensity.shape, trusted, info['seed']+30000, kind)
    target = mask & trusted
    ij = np.argwhere(target)
    record = {'heat_id': piece.heat_id, **info, 'kind': kind,
              'hidden_indices': np.argwhere(mask).tolist(), 'scored_indices': ij.tolist()}
    if not len(ij):
        return [], record
    if kind in ('removed_row', 'removed_column'):
        kt, kw = ~mask.all(axis=1), ~mask.all(axis=0)
        visible = replace(piece, sequence=piece.sequence[kt], time_s=piece.time_s[kt],
                          process=piece.process[kt], wavelength_nm=piece.wavelength_nm[kw],
                          intensity=piece.intensity[np.ix_(kt, kw)])
    else:
        shown = piece.intensity.copy()
        shown[mask] = np.nan
        visible = replace(piece, intensity=shown)
    predictions, nodes = {}, {}
    for name, cfg in configs.items():
        # Only continuous interpolation differs for these two ablation pairs.
        key = json.dumps({k: v for k, v in cfg.items() if k != 'surface_method'}, sort_keys=True)
        if key not in nodes:
            values, q, _, _ = reconstruct_heat(visible, cfg)
            nodes[key] = values, q
        model = ContinuousSpectrum(visible.time_s, visible.wavelength_nm, *nodes[key],
                                   cfg['surface_method'])
        predictions[name], _ = model.evaluate(piece.time_s[ij[:, 0]],
                                              piece.wavelength_nm[ij[:, 1]])
    truth = piece.intensity[target]
    rows = []
    for name, pred in predictions.items():
        baseline = predictions['baseline']
        common = np.isfinite(pred) & np.isfinite(baseline)
        common_score = metrics(pred[common], truth[common])
        common_base = metrics(baseline[common], truth[common])
        added = np.isfinite(pred) & ~np.isfinite(baseline)
        rows.append({'heat_id': piece.heat_id, **info, 'kind': kind, 'method': name,
                     **metrics(pred, truth), 'normalization_scale': max(1., float(np.median(truth))),
                     'common_targets': int(common.sum()), 'common_mae': common_score['mae'],
                     'common_rmse': common_score['rmse'], 'common_base_mae': common_base['mae'],
                     'common_base_rmse': common_base['rmse'],
                     'added_targets': int(added.sum()), 'added_mae': metrics(pred[added], truth[added])['mae']})
    record['reference'] = truth.tolist()
    record['predictions'] = {name: [float(x) if np.isfinite(x) else None for x in values]
                             for name, values in predictions.items()}
    return rows, record


def experiment(configs, phase, excluded):
    rows, detections, cases = [], [], []
    base = configurations()['baseline']
    for _, heat_id, path in discover(ROOT/base['data_dir']):
        heat = load_heat(path, base, ROOT/'B/output/q1/raw')
        options = configs[heat_id] if phase == 'confirmation' else configs
        seeds = DEV_SEEDS if phase == 'development' else CONFIRM_SEEDS
        kinds = KINDS if phase == 'confirmation' else [
            'points', 'time3', 'wave5', 'block5', 'edge', 'removed_row', 'removed_column']
        for seed in seeds:
            piece, trusted, info = patch(heat, base, seed, phase == 'development',
                                          excluded.get(heat_id))
            for kind in kinds:
                scores, record = case(piece, trusted, info, options, kind)
                rows.extend(scores)
                cases.append(record)
            for kind in ('point', 'time3', 'wave3', 'block3', 'whole_frame'):
                for amplitude in (4., 8.):
                    shown, truth, changes = inject(piece.intensity, trusted, seed+40000, kind, amplitude)
                    cache = {}
                    for name, cfg in options.items():
                        key = (cfg['method'], cfg.get('detector_rule', 'dual'),
                               cfg['threshold'], cfg.get('weak_fraction', .5),
                               cfg.get('structure_threshold', cfg['threshold']))
                        if key not in cache:
                            q, _ = detect(shown, piece.time_s, piece.wavelength_nm, cfg, cfg['method'])
                            cache[key] = detection_metrics(q, truth, trusted)
                        detections.append({'heat_id': heat_id, **info, 'kind': kind,
                                           'amplitude': amplitude, 'method': name, **cache[key]})
                    cases.append({'heat_id': heat_id, **info, 'kind': 'injection_'+kind,
                                  'amplitude': amplitude, 'injections': changes})
        print(f'{phase} {heat_id}: {len(rows)} reconstruction rows', flush=True)
        write_csv(DEST/f'{phase}_reconstruction.csv', rows)
        write_csv(DEST/f'{phase}_detection.csv', detections)
        write_json(DEST/f'{phase}_cases.json', cases)
    return rows, detections, cases


def pooled(rows, error='mae', count='restored'):
    usable = [r for r in rows if r.get(error) is not None and r[count]]
    n = sum(r[count] for r in usable)
    power = 2 if 'rmse' in error else 1
    return (sum(r[error]**power*r[count] for r in usable)/n)**(1/power) if n else None


def summarize(rows, detections, names):
    result = []
    for heat in sorted({r['heat_id'] for r in rows}):
        for name in names:
            rs = [r for r in rows if r['heat_id'] == heat and r['method'] == name]
            ds = [r for r in detections if r['heat_id'] == heat and r['method'] == name
                  and r['kind'] != 'whole_frame']
            # Equal weight to each sampled missingness pattern for model choice;
            # errors are normalized locally so bright phases do not dominate.
            loss = float(np.mean([(r['rmse']/r['normalization_scale'] if r['rmse'] is not None else 1.)
                                  + 2*(1-r['coverage']) for r in rs]))
            recall = np.mean([r['recall'] for r in ds if r['recall'] is not None])
            fpr = np.mean([r['screened_background_fpr'] for r in ds])
            whole = [r['suspect_recall'] for r in detections if r['heat_id'] == heat
                     and r['method'] == name and r['kind'] == 'whole_frame'
                     and r['suspect_recall'] is not None]
            result.append({'heat_id': heat, 'method': name,
                           'targets': sum(r['targets'] for r in rs),
                           'restored': sum(r['restored'] for r in rs),
                           'coverage': sum(r['restored'] for r in rs)/sum(r['targets'] for r in rs),
                           'mae': pooled(rs), 'rmse': pooled(rs, 'rmse'),
                           'common_mae': pooled(rs, 'common_mae', 'common_targets'),
                           'common_base_mae': pooled(rs, 'common_base_mae', 'common_targets'),
                           'recall_local': float(recall), 'screened_fpr': float(fpr),
                           'whole_frame_suspect_recall': float(np.mean(whole)),
                           'loss': loss+.25*(1-recall)+10*fpr})
    return result


def development():
    DEST.mkdir(parents=True, exist_ok=True)
    choices = configurations()
    exclusions = exclusion_ledger()
    write_json(DEST/'exclusions.json', exclusions)
    write_json(DEST/'protocol.json', {
        'baseline_commit': 'd73305a', 'development_seeds': DEV_SEEDS,
        'confirmation_seeds': CONFIRM_SEEDS, 'candidates': choices,
        'selection_loss': 'mean(case RMSE/reference_median + 2*(1-coverage)) + .25*(1-local_recall) + 10*screened_FPR',
        'guardrails': 'nine-training-heat mean FPR <= min(.01, baseline+.001); common-support MAE <= baseline*1.05; whole-frame suspect recall >= baseline-.01',
        'phase_boundary': 'development first 50%; confirmation last 40%; prior scored targets excluded',
        'scope': 'Automatically screened observations; not human anomaly labels; offline only.'})
    start = time.perf_counter()
    rows, det, _ = experiment(choices, 'development', exclusions)
    summary = summarize(rows, det, choices)
    write_csv(DEST/'development_per_heat.csv', summary)
    folds = []
    heats = sorted({r['heat_id'] for r in summary})
    for test_heat in heats:
        training = [h for h in heats if h != test_heat]
        eligible, scores = {}, {}
        baseline = [r for r in summary if r['method'] == 'baseline' and r['heat_id'] in training]
        base_fpr = np.mean([r['screened_fpr'] for r in baseline])
        base_whole = np.mean([r['whole_frame_suspect_recall'] for r in baseline])
        for name in choices:
            train = [r for r in summary if r['method'] == name and r['heat_id'] in training]
            ok = (np.mean([r['screened_fpr'] for r in train]) <= min(.01, base_fpr+.001)
                  and np.mean([r['common_mae'] for r in train]) <=
                  1.05*np.mean([r['common_base_mae'] for r in train])
                  and np.mean([r['whole_frame_suspect_recall'] for r in train]) >= base_whole-.01)
            scores[name] = {'loss': float(np.mean([r['loss'] for r in train])), 'eligible': bool(ok)}
            if ok:
                eligible[name] = {r['heat_id']: r['loss'] for r in summary if r['method'] == name}
        winner, _ = select_fold(eligible, test_heat)
        folds.append({'test_heat': test_heat, 'training_heats': training,
                      'selected_candidate': winner, 'development_scores': scores,
                      'selected_config': choices[winner]})
    write_json(DEST/'folds.json', folds)
    manifest = runtime_manifest(choices['baseline'], ['python', '-m', 'B.q1.optimize', 'development'])
    manifest.update(elapsed_seconds=time.perf_counter()-start, folds=folds)
    write_json(DEST/'development_manifest.json', manifest)
    progress('完成第一问六种候选的十炉开发对照，按另外九炉误报与共同支撑误差约束冻结各折配置',
             '使用冻结配置运行新的确认目标，保留基线与全部失败样本。')
    print(json.dumps({f['test_heat']: f['selected_candidate'] for f in folds}), flush=True)


def confirmation():
    protocol = read_config(DEST/'protocol.json')
    manifest = read_config(DEST/'development_manifest.json')
    current = runtime_manifest(configurations()['baseline'], ['confirmation'])
    if current['source_code_sha256'] != manifest['source_code_sha256']:
        raise ValueError('Algorithm changed after development freeze; rerun development before confirmation')
    folds = read_config(DEST/'folds.json')
    choices = {f['test_heat']: {'baseline': protocol['candidates']['baseline'],
                               'selected': f['selected_config']} for f in folds}
    start = time.perf_counter()
    rows, det, cases = experiment(choices, 'confirmation', read_config(DEST/'exclusions.json'))
    config = {**configurations()['baseline'],
              'exclude_prior_confirmation': str((DEST/'exclusions.json').relative_to(ROOT))}
    integrity = integrity_check(config, cases, folds)
    per_heat = summarize(rows, det, ['baseline', 'selected'])
    write_csv(DEST/'confirmation_per_heat.csv', per_heat)
    summary = {'per_heat': per_heat, 'integrity': integrity, 'by_kind': []}
    for kind in KINDS:
        for name in ('baseline', 'selected'):
            rs = [r for r in rows if r['kind'] == kind and r['method'] == name]
            n, restored = sum(r['targets'] for r in rs), sum(r['restored'] for r in rs)
            summary['by_kind'].append({'kind': kind, 'method': name, 'targets': n,
                                       'restored': restored, 'coverage': restored/max(1,n),
                                       'mae': pooled(rs), 'rmse': pooled(rs, 'rmse'),
                                       'common_mae': pooled(rs, 'common_mae', 'common_targets'),
                                       'common_base_mae': pooled(rs, 'common_base_mae', 'common_targets')})
    rng = np.random.default_rng(2080)
    delta = np.array([next(r for r in per_heat if r['heat_id'] == f['test_heat'] and r['method'] == 'selected')['mae']
                      - next(r for r in per_heat if r['heat_id'] == f['test_heat'] and r['method'] == 'baseline')['mae']
                      for f in folds])
    boot = np.mean(rng.choice(delta, size=(10000,len(delta)), replace=True), axis=1)
    summary['heat_bootstrap_mae_difference_95pct'] = np.quantile(boot, [.025,.975]).tolist()
    summary['bootstrap_note'] = 'Ten heat resampling units; exploratory interval, not external generalization proof.'
    write_json(DEST/'summary.json', summary)
    current.update(elapsed_seconds=time.perf_counter()-start, integrity=integrity)
    write_json(DEST/'confirmation_manifest.json', current)
    progress('完成第一问优化的十折配对确认，保存逐目标预测、误差、覆盖率、检测误报和历史目标零重叠核查',
             '根据确认结果保留有效改进、记录负结果并更新人审文档。')


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['development', 'confirmation'])
    args = parser.parse_args()
    {'development': development, 'confirmation': confirmation}[args.phase]()
