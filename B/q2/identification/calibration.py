"""Blind parameter fitting, truth-only scoring and explicit development gates."""

import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from B.q1.io import write_json
from B.q2.common import csv_write, log
from .data import REPORT, OUT, GASES
from .model import VolumeClock, make_window
from .synthetic import controlled, generate, as_record
from .fit import Fitter, assess, clean_fit
from .audit import verify_frozen


def jobs(all_records, cfg, phase):
    real=list(all_records['CO2'].items())
    seeds=cfg[f'{phase}_seeds']
    negative={'fixed','zero','leading','independent','common'}
    for si,seed in enumerate(seeds):
        for group in ('controlled','real_input'):
            for mechanism in cfg['synthetic_mechanisms']:
                if group=='controlled':
                    count=12 if mechanism=='dynamic' else 6 if mechanism in negative else 4
                    shapes=[(f'controlled_{i%4}',controlled(i%4)) for i in range(count)]
                elif mechanism=='dynamic':
                    shapes=[(name,record.clock) for name,record in real for _ in range(4)]
                else:
                    shapes=[(real[(si*2+i)%len(real)][0],real[(si*2+i)%len(real)][1].clock)
                            for i in range(6)]
                for i,(name,clock) in enumerate(shapes):
                    if mechanism=='weak':
                        clock=VolumeClock(clock.knots,np.mean(clock.rates)+.01*(clock.rates-np.mean(clock.rates)))
                    d=cfg['synthetic_reference_delays_s'][(si+i)%3]
                    response=cfg['synthetic_T_s'][(si+i//3)%3]
                    qref=float(np.median(clock.flow(np.linspace(clock.knots[0],clock.knots[-1],1001))))
                    theta=qref*d
                    for gi,gas in enumerate(GASES):
                        # Independent deterministic noise streams; base seed remains recorded.
                        case_seed=seed*100000+si*10000+i*100+gi*10+cfg['synthetic_mechanisms'].index(mechanism)+(50000 if group=='real_input' else 0)
                        yield {'group':group,'mechanism':mechanism,'input_heat':name,
                               'clock':clock,'qref':qref,'theta':theta,'T':response,
                               'gas':gas,'base_seed':seed,'case_seed':case_seed,'replicate':i}


def summarize(rows,cfg):
    groups=[]
    for group in ('controlled','real_input'):
        for gas in GASES:
            for mechanism in cfg['synthetic_mechanisms']:
                part=[r for r in rows if r['group']==group and r['gas']==gas and r['mechanism']==mechanism]
                if not part:
                    continue
                accepted=[r for r in part if r['accepted']]
                flow=[r for r in part if r['strong_flow_truth']]
                groups.append({'group':group,'gas':gas,'mechanism':mechanism,'n':len(part),
                               'accepted':len(accepted),'acceptance_rate':len(accepted)/len(part),
                               'accepted_tau_recovery_rate':float(np.mean([r['tau_recovered'] for r in accepted])) if accepted else None,
                               'accepted_T_recovery_rate':float(np.mean([r['T_recovered'] for r in accepted])) if accepted else None,
                               'all_tau_error_median_s':float(np.median([r['tau_error_s'] for r in part])),
                               'all_T_error_median_s':float(np.median([r['T_error_s'] for r in part])),
                               'flow_detected':sum(r['flow_law_detected'] for r in part),
                               'flow_detection_rate':sum(r['flow_law_detected'] for r in part)/len(part),
                               'strong_flow_truth_n':len(flow),
                               'strong_flow_detection_rate':float(np.mean([r['flow_law_detected'] for r in flow])) if flow else None})
    gates=[]
    for group in ('controlled','real_input'):
        for gas in GASES:
            part=[g for g in groups if g['group']==group and g['gas']==gas]
            dynamic=next(g for g in part if g['mechanism']=='dynamic')
            reasons=[]
            if dynamic['n']<20 or dynamic['acceptance_rate']<cfg['minimum_positive_acceptance']:
                reasons.append('positive_acceptance')
            if dynamic['accepted_tau_recovery_rate'] is None or dynamic['accepted_tau_recovery_rate']<cfg['minimum_accepted_recovery']:
                reasons.append('tau_recovery')
            if dynamic['accepted_T_recovery_rate'] is None or dynamic['accepted_T_recovery_rate']<cfg['minimum_accepted_recovery']:
                reasons.append('T_recovery')
            for mechanism in ('zero','leading','independent','common'):
                item=next(g for g in part if g['mechanism']==mechanism)
                if item['n']<30 or item['acceptance_rate']>cfg['maximum_negative_acceptance']:
                    reasons.append(f'negative_{mechanism}')
            flow_reasons=[]
            if dynamic['strong_flow_truth_n']<20 or (dynamic['strong_flow_detection_rate'] or 0)<.8:
                flow_reasons.append('decreasing_law_power')
            for mechanism in ('fixed','leading'):
                if next(g for g in part if g['mechanism']==mechanism)['flow_detection_rate']>.1:
                    flow_reasons.append(f'false_flow_law_{mechanism}')
            gates.append({'group':group,'gas':gas,'parameter_gate_passed':not reasons,
                          'reasons':reasons,'flow_gate_passed':not reasons and not flow_reasons,
                          'flow_reasons':flow_reasons})
    byheat=[]
    for heat in sorted({r['input_heat'] for r in rows if r['group']=='real_input'}):
        for gas in GASES:
            part=[r for r in rows if r['group']=='real_input' and r['input_heat']==heat and
                  r['gas']==gas and r['mechanism']=='dynamic']
            accepted=[r for r in part if r['accepted']]
            byheat.append({'input_heat':heat,'gas':gas,'n':len(part),'accepted':len(accepted),
                           'acceptance_rate':len(accepted)/len(part),
                           'accepted_tau_recovery':float(np.mean([r['tau_recovered'] for r in accepted])) if accepted else None,
                           'accepted_T_recovery':float(np.mean([r['T_recovered'] for r in accepted])) if accepted else None})
    return {'groups':groups,'gates':gates,'by_heat':byheat,
            'scope':'Single-record recovery only. No truth enters fitting; this is not synthetic cold-heat generalization.'}


def _fit_chunk(payload):
    chunk, cfg = payload
    details=[]
    cache={}
    localcfg={**cfg,'target_end_guard_s':cfg['signed_diagnostics_end_guard_s']}
    for counter,job in enumerate(chunk,1):
        clock=job['clock']
        key=(job['group'],job['input_heat'],job['mechanism']=='weak')
        generated=generate(clock.knots,clock.rates,job['theta'],job['T'],job['gas'],job['case_seed'],job['mechanism'],cfg['generator_step_s'])
        record=as_record(job['input_heat'],clock,generated)
        if key not in cache:
            window=make_window(record,job['qref'],clock.volumes[-1],localcfg)
            cache[key]=Fitter(window,localcfg)
        fitter=cache[key]
        window=fitter.window
        if window.status!='scored':
            raise RuntimeError(f'Calibration support insufficient for {key}: {window.coverage}')
        y=generated['y'][window.indices]
        fits={}
        for family in ('dynamic','background','zero','fixed','signed'):
            fits[family],grid=fitter.fit(y,family)
            if family=='dynamic':
                dynamic_grid=grid
        profile=fitter.profile(y,fits['dynamic'],dynamic_grid)
        assessment=assess(fits['dynamic'],fits['background'],fits['zero'],fits['fixed'],fits['signed'],profile,cfg)
        best=fits['dynamic']
        target=window.record.time[window.indices]
        paired=clock.pair(target,best['theta_m3'])[0]
        truth=generated['truth_tau'][window.indices]
        error=float(np.mean(abs(target-paired-truth)))
        terror=abs(best['T_s']-job['T'])
        strong=bool(job['mechanism']=='dynamic' and np.quantile(truth,.9)-np.quantile(truth,.1)>=20)
        row={k:job[k] for k in ('group','mechanism','input_heat','gas','base_seed','case_seed','replicate')}
        row.update({'true_theta_m3':job['theta'],'true_T_s':job['T'],'estimated_theta_m3':best['theta_m3'],
                    'estimated_T_s':best['T_s'],'theta_error_m3':abs(best['theta_m3']-job['theta']),
                    'tau_error_s':error,'T_error_s':terror,'tau_recovered':error<=cfg['tau_error_tolerance_s'],
                    'T_recovered':terror<=max(cfg['T_absolute_tolerance_s'],cfg['T_relative_tolerance']*job['T']),
                    'accepted':assessment['accepted'],'reasons':';'.join(assessment['reasons']),
                    'flow_law_detected':assessment['flow_law_detected'],'strong_flow_truth':strong,
                    'gain_background':assessment['gain_background'],'gain_fixed':assessment['gain_fixed'],
                    'tau_profile_width_s':profile['maximum_tau_width_s'],
                    'T_profile_width_s':profile['T_range_s'][1]-profile['T_range_s'][0],
                    'MAE_m3_s':best['mae'],'condition':best['condition'],'coverage':window.coverage})
        details.append({'case':row,'fits':{f:clean_fit(v) for f,v in fits.items()},'profile':profile})
        if counter%25==0:
            print(f"E1 {job['group']}/{job['input_heat']}: {counter}/{len(chunk)}",flush=True)
    return details


def calibrate(all_records,cfg,phase):
    verify_frozen()
    destination=REPORT/phase
    destination.mkdir(parents=True,exist_ok=True)
    if (destination/'summary.json').exists():
        return json.loads((destination/'summary.json').read_text(encoding='utf-8'))
    rows=[]
    details=[]
    started=time.monotonic()
    grouped=defaultdict(list)
    alljobs=list(jobs(all_records,cfg,phase))
    for ordinal,job in enumerate(alljobs):
        job['ordinal']=ordinal
        grouped[(job['group'],job['input_heat'],job['mechanism']=='weak')].append(job)
    with ProcessPoolExecutor(max_workers=cfg['workers']) as pool:
        futures=[pool.submit(_fit_chunk,(chunk,cfg)) for chunk in grouped.values()]
        try:
            for future in as_completed(futures):
                block=future.result()
                details.extend(block)
                rows.extend(d['case'] for d in block)
                csv_write(destination/'cases_partial.csv',rows)
                print(f'{phase}: {len(rows)}/{len(alljobs)}, elapsed {time.monotonic()-started:.1f}s',flush=True)
        except BaseException:
            # Python3.12 lacks terminate_workers(); stop only this owned pool
            # so a numerical error is reported immediately, not after all jobs.
            for future in futures:
                future.cancel()
            for process in list(pool._processes.values()):
                process.terminate()
            raise
    # Sort independent jobs deterministically after parallel execution.
    keys=('group','input_heat','mechanism','base_seed','replicate','gas')
    details.sort(key=lambda d: tuple(d['case'][k] for k in keys))
    rows=[d['case'] for d in details]
    csv_write(destination/'cases.csv',rows)
    summary=summarize(rows,cfg)
    summary.update(phase=phase,cases=len(rows),elapsed_s=time.monotonic()-started)
    write_json(OUT/f'{phase}_full_cases.json',details)
    write_json(destination/'summary.json',summary)
    csv_write(destination/'by_heat.csv',summary['by_heat'])
    log(f'第五轮E1 {phase}已实际完成{len(rows)}个盲拟合案例，记录真实输入形状/受控输入的θ/T恢复、负例和流量规律门槛，结果见identification/{phase}；不以拟合收敛自动升级真实时延结论。')
    return summary
