"""Gated ten-heat descriptive and cold-heat evaluation of the same model."""

import numpy as np
from B.q1.io import write_json
from B.q2.common import csv_write, log
from .model import design, make_window
from .data import REPORT, OUT, GASES, scales
from .fit import Fitter, assess, clean_fit


class SharedFitter(Fitter):
    """One coefficient vector; equal heat loss; no held-out gas in any fit."""

    def __init__(self, windows, cfg, degree):
        super().__init__(windows[0],cfg,degree)
        self.windows=windows
        self.sizes=[len(w.indices) for w in windows]

    def matrix(self,family,d,response):
        key=(family,round(float(d),7),round(float(response),7))
        if key not in self.cache:
            blocks=[]
            for w in self.windows:
                x,labels=design(w,d,response,family,self.degree)
                blocks.append(x/np.sqrt(len(x)))
            x=np.vstack(blocks)
            scale=np.linalg.norm(x,axis=0)
            keep=scale>1e-10
            u,s,vt=np.linalg.svd(x[:,keep]/scale[keep],full_matrices=False)
            rank=int(np.sum(s>s[0]*1e-10))
            inverse=(vt[:rank].T/s[:rank])@u[:,:rank].T
            self.cache[key]=x,labels,scale,keep,inverse,rank,s
            if len(self.cache)>400:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[key]

    def targets(self):
        return np.concatenate([w.record.observed[w.indices]/np.sqrt(len(w.indices)) for w in self.windows])

    def evaluate(self,y,family,d,response):
        row=super().evaluate(y,family,d,response)
        error=row['prediction']-y
        offset=0
        maes=[]
        for n in self.sizes:
            maes.append(float(np.mean(abs(error[offset:offset+n]*np.sqrt(n)))))
            offset+=n
        row['mse']=float(np.sum(error**2)/len(self.sizes))
        row['rmse']=float(np.sqrt(row['mse']))
        row['mae']=float(np.mean(maes))
        return row


def prediction(window,fit,degree):
    x,labels=design(window,fit['delay_ref_s'],fit['T_s'],fit['family'],degree)
    coef=np.array([fit['coefficients'][label] for label in labels])
    return x@coef


def metric(y,p):
    return {'mae':float(np.mean(abs(y-p))),'rmse':float(np.sqrt(np.mean((y-p)**2))),
            'negative_fraction':float(np.mean(p<0))}


def run_real(all_records,cfg,confirmation):
    gasgate={g['gas']:g for g in confirmation['gates'] if g['group']=='real_input'}
    rows=[]
    profiles=[]
    predictions=[]
    foldrows=[]
    for gas in GASES:
        items=all_records[gas]
        if not gasgate[gas]['parameter_gate_passed']:
            for name in items:
                rows.append({'gas':gas,'heat':name,'status':'not_run_E1_parameter_gate_failed'})
            continue
        for name,record in items.items():
            heatgate=next(h for h in confirmation['by_heat'] if h['gas']==gas and h['input_heat']==name)
            if (heatgate['acceptance_rate']<.8 or (heatgate['accepted_tau_recovery'] or 0)<.8 or
                    (heatgate['accepted_T_recovery'] or 0)<.8):
                rows.append({'gas':gas,'heat':name,'status':'not_run_E1_heat_recovery_failed'})
                continue
            qref,vref=scales([record])
            localcfg={**cfg,'target_end_guard_s':60}
            window=make_window(record,qref,vref,localcfg)
            if window.status!='scored':
                rows.append({'gas':gas,'heat':name,'status':window.status,'coverage':window.coverage})
                continue
            fitter=Fitter(window,localcfg)
            y=record.observed[window.indices]
            fits={}
            for family in ('dynamic','background','zero','fixed','signed'):
                fits[family],grid=fitter.fit(y,family)
                if family=='dynamic':
                    dynamic_grid=grid
            profile=fitter.profile(y,fits['dynamic'],dynamic_grid)
            a=assess(fits['dynamic'],fits['background'],fits['zero'],fits['fixed'],fits['signed'],profile,cfg)
            rows.append({'gas':gas,'heat':name,'status':'descriptive_scored','coverage':window.coverage,
                         **clean_fit(fits['dynamic']),**a,'profile_width_s':profile['maximum_tau_width_s']})
            profiles.append({'gas':gas,'heat':name,'profile':profile,
                             'fits':{k:clean_fit(v) for k,v in fits.items()}})
            for i,idx in enumerate(window.indices):
                t=record.time[idx]
                paired=record.clock.pair(np.array([t]),fits['dynamic']['theta_m3'])[0][0]
                predictions.append({'scope':'descriptive','gas':gas,'heat':name,'time_s':float(t),
                                    'observed_m3_s':float(y[i]),'prediction_m3_s':float(fits['dynamic']['prediction'][i]),
                                    'q_m3_s':float(record.clock.flow(np.array([t]))[0]),
                                    'tau_s':float(t-paired),'reliable':a['accepted']})
        # Degree2 primary and degree1 sensitivity are frozen, never selected by
        # held-out results; nonlinear parameters minimize training SSE directly.
        for held,record in items.items():
            train=[r for name,r in items.items() if name!=held]
            qref,vref=scales(train)
            windows=[make_window(r,qref,vref,cfg) for r in train]
            valid=[w for w in windows if w.status=='scored']
            test=make_window(record,qref,vref,cfg)
            if len(valid)<3 or test.status!='scored':
                foldrows.append({'gas':gas,'held_heat':held,'status':'insufficient_common_support'})
                continue
            # No tunable structural hyperparameter is chosen here. Both fixed
            # degrees are reported, so there is no validation-to-test selection.
            for degree in (2,1):
                fitter=SharedFitter(valid,cfg,degree)
                train_y=fitter.targets()
                for family in ('background','zero','fixed','dynamic'):
                    fitted,_=fitter.fit(train_y,family)
                    pred=prediction(test,fitted,degree)
                    y=record.observed[test.indices]
                    row={'gas':gas,'held_heat':held,'status':'scored','degree':degree,
                         'family':family,'train_heats':[w.record.heat_id for w in valid],
                         'q_ref_m3_s':qref,'V_ref_m3':vref,'coverage':test.coverage,
                         'targets':len(y),**metric(y,pred),'fit':clean_fit(fitted),
                         'selection':'fixed-degree sensitivity; joint parameters fit training only'}
                    foldrows.append(row)
                    for idx,p in zip(test.indices,pred):
                        predictions.append({'scope':f'cold_LOHO_degree{degree}_{family}','gas':gas,
                                            'heat':held,'time_s':float(record.time[idx]),
                                            'observed_m3_s':float(record.observed[idx]),'prediction_m3_s':float(p)})
            print(f'E2 cold-heat {gas}/{held} completed',flush=True)
    csv_write(REPORT/'real_descriptive.csv',rows)
    write_json(REPORT/'real_profiles.json',profiles)
    write_json(REPORT/'real_loho_folds.json',foldrows)
    csv_write(OUT/'real_predictions.csv',predictions)
    summary=[]
    for gas in GASES:
        for family in ('background','zero','fixed','dynamic'):
            for degree in (2,1):
                part=[r for r in foldrows if r.get('family')==family and r.get('degree')==degree and r['gas']==gas]
                summary.append({'gas':gas,'family':family,'degree':degree,'heats':len(part),
                                'macro_mae':float(np.mean([r['mae'] for r in part])) if part else None,
                                'macro_rmse':float(np.mean([r['rmse'] for r in part])) if part else None})
    write_json(REPORT/'real_summary.json',{'scores':summary,'no_physical_transport_claim':True})
    log('第五轮按E1合格分支开展真实条件辨识与固定结构留一炉验证，测试烟气只评分；不合格气体/炉次保留明确未运行状态，条件辨识与跨炉指标分表，未将结构递减当数据证据。')
    return {'scores':summary}
