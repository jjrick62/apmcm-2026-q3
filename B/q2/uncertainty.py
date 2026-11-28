"""Block-internal resampling; no fabricated cross-seam input/output pairs."""

import numpy as np
from .delay import score_curve


def block_stability(p,cfg):
    result=[]
    lag=int(cfg["delay_max_s"]/0.5)
    margin=int(p.span_s/0.5)
    rng=np.random.default_rng(cfg["seed"])
    for length_s in (120,240,480):
        length=int(length_s/0.5)
        for k,gas in enumerate(("CO2","CO")):
            curves=[]
            source_blocks=[]
            for a in range(0,len(p.time)-length+1,length):
                # Complete lag and preprocessing support stays inside this block.
                indices=np.arange(a+margin,a+length-lag-margin)
                if len(indices)<8:
                    continue
                curve,_,reason=score_curve(p.q_offline,p.clean[:,k+1],indices,lag,cfg["min_support"])
                if reason is None and np.isfinite(curve).all():
                    curves.append(curve)
                    source_blocks.append([float(p.time[a]),float(p.time[a+length-1])])
            for sign in (1,-1):
                base={"heat_id":p.heat_id,"gas":gas,"sign":sign,"block_length_s":length_s,
                      "source_blocks":source_blocks,"block_count":len(curves),
                      "repetitions":cfg["bootstrap_repetitions"],"seed":cfg["seed"],
                      "statistic":"argmax of average within-block detrended signed correlations",
                      "interval_type":"conditional_block_resampling_percentiles_not_transport_CI",
                      "cross_seam_pairs":0}
                if len(curves)<4:
                    result.append(base|{"status":"insufficient_blocks","low_s":None,"high_s":None})
                    continue
                curves=np.asarray(curves)
                estimates=[]
                for _ in range(cfg["bootstrap_repetitions"]):
                    selected=rng.integers(0,len(curves),len(curves))
                    estimates.append(float(np.argmax(sign*curves[selected].mean(axis=0)))*0.5)
                low,high=np.percentile(estimates,[2.5,97.5])
                result.append(base|{"status":"conditional_stability_only","low_s":float(low),"high_s":float(high),
                                    "median_s":float(np.median(estimates)),
                                    "boundary_fraction":float(np.mean(np.isin(estimates,[0,cfg["delay_max_s"]]))),
                                    "stationarity_verified":False})
    return result
