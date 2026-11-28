"""Controlled experiments with separate development/confirmation realizations."""

from types import SimpleNamespace
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter
from .core import ContinuousSignal, process, detect, finite_number
from .delay import score_curve, peaks


def synthetic(seed, scenario, duration_s=900):
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration_s+0.25, 0.5)
    noise = gaussian_filter1d(rng.normal(size=len(t)), 10)
    noise = noise / noise.std()
    q = 5 + 0.5*noise + 0.8*np.sin(t/17) + 0.4*np.sin(t/6)
    tau = np.full(len(t), 20.)
    if scenario == "zero_delay":
        tau[:] = 0
    elif scenario == "negative_response":
        tau[:] = 30
    elif scenario == "variable_delay":
        # Smooth variation guarantees that the generation map is one-to-one.
        q = 5 + 0.7*np.sin(t/55) + 0.25*np.sin(t/19)
        tau = 35 - 3*q
    s = t + tau
    assert np.all(np.diff(s) > 0)
    y = np.interp(t, s, q, left=q[0], right=q[-1])
    if scenario == "negative_response":
        y = 12-y
    if scenario == "smoothed_response":
        y = lfilter([1-np.exp(-0.5/5)], [1, -np.exp(-0.5/5)], y-y[0])+y[0]
    y = 2*y + 0.08*rng.normal(size=len(t))
    if scenario == "independent":
        y = 10 + gaussian_filter1d(rng.normal(size=len(t)), 12)*8
    elif scenario == "shared_trend":
        q = 3 + 0.004*t + 0.02*rng.normal(size=len(t))
        y = 8 + 0.01*t + gaussian_filter1d(rng.normal(size=len(t)), 10)*0.5
    elif scenario == "leading_response":
        y = 2*np.interp(t+20, t, q)
    elif scenario == "stage_confounding":
        q = np.where(t < duration_s/2, 4., 7.) + 0.04*rng.normal(size=len(t))
        y = np.where(t < duration_s/2, 8., 14.) + gaussian_filter1d(rng.normal(size=len(t)), 12)
    elif scenario == "all_zero":
        y[:] = 0
    oxygen = np.r_[0, np.cumsum((q[1:]+q[:-1])*0.25)]
    if scenario == "repeated_readings":
        hold = (np.arange(len(t))//3)*3
        oxygen = np.round(oxygen[hold], 1)
        y = y[hold]
    heat = SimpleNamespace(heat_id=f"synthetic_{scenario}_{seed}", time_s=t,
                           sequence=np.arange(1,len(t)+1), process=np.column_stack([oxygen, y, y]))
    return heat, q, tau


NULLS = ("independent", "shared_trend", "leading_response", "stage_confounding", "all_zero")
POSITIVES = ("zero_delay", "fixed_delay", "negative_response", "variable_delay", "smoothed_response", "repeated_readings")


def calibration(cfg):
    # Family maxima include all enumerated windows, signs, lags and null types
    # within each independent development seed. Only five seed families exist:
    # this is an empirical safety gate, not a claim of a calibrated formal p value.
    scores = {str(w): [] for w in cfg["windows_s"]}
    flow_errors = {str(h): [] for h in cfg["flow_spans_s"]}
    for seed in cfg["development_seeds"]:
        family = {str(w): [] for w in cfg["windows_s"]}
        for scenario in NULLS:
            heat, _, _ = synthetic(seed, scenario)
            p = process(heat, cfg["cleaning"], 8)
            for w in cfg["windows_s"]:
                n, lag = int(w/0.5)+1, int(cfg["delay_max_s"]/0.5)
                for start in range(16, len(p.time)-n-lag, n):
                    curve, _, _ = score_curve(p.q_offline, p.clean[:,1], np.arange(start,start+n), lag)
                    if np.isfinite(curve).any():
                        family[str(w)].append(float(np.nanmax(np.abs(curve))))
        for w in scores:
            scores[w].append(max(family[w]) if family[w] else 1.)
        heat, qtrue, _ = synthetic(seed, "repeated_readings")
        for h in cfg["flow_spans_s"]:
            p = process(heat, cfg["cleaning"], h)
            good = np.isfinite(p.q_offline)
            flow_errors[str(h)].append(float(np.sqrt(np.mean((p.q_offline[good]-qtrue[good])**2))))
    thresholds = {w: min(0.999999, max(cfg["min_correlation"], max(values)+0.005)) for w,values in scores.items()}
    span = min(flow_errors, key=lambda h: np.mean(flow_errors[h]))
    return {"thresholds": thresholds, "null_seed_family_maxima": scores,
            "scope": "empirical family gate from 5 synthetic development families; not a real-data p value",
            "flow_rmse_m3_s": flow_errors, "selected_display_span_s": float(span)}


def synthetic_validation(cfg, seeds, thresholds, span):
    rows = []
    for seed in seeds:
        for scenario in (*POSITIVES, *NULLS):
            heat, qtrue, truth = synthetic(seed, scenario)
            p = process(heat, cfg["cleaning"], span)
            for w in cfg["windows_s"]:
                n, lag = int(w/0.5)+1, int(cfg["delay_max_s"]/0.5)
                # Nonoverlapping input windows; response support still extends.
                for start in range(16, len(p.time)-n-lag, n):
                    ix = np.arange(start,start+n)
                    curve, valid, missing = score_curve(p.q_offline, p.clean[:,1], ix, lag)
                    expected = float(np.median(truth[ix])) if scenario in POSITIVES else None
                    selected = max(peaks(curve,cfg,thresholds[str(w)]), key=lambda r:r.get("peak_score",-2))
                    status = missing or selected["status"]
                    # Zero lag is permitted only as a controlled truth check. On
                    # real data a search boundary remains unresolved.
                    if scenario == "zero_delay" and selected.get("tau_s") == 0 and selected.get("peak_score",0) >= thresholds[str(w)]:
                        status = "zero_boundary_supported_by_known_truth"
                    good = status in ("candidate", "zero_boundary_supported_by_known_truth")
                    estimate = selected.get("tau_s")
                    rows.append({"seed": seed, "scenario": scenario, "window_s": w,
                                 "start_s": float(p.time[start]), "valid_n": valid, "status": status,
                                 "accepted": good, "true_delay_median_s": expected,
                                 "estimated_delay_s": estimate, "sign": selected["sign"],
                                 "peak_score": selected.get("peak_score"),
                                 "abs_error_s": abs(estimate-expected) if good and expected is not None else None,
                                 "peak_interval_contains_truth": bool(selected.get("peak_interval_low_s",np.inf) <= expected <= selected.get("peak_interval_high_s",-np.inf)) if expected is not None else None,
                                 "interval_type": "peak_support_not_CI",
                                 "generation_map_strictly_increasing": True})
    return rows


def reconstruction_experiments(heats, cfg, seeds):
    """Hide first, then detect/interpolate. Even/odd grids separate target sets."""
    rows, positions = [], []
    phase_offset = 0 if seeds[0] < 2300 else 1
    for hi, heat in enumerate(heats):
        for seed in seeds:
            rng = np.random.default_rng(seed+hi*100)
            for k, channel in enumerate(("oxygen_m3", "CO2", "CO")):
                x, t = heat.process[:,k], heat.time_s
                pool = np.arange(20+phase_offset*20, len(t)-20, 80)
                if not len(pool):
                    continue
                start = int(rng.choice(pool))
                for shape, indices in (("single",[start]), ("short_gap",list(range(start,start+3))),
                                       ("long_gap",list(range(start,start+12))),
                                       ("boundary",[phase_offset]),
                                       ("turn",[int(pool[np.argmax(np.abs(np.gradient(x))[pool])])])):
                    # Boundary phases have disjoint endpoints (first vs last).
                    if shape == "boundary":
                        indices = [0] if phase_offset == 0 else [len(t)-1]
                    hidden = x.copy()
                    hidden[indices] = np.nan
                    _, bad = detect(t,hidden,cfg["cleaning"],cumulative=k == 0)
                    valid = np.flatnonzero(~bad & np.isfinite(hidden))
                    xp, yp = t[valid], hidden[valid]
                    targets = t[indices]
                    for method in ("linear","pchip"):
                        if method == "pchip":
                            signal = ContinuousSignal(t,hidden,bad,cfg["cleaning"]["max_gap_s"],cumulative=k==0)
                            prediction = signal(targets)
                        else:
                            prediction = np.interp(targets,xp,yp,left=np.nan,right=np.nan)
                            left = np.searchsorted(xp,targets,side="right")-1
                            right = left+1
                            for z, (a,b) in enumerate(zip(left,right)):
                                if a<0 or b>=len(xp) or xp[b]-xp[a]>cfg["cleaning"]["max_gap_s"]:
                                    prediction[z] = np.nan
                        good = np.isfinite(prediction)
                        error = prediction[good]-x[indices][good]
                        rows.append({"heat_id":heat.heat_id,"seed":seed,"channel":channel,"shape":shape,
                                     "method":method,"start_index":min(indices),"end_index":max(indices),
                                     "hidden_n":len(indices),"coverage":float(good.mean()),
                                     "mae":float(np.mean(np.abs(error))) if len(error) else None,
                                     "rmse":float(np.sqrt(np.mean(error**2))) if len(error) else None,
                                     "peak_amplitude_error":float(abs(np.max(prediction[good])-np.max(x[indices][good]))) if len(error) else None,
                                     "turn_time_error_s":float(abs(targets[good][np.argmax(prediction[good])]-targets[good][np.argmax(x[indices][good])] )) if len(error) else None})
                    positions.extend((heat.heat_id,k,int(i)) for i in indices)
    return rows, sorted(set(positions))


def injection_experiments(cfg, seeds):
    rows=[]
    t=np.arange(0,100,0.5)
    for seed in seeds:
        rng=np.random.default_rng(seed)
        base=10+0.1*np.sin(t/4)
        for kind in ("spike","short_block","step","plateau","rollback"):
            x=base.copy()
            truth=np.zeros(len(t),bool)
            if kind=="spike":
                indices=rng.choice(np.arange(20,len(t)-20,10),3,replace=False)
                x[indices]+=20; truth[indices]=True
            elif kind=="short_block":
                x[80:83]+=20; truth[80:83]=True
            elif kind=="step":
                x[100:]+=4
            elif kind=="plateau":
                x[70:130]=10
            elif kind=="rollback":
                x=4*t; x[100:]-=30
            _,bad=detect(t,x,cfg["cleaning"],cumulative=kind=="rollback")
            refused=False
            try:
                ContinuousSignal(t,x,bad,2,cumulative=kind=="rollback")
            except ValueError:
                refused=True
            tp=int((bad & truth).sum()); fp=int((bad & ~truth).sum())
            rows.append({"seed":seed,"kind":kind,"tp":tp,"fp":fp,"truth_n":int(truth.sum()),
                         "precision":tp/(tp+fp) if tp+fp else None,
                         "recall":tp/truth.sum() if truth.any() else None,
                         "false_repair_rate":fp/max(1,(~truth).sum()),"rollback_refused":refused})
    return rows


def unit_checks(cfg):
    t=np.arange(0,2.01,0.5)
    qsig=ContinuousSignal(t,4*t,np.zeros(len(t),bool),2,cumulative=True)
    gas=ContinuousSignal(t,np.full(len(t),3.),np.zeros(len(t),bool),2)
    checks={"oxygen_2m3_per_half_second_gives_4m3_s": bool(np.allclose(qsig(t,1),4)),
            "gas_3m3_s_for_2s_gives_6m3": bool(np.isclose(gas.integral(np.array([2.]))[0],6)),
            "no_extrapolation":bool(np.isnan(gas(np.array([-0.1,2.1]))).all())}
    assert all(checks.values()),checks
    return checks
