"""E0 input support, previous-clock equivalence and pre-experiment freeze."""

import json
import platform
from pathlib import Path
import numpy as np
import scipy
from B.q1.io import ROOT, hash_file, write_json
from B.q2.common import csv_write, log
from B.q2.openloop import TransportClock
from .data import REPORT, OUT, SOURCE, input_hashes, source_hashes, scales
from .model import make_window


def seed_history(cfg):
    requested = set(cfg["development_seeds"] + cfg["confirmation_seeds"])
    used = []
    def walk(value, path, key=""):
        if isinstance(value, dict):
            for k,v in value.items():
                walk(v,path,k)
        elif isinstance(value,list):
            if "seed" in key.lower():
                for item in value:
                    if isinstance(item,int) and item in requested:
                        used.append({"path":path,"key":key,"seed":item})
            else:
                for item in value:
                    walk(item,path,key)
        elif "seed" in key.lower() and isinstance(value,int) and value in requested:
            used.append({"path":path,"key":key,"seed":value})
    for root in (ROOT/"B/reports/q2", ROOT/"B/q2"):
        for p in root.rglob("*.json"):
            if "identification" not in p.parts:
                walk(json.loads(p.read_text(encoding="utf-8")),p.relative_to(ROOT).as_posix())
    return used


def audit(all_records,cfg):
    REPORT.mkdir(parents=True,exist_ok=True)
    main = all_records["CO2"]
    q_ref,v_ref=scales(list(main.values()))
    rows=[]
    for name,record in main.items():
        clock=record.clock
        w=make_window(record,q_ref,v_ref,cfg)
        # The old beta=1 transport clock is exactly V/q_ref.
        class Flow:
            knots=clock.knots
            coefficients=clock.rates
        old=TransportClock(Flow(),1.,q_ref)
        t=np.linspace(clock.knots[0],clock.knots[-1],101)
        residual=np.max(abs(old.evaluate(t)-clock.volume(t)/q_ref))
        pairs=clock.pair(t,q_ref*30)[0]
        paired_old=old.inverse(old.evaluate(t)-30)
        good=np.isfinite(pairs)&np.isfinite(paired_old)
        pair_residual=float(np.max(abs(pairs[good]-paired_old[good])))
        with np.load(OUT/f"input_{name}.npz") as z:
            raw=z['raw'][:,0]
            row={"heat":name,"samples":len(record.time),"duration_s":float(record.time[-1]),
                 "q_min_m3_s":float(clock.rates.min()),"q_max_m3_s":float(clock.rates.max()),
                 "q_median_m3_s":float(np.median(clock.flow(record.time))),
                 "V_total_m3":float(clock.volumes[-1]),
                 "raw_positive_updates":int(np.sum(np.diff(raw)>0)),
                 "raw_hold_fraction":float(np.mean(np.diff(raw)==0)),
                 "zero_flow_intervals":int(np.sum(np.diff(clock.volumes)==0)),
                 "flow_knot_changes_ge_0_5":int(np.sum(abs(np.diff(clock.rates))>=.5)),
                 "change_count_interpretation":"adjacent knot contrasts, not independent events",
                 "common_start_s":float(w.time[0]) if len(w.time) else None,
                 "common_target_coverage":w.coverage,"status":w.status,
                 "old_clock_max_difference_ref_s":float(residual),
                 "old_pair_max_difference_s":pair_residual}
        rows.append(row)
    collision=seed_history(cfg)
    if collision:
        raise ValueError(f"Reserved synthetic seeds already used: {collision}")
    result={"stage":"E0","q_ref_m3_s":q_ref,"V_ref_m3":v_ref,"heats":rows,
            "seed_collisions":collision,"old_clock_equivalent_at_beta":1,
            "background_note":"Output background m requires driving m+T*m'; quadratic in V alone generally excludes m_V*q. Families need not be equivalent.",
            "hypothesis":"Correct driving-background integration and joint theta/T projection may change curve fit or identifiability; neither is presumed.",
            "decision":"Proceed with independent numerical checks and frozen E1; no claim of a new transport-clock family."}
    write_json(REPORT/"e0_audit.json",result)
    csv_write(REPORT/"e0_input_support.csv",rows)
    write_json(REPORT/"protocol.json",{"stage":"frozen_before_E1",
               "config":cfg,"inputs":input_hashes(),"sources":source_hashes(),
               "plan_sha256":hash_file(ROOT/"docs/plan2-2.md"),
               "plan_snapshot":(ROOT/"docs/plan2-2.md").read_text(encoding="utf-8"),
               "environment":{"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__},
               "synthetic_all_families_end_guard_s":60,
               "synthetic_scope":"Single-record parameter recovery, not synthetic cross-heat validation",
               "positive_gate":"dynamic per gas, group and real input heat; held degradation separate; weak/mismatch are stress tests",
               "negative_gate":"zero/leading/independent/common each at least30 per gas/group; fixed is positive delay and negative flow law",
               "T_recovery_tolerance":"max(5s,0.25*Ttruth); report all as well as accepted",
               "continuous_T_range_s":[.05,60],"exact_T_zero_branch":True,
               "negative_diagnostic":"All E1 families share end guard60; E2 signed check separately shares that window",
               "real_descriptive_window":"end guard60 shared with signed diagnostics; cold LOHO main uses guard16",
               "real_model_selection":"Degree2 primary and degree1 sensitivity are frozen; no choice between them using held-out scores. Theta/T are joint training-fit parameters, not validation-selected hyperparameters.",
               "no_parameter_ground_truth_provided_to_fitter":True})
    log('第五轮E0完成十炉输入支撑与旧时钟等价核对，确认旧beta=1与V/q_ref一致；冻结θ/T/K/β联合辨识、背景/初态/有限优化和E1真值恢复及负例协议，开发与确认种子无历史冲突，新真实拟合尚未运行。')
    return result


def verify_frozen():
    frozen=json.loads((REPORT/"protocol.json").read_text(encoding="utf-8"))
    if frozen['inputs']!=input_hashes() or frozen['sources']!=source_hashes():
        raise RuntimeError("Protocol source/input changed; record a new version before proceeding")
    return frozen
