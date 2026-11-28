"""Frozen controlled confirmation and genuinely nested leave-one-heat-out scoring.

Prediction-optimal fixed lag is a consistency baseline, not an observed physical
delay. Flow-delay fitting is gated by independently interpretable local evidence.
"""

import json
from collections import Counter
from pathlib import Path
import numpy as np
from .common import (OUT, REPORT, config, heats, manifest, code_hashes,
                     csv_write, write_json, log)
from .core import process
from .delay import scan
from .experiments import (calibration, synthetic_validation, reconstruction_experiments,
                          injection_experiments, unit_checks)


def summary_synthetic(rows):
    result={}
    for scenario in sorted({r["scenario"] for r in rows}):
        records=[r for r in rows if r["scenario"]==scenario]
        errors=[r["abs_error_s"] for r in records if r["abs_error_s"] is not None]
        result[scenario]={"n":len(records),"accepted":sum(r["accepted"] for r in records),
                          "acceptance_rate":float(np.mean([r["accepted"] for r in records])),
                          "accepted_delay_mae_s":float(np.mean(errors)) if errors else None,
                          "interval_note":"peak support only, no confidence-interval coverage claim"}
    return result


def evidence_gate(processed, cfg, calibrated):
    rows=[]
    for p in processed:
        r,_=scan(p,cfg,thresholds=calibrated["thresholds"])
        rows.extend(r)
    eligible=[r for r in rows if r["eligible_for_flow_model"]]
    source_heats=sorted({r["heat_id"] for r in eligible})
    # Empirical thresholds alone do not establish real-data significance. All
    # accepted real candidates must also have both-sign ambiguity resolved.
    ambiguous=set()
    for r in eligible:
        key=(r["heat_id"],r["gas"],r["window_s"],r["start_s"])
        if sum(v["status"]=="candidate" for v in rows if (v["heat_id"],v["gas"],v["window_s"],v["start_s"])==key)>1:
            ambiguous.add(key)
    eligible=[r for r in eligible if (r["heat_id"],r["gas"],r["window_s"],r["start_s"]) not in ambiguous]
    source_heats=sorted({r["heat_id"] for r in eligible})
    enough=len(source_heats)>=cfg["min_model_heats"]
    return rows,{"eligible_windows":len(eligible),"eligible_heats":source_heats,
                 "minimum_heats":cfg["min_model_heats"],"support_met":enough,
                 "flow_model_status":"requires_additional_stationarity_and_surrogate_review" if enough else "not_identifiable_stop_complex_fitting",
                 "reason":"Require narrow, unambiguous, event-supported local peaks and at least three heats; synthetic-only calibration does not give real-data p values."}


def _pairs(p, mode, gas_k, tau):
    """Same target s for EVERY method; predeclared common 68s edge guard."""
    step=0.5
    guard=int(68/step)
    target=np.arange(guard,len(p.time)-16)
    ix=target-int(round(tau/step))
    q=getattr(p,"q_"+mode)[ix]
    y=p.raw[target,gas_k+1]
    good=np.isfinite(q)&np.isfinite(y)&~p.influence[target,gas_k+1]
    if np.ptp(p.raw[:,gas_k+1])<1e-10:
        good[:]=False
    return q[good],y[good],target[good],len(target)


def _fit(pairs):
    valid=[(x,y) for x,y,*_ in pairs if len(x)]
    if not valid:
        return None
    # Each heat contributes total weight one, independently of its length.
    mx=np.mean([np.mean(x) for x,y in valid]); my=np.mean([np.mean(y) for x,y in valid])
    xx=np.mean([np.mean(x*x) for x,y in valid])-mx*mx
    xy=np.mean([np.mean(x*y) for x,y in valid])-mx*my
    b=xy/xx if xx>1e-12 else 0.
    return float(my-b*mx),float(b)


def nested_evaluation(all_heats,cfg):
    prepared={h:[process(heat,cfg["cleaning"],h) for heat in all_heats] for h in cfg["flow_spans_s"]}
    lag_grid=list(range(0,61,10))
    cache={}
    for span in cfg["flow_spans_s"]:
        for mode in ("offline","causal"):
            for gas_k in (0,1):
                for lag in lag_grid:
                    cache[(span,mode,gas_k,lag)]=[_pairs(p,mode,gas_k,lag) for p in prepared[span]]
    rows,folds,predictions=[],[],[]
    for test_index,test in enumerate(all_heats):
        train=[i for i in range(10) if i!=test_index]
        fold={"fold_id":test.heat_id,"test_heat_id":test.heat_id,
              "train_heat_ids":[all_heats[i].heat_id for i in train],"selections":[],
              "target_grid":"s=68,68.5,...,record_end-8 seconds; raw trusted gas labels",
              "delay_interpretation":"prediction_optimal_grid_lag_not_physical_delay_truth",
              "cleaning":"predeclared fixed per-heat offline rule; no learned preprocessing parameters",
              "flow_models":"inapplicable unless local evidence gate passes"}
        for mode in ("offline","causal"):
            for gas_k,gas in enumerate(("CO2","CO")):
                candidates=[]
                for span in cfg["flow_spans_s"]:
                    for lag in lag_grid:
                        data=cache[(span,mode,gas_k,lag)]
                        inner=[]
                        for val_index in train:
                            if not len(data[val_index][0]):
                                continue
                            inner_train=[i for i in train if i!=val_index]
                            fit=_fit([data[i] for i in inner_train])
                            if fit:
                                x,y,*_=data[val_index]
                                inner.append(float(np.mean(np.abs(fit[0]+fit[1]*x-y))))
                        candidates.append({"span_s":span,"lag_s":lag,"mae":float(np.mean(inner)) if inner else float("inf"),
                                           "inner_valid_heats":len(inner)})
                chosen=min(candidates,key=lambda r:(r["mae"],r["lag_s"],r["span_s"]))
                fold["selections"].append({"mode":mode,"gas":gas,"selected":chosen,
                                           "inner_candidates":candidates})
                span=chosen["span_s"]
                supports={}
                for method,lag in (("unaligned",0),("predictive_fixed",chosen["lag_s"])):
                    data=cache[(span,mode,gas_k,lag)]
                    fit=_fit([data[i] for i in train])
                    x,y,target,denom=data[test_index]
                    supports[method]=set(target.tolist())
                    errors=fit[0]+fit[1]*x-y
                    rows.append({"fold_id":test.heat_id,"heat_id":test.heat_id,"gas":gas,"mode":mode,
                                 "method":method,"span_s":span,"prediction_lag_s":lag,
                                 "status":"unverifiable_all_zero" if not len(x) else "scored",
                                 "mae_m3_s":float(np.mean(np.abs(errors))) if len(x) else None,
                                 "rmse_m3_s":float(np.sqrt(np.mean(errors**2))) if len(x) else None,
                                 "n":len(x),"target_grid_n":denom,"coverage":len(x)/max(1,denom),
                                 "record_coverage":len(x)/len(test.time_s),
                                 "intercept":fit[0],"slope":fit[1],"train_heats_with_valid_gas":sum(bool(len(data[i][0])) for i in train),
                                 "label_source":"raw_trusted_original_measurement",
                                 "physical_delay_mae_s":None})
                    # Every evaluated target is auditable, including causal availability.
                    for xi,yi,s_index in zip(x,y,target):
                        s=float(test.time_s[s_index]); t=s-lag
                        predictions.append({"fold_id":test.heat_id,"gas":gas,"mode":mode,"method":method,
                                            "s_s":s,"t_s":t,"flow_m3_s":float(xi),"observed_m3_s":float(yi),
                                            "predicted_m3_s":float(fit[0]+fit[1]*xi),"span_s":span,
                                            "history_start_s":t-span if mode=="causal" else t-span/2,
                                            "available_at_s":t if mode=="causal" else t+span/2,
                                            "prediction_lag_s":lag})
                assert supports["unaligned"]==supports["predictive_fixed"]
                for method in ("flow_unconstrained","flow_nonincreasing"):
                    rows.append({"fold_id":test.heat_id,"heat_id":test.heat_id,"gas":gas,"mode":mode,
                                 "method":method,"status":"inapplicable_insufficient_delay_evidence",
                                 "mae_m3_s":None,"rmse_m3_s":None,"n":0,"coverage":0,
                                 "prediction_lag_s":None})
        folds.append(fold)
        print(f"nested fold {test.heat_id}: completed",flush=True)
    return rows,folds,predictions


def develop():
    cfg=config(); all_heats=heats()
    calibrated=calibration(cfg)
    synthetic_rows=synthetic_validation(cfg,cfg["development_seeds"],calibrated["thresholds"],calibrated["selected_display_span_s"])
    reconstruction,positions=reconstruction_experiments(all_heats,cfg,cfg["development_seeds"])
    injections=injection_experiments(cfg,cfg["development_seeds"])
    p=[process(h,cfg["cleaning"],calibrated["selected_display_span_s"]) for h in all_heats]
    local,gate=evidence_gate(p,cfg,calibrated)
    # This execution follows the conservative branch. Do not silently pretend
    # that the optional flow-model path was implemented if its gate changes.
    if gate["support_met"]:
        raise RuntimeError("New identifiable flow evidence requires implementing and reviewing the optional flow-model branch")
    rows,folds,predictions=nested_evaluation(all_heats,cfg)
    csv_write(OUT/"validation/development_synthetic.csv",synthetic_rows)
    csv_write(OUT/"validation/development_reconstruction.csv",reconstruction)
    csv_write(OUT/"validation/development_injection.csv",injections)
    csv_write(OUT/"delay/development_windows.csv",local)
    csv_write(REPORT/"development_per_heat.csv",rows)
    csv_write(OUT/"validation/development_predictions.csv",predictions)
    frozen={"phase":"development_frozen","manifest":manifest(".venv/Scripts/python.exe -m B.q2 validate --phase development --split leave-one-heat-out"),
            "calibration":calibrated,"evidence_gate":gate,"folds":folds,
            "development_positions":positions,"synthetic_summary":summary_synthetic(synthetic_rows),
            "unit_checks":unit_checks(cfg),"config":cfg,
            "split_note":"Outer tests do not select lag or span; inner leave-one-heat-out refits equal-heat affine response. No-delay physical truth is unavailable."}
    write_json(OUT/"validation/folds.json",frozen)
    write_json(REPORT/"development_protocol.json",frozen)
    full={"manifest":frozen["manifest"],"calibration":calibrated,"config":cfg,"evidence_gate":gate,
          "folds_manifest":"B/output/q2/validation/folds.json"}
    write_json(OUT/"validation/full_fit_config.json",full)
    log(f"Q2-P4/P5：完成合成开发及十折嵌套预测一致性基线，局部证据门控仅 {gate['eligible_windows']} 窗、{len(gate['eligible_heats'])} 炉满足条件，流量相关时延不进入拟合，配置和逐折选择已冻结。")
    print("development frozen",calibrated,gate,flush=True)


def confirm(path):
    frozen=json.loads(Path(path).read_text(encoding="utf-8"))
    if frozen["manifest"]["code_sha256"] != code_hashes():
        raise RuntimeError("Code/config hash differs from frozen development; confirmation refused")
    cfg=frozen["config"]; all_heats=heats()
    if frozen["manifest"]["inputs"] != manifest("check")["inputs"]:
        raise RuntimeError("Input hash changed")
    calibrated=frozen["calibration"]
    synthetic_rows=synthetic_validation(cfg,cfg["confirmation_seeds"],calibrated["thresholds"],calibrated["selected_display_span_s"])
    reconstruction,positions=reconstruction_experiments(all_heats,cfg,cfg["confirmation_seeds"])
    overlap=set(map(tuple,positions)) & set(map(tuple,frozen["development_positions"]))
    assert not overlap, f"Hidden target reuse: {len(overlap)}"
    injections=injection_experiments(cfg,cfg["confirmation_seeds"])
    # Reproduce, not retune: real ten heats are unchanged; this is NOT a new
    # independent real-world confirmation dataset.
    rows,folds,predictions=nested_evaluation(all_heats,cfg)
    assert folds==frozen["folds"],"Frozen fold choices not reproduced"
    csv_write(OUT/"validation/confirmation_synthetic.csv",synthetic_rows)
    csv_write(OUT/"validation/confirmation_reconstruction.csv",reconstruction)
    csv_write(OUT/"validation/confirmation_injection.csv",injections)
    csv_write(OUT/"validation/predictions.csv",predictions)
    csv_write(REPORT/"per_heat_metrics.csv",rows)
    csv_write(REPORT/"reconstruction.csv",reconstruction)
    csv_write(REPORT/"injection.csv",injections)
    write_json(REPORT/"confirmation.json",{
        "manifest":manifest(".venv/Scripts/python.exe -m B.q2 validate --phase confirmation --manifest B/output/q2/validation/folds.json"),
        "unit_checks":unit_checks(cfg),"synthetic_summary":summary_synthetic(synthetic_rows),
        "hidden_target_overlap":len(overlap),"confirmation_positions":positions,
        "fold_choices_reproduced":True,"evidence_gate":frozen["evidence_gate"],
        "independence_limit":"New controlled realizations and hidden cells, but the same ten heats; real LOHO is reproduced, not a new independent external validation."})
    log("Q2-P6：用 2301–2305 新种子完成合成、遮盖与注入确认，开发/确认隐藏目标零重叠且十折冻结选择复现，逐炉固定目标误差、覆盖率及因果 available_at 已保存，更正版数据参与汇总。")
    print("confirmation complete; independent controlled targets, reproduced real LOHO",flush=True)
