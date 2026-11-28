"""Full offline artifacts, numerical reproduction and a single review entry."""

import csv
import json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.signal import detrend
from scipy.integrate import cumulative_trapezoid
from .common import (OUT,REPORT,config,heats,manifest,code_hashes,csv_write,write_json,log)
from .core import process,correlation,finite_number,ContinuousSignal
from .delay import scan,whole_heat
from .uncertainty import block_stability
from . import plotting


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def numerical_checks(p):
    rows=[]
    for k,sig in enumerate(p.signals):
        # Independent two-point Gaussian quadrature integrates cubic PCHIP
        # exactly, without using its antiderivative implementation.
        total=0.;analytic=0.;minimum=float("inf")
        for start,end,pp in sig.segments:
            a,b=pp.x[:-1],pp.x[1:]
            mid=(a+b)/2;half=(b-a)/2
            nodes=np.array([mid-half/np.sqrt(3),mid+half/np.sqrt(3)])
            if k==0:
                total+=float(np.sum(half*(pp(nodes,nu=1).sum(axis=0))))
                analytic+=float(pp(end)-pp(start))
                minimum=min(minimum,float(np.min(pp(np.linspace(start,end,4*len(a)+1),nu=1))))
            else:
                total+=float(np.sum(half*pp(nodes).sum(axis=0)))
                analytic+=float(pp.integrate(start,end))
                minimum=min(minimum,float(np.min(pp(np.linspace(start,end,4*len(a)+1)))))
        passed=bool(np.isclose(total,analytic,atol=1e-7,rtol=1e-8) and minimum>=-1e-10)
        row={"heat_id":p.heat_id,"channel":("oxygen","CO2","CO")[k],
             "analytic_integral_or_deltaQ_m3":analytic,"gauss_quadrature_m3":total,
             "absolute_difference_m3":abs(total-analytic),"dense_min_flow_m3_s":minimum,"passed":passed}
        if k:
            trap=float(np.trapezoid(p.clean[:,k],p.time))
            row.update(raw_grid_trapezoid_m3=trap,trapezoid_minus_analytic_m3=trap-analytic)
        rows.append(row)
    assert all(r["passed"] for r in rows),rows
    return rows


def relation_rows(p):
    result=[]
    n=len(p.time); deltaq=p.clean[:,0]-p.clean[0,0]
    for stage,mask in (("all",np.ones(n,bool)),("early",p.time/p.time[-1]<1/3),
                       ("middle",(p.time/p.time[-1]>=1/3)&(p.time/p.time[-1]<2/3)),
                       ("late",p.time/p.time[-1]>=2/3)):
        for k,gas in enumerate(("CO2","CO")):
            g=p.clean[:,k+1];e=p.emissions[:,k]
            ratio=np.full(n,np.nan)
            h=16;dq=p.clean[h:,0]-p.clean[:-h,0];de=e[h:]-e[:-h]
            np.divide(de,dq,out=ratio[h:],where=np.isfinite(dq)&(dq>0.01))
            good=mask&np.isfinite(ratio)
            raw_valid=mask&np.isfinite(p.q_offline)&np.isfinite(g)
            dtcorr=None
            if raw_valid.sum()>8:
                dx=detrend(p.q_offline[raw_valid]);dy=detrend(g[raw_valid])
                if np.std(dx)>1e-9 and np.std(dy)>1e-9:
                    dtcorr=float(np.corrcoef(dx,dy)[0,1])
            result.append({"heat_id":p.heat_id,"gas":gas,"stage":stage,
                           "stage_definition":"fixed record-time thirds, not inferred physical phases",
                           "rho_deltaQ_g":correlation(deltaq[mask],g[mask]),
                           "rho_deltaQ_E":correlation(deltaq[mask],e[mask]),
                           "rho_8s_deltaQ_deltaE":correlation(dq[mask[h:]],de[mask[h:]]),
                           "detrended_q_g_pearson":dtcorr,"valid_ratio_n":int(good.sum()),
                           "local_dE_dQ_median":float(np.median(ratio[good])) if good.any() else None,
                           "local_dE_dQ_p10":float(np.percentile(ratio[good],10)) if good.any() else None,
                           "local_dE_dQ_p90":float(np.percentile(ratio[good],90)) if good.any() else None,
                           "gas_status":"unverifiable_all_zero" if np.all(g==0) else "observed_variation"})
    return result


def run(frozen_path):
    frozen=json.loads(Path(frozen_path).read_text(encoding="utf-8"))
    if frozen["manifest"]["code_sha256"]!=code_hashes():
        raise RuntimeError("Frozen code/config hashes differ; run development again before full processing")
    cfg=frozen["config"];span=frozen["calibration"]["selected_display_span_s"]
    processed=[process(h,cfg["cleaning"],span) for h in heats()]
    local_rows,local_curves,full_rows,full_curves,checks,relations,stability,sensitivity,flow_stats=[],[],[],[],[],[],[],[],[]
    for p in processed:
        folder=OUT/"processed";folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/f"{p.heat_id}.npz",time_s=p.time,raw=p.raw,clean=p.clean,
                            candidates=p.candidates,bad=p.bad,repaired=p.repaired,influence=p.influence,
                            q_raw=p.q_raw,q_display=p.q_display,q_offline=p.q_offline,q_causal=p.q_causal,
                            causal_history_start_s=p.causal_start,available_at_s=p.time,emissions=p.emissions)
        write_json(folder/f"{p.heat_id}_metadata.json",{
            "heat_id":p.heat_id,"mode":"offline except q_causal","q_definition":{
                "q_raw":"backward increment / actual dt", "q_display":"analytic PCHIP Q derivative",
                "q_offline":f"[Q(t+{span/2:g})-Q(t-{span/2:g})]/{span:g}",
                "q_causal":f"[rawQ(t)-rawQ(t-{span:g})]/{span:g}; cold start unavailable"},
            "q_units":"m3/s","gas_units":"m3/s","Q_and_E_units":"m3",
            "cumulative_oxygen_start_m3":float(p.raw[0,0]),"emission_reference":"E(record start)=0",
            "gas_status":"source_all_zero_unverified" if np.all(p.raw[:,1:]==0) else "observed_variation",
            "span_s":span,"repairs":p.repairs,
            "continuous_query":"ContinuousSignal(time_s, raw[:,k], bad[:,k], max_gap_s=2, cumulative=(k==0)); no extrapolation",
            "available_at_s_scope":"available_at_s=time_s applies ONLY to q_causal; offline signals can use future observations"})
        csv_write(folder/f"{p.heat_id}.csv",[
            {"heat_id":p.heat_id,"time_s":float(t),"raw_Q_m3":float(p.raw[i,0]),"raw_CO2_m3_s":float(p.raw[i,1]),
             "raw_CO_m3_s":float(p.raw[i,2]),"Q_m3":finite_number(p.clean[i,0]),
             "q_PCHIP_m3_s":finite_number(p.q_display[i]),"q_centered_m3_s":finite_number(p.q_offline[i]),
             "q_causal_m3_s":finite_number(p.q_causal[i]),"causal_available_at_s":float(t),
             "causal_history_start_s":finite_number(p.causal_start[i]),
             "CO2_m3_s":finite_number(p.clean[i,1]),"CO_m3_s":finite_number(p.clean[i,2]),
             "E_CO2_m3":finite_number(p.emissions[i,0]),"E_CO_m3":finite_number(p.emissions[i,1]),
             "any_repair":bool(p.repaired[i].any()),"any_unavailable":bool((~np.isfinite(p.clean[i])).any())}
            for i,t in enumerate(p.time)])
        checks.extend(numerical_checks(p));relations.extend(relation_rows(p))
        rows,curves=scan(p,cfg,thresholds=frozen["calibration"]["thresholds"])
        offset=len(local_curves)
        for r in rows:
            r["curve_id"]+=offset
            r["inference_status"]="exploratory_no_real_data_p_value"
            r["formal_p_value"]=None
            r["null_limitation"]="local windows too short for distant cyclic shifts with full lag support; stationarity not established"
        local_rows.extend(rows);local_curves.extend(curves)
        rows,curves=whole_heat(p,cfg);full_rows.extend(rows);full_curves.append(curves)
        stability.extend(block_stability(p,cfg))
        for kind,max_s,exclude in (("raw",60,False),("offline",60,False),("causal",60,False),
                                   ("offline",120,False),("offline",60,True)):
            r,_=scan(p,cfg,q_kind=kind,max_s=max_s,thresholds=frozen["calibration"]["thresholds"],exclude_repairs=exclude)
            count=Counter(row["status"] for row in r)
            sensitivity.append({"heat_id":p.heat_id,"q_kind":kind,"search_max_s":max_s,"exclude_repair_influence":exclude,
                                "sign_window_records":len(r),"candidate_count":count.get("candidate",0),
                                "status_counts":dict(count),"scope":"extended search exploratory; 60s gate reused conservatively, not a new calibration"})
        for kind in ("raw","display","offline","causal"):
            x=getattr(p,"q_"+kind);good=np.isfinite(x)
            flow_stats.append({"heat_id":p.heat_id,"kind":kind,"span_s":0.5 if kind=="raw" else span if kind in ("offline","causal") else None,
                               "valid_fraction":float(good.mean()),"zero_fraction":float(np.mean(x[good]==0)),
                               "p50_m3_s":float(np.median(x[good])),"p99_m3_s":float(np.percentile(x[good],99)),"max_m3_s":float(np.max(x[good]))})
        plotting.six_panels(p);plotting.relationship(p)
        print(f"full run {p.heat_id}: curves, relations, delay and sensitivity saved",flush=True)
    csv_write(REPORT/"numerical_checks.csv",checks);csv_write(REPORT/"relationships.csv",relations)
    csv_write(REPORT/"flow_definitions.csv",flow_stats)
    csv_write(OUT/"delay/local_windows.csv",local_rows);csv_write(REPORT/"full_heat_delay.csv",full_rows)
    write_json(REPORT/"block_stability.json",stability);write_json(REPORT/"sensitivity.json",sensitivity)
    np.savez_compressed(OUT/"delay/score_curves.npz",local=np.asarray(local_curves),full=np.asarray(full_curves),lags_s=np.arange(121)*.5)
    # Training-only flow boundaries are descriptive support groups, not estimated
    # delay labels. Do not fill a missing tau with a group mean or zero.
    groups=[]
    for i,p in enumerate(processed):
        training=np.concatenate([other.q_offline[np.isfinite(other.q_offline)] for j,other in enumerate(processed) if j!=i])
        bounds=np.unique(np.quantile(training,[1/3,2/3]))
        for k,gas in enumerate(("CO2","CO")):
            relevant=[r for r in local_rows if r["heat_id"]==p.heat_id and r["gas"]==gas and r["sign"]==1 and r["representative_flow_m3_s"] is not None]
            for g in range(len(bounds)+1):
                rr=[r for r in relevant if np.searchsorted(bounds,r["representative_flow_m3_s"],side="right")==g]
                groups.append({"fold_id":p.heat_id,"heat_id":p.heat_id,"gas":gas,"flow_group":g,
                               "train_boundaries_m3_s":bounds.tolist(),"candidate_windows":len(rr),
                               "accepted_windows":sum(r["eligible_for_flow_model"] for r in rr),
                               "contributing_test_heats":1 if rr else 0,"delay_s":None,
                               "status":"unverifiable_all_zero" if np.all(p.raw[:,k+1]==0) else "insufficient_identifiable_delay_evidence"})
    write_json(REPORT/"flow_groups.json",groups)
    plotting.overview(processed);plotting.flow_figures(processed)
    plotting.delay_figures(processed,np.asarray(full_curves),cfg,local_rows,np.asarray(local_curves))
    write_json(OUT/"run.json",{"manifest":manifest(f".venv/Scripts/python.exe -m B.q2 run --all --config {frozen_path}"),
                              "heat_ids":[p.heat_id for p in processed],"span_s":span,"numerical_passed":all(r["passed"] for r in checks),
                              "local_status_counts":dict(Counter(r["status"] for r in local_rows)),
                              "candidate_windows":sum(r["status"]=="candidate" for r in local_rows),
                              "evidence_gate":frozen["evidence_gate"]})
    write_json(OUT/"processed/q3_interface.json",{
        "time_convention":"input t, target s=t+tau(t), tau>=0; no label extrapolation",
        "causal_flow_span_s":span,"history_support":"[t-span,t] on raw cumulative oxygen; reject cold start/rollback/nonfinite",
        "available_at":"t for causal_flow only; never reuse offline PCHIP or centered flow as a real-time feature",
        "flow_delay_function":None,"status":"not_identified; no real-time flow-dependent delay function delivered",
        "causal_prediction_baselines":"validation/folds.json and validation/predictions.csv; separately refitted with causal flow",
        "warning":"prediction-optimal fixed lag is not proven spectrum-to-gas transport alignment; Q3 must compare independently"})
    log("Q2-P2/P3：完成十炉分段 PCHIP、连续导数、8 秒离线/因果流量与解析烟气积分，保存六类曲线、四组关系及源坐标，30 项独立高斯求积/非负检查通过，重复读数全部保留。")
    log("Q2-P6：完成 30/60/120 秒局部窗口、0–60/120 秒搜索、三种流量及排除修复影响区敏感性和 120/240/480 秒块内重采样，短块/非平稳限制与无法辨识状态均已输出。")


def verify():
    run_info=json.loads((OUT/"run.json").read_text(encoding="utf-8"))
    assert run_info["manifest"]["code_sha256"]==code_hashes(),"Code changed since full run"
    results=[]
    for heat in heats():
        p=process(heat,config()["cleaning"],run_info["span_s"])
        with np.load(OUT/f"processed/{heat.heat_id}.npz") as saved:
            fields={"raw":p.raw,"clean":p.clean,"bad":p.bad,"repaired":p.repaired,"influence":p.influence,
                    "q_offline":p.q_offline,"q_display":p.q_display,"q_causal":p.q_causal,"emissions":p.emissions}
            match={name:bool(np.array_equal(value,saved[name],equal_nan=True)) for name,value in fields.items()}
        numerical=numerical_checks(p)
        assert all(match.values()) and all(r["passed"] for r in numerical)
        results.append({"heat_id":heat.heat_id,"arrays_exactly_reproduced":match,"numerical_passed":True})
    predictions=read_csv(OUT/"validation/predictions.csv")
    causal=[r for r in predictions if r["mode"]=="causal"]
    available=all(float(r["available_at_s"])<=float(r["t_s"])+1e-10 for r in causal)
    pairing=all(abs(float(r["s_s"])-float(r["t_s"])-float(r["prediction_lag_s"]))<1e-10 for r in predictions)
    assert available and pairing
    write_json(REPORT/"reproduction.json",{"manifest":manifest(".venv/Scripts/python.exe -m B.q2 verify --all"),
                                          "heats":results,"causal_available_at_checked_rows":len(causal),
                                          "causal_availability_passed":available,"time_pairing_passed":pairing,
                                          "official_input_hashes_unchanged":run_info["manifest"]["inputs"]==manifest("check")["inputs"]})
    log(f"Q2-P6：独立重算十炉处理数组逐项完全一致，检查 {len(causal)} 行因果输入 available_at≤t 与所有目标 s=t+τ 均通过，官方附件哈希保持一致。")
    print("verify: ten heats exactly reproduced; availability and time pairing passed")


def report():
    frozen=json.loads((OUT/"validation/folds.json").read_text(encoding="utf-8"))
    confirmation=json.loads((REPORT/"confirmation.json").read_text(encoding="utf-8"))
    run_info=json.loads((OUT/"run.json").read_text(encoding="utf-8"))
    audit=json.loads((REPORT/"audit.json").read_text(encoding="utf-8"))
    rows=read_csv(REPORT/"per_heat_metrics.csv")
    numeric_rows=[]
    for row in rows:
        r=row.copy()
        for key in ("mae_m3_s","rmse_m3_s","coverage","prediction_lag_s"):
            r[key]=float(r[key]) if r.get(key) else None
        numeric_rows.append(r)
    plotting.cross_validation(numeric_rows)
    summary=[]
    for mode in ("offline","causal"):
        for gas in ("CO2","CO"):
            for method in ("unaligned","predictive_fixed"):
                rr=[r for r in numeric_rows if r["mode"]==mode and r["gas"]==gas and r["method"]==method and r["status"]=="scored"]
                summary.append({"mode":mode,"gas":gas,"method":method,"effective_heats":len(rr),
                                "heat_equal_mae_m3_s":float(np.mean([r["mae_m3_s"] for r in rr])),
                                "heat_equal_rmse_m3_s":float(np.mean([r["rmse_m3_s"] for r in rr])),
                                "mean_target_coverage":float(np.mean([r["coverage"] for r in rr]))})
    write_json(REPORT/"summary.json",{"predictive_consistency":summary,"physical_delay_identified":False,
                                     "evidence_gate":frozen["evidence_gate"],"local_status_counts":run_info["local_status_counts"],
                                     "controlled_confirmation":confirmation["synthetic_summary"],
                                     "effective_gas_heats":min(r["effective_heats"] for r in summary),"all_heats_reported":10})
    relations=read_csv(REPORT/"relationships.csv")
    relation_findings=[]
    for gas in ("CO2","CO"):
        rr=[r for r in relations if r["gas"]==gas and r["stage"]=="all" and r["gas_status"]!="unverifiable_all_zero"]
        intervals={key:(min(float(r[key]) for r in rr),max(float(r[key]) for r in rr))
                   for key in ("rho_deltaQ_g","rho_deltaQ_E","rho_8s_deltaQ_deltaE","detrended_q_g_pearson")}
        relation_findings.append(f"{gas}：ΔQ与瞬时流量的Spearman为 {intervals['rho_deltaQ_g'][0]:.3f}–{intervals['rho_deltaQ_g'][1]:.3f}，"
                                 f"ΔQ与累计排放为 {intervals['rho_deltaQ_E'][0]:.6f}–{intervals['rho_deltaQ_E'][1]:.6f}；"
                                 f"8s增量相关为 {intervals['rho_8s_deltaQ_deltaE'][0]:.3f}–{intervals['rho_8s_deltaQ_deltaE'][1]:.3f}，"
                                 f"去趋势q与流量Pearson为 {intervals['detrended_q_g_pearson'][0]:.3f}–{intervals['detrended_q_g_pearson'][1]:.3f}。")
    comparison=[]
    for mode in ("offline","causal"):
        for gas in ("CO2","CO"):
            rr={r["method"]:r for r in summary if r["mode"]==mode and r["gas"]==gas}
            zero=rr["unaligned"]["heat_equal_mae_m3_s"]; fixed=rr["predictive_fixed"]["heat_equal_mae_m3_s"]
            comparison.append(f"{mode} {gas}：{zero:.4f}→{fixed:.4f} m³/s（{(fixed/zero-1)*100:+.1f}%）")
    actual_comparison="；".join(comparison)
    reconstruction=read_csv(REPORT/"reconstruction.csv")
    recon_table=[]
    for channel in ("oxygen_m3","CO2","CO"):
        for shape in ("single","short_gap","long_gap","boundary","turn"):
            for method in ("linear","pchip"):
                rr=[r for r in reconstruction if r["channel"]==channel and r["shape"]==shape and r["method"]==method
                    ]
                coverage=np.mean([float(r["coverage"]) for r in rr])
                error=[float(r["mae"]) for r in rr if r["mae"]]
                recon_table.append(f"| {channel} | {shape} | {method} | {coverage:.1%} | {np.mean(error):.4f} |" if error else f"| {channel} | {shape} | {method} | {coverage:.1%} | 不适用 |")
    injections=read_csv(REPORT/"injection.csv")
    spike_tp=sum(int(r["tp"]) for r in injections if r["kind"]=="spike")
    spike_n=sum(int(r["truth_n"]) for r in injections if r["kind"]=="spike")
    fp=sum(int(r["fp"]) for r in injections)
    rollback_refused=sum(r["rollback_refused"]=="True" for r in injections if r["kind"]=="rollback")
    table="\n".join(f"| {r['mode']} | {r['gas']} | {r['method']} | {r['effective_heats']} | {r['heat_equal_mae_m3_s']:.4f} | {r['mean_target_coverage']:.1%} |" for r in summary)
    synth="\n".join(f"| {scenario} | {r['n']} | {r['accepted']} | {r['acceptance_rate']:.1%} | {r['accepted_delay_mae_s'] if r['accepted_delay_mae_s'] is not None else '不适用'} |" for scenario,r in confirmation["synthetic_summary"].items())
    perheat=[]
    for h in audit["heats"]:
        heat=h["heat_id"];rr=[r for r in numeric_rows if r["heat_id"]==heat and r["mode"]=="offline" and r["method"]=="predictive_fixed"]
        co2=next(r for r in rr if r["gas"]=="CO2");co=next(r for r in rr if r["gas"]=="CO")
        fmt=lambda v:f"{v:.3f}" if v is not None else "不适用"
        perheat.append(f"| {heat} | {h['samples']} | {fmt(co2['prediction_lag_s'])} | {fmt(co['prediction_lag_s'])} | {fmt(co2['mae_m3_s'])} | {fmt(co['mae_m3_s'])} | {'全零来源冲突，不验证' if co2['mae_m3_s'] is None and co['mae_m3_s'] is None else '未辨识物理时延'} |")
    text=f"""# 第二问：烟气重建与时延辨识实验报告

## 1. 本轮结论与完成范围

按照 [plan2](../../../docs/plan2.md) 的保守路线，已完成十炉正式审计、连续重建、六类时间曲线、四组氧耗关系、局部/全程时延探索、受控开发与确认、十折嵌套预测一致性验证和独立数值复现；当前不能从这些数据和方法可靠给出不同氧枪流量下的物理时延，未拟合流量相关函数，也未验证“流量越大、运输时延越小”。这符合计划的证据不足停止分支，不能理解为已经证明没有传输延迟。正式论文未开展。

最重要的边界：固定滞后预测基线有逐炉数值，但它只是按训练内误差选择的滞后，不是测得的运输时延；不得作为第三问的真实对齐标签。常量或证据不足的时延用空值表示。固定滞后的折外效果见第 6 节。

## 2. 题意、单位与数据事实

已核对原题第 3–4 页：CO₂/CO 字段虽名为 concentration，题面定义为体积流量 m³/s。累计氧量 Q 为 m³，q=dQ/dt 为 m³/s，Eₖ(t)=∫gₖ(u)du 为 m³。记录时间 t=0.5×(序号−1)，使用 ΔQ=Q(t)−Q(0)，E(记录起点)=0。

十炉共 {sum(h['samples'] for h in audit['heats'])} 行；逐炉工作表、字段变体、坐标、哈希和重复读数见 [正式审计](audit.json)，平台/零段/跳变全表在 `B/output/q2/audit/`。三路均未发现非有限或负值，累计氧量无回退。本轮保守 MAD+孤立回归判据确认修复 0 点，原值全部保留；这不等于证明不存在异常，真实异常真值仍缺失。持续块状异常可能漏检。

6B03205 使用组委会更正版附件，两路烟气已恢复，随其他炉次纳入本轮重建与验证。

## 3. 方法选择、重建与氧耗关系

采用不外推的分段 PCHIP：可信节点原值不变，短缺口只在双侧支撑且跨度≤2s时重建；长缺口不连接，累计排放遇未解决缺口后未知。累计回退默认拒绝并要求分段诊断，不自动移位拼接或保序改写。连续相同读数完整保留，阶跃和停吹平台不自动修复。当前实际数据没有需要填补的缺口。

Q 的 PCHIP 一阶导数连续且非负，但在重复读数节点会产生大量零值和区间脉冲，不能解释为真实氧枪启停。另保存 0.5s 原始后向增量、8s 居中增量和8s因果增量。8s跨度由量化/保持合成开发中4s/8s候选误差选定；实际瞬时流量没有真值，因此不宣称8s最准确。逐折预测评估另在训练炉选择4s/8s。边界不足完整支撑时保留未知，不缩窗偷偷改变定义。详见 [流量定义统计](flow_definitions.csv) 和 [敏感性图](../../output/q2/figures/flow_definition_sensitivity.png)。

E 使用 PCHIP 解析积分，原0.5s梯形积分作为独立对照，见 [数值检查](numerical_checks.csv)；两点高斯求积与累计氧量端点差/烟气解析积分及非负检查共30项通过。

每炉有六面板和四关系图（[十炉总览](overview.png)，完整图在 `B/output/q2/figures/`）。横轴 ΔQ，颜色为记录时间；比较同测量时间，不擅自移动累计排放。每炉/气体按全程及记录时长三等分报告 Spearman、8s增量相关、去趋势相关、8s局部 ΔE/ΔQ 的中位数/10%/90%分位，ΔQ≤0.01m³时不算斜率，见 [关系指标](relationships.csv)。三等分是固定描述规则，不是经辨识的物理反应阶段。累计量共同增加会制造高相关，描述性关系不证明因果或质量守恒；全零炉的相关为不适用。

实际有效炉次的全程关系：{' '.join(relation_findings)} 这说明累计量的近1相关主要不能用于区分模型，而瞬时关系明显依赖气体和炉次；CO随观测期氧耗总体增加，并不意味着同一时刻的氧枪流量足以线性解释CO变化。增量/去趋势后关系减弱或改变符号，故不以累计相关证明吹氧导致烟气变化，也不据此推出唯一时延。

## 4. 时延证据与拒绝

统一正号：输入 t 对应响应 s=t+τ，τ≥0。30/60/120s为输入窗口长度，起点固定W/2步长；每个窗口另有完整0–60s响应支撑。各τ使用同一有效锚点，不随滞后缩短评分样本；两种响应符号分别保存。线性去趋势后评分，报告峰位置、宽度、次峰及事件匹配。区间是相关下降0.05的峰支撑，**不是置信区间**。全部局部候选和得分在 `B/output/q2/delay/`，[全程探索](full_heat_delay.csv)、[得分曲线](delay_scores.png) 可审查。

冻结的经验门槛：{frozen['calibration']['thresholds']}，来源为5个开发种子中无关联、共同趋势、反向领先、阶段混杂和全零对照，重新搜索全部正负峰和窗口。使用每个种子族最大得分加0.005；这是一项保守经验拒绝门槛，不是有足够样本证明的正式显著性检验。30s负对照也能出现近1的周期错配峰，故不能只取高相关为真值；该门槛同时损失检出率。

真实局部状态（每一记录是一个“窗口×气体×符号”，重叠窗口不独立）：`{run_info['local_status_counts']}`。满足流量模型条件的窗口为 {frozen['evidence_gate']['eligible_windows']} 个，涉及 {len(frozen['evidence_gate']['eligible_heats'])} 炉，未达到至少3炉门槛。**流量相关模型停止拟合**。训练炉33%/67%流量边界及各测试炉窗口数见 [流量分组](flow_groups.json)，所有组的可靠时延均为空；不能将炉间/阶段差异解释成流量效应。无约束线性、非增保序及炉聚类函数置信区间均不适用。

未计算真实窗口的正式p值：窗口较短，无法可靠兼顾大于最大搜索延迟的双向循环错位距离、接缝屏蔽及近似平稳；也未声称进行了真实多窗口显著性推断。已用合成整族最大值保守拒绝，局部原始峰仅供探索。动态响应回归本轮未启动，简单低复杂度一致性基线尚不能消除反应动力学与运输/仪器时延混淆。

## 5. 受控实验与独立目标

开发种子2201–2205，确认2301–2305；真实遮盖点在先隐藏后检测/拟合，开发与确认目标交集为0，具体源位置存于协议和确认JSON。确认是新的受控扰动，仍来自同十炉，不能视为真正新增外部炉。清洗规则预登记固定且逐炉离线自适应，没有用测试真值选阈值。

确认合成结果（所有窗长合计，延迟MAE仅统计接受且有真值的窗口）：

| 场景 | 窗口数 | 接受数 | 接受率 | 接受子集延迟MAE(s) |
| --- | --- | --- | --- | --- |
{synth}

响应平滑时估计量含动态反应时间，不等于注入的纯运输延迟。重复读数、变时延检出弱，保守拒绝不能作为已经解决这些场景的证据。零延迟只在已知真值合成检查中允许边界，真实数据边界峰仍拒绝。峰支撑包含真值的标记有保存，但不把它命名为置信区间覆盖。

遮盖实验覆盖单点、3点短缺口、12点长缺口、边界和局部转折；线性/PCHIP同一隐藏目标比较，MAE/RMSE、覆盖率、局部峰幅与峰时代理见 [重建结果](reconstruction.csv)。峰时仅为隐藏片段最大值时间的代理，不是完整物理阶跃定位精度。受控背景不等于已知干净真值。下表是确认案例等权汇总（更正版十炉；oxygen单位m³，气体单位m³/s），不是异常真值上的精度：

| 字段 | 隐藏形态 | 方法 | 覆盖率 | 案例平均MAE |
| --- | --- | --- | --- | --- |
{chr(10).join(recon_table)}

PCHIP在本轮单点遮盖的平均误差未优于线性；不能称其具有已验证的恢复精度优势。选它连接未改动观测的依据是一阶连续和保形，尤其用于给Q导出连续非负q；实际没有需要插补的异常点，所以当前主流程也没有据此修改原观测。气体短缺口今后的方法选择应保留线性基线，不能只因PCHIP画得平滑就优先选用。

注入结果：孤立尖点检出 {spike_tp}/{spike_n}，全场景正常点误删 {fp}；3点短块召回为0，证明本规则确有漏检能力边界；阶跃和平台未误删，累计复位 {rollback_refused}/5 拒绝自动拼接，见 [注入结果](injection.csv)。长/边界隐藏缺口拒绝是预期行为。

## 6. 十折跨炉预测一致性

外层十折留一炉，内层对另外九炉再按炉留出，分别重拟合炉等权的 ĝ(s)=c+bq(t)。固定滞后候选0/10/20/30/40/50/60s，流量跨度4/8s；所有选择只依赖内层MAE。所有方案固定同一原始可信烟气目标网格 s=68s 到记录末端前8s，用 t=s−τ 取输入，未用平滑标签替代原值。共有支撑已断言一致；表中覆盖率分母为该目标网格，记录全长覆盖率另列。零时移是明确命名的对照，不是给未知物理时延补0。

| 模式 | 气体 | 方法 | 有效炉数 | 炉等权MAE(m³/s) | 目标覆盖率 |
| --- | --- | --- | --- | --- | --- |
{table}

逐炉离线固定预测滞后与误差如下，滞后是预测选择结果，**均不能读作物理运输时延**：

| 炉号 | 行数 | CO₂预测滞后(s) | CO预测滞后(s) | CO₂ MAE(m³/s) | CO MAE(m³/s) | 科学时延状态 |
| --- | --- | --- | --- | --- | --- | --- |
{chr(10).join(perheat)}

实际折外比较：{actual_comparison}。括号内为相对零时移对照的误差变化。折外预测表现仅反映当前模型和候选时移的适用性。

完整离线/因果逐炉结果见 [逐炉指标](per_heat_metrics.csv)，[对比图](cross_validation.png)，折内候选/训练炉ID/系数和逐时刻预测在 `B/output/q2/validation/`。每炉总训练权重相同，更正后的首炉参与验证及汇总。

## 7. 不确定性、敏感性及第三问接口

已比较0.5s原始增量/8s离线增量/8s因果增量、30/60/120s窗口、60/120s上限和排除修复影响区（本轮无修复，后者应一致），详见 [敏感性记录](sensitivity.json)。120s扩展只作边界检查，没有反过来依据测试峰选主上限。原始/因果流量产生不同峰，即处理依赖，不能将搜索网格0.5s当测量精度。

[块重采样稳定性](block_stability.json) 在120/240/480s原始共同时间块内部取锚点，所有响应和预处理支撑均不越过块边界，每次成对抽取多通道块、重算块内相关曲线平均的峰；不拼接评分，跨接缝伪造配对数为0。至少4块才给200次重采样的条件分位，块数不足拒绝；块长是预登记尺度敏感性，并未从数据确认独立性或平稳性，所以这些分位不是已校准运输时延置信区间，也不替代全程峰。

第三问只导出因果流量定义和独立重拟合的因果固定预测基线：仅用[t−h,t]原始Q，历史不足/回退/缺失拒绝，输入available_at=t；未来扰动不影响过去流量。离线PCHIP和居中流量不可作实时输入。没有可用的可靠流量时延函数，接口明确为null，见 `B/output/q2/processed/q3_interface.json`；不能只把离线函数换个流量输入就声称实时验证。

## 8. 复现、证据与待审事项

在仓库根目录使用已有 `.venv`，依赖见 [requirements](../../q2/requirements.txt)：

```powershell
.venv/Scripts/python.exe -m B.q2 audit
.venv/Scripts/python.exe -m B.q2 validate --phase development --split leave-one-heat-out
.venv/Scripts/python.exe -m B.q2 validate --phase confirmation --manifest B/output/q2/validation/folds.json
.venv/Scripts/python.exe -m B.q2 run --all --config B/output/q2/validation/full_fit_config.json
.venv/Scripts/python.exe -m B.q2 verify --all
.venv/Scripts/python.exe -m B.q2 report
.venv/Scripts/python.exe -m pytest B/q1/tests B/q2/tests -q
```

[开发协议](development_protocol.json)、[确认记录](confirmation.json)、[独立复现](reproduction.json) 保存配置、输入/代码SHA-256和依赖版本；代码或输入不匹配时确认/全量流程拒绝继续。大型原值/重建数组按既有规则留在忽略的 `B/output/q2/`，小型审计/实验摘要在本目录。首次复现按上述顺序生成；不改官方附件。

人工验收状态仍为待审，见 [验收清单](../../../docs/acceptance.md)。需要人工特别检查：首炉来源冲突、未自动删点是否过于保守、真实阶段变化是否解释得当、局部峰拒绝是否合理，以及未来是否值得引入动态响应模型或外部仪器标定。当前无法交付题面要求的可靠分流量精确时延，这是明确保留的研究缺口，不用人为秒数填补。
"""
    from B.report_layout import relocated_markdown
    text = relocated_markdown(text, "B/reports/q2/initial_review.md", REPORT/"review.md")
    (REPORT/"review.md").write_text(text,encoding="utf-8")
    log("Q2-P7：生成第二问统一实验报告、逐炉指标和人工审查入口，明确重建/验证已完成但可靠分流量时延尚不可辨识，因果第三问接口未伪造时延函数。")
    print(f"report: {REPORT/'review.md'}")
