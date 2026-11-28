"""Render the Q2 event experiment report from completed run artifacts."""

import csv
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from B.q1.io import ROOT, hash_file


REPORT = ROOT / "B/reports/q2/events"
OUT = ROOT / "B/output/q2_events"
FAMILY_NAMES = {
    "baseline": "无事件扰动背景", "zero": "零时移", "fixed": "固定时延",
    "clock_free": "自由时钟", "clock_nonincreasing": "非增时钟", "fir": "有限响应核",
}
FAMILY_EN = {
    "baseline": "No perturbation", "zero": "Zero delay", "fixed": "Fixed delay",
    "clock_free": "Free clock", "clock_nonincreasing": "Nonincreasing clock", "fir": "FIR",
}
COLORS = dict(zip(FAMILY_NAMES, ("#737d8a", "#9fb7c9", "#a95930", "#217772", "#5e65a3", "#b39857")))
STATUS_NAMES = {
    "scored_window_available": "有计分时间点", "no_accepted_events": "未检出合格事件",
    "no_complete_window": "合格事件缺完整窗口", "ok": "已计分", "no_events": "无计分事件",
    "insufficient_training_heats": "训练炉次不足", "unsupported_training_design": "训练设计缺支撑",
    "no_supported_candidate": "无受支持候选", "unsupported_test_design": "测试设计缺支撑",
}


def _read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def _read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _number(value):
    if value is None or value == "":
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _fmt(value, digits=2):
    number = _number(value)
    return "—" if number is None else f"{number:.{digits}f}"


def _pct(value):
    number = _number(value)
    return "—" if number is None else f"{number:.1%}"


def _boolean(value):
    return value is True or str(value).strip().lower() in {"true", "1"}


def _decision(value):
    return "未报告" if value is None else "支持" if _boolean(value) else "未获支持"


def _table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *("| " + " | ".join(str(value) for value in row) + " |" for row in rows),
        "",
    ]


def _group(rows, *columns):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[column] for column in columns)].append(row)
    return out


def _med(rows, column):
    values = [number for row in rows if (number := _number(row.get(column))) is not None]
    return median(values) if values else None


def _span(values, digits=2):
    finite = [number for value in values if (number := _number(value)) is not None]
    return f"{min(finite):.{digits}f}–{max(finite):.{digits}f}" if finite else "—"


def _save(fig, path):
    fig.savefig(path, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _coverage_plot(coverage, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4.3), sharey=True, layout="constrained")
    y = np.arange(len(coverage))
    left.barh(y, [int(row["candidate_events"]) for row in coverage], color="#6c8092")
    left.set(yticks=y, yticklabels=[row["heat_id"] for row in coverage], xlabel="Oxygen-only candidate count")
    left.invert_yaxis()
    for offset, field, name, color in (
        (-0.18, "accepted_events", "Accepted", "#a95930"),
        (0.18, "complete_window_events", "Complete window", "#217772"),
    ):
        counts = [int(row[field]) for row in coverage]
        right.barh(y + offset, counts, height=0.32, color=color, label=name)
        for pos, count in zip(y, counts):
            right.annotate(str(count), (count, pos + offset), xytext=(3, 0), textcoords="offset points", va="center")
    max_accepted = max((int(row["accepted_events"]) for row in coverage), default=1)
    right.set(xlabel="Events", xlim=(0, max(1, max_accepted) + 0.65))
    right.xaxis.set_major_locator(MaxNLocator(integer=True))
    right.legend(loc="lower right", frameon=False, fontsize=9)
    _save(fig, path)


def _mae_plot(real, path):
    fig, axes = plt.subplots(1, len(real), figsize=(4.7 * len(real), 4.1), squeeze=False, layout="constrained")
    maximum = max((value for gas in real for row in gas["models"]
                   if (value := _number(row.get("mae"))) is not None), default=1)
    for ax, gas in zip(axes[0], real):
        rows = gas["models"]
        y = np.arange(len(rows))
        ax.set(yticks=y, yticklabels=[FAMILY_EN.get(m["family"], m["family"]) for m in rows],
               title=gas["gas"], xlabel="Held-out MAE (m³/s)")
        ax.invert_yaxis()
        ax.set_xlim(0, max(0.001, maximum) * 1.32)
        for pos, row in zip(y, rows):
            mae = _number(row.get("mae"))
            if mae is not None:
                ax.barh(pos, mae, color=COLORS.get(row["family"], "#737d8a"))
            ax.annotate(f"{row['valid_heats']} heats", (mae or 0, pos), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8)
        ax.grid(axis="x", alpha=0.2)
    _save(fig, path)


def _controls_plot(controls, path):
    groups = _group(controls, "scenario", "gas")
    scenarios = list(dict.fromkeys(row["scenario"] for row in controls))
    gases = list(dict.fromkeys(row["gas"] for row in controls))
    fig, axes = plt.subplots(1, max(1, len(gases)), figsize=(4 + 3.2 * len(gases), 5),
                             sharey=True, squeeze=False, layout="constrained")
    if not controls:
        axes[0, 0].text(0.5, 0.5, "No synthetic control rows", ha="center", va="center")
        axes[0, 0].set_axis_off()
    for ax, gas in zip(axes[0], gases):
        y = np.arange(len(scenarios))
        ax.set(yticks=y, yticklabels=[item.replace("_", " ") for item in scenarios],
               xlim=(0, 1.25), xticks=[0, 0.25, 0.5, 0.75, 1], title=gas, xlabel="Fraction of confirmation seeds")
        for offset, field, label, color in (
            (-0.17, "effective_supported", "Effective delay", "#217772"),
            (0.17, "decreasing_supported", "Decreasing delay", "#a95930"),
        ):
            for pos, scenario in zip(y, scenarios):
                rows = groups.get((scenario, gas), [])
                if not rows:
                    continue
                passed = sum(_boolean(row.get(field)) for row in rows)
                fraction = passed / len(rows)
                ax.barh(pos + offset, fraction, height=0.28, color=color, label=label if pos == 0 else None)
                ax.annotate(f"{passed}/{len(rows)}", (fraction, pos + offset), xytext=(4, 0),
                            textcoords="offset points", va="center", fontsize=8)
        ax.grid(axis="x", alpha=0.2)
    if len(gases):
        axes[0, 0].invert_yaxis()
        handles, labels = axes[0, -1].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    _save(fig, path)


def _response_plot(predictions, events, path):
    rows_by_event = _group(predictions, "event_id", "gas")
    gases = list(dict.fromkeys(row["gas"] for row in predictions)) or ["CO2", "CO"]
    fig, axes = plt.subplots(max(1, len(events)), len(gases), figsize=(10, max(2.6, 2.35 * len(events))),
                             squeeze=False, sharex=True, layout="constrained")
    if not events:
        for ax in axes[0]:
            ax.set_axis_off()
        fig.text(0.5, 0.5, "No complete event windows", ha="center", va="center")
    handles = {}
    for row_axes, event in zip(axes, events):
        event_id = event["event_id"]
        for ax, gas in zip(row_axes, gases):
            rows = rows_by_event.get((event_id, gas), [])
            raw = {float(row["observation_s"]): float(row["raw_label"]) for row in rows}
            origin = float(event["event_time_s"])
            if raw:
                timestamps = sorted(raw)
                handles["Raw scored label"] = ax.scatter(
                    np.array(timestamps) - origin, [raw[t] for t in timestamps],
                    color="#35414b", s=9, alpha=0.62, zorder=3,
                )
                for family in ("fixed", "clock_free"):
                    matching = [row for row in rows if row["family"] == family]
                    if matching:
                        name = FAMILY_EN[family]
                        handles[name] = ax.scatter(
                            [float(row["observation_s"]) - origin for row in matching],
                            [float(row["prediction"]) for row in matching],
                            color=COLORS[family], marker="+" if family == "fixed" else "x", s=12,
                        )
            else:
                ax.text(0.5, 0.5, "No scored predictions", ha="center", va="center", transform=ax.transAxes)
            ax.axvline(0, color="#a3a8ad", linewidth=0.8, linestyle="--")
            ax.set(title=f"{event_id}  |  {gas}", ylabel="Gas flow (m³/s)")
    for ax in axes[-1] if events else []:
        ax.set_xlabel("Time relative to oxygen event (s)")
    if handles:
        fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=3, frameon=False)
    _save(fig, path)


def _report_lines(development, confirmation, coverage, events, scored_events, folds, controls, audits,
                  sensitivity, descriptive, config):
    real = confirmation["real"]
    supported_heats = sum(int(row["target_rows"]) > 0 for row in coverage)
    entered = sum(int(row["complete_window_events"]) for row in coverage)
    no_rows = [row["heat_id"] for row in coverage if int(row["target_rows"]) == 0]
    after = [row["flow_after_m3_s"] for row in scored_events]
    lines = [
        "# 第二问第四轮｜可信氧量变化附近的局部烟气响应", "",
        f"**真实附件共 {len(coverage)} 炉。主窗有 {entered} 个完整事件，来自 {supported_heats} 炉，"
        f"事件后氧枪流量为 {_span(after)} m³/s。**",
    ]
    if after and max(float(value) for value in after) < 7.5:
        lines.append("主窗缺少 8 m³/s 附近的高流工况，高流时延及其变化方向缺少事件证据。")
    if no_rows:
        lines.append(f"其余 {len(no_rows)} 炉没有计分时间点，仍进入覆盖清单，分别为 {'、'.join(no_rows)}。")
    lines.extend([
        "",
        "确认轮的真实留炉结果显示，"
        + "。".join(f"{row['gas']} 的局部有效时延{_decision(row.get('effective_supported'))}，"
                     f"递减时延关系{_decision(row.get('decreasing_supported'))}" for row in real)
        + "。本轮未考虑无数据支持的设备时钟、管路参数与操作标签，不把条件时延解释为已标定的纯运输时间。", "",
    ])
    for gas in real:
        models = {row["family"]: row for row in gas["models"]}
        baseline, free = models.get("baseline", {}), models.get("clock_free", {})
        if _number(baseline.get("mae")) is not None and _number(free.get("mae")) is not None:
            lines.append(f"{gas['gas']} 的无事件扰动背景和自由时钟 MAE 分别为 "
                         f"{_fmt(baseline['mae'], 3)} 和 {_fmt(free['mae'], 3)} m³/s。")
    if real and all(gas.get("matched_heat_count") == 0 for gas in real):
        lines.append("按冻结的同炉、相近耗氧进程和流量差判据，本轮没有匹配炉次。")
    if confirmation.get("synthetic_gate"):
        lines.append(f"独立合成确认门槛{_gate_text(confirmation['synthetic_gate'])}。")
    lines.extend([
        "",
        "本轮结论适用于冻结门槛与主窗覆盖范围。上一轮开环和更早的 ARX 实验使用不同目标窗口、"
        "标签或可用输入，本报告的局部 MAE 仅用于本轮共同计分点内的模型比较。", "",
        "## 氧侧筛选与计分覆盖", "",
        "按累计氧量的 4、8、16 s 多尺度增量定位候选，要求两侧有稳定支撑，并保留临近异常补记和拒绝原因。"
        "主分析保留原始累计氧量。事件和完整窗口均由氧侧和时间轴确定。"
        "重叠窗口的时间点交给最近的事件，评分使用共同的原始烟气记录值。", "",
        f"共记录 {len(events)} 个候选，氧侧合格 {sum(int(row['accepted_events']) for row in coverage)} 个，"
        f"完整主窗 {entered} 个。主窗共有 {sum(int(row['target_rows']) for row in coverage)} 个计分时刻（每种气体各用同一组时刻）。", "",
        "![十炉候选与可用窗口](figures/coverage.png)", "",
    ])
    if config:
        lines += [
            f"主窗取事件前 {config['window_before_s']} s 和事件后 {config['window_after_s']} s，"
            f"窗口两端要求另有 {config['timing_margin_s']} s 记录支撑，"
            f"计分按 {config['target_stride_s']} s 步长抽取原始记录。", "",
        ]
    lines.extend(_table(
        ["炉次", "候选", "氧侧合格", "完整主窗", "主窗计分时刻", "状态"],
        [(row["heat_id"], row["candidate_events"], row["accepted_events"],
          row["complete_window_events"], row["target_rows"], STATUS_NAMES.get(row["status"], row["status"]))
         for row in coverage],
    ))
    lines.extend(_table(
        ["主窗事件", "中心时刻 (s)", "中心候选范围 (s)", "前流量 (m³/s)", "后流量 (m³/s)", "变化量 (m³/s)"],
        [(row["event_id"], _fmt(row["event_time_s"], 1),
          _span([row.get("event_time_low_s"), row.get("event_time_high_s")], 1),
          _fmt(row.get("flow_before_m3_s")), _fmt(row.get("flow_after_m3_s")), _fmt(row.get("delta_flow_m3_s")))
         for row in scored_events],
    ))
    lines.extend([
        "事件中心候选范围来自氧侧记录和多尺度检测。其宽度描述氧事件时间定位，设备刷新周期和运输时延精度需要额外依据。"
        "逐候选原因见 [事件清单](development/events.csv)。", "",
        "## 留一炉响应比较", "",
        "外层整炉留出，内层仅用训练炉选择时延、响应时间和岭惩罚强度。留出炉的原始烟气用于评分。"
        "各族共享背景项，主分析背景包含事件前累计耗氧和流量。无事件扰动背景只使用这些背景特征。"
        "零时移模型允许有限响应时间，固定时延和流量时钟模型分别考虑起始时间和响应弛豫。"
        "探索性 FIR 使用离散滞后氧流基函数和岭回归，系数允许正负。"
        "本轮以事后识别的完整氧事件窗口做回顾性响应诊断。图表各族 MAE 和 RMSE 按计分炉平均。", "",
        "![各族留炉 MAE](figures/family_mae.png)", "",
    ])
    lines.extend(_table(
        ["气体", "模型族", "计分炉数", "MAE (m³/s)", "RMSE (m³/s)", "负预测比例"],
        [(gas["gas"], FAMILY_NAMES.get(row["family"], row["family"]), row["valid_heats"],
          _fmt(row.get("mae"), 3), _fmt(row.get("rmse"), 3), _pct(row.get("negative_fraction")))
         for gas in real for row in gas["models"]],
    ))
    lines.extend(_table(
        ["气体", "相对无事件扰动背景收益", "相对固定时延收益", "改善炉次比例", "正 β 比例", "正时延比例",
         "方向否决炉次", "近优时延宽度 (s)", "近优触及边界", "同炉匹配数", "有效时延", "递减关系"],
        [(gas["gas"], _pct(gas.get("improvement_vs_baseline")), _pct(gas.get("improvement_vs_fixed")),
          _pct(gas.get("improved_fraction")),
          _pct(gas.get("positive_beta_fraction")), _pct(gas.get("positive_delay_fraction")),
          "、".join(gas.get("direction_veto_heats") or []) or "—", _fmt(gas.get("profile_width_s")),
          "是" if gas.get("profile_touches_delay_boundary") else "否",
          gas.get("matched_heat_count", "—"), _decision(gas.get("effective_supported")),
          _decision(gas.get("decreasing_supported"))) for gas in real],
    ))
    if all(gas.get("real_data_gate_without_controls") is not None for gas in real):
        lines.extend(_table(
            ["气体", "仅真实数据的有效时延", "仅真实数据的递减关系", "合成门槛"],
            [(gas["gas"], _decision(gas["real_data_gate_without_controls"].get("effective")),
              _decision(gas["real_data_gate_without_controls"].get("decreasing")),
              _gate_text({"passed": gas.get("controlled_gate_passed")})) for gas in real],
        ))
    lines.extend(_table(
        ["气体", "条件流量 (m³/s)", "事件数", "炉数", "近优下界 (s)", "近优上界 (s)", "条件中位数 (s)"],
        [(gas["gas"], _fmt(point.get("flow_m3_s")), point.get("event_count", "—"), point.get("heat_count", "—"),
          *(_fmt(point.get(key)) if point.get("event_count") else "—"
            for key in ("lag_low_s", "lag_high_s", "conditional_median_s")))
         for gas in real for point in gas.get("supported_flow_points") or []],
    ))
    rule = config.get("reliability")
    if rule:
        lines += [
            f"有效时延门槛要求至少 {rule['minimum_valid_heats']} 炉共同计分，相对无事件扰动背景收益至少 "
            f"{_pct(rule['minimum_no_input_gain'])}，改善炉次和正时延比例分别至少 "
            f"{_pct(rule['minimum_improved_fraction'])} 和 {_pct(rule['minimum_positive_delay_fraction'])}，"
            f"近优宽度至多 {rule['maximum_profile_width_s']} s，并检查边界、标签变化和提前响应否决。"
            f"递减关系另外要求相对固定时延收益至少 {_pct(rule['minimum_fixed_gain'])}、"
            f"正 β 比例至少 {_pct(rule['minimum_positive_beta_fraction'])}、"
            f"至少 {rule['minimum_supported_flow_points']} 个有跨炉支持的流量点以及 "
            f"{rule['minimum_matched_heats']} 炉同进程流量匹配。两项最终判定均使用该气体的确认合成门槛。", "",
        ]
    lines.extend([
        "表中列出冻结的流量点及邻域样本数，零覆盖位置留空。近优范围条件于当前事件、网格和模型，"
        "是否支持发布时延以确认轮判定为准。少事件、同炉同进程流量匹配不足及响应参数耦合会限制可辨识范围。", "",
        "![分事件的原始烟气与留炉预测](figures/event_responses.png)", "",
        "各面板只绘制主窗保留的计分时间点。灰点是未平滑的持续记录值，彩色标记是固定时延及自由时钟的折外预测。"
        "零点是氧侧估计的事件中心。", "",
        "<details><summary>逐炉的自由时钟折外分数和状态</summary>", "",
    ])
    lines.extend(_table(
        ["炉次", "气体", "状态", "所选候选", "MAE (m³/s)", "RMSE (m³/s)"],
        [(row["held_out_heat_id"], row["gas"], STATUS_NAMES.get(row["status"], row["status"]),
          row.get("selected_candidate_id") or "—", _fmt(row.get("mae"), 3), _fmt(row.get("rmse"), 3))
         for row in folds if row["family"] == "clock_free"],
    ))
    lines.extend(["</details>", ""])
    if descriptive is not None:
        boundary_count = sum(_boolean(row.get("delay_boundary_touched")) for row in descriptive)
        lines += [
            "## 本事件内的描述性拟合", "",
            "每个事件和气体单独使用主窗保留的全部本事件烟气标签拟合。下表用于描述响应形状、"
            "可替代的近优参数和边界触及情况。MAE 为本事件内拟合误差。"
            "前节的留炉比较承担折外验证。本事件到达差及其近优范围条件于输入表示、响应形状和候选网格，物理输运字段留空。", "",
            f"共有 {len(descriptive)} 个事件与气体组合，{boundary_count} 个组合的近优解触及搜索边界。"
            "近优范围两端相同反映当前离散网格和容许损失下的解集宽度，实际时延精度仍需要独立证据。", "",
        ]
        lines += _table(
            ["事件", "气体", "计分点", "条件到达差 (s)", "近优范围 (s)", "近优参数数", "触及边界",
             "响应 T (s)", "本事件 MAE (m³/s)", "本事件背景 MAE (m³/s)"],
            [(row["event_id"], row["gas"], row.get("target_rows", "—"), _fmt(row.get("conditional_arrival_delay_s")),
              _span((row.get("near_delay_low_s"), row.get("near_delay_high_s"))), row.get("near_parameter_count", "—"),
              "是" if _boolean(row.get("delay_boundary_touched")) else "否", _fmt(row.get("response_s")),
              _fmt(row.get("local_mae"), 3), _fmt(row.get("background_mae"), 3)) for row in descriptive],
        )
        lines += ["[事件内参数、RMSE 与记录边界](descriptive.csv)", ""]
    if sensitivity:
        lines += [
            "## 敏感性检查", "",
            "背景变量、氧流样条节点和输入时间平移分支沿用主分析的正反方向诊断，表中比较预测收益和近优宽度。"
            "逐一省略炉次的对照重做了正反方向比较。", "",
        ]
        lines += _table(
            ["分支", "气体", "共同计分炉次", "相对无事件扰动背景收益", "相对固定时延收益", "最大近优宽度 (s)"],
            [(row["case"], row["gas"], row.get("valid_heats", "—"), _pct(row.get("improvement_vs_baseline")),
              _pct(row.get("improvement_vs_fixed")), _fmt(row.get("profile_width_s")))
             for row in sensitivity],
        )
        lines += ["[敏感性汇总](development/sensitivity.json)", ""]
    lines.extend(["## 合成对照与流程门槛", ""])
    gates = [(name, summary.get("synthetic_gate") or {})
             for name, summary in (("开发", development), ("确认", confirmation))]
    lines.extend(_table(["轮次", "合成门槛"], [(name, _gate_text(gate)) for name, gate in gates]))
    lines.extend(_table(
        ["轮次", "气体", "气体门槛", "负例误报", "正例判定", "时延误差达标数", "固定误判递减", "反向流量律误判递减"],
        [(name, gas, _gate_text(metrics), f"{metrics['negative_accepted']}/{metrics['negative_total']}",
          f"{metrics['positive_accepted']}/{metrics['positive_total']}", metrics.get("within_tolerance", "—"),
          metrics.get("false_decreasing_fixed", "—"), metrics.get("false_decreasing_reverse", "—"))
         for name, gate in gates for gas, metrics in gate.get("by_gas", {}).items()],
    ))
    lines.extend([
        "合成样本用更细的独立时钟生成，分开设置氧流扰动、输运到达、气体响应以及记录保持。"
        "固定、递减和反向流量律三组都注入正时延。提前、零时移、独立过程、共同阶段、同步假跳和弱激励检验不应发布时延的情况。"
        "弱激励仍带已知输运，但氧量扰动幅度不足。固定与反向流量律另外检验递减结论的误判。"
        "合成门槛衡量已知情境下流程表现。设备时钟、管路和操作标记没有纳入这次实验，真实炉次的设备级时延仍无标定依据。", "",
        "![确认轮各对照的判定比例](figures/synthetic_controls.png)", "",
    ])
    lines.extend(_table(
        ["情境", "气体", "有效判定", "递减判定", "时延误差中位数 (s)", "到达误差中位数 (s)", "响应误差中位数 (s)"],
        [(scenario, gas, f"{sum(_boolean(r.get('effective_supported')) for r in rows)}/{len(rows)}",
          f"{sum(_boolean(r.get('decreasing_supported')) for r in rows)}/{len(rows)}",
          _fmt(_med(rows, "median_delay_error_s")), _fmt(_med(rows, "median_arrival_error_s")),
          _fmt(_med(rows, "response_error_s")))
         for (scenario, gas), rows in _group(controls, "scenario", "gas").items()],
    ))
    flow_controls = _group([row for row in controls if row["scenario"] == "flow"], "gas")
    if flow_controls:
        results = "、".join(f"{gas} 为 {sum(_boolean(row.get('decreasing_supported')) for row in rows)}/{len(rows)}"
                           for (gas,), rows in flow_controls.items())
        lines += [f"在真值递减的确认情境下，递减判定通过次数 {results}。"
                  "合成门槛通过反映有效时延的检出、到达误差及假阳性控制。递减关系的检出率另见此处。", ""]
    lines.extend([
        "误差列按确认种子的已记录误差汇总。破折号表示运行没有该量，逐种子结果见 [确认对照表](confirmation/synthetic_summary.csv)。", "",
        "## 复现与证据", "",
        "```powershell",
        "python -m B.q2.events.experiment --phase pilot",
        "python -m B.q2.events.experiment --phase development",
        "python -m B.q2.events.experiment --phase confirmation",
        "python -m B.q2.events.experiment --phase verify",
        "python -m B.q2.events.verify_clock --phase confirmation",
        "python -m B.q2.events.descriptive",
        "python -m B.q2.events.report",
        "```", "",
        "报告命令读取已完成的开发和确认产物，生成本页、四张图和带源文件哈希的清单。"
        "完整输入输出路径和版本见 [报告清单](report_manifest.json)。", "",
        "- [开发汇总](development/summary.json)、[确认汇总](confirmation/summary.json)",
        "- [十炉覆盖](development/coverage.csv)、[逐候选清单](development/events.csv)",
        "- [确认轮留炉模型](confirmation/main_folds.json)、[确认轮合成对照](confirmation/synthetic_summary.csv)",
        "- [共同计分点和原始标签](../../../output/q2_events/confirmation/main_predictions.csv)", "",
    ])
    if audits:
        lines.extend(_table(
            ["独立审计", "结果", "核验外层折记录", "核验预测点", "预测最大残差 (m³/s)"],
            [(f"[{name}]({path})", _gate_text({"passed": audit.get("all_passed")}), audit.get("checked_fold_count", "—"),
              audit.get("checked_prediction_rows", "—"), f"{audit['max_prediction_residual']:.2e}")
             for name, path, audit in audits],
        ))
    return lines


def _gate_text(gate):
    if isinstance(gate, bool):
        return "通过" if gate else "未通过"
    for key in ("passed", "pass", "supports", "accepted", "all_passed"):
        if key in gate and isinstance(gate[key], bool):
            return "通过" if gate[key] else "未通过"
    fields = [f"{key}={value}" for key, value in gate.items() if isinstance(value, (bool, int, float))]
    return "、".join(fields) if fields else "详见轮次汇总"


def _ablation_lines(ablation):
    comparison = []
    ranks = []
    for case in ablation["cases"]:
        rank = case["rank"]["main"]
        ranks.append((case["case"], rank["inner_rank_deficient_folds"], rank["outer_rank_deficient_folds"],
                      rank["scored_folds"]))
        for gas in case["real"]:
            models = {model["family"]: model for model in gas["models"]}
            baseline, free = models["baseline"], models["clock_free"]
            raw = gas["raw_gate"]
            comparison.append((case["case"], gas["gas"], _fmt(baseline["mae"], 3), _fmt(free["mae"], 3),
                               _fmt(free["mae_delta_vs_full_background"], 3), _pct(gas["improvement_vs_baseline"]),
                               _decision(raw["effective_supported"]), _decision(raw["decreasing_supported"])))
    lines = [
        "## 背景项消融（事后探索）", "",
        "发现部分内层设计秩亏后，额外考察两种较短的背景。`minimal` 保留常数、事件前累计耗氧和相对时间，"
        "`linear` 再加入事件前流量。沿用主窗标签、留一炉划分及响应候选。"
        "此处比较背景结构和折外误差，冻结主模型原样用于确认。消融分支缺独立合成确认，表中仅真实数据的门槛判定留作诊断。", "",
    ]
    lines += _table(["分支", "有内层秩亏组合", "有外层秩亏组合", "计分组合"], ranks)
    lines += _table(
        ["分支", "气体", "本分支背景 MAE (m³/s)", "本分支自由时钟 MAE (m³/s)",
         "自由时钟相对完整背景时钟的 MAE 差 (m³/s)", "相对本分支背景收益",
         "仅真实数据的有效时延", "仅真实数据的递减关系"], comparison,
    )
    if ranks and all(row[1] == row[2] == 0 for row in ranks) and all(
        not _boolean(gas["raw_gate"]["effective_supported"]) and not _boolean(gas["raw_gate"]["decreasing_supported"])
        for case in ablation["cases"] for gas in case["real"]
    ):
        lines += ["两种简化背景的内外层设计均恢复满列秩，预测收益仍随背景和气体变化，两种时延判据仍未达标。", ""]
    lines += ["[背景消融、方向诊断及独立复算](background_ablation.json)", ""]
    return lines


def render():
    """Read the exact run artifacts and generate the report and evidence manifest."""
    development = REPORT / "development"
    confirmation = REPORT / "confirmation"
    sources = {
        "development_summary": development / "summary.json", "confirmation_summary": confirmation / "summary.json",
        "coverage": development / "coverage.csv", "events": development / "events.csv",
        "folds": confirmation / "main_folds.json", "synthetic_controls": confirmation / "synthetic_summary.csv",
        "scored_predictions": OUT / "confirmation/main_predictions.csv",
    }
    missing = [path for path in sources.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Run artifacts are required before report generation:\n" + "\n".join(map(str, missing)))
    dev_summary = _read_json(sources["development_summary"])
    conf_summary = _read_json(sources["confirmation_summary"])
    coverage = _read_csv(sources["coverage"])
    events = _read_csv(sources["events"])
    scored_events = [row for row in events if _boolean(row.get("used_for_model"))]
    coverage_rows = {row["heat_id"]: int(row["target_rows"]) for row in coverage}
    confirmation_rows = {row["heat_id"]: int(row["target_rows"]) for row in conf_summary["coverage"]}
    if coverage_rows != confirmation_rows or len(scored_events) != sum(int(row["complete_window_events"]) for row in coverage):
        raise RuntimeError("Window coverage disagrees between report source artifacts")
    folds = _read_json(sources["folds"])
    if isinstance(folds, dict):
        folds = folds["folds"]
    controls = _read_csv(sources["synthetic_controls"])
    predictions = _read_csv(sources["scored_predictions"])
    audits = []
    for key, label, filename in (("main_audit", "主窗模型", "main_audit.json"),
                                 ("signed_audit", "正反方向对照", "signed_audit.json")):
        audit_path = confirmation / filename
        if audit_path.is_file():
            sources[key] = audit_path
            audits.append((label, f"confirmation/{filename}", _read_json(audit_path)))
    sensitivity_path = development / "sensitivity.json"
    sensitivity = []
    if sensitivity_path.is_file():
        sources["sensitivity"] = sensitivity_path
        sensitivity = _read_json(sensitivity_path)
    descriptive_path = REPORT / "descriptive.csv"
    descriptive = None
    if descriptive_path.is_file():
        sources["descriptive"] = descriptive_path
        descriptive = _read_csv(descriptive_path)
    freeze_path = REPORT / "development_manifest.json"
    config = {}
    if freeze_path.is_file():
        sources["development_manifest"] = freeze_path
        config = _read_json(freeze_path).get("config", {})
    lines = _report_lines(dev_summary, conf_summary, coverage, events, scored_events, folds, controls, audits,
                          sensitivity, descriptive, config)
    ablation_path = REPORT / "background_ablation.json"
    if ablation_path.is_file():
        sources["background_ablation"] = ablation_path
        evidence_index = lines.index("## 复现与证据")
        lines[evidence_index:evidence_index] = _ablation_lines(_read_json(ablation_path))
        lines.insert(lines.index("python -m B.q2.events.report"), "python -m B.q2.events.background_ablation")
    if config:
        lines += ["[冻结的参数、代码与附件哈希](development_manifest.json)", ""]
    confirmation_manifest = REPORT / "confirmation_manifest.json"
    if confirmation_manifest.is_file():
        sources["confirmation_manifest"] = confirmation_manifest
        lines += ["[独立确认轮指纹](confirmation_manifest.json)", ""]
    verification_path = REPORT / "verification.json"
    if verification_path.is_file():
        sources["verification"] = verification_path
        lines += ["[冻结配置与复现核验](verification.json)", ""]
    clock_path = REPORT / "clock_verification_confirmation.json"
    if clock_path.is_file():
        sources["clock_verification"] = clock_path
        clock = _read_json(clock_path)
        lines += [
            f"确认轮独立积分复算检查 {clock['clock_rows_checked']} 条输入和到达时刻对，"
            f"积分时钟最大残差 {clock['maximum_absolute_clock_residual_reference_s']:.2e} s。"
            "[积分时钟核验](clock_verification_confirmation.json)", "",
        ]
    design_path = REPORT / "design_conditioning.json"
    if design_path.is_file():
        sources["design_conditioning"] = design_path
        ranks = _read_json(design_path)["folds"]
        inner_deficient = sum(row["minimum_inner_training_rank"] < row["columns"] for row in ranks)
        lines += [
            f"所选模型设计共查 {len(ranks)} 个气体、模型族及留出炉组合，其中 {inner_deficient} 个组合存在内层设计秩低于列数。"
            "背景及响应系数需结合小样本支撑解释。[设计矩阵秩检查](design_conditioning.json)", "",
        ]

    figures = REPORT / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plots = [
        ("coverage.png", _coverage_plot, (coverage,)),
        ("family_mae.png", _mae_plot, (conf_summary["real"],)),
        ("synthetic_controls.png", _controls_plot, (controls,)),
        ("event_responses.png", _response_plot, (predictions, scored_events)),
    ]
    for name, plot, args in plots:
        plot(*args, figures / name)
    review = REPORT / "review.md"
    review.write_text("\n".join(lines), encoding="utf-8")

    def entry(path: Path):
        return {"path": path.relative_to(ROOT).as_posix(), "sha256": hash_file(path)}

    manifest = {
        "command": "python -m B.q2.events.report", "generator": entry(Path(__file__).resolve()),
        "sources": {name: entry(path) for name, path in sources.items()},
        "outputs": [entry(review), *(entry(figures / name) for name, _, _ in plots)],
        "heat_count": len(coverage), "complete_main_window_events": len(scored_events),
        "heats_with_main_window_rows": sum(int(row["target_rows"]) > 0 for row in coverage),
        "heats_without_main_window_rows": [row["heat_id"] for row in coverage if int(row["target_rows"]) == 0],
        "main_window_rows": sum(int(row["target_rows"]) for row in coverage),
    }
    (REPORT / "report_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
    return review


if __name__ == "__main__":
    print(render())
