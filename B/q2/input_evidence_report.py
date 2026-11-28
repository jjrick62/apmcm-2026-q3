"""Build descriptive audit figures from official Q2 observations."""

from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

from B.q2.common import ROOT, csv_write, heats
from B.q2.input_evidence import audit_inputs
from B.q2.robust import robust_signals
from B.q1.io import discover, hash_file, write_json


REPORT = ROOT / "B/reports/q2/openloop"
OUTPUT = ROOT / "B/output/q2_openloop"
SETTINGS = {
    "figure_half_width_s": 12.0,
    "flow_knot_s": 8.0,
    "flow_threshold_m3_s": 8.0,
    "long_heat_minimum_duration_s": 500.0,
    "adjacent_update_group_gap_s": 1.0,
    "paired_peak_search_half_width_s": 16.0,
    "maximum_joint_examples": 2,
}


def _high_section(section):
    return next(row for row in section["thresholds"]
                if row["threshold_m3_s"] == SETTINGS["flow_threshold_m3_s"])


def _examples(rows):
    # Rank joint drops by the total magnitude of their two measured changes.
    joint = sorted(
        [(row, event) for row in rows for event in row["joint_gas_drops"]],
        key=lambda pair: pair[1]["delta_co2_m3_s"] + pair[1]["delta_co_m3_s"],
    )
    cases = [
        {"heat_id": row["heat_id"], "center_s": event["time_s"],
         "kind": "joint_drop", "updates": [event["oxygen_update"]] if event["oxygen_update"] else []}
        for row, event in joint[:SETTINGS["maximum_joint_examples"]]
    ]
    high_candidates = []
    for row in rows:
        if row["duration_s"] < SETTINGS["long_heat_minimum_duration_s"]:
            continue
        episodes = _high_section(row["flow_support"]["full"])["episodes"]
        for episode in episodes:
            for update in row["suspicious_oxygen_updates"]:
                if episode["start_s"] <= update["time_s"] <= episode["end_s"]:
                    high_candidates.append((row, update, episode))
    if high_candidates:
        row, update, episode = max(high_candidates, key=lambda entry: entry[1]["rate_ratio"])
        # Adjacent highest volume updates can contribute to a single flow peak.
        close = [entry for entry in row["top_oxygen_increments"]
                 if abs(entry["time_s"] - update["time_s"]) <= SETTINGS["adjacent_update_group_gap_s"]]
        cases.append({"heat_id": row["heat_id"], "center_s": update["time_s"],
                      "kind": "long_heat_high_flow", "episode": episode,
                      "updates": sorted(close, key=lambda entry: entry["time_s"])})
    return cases


def _timing_comparison(heat, processed, row):
    time = heat.time_s
    q_raw = heat.process[:, 0]
    q_fitted = processed["signals"][0](time)
    contrast_sets = row["oxygen_contrasts"]
    preferred = contrast_sets[-1]["early_positive"]
    reference = preferred[0]["time_s"] if preferred else None
    timing = []
    if reference is not None:
        for source, cumulative in (("raw", q_raw), ("fitted", q_fitted)):
            for entry in contrast_sets:
                width = entry["half_width_s"]
                near = (abs(time - reference) <= SETTINGS["paired_peak_search_half_width_s"])
                inside = near & (time >= time[0] + width) & (time <= time[-1] - width)
                centers = time[inside]
                values = (np.interp(centers + width, time, cumulative) - 2 * cumulative[inside]
                          + np.interp(centers - width, time, cumulative)) / width
                if values.size:
                    peak = np.argmax(values)
                    timing.append({"source": source, "window_s": width,
                                   "peak_s": float(centers[peak]), "peak_m3_s": float(values[peak])})
    return {"reference_raw_early_largest_scale_peak_s": reference, "matched_window_maxima": timing,
            "matched_peak_span_s": (max(item["peak_s"] for item in timing)
                                    - min(item["peak_s"] for item in timing)) if timing else None}


def _profile(heat, processed, row):
    flow = processed["flow"]
    pchip = PchipInterpolator(heat.time_s, heat.process[:, 0], extrapolate=False).derivative()(heat.time_s)
    high = _high_section(row["flow_support"]["full"])
    threshold = high["threshold_m3_s"]
    return {
        "heat_id": heat.heat_id,
        "duration_s": row["duration_s"],
        "q_increment_total_m3": row["q_increment_total_m3"],
        "repeat_fraction": row["repeat_fraction_valid_adjacent_pairs"],
        "longest_hold_span_s": row["longest_hold_span_s"],
        "pchip_zero_fraction": float(np.mean(np.isclose(pchip, 0))),
        "pchip_p99_m3_s": float(np.percentile(pchip, 99)),
        "integral_p99_m3_s": float(np.percentile(flow, 99)),
        "pchip_high_sample_fraction": float(np.mean(pchip > threshold)),
        "integral_high_sample_fraction": high["sample_fraction"],
        "integral_high_episodes": high["episodes"],
        "positive_update_count": len(row["oxygen_updates"]),
        "candidate_count": len(row["suspicious_oxygen_updates"]),
        "top_oxygen_increments": row["top_oxygen_increments"],
        "timing_comparison": _timing_comparison(heat, processed, row),
        "flow_support": row["flow_support"],
    }


def _selected_observations(case, heat, processed):
    index = int(np.searchsorted(heat.time_s, case["center_s"]))
    current = heat.process[index]
    previous = heat.process[index - 1]
    spectrum = np.median(heat.intensity[index - 1:index + 1], axis=1)
    return {
        "sequence": int(heat.sequence[index]),
        "raw_delta_q_m3": float(current[0] - previous[0]),
        "raw_delta_co2_m3_s": float(current[1] - previous[1]),
        "raw_delta_co_m3_s": float(current[2] - previous[2]),
        "spectrum_median_previous_w_per_cm2": float(spectrum[0]),
        "spectrum_median_current_w_per_cm2": float(spectrum[1]),
        "integral_flow_m3_s": float(processed["flow"][index]),
    }


def _plot_events(cases, inputs, output):
    if not cases:
        return
    fig, axes = plt.subplots(len(cases), 4, figsize=(15.5, 3.1 * len(cases)), squeeze=False)
    for case, (q_axis, step_axis, gas_axis, spectrum_axis) in zip(cases, axes):
        heat, processed = inputs[case["heat_id"]]
        center = case["center_s"]
        mask = abs(heat.time_s - center) <= SETTINGS["figure_half_width_s"]
        t = heat.time_s[mask]
        oxygen, co2, co = heat.process[mask].T
        q_axis.plot(t, oxygen, "o-", color="#315781", markersize=2.5, label="Raw Q")
        q_axis.plot(t, processed["signals"][0](t), color="#8454a3", lw=1.4, label="Fitted Q")
        q_axis.set_ylabel("Cumulative oxygen (m³)")
        q_axis.legend(loc="best", fontsize=8)
        q_axis.set_title(f'{case["heat_id"]}  @ {center:g} s', loc="left")
        increments = np.r_[np.nan, np.diff(heat.process[:, 0])]
        step_axis.vlines(t, 0, increments[mask], color="#286d81", linewidth=1.4)
        step_axis.set_ylabel("Raw adjacent ΔQ (m³)")
        gas_axis.step(t, co2, where="post", color="#28785d", label="CO₂ (raw)")
        gas_axis.step(t, co, where="post", color="#cd6647", label="CO (raw)")
        gas_axis.set_ylabel("Flue-gas volume flow (m³/s)")
        gas_axis.legend(loc="best", fontsize=8)
        spectrum_axis.plot(t, np.median(heat.intensity[mask], axis=1), "o-", color="#755290", markersize=2.3)
        spectrum_axis.set_ylabel("Raw spectrum median (W/cm²)")
        for ax in (q_axis, step_axis, gas_axis, spectrum_axis):
            for update in case["updates"]:
                ax.axvline(update["time_s"], color="#38404c", ls="--", lw=.9, alpha=.8)
            ax.set_xlabel("Time since first sample (s)")
            ax.grid(axis="y", alpha=.2)
    fig.suptitle("Observed oxygen updates and gas transitions for review", x=.055, ha="left")
    fig.tight_layout()
    fig.savefig(output, dpi=145)
    plt.close(fig)


def _plot_support(rows, inputs, overlap, output):
    threshold = SETTINGS["flow_threshold_m3_s"]
    progress_rows = [row for row in overlap if row["threshold_m3_s"] == threshold and row["progress"] is not None]
    n = len(rows)
    fig, (flow_axis, phase_axis, count_axis) = plt.subplots(
        3, 1, figsize=(12, 9), gridspec_kw={"height_ratios": [2.35, 2.4, 1.25]})
    names = [row["heat_id"] for row in rows]
    for index, heat_id in enumerate(names):
        q = inputs[heat_id][1]["flow"]
        lo, q25, mid, q75, hi = np.percentile(q, [5, 25, 50, 75, 95])
        flow_axis.vlines(index, lo, hi, lw=1.3, color="#315781")
        flow_axis.vlines(index, q25, q75, lw=10, color="#7198bc")
        flow_axis.scatter(index, mid, s=17, color="#193f65", zorder=3)
    flow_axis.axhline(threshold, color="#ca6749", ls="--", label=f"High-flow threshold {threshold:g} m³/s")
    flow_axis.set_xticks(np.arange(n), names)
    flow_axis.set_ylabel("Integral flow estimates (m³/s)")
    flow_axis.set_title("Each furnace: 5th–95th percentile, interquartile range and median", loc="left")
    flow_axis.legend(loc="upper right", fontsize=8)
    flow_axis.grid(axis="y", alpha=.21)

    medians = np.array([[entry["median_flow_m3_s"] for entry in item["flow_support"]["by_progress"]]
                        for item in rows], dtype=float)
    sections = [f'{100 * row["progress"][0]:g}–{100 * row["progress"][1]:g}%'
                for row in progress_rows]
    image = phase_axis.imshow(medians, aspect="auto", cmap="Blues")
    phase_axis.set_xticks(np.arange(len(sections)), sections)
    phase_axis.set_yticks(np.arange(n), names)
    for (i, j), median in np.ndenumerate(medians):
        if np.isfinite(median):
            color = "white" if median > np.nanmean([medians.min(), medians.max()]) else "#172941"
            phase_axis.text(j, i, f"{median:.1f}", va="center", ha="center", color=color, fontsize=8)
    phase_axis.set_title("Median reconstructed flow by cumulative oxygen progress", loc="left")
    fig.colorbar(image, ax=phase_axis, pad=.02, label="m³/s")
    x = np.arange(len(sections))
    any_high = [len(row["heats_with_any_high_samples"]) for row in progress_rows]
    sustained = [len(row["heats_with_sustained_high_episodes"]) for row in progress_rows]
    count_axis.bar(x - .17, any_high, .34, color="#9ab6cc", label="Any high-flow samples")
    count_axis.bar(x + .17, sustained, .34, color="#32648d", label="Sustained ≥4 s inside progress interval")
    count_axis.set_xticks(x, sections)
    count_axis.set_yticks(np.arange(max(any_high, default=0) + 1))
    count_axis.set_ylabel("Distinct heat count")
    count_axis.set_xlabel("Cumulative oxygen progress")
    count_axis.legend(loc="upper right", fontsize=8)
    count_axis.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(output, dpi=145)
    plt.close(fig)


def _csv_reports(rows, inputs, report):
    def update_rows():
        for row in rows:
            for update in row["suspicious_oxygen_updates"]:
                yield {"heat_id": row["heat_id"], **update,
                       "support_times_s": json.dumps(update["support_times_s"], separators=(",", ":"))}

    def joint_rows():
        for row in rows:
            h = row["heat_id"]
            for event in row["joint_gas_drops"]:
                observed = _selected_observations({"heat_id": h, "center_s": event["time_s"]}, *inputs[h])
                yield {"heat_id": h, **event, **observed,
                       "oxygen_update": json.dumps(event["oxygen_update"], separators=(",", ":"))}

    csv_write(report / "input_candidates.csv", list(update_rows()))
    csv_write(report / "input_joint_events.csv", list(joint_rows()))


def _summary_markdown(summary):
    rows = summary["per_heat"]
    counts = summary["update_status_counts"]
    details = []
    for case in summary["selected_examples"]:
        h, t = case["heat_id"], case["center_s"]
        if case["kind"] == "joint_drop":
            event = case["observations"]
            details.append(
                f'- **{h} · {t:g} s**。CO₂、CO 分别变化 {event["raw_delta_co2_m3_s"]:.2f}、'
                f'{event["raw_delta_co_m3_s"]:.2f} m³/s，同一记录的累计氧量增加 '
                f'{event["raw_delta_q_m3"]:.2f} m³。光谱全波段中值从 '
                f'{event["spectrum_median_previous_w_per_cm2"]:.0f} 变为 '
                f'{event["spectrum_median_current_w_per_cm2"]:.0f} W/cm²。')
        else:
            updates = "，".join(
                f'{item["time_s"]:g} s 增加 {item["delta_q_m3"]:.2f} m³'
                f'（邻域速率比 {item["rate_ratio"]:.2f}）' for item in case["updates"])
            start, end = case["episode"]["start_s"], case["episode"]["end_s"]
            details.append(f'- **{h} · {start:g}–{end:g} s**。长炉高流段内的更新对照见下列时刻。{updates}。')
    overlap = next(row for row in summary["flow_overlap"]
                   if row["threshold_m3_s"] == SETTINGS["flow_threshold_m3_s"] and row["progress"] is None)
    stages = [entry["heats_with_sustained_high_episodes"] for entry in summary["flow_overlap"]
              if entry["threshold_m3_s"] == SETTINGS["flow_threshold_m3_s"] and entry["progress"] is not None]
    same_coverage = sum(len(stage) == 1 for stage in stages)
    timing = max(rows, key=lambda row: row["timing_comparison"]["matched_peak_span_s"] or 0)
    timing_methods = "、".join(
        f'{item["source"]} D{item["window_s"]:g} {item["peak_s"]:g} s'
        for item in timing["timing_comparison"]["matched_window_maxima"])
    table = [
        "| 炉次 | 相邻 Q 持值率 | 最长持值跨度 (s) | PCHIP 求导零占比 | q>8 采样占比，PCHIP / 积分 | 待审更新数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        table.append(
            f'| {row["heat_id"]} | {row["repeat_fraction"]:.1%} | {row["longest_hold_span_s"]:g} | '
            f'{row["pchip_zero_fraction"]:.1%} | {row["pchip_high_sample_fraction"]:.1%} / '
            f'{row["integral_high_sample_fraction"]:.1%} | {row["candidate_count"]} |')
    return "\n".join([
        "# 第二问输入证据审查",
        "",
        f'十炉共记录 {sum(counts.values()):,} 次正向累计氧量更新。'
        f'按实际更新间隔换算速率后，{counts.get("suspicious_accumulated_update", 0)} 次超过待审阈值。'
        "审查保留官方观测和现有正式重建。候选计数用于确定复核范围，实测异常真值未知。",
        "",
        "## 氧量更新与同步骤降",
        "",
        "持值后的正向变化计作一次更新。速率除以上一次有效更新到本次的实际时间间隔，"
        "再与前后 16 秒内至少四次其他有效更新的速率中位数比较。速率比大于 3 进入待审列表。"
        "气体同步骤降要求同一个原始相邻样本内 CO₂ 下降超过 5 m³/s 且 CO 下降超过 10 m³/s。",
        "",
        "图中按两路跌幅之和排序选取前两个同步骤降，并从记录时长至少 500 秒的炉次中，"
        "选择积分重建 q>8 m³/s 持续段里邻域速率比最大的待审更新。"
        "同时展示该更新前后 1 秒内位于该炉最大增量清单上的相邻更新。",
        "",
        *details,
        "",
        "两个同步骤降样例中，光谱中值在一个炉次下降，在另一个炉次上升。现有迹象不足以指定共同的火焰熄灭锚点，"
        "同样无法区分采集刷新、累计补记和真实过程变化。"
        "前后独立流量窗的明细见 [同步骤降表](input_joint_events.csv)。",
        "",
        "![关键氧量与气体更新](input_joint_events.png)",
        "",
        "## 流量覆盖与峰时方法依赖",
        "",
        f'q>8 m³/s 且持续至少 4 秒的积分重建区间来自 '
        f'{len(overlap["heats_with_sustained_high_episodes"])} 炉'
        f'（{"、".join(overlap["heats_with_sustained_high_episodes"])}）。'
        f'按观测累计氧量增量占全记录增量的比例分层后，{len(stages)} 个进程区间中有 {same_coverage} 个的高流持续段只来自一炉。'
        "积分流量来自 8 秒节点的离线重建。原始累计量的逐点 PCHIP 导数仅用于方法对照。",
        "",
        *table,
        "",
        "以每炉前 120 秒内最强的原始 D16 正峰为中心，在其前后 16 秒内寻找 D4、D8 和 D16 的"
        "最大值。D_h 是后 h 秒平均流量减去前 h 秒平均流量。使用记录区间内支持的观测查询，"
        "分别比较原始 Q 与积分模型拟合的 Q。",
        f'本数据的匹配峰最大跨度来自 {timing["heat_id"]}，为 '
        f'{timing["timing_comparison"]["matched_peak_span_s"]:g} s（{timing_methods}）。'
        "同一搜索窗可能含有多个相邻峰，切换方法时最强峰可能换成另一个事件。该跨度只描述局部峰选择的方法依赖。设备刷新周期和真实时延仍需其他证据。",
        "",
        "![跨炉流量和氧量进程覆盖](input_support.png)",
        "",
        "## 数据与复现",
        "",
        "参数、官方附件与运行源码 SHA-256、逐炉计数及匹配峰明细见 "
        "[输入审查摘要](input_summary.json)。全部待审更新见 [候选表](input_candidates.csv)。"
        "逐次更新和完整邻域明细随复现写入 [完整审查输出](../../../output/q2_openloop/input_review_full.json)。",
        "",
        "```powershell",
        ".venv/Scripts/python.exe -m B.q2.input_evidence_report",
        "```",
        "",
    ])


def main():
    all_heats = heats()
    config_path = Path(__file__).with_name("optimized_config.json")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    processed = [robust_signals(heat, cfg["cleaning"], knot_s=SETTINGS["flow_knot_s"])
                 for heat in all_heats]
    audit = audit_inputs(all_heats, processed)
    inputs = {heat.heat_id: (heat, item) for heat, item in zip(all_heats, processed)}
    cases = _examples(audit["heats"])
    for case in cases:
        case["observations"] = _selected_observations(case, *inputs[case["heat_id"]])
    profiles = [_profile(*inputs[row["heat_id"]], row) for row in audit["heats"]]
    paths = [
        Path(__file__), Path(__file__).with_name("input_evidence.py"),
        Path(__file__).with_name("robust.py"), Path(__file__).with_name("core.py"),
        Path(__file__).with_name("common.py"), config_path, ROOT / "B/q1/io.py",
    ]
    summary = {
        "schema": 1,
        "mode": audit["mode"],
        "units": audit["units"],
        "audit_config": audit["config"],
        "report_config": SETTINGS,
        "reconstruction_cleaning": cfg["cleaning"],
        "inputs_sha256": {str(path.relative_to(ROOT).as_posix()): hash_file(path)
                          for _, _, path in discover(ROOT / "B/Data")},
        "sources_sha256": {path.relative_to(ROOT).as_posix(): hash_file(path) for path in paths},
        "update_status_counts": audit["update_status_counts"],
        "joint_drop_count": sum(len(row["joint_gas_drops"]) for row in audit["heats"]),
        "per_heat": profiles,
        "flow_overlap": audit["flow_overlap"],
        "selected_examples": cases,
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "input_review_full.json", audit)
    write_json(REPORT / "input_summary.json", summary)
    _csv_reports(audit["heats"], inputs, REPORT)
    _plot_events(cases, inputs, REPORT / "input_joint_events.png")
    _plot_support(profiles, inputs, audit["flow_overlap"], REPORT / "input_support.png")
    (REPORT / "input_review.md").write_text(_summary_markdown(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
