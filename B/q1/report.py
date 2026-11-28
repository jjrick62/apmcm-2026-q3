"""Build a human-readable review packet from completed, real run artifacts."""

from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import csv
import json
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .io import ROOT, hash_file, write_json
from B.report_layout import relocated_markdown
from .pipeline import progress
from .outliers import Quality
from .validate import integrity_check


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def comparison_plot(rows, folder):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    methods = ("B0", "B1", "M1T", "M1", "M2")
    heat_ids = sorted({row["heat_id"] for row in rows})
    for n, (key, title) in enumerate([("mae", "MAE (W/cm²)"),
                                     ("rmse", "RMSE (W/cm²)"),
                                     ("coverage", "Restored fraction")]):
        for j, method in enumerate(methods):
            subset = {row["heat_id"]: float(row[key]) for row in rows if row["method"] == method}
            axes[n].bar(np.arange(len(heat_ids))+(j-2)*.16,
                        [subset[h] for h in heat_ids], width=.16, label=method)
        axes[n].set_xticks(np.arange(len(heat_ids)), heat_ids, rotation=65, fontsize=7)
        axes[n].set_title(title)
    axes[0].legend(fontsize=8)
    fig.suptitle("Held-out heat confirmation | Same masks | Automatically screened local references")
    path = folder/"validation_comparison.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def report(config):
    output = ROOT/config["output_dir"]
    folder = ROOT/config["report_dir"]
    folder.mkdir(parents=True, exist_ok=True)
    runs = json.loads((output/"run_all.json").read_text(encoding="utf-8"))
    audit = json.loads((output/"audit/summary.json").read_text(encoding="utf-8"))
    validation = json.loads((output/"validation/manifest.json").read_text(encoding="utf-8"))
    checks = json.loads((output/"numerical_checks_all.json").read_text(encoding="utf-8"))
    per_heat = read_csv(output/"validation/per_heat.csv")
    detailed = read_csv(output/"validation/reconstruction.csv")
    detection = read_csv(output/"validation/detection.csv")
    case_records = json.loads((output/"validation/cases.json").read_text(encoding="utf-8"))
    no_reference_cases = sum("note" in case for case in case_records)
    folds = json.loads((output/"validation/folds.json").read_text(encoding="utf-8"))
    write_json(folder/"validation_integrity.json", integrity_check(validation["config"], case_records, folds))
    confirmation_seeds = validation["config"].get("confirmation_seeds", validation["config"]["validation_seeds"])
    issue_records = json.loads((folder/"known_issues.json").read_text(encoding="utf-8"))
    active_issues = [issue for issue in issue_records if issue["status"] == "open"]
    issue_status = ("仍有未处理的自动修复风险，详见 known_issues.json；结果不能视为已正确修复。"
                    if active_issues else
                    "Q1-ISSUE-01 已完成代码修订及真实片段回查，修订后的十炉结果等待人工审查；这不代表真实光强已知。")
    reproduction_path = output/"reproduction.json"
    reproduction = json.loads(reproduction_path.read_text(encoding="utf-8")) if reproduction_path.exists() else None
    test_root = ET.parse(output/"tests.xml").getroot()
    suites = [test_root] if test_root.tag == "testsuite" else test_root.findall(".//testsuite")
    test_count = sum(int(s.get("tests", 0)) for s in suites)
    test_failures = sum(int(s.get("failures", 0))+int(s.get("errors", 0)) for s in suites)
    if test_failures:
        raise ValueError("Resolve test failures before generating the review packet")
    if len(runs) != 10 or len(checks) != 10 or not all(row["source_unchanged"] for row in runs):
        raise ValueError("Report requires completed ten-heat outputs and unchanged source hashes")
    comparison_plot(per_heat, folder)
    selected = validation["selected_candidate"]
    selected_config = json.loads((output/"validation/selected_config.json").read_text(encoding="utf-8"))
    review_date = datetime.now(ZoneInfo("America/Los_Angeles")).date().isoformat()
    experiment_date = validation["created_at"].split("T")[0]
    total_outliers = sum(row["outlier"] for row in runs)
    total_repaired = sum(row["repaired_time"]+row["repaired_wavelength"] for row in runs)
    total_unresolved = sum(row["unresolved"] for row in runs)
    unresolved_locations = []
    for row in runs:
        if not row["unresolved"]:
            continue
        h = row["heat_id"]
        with np.load(output/"processed"/f"{h}.npz", allow_pickle=False) as z:
            quality = z["quality"]
            positions = np.argwhere((quality & int(Quality.UNRESOLVED)) != 0)
            t, w = z["time_s"], z["wavelength_nm"]
            with np.load(output/"raw"/f"{h}.npz", allow_pickle=False) as raw:
                original = raw["intensity"]
            for i, j in positions:
                unresolved_locations.append({"heat_id": h, "excel_row": int(i+2),
                                             "excel_column": int(j+2), "time_s": float(t[i]),
                                             "wavelength_nm": float(w[j]), "original": float(original[i, j]),
                                             "quality_flags": [flag.name for flag in Quality
                                                               if quality[i, j] & int(flag)],
                                             "reason": "No admissible two-sided support; persistent features cannot use a continuum replacement"})
    write_json(folder/"unresolved.json", unresolved_locations)
    if any("persistent_feature" not in row for row in runs):
        raise ValueError("Regenerate all heat outputs using the persistent-feature guard first")
    table = ["| 炉号 | 异常候选并排除 | 已修复 | 持久谱特征保护 | 待复核结构单元 | 共同上限 | 未解决 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in runs:
        table.append(f"| {row['heat_id']} | {row['outlier']} | "
                     f"{row['repaired_time']+row['repaired_wavelength']} | {row['persistent_feature']} | {row['structure']} | "
                     f"{row['ceiling']} | {row['unresolved']} |")
    metric_table = ["| 方法 | 炉均 MAE | 炉均 RMSE | 炉均覆盖率 |",
                    "| --- | ---: | ---: | ---: |"]
    group_rows = []
    for group in ("ALL", "G1", "G2"):
        for method in ("B0", "B1", "M1T", "M1", "M2"):
            sub = [r for r in per_heat if r["method"] == method and
                   (group == "ALL" or r["grid_group"] == group)]
            means = {k: float(np.mean([float(r[k]) for r in sub])) for k in ("mae", "rmse", "coverage")}
            group_rows.append({"group": group, "method": method, **means})
            if group == "ALL":
                metric_table.append(f"| {method} | {means['mae']:.3f} | {means['rmse']:.3f} | {means['coverage']:.2%} |")
    with (folder/"group_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(group_rows[0]))
        writer.writeheader()
        writer.writerows(group_rows)
    overall = {row["method"]: row for row in group_rows if row["group"] == "ALL"}
    rmse_reduction = 1-overall["M1"]["rmse"]/overall["B0"]["rmse"]
    coverage_note = (f"两者平均覆盖率同为 {overall['M1']['coverage']:.2%}"
                     if np.isclose(overall["B0"]["coverage"], overall["M1"]["coverage"], atol=1e-12, rtol=0)
                     else f"B0 覆盖率 {overall['B0']['coverage']:.2%}，M1 为 {overall['M1']['coverage']:.2%}，须合并解读")
    # Averages by difficulty expose zero-coverage blocks rather than hiding them.
    kind_table = ["| 留出类型 | M1 成功恢复点 / 留出点 | 覆盖率 | 恢复点 MAE |",
                  "| --- | ---: | ---: | ---: |"]
    kind_summaries = {}
    for kind in sorted({r["kind"] for r in detailed}):
        subset = [r for r in detailed if r["kind"] == kind and r["method"] == "M1"]
        count = sum(int(r["targets"]) for r in subset)
        restored = sum(int(r["restored"]) for r in subset)
        error = sum(float(r["mae"])*int(r["restored"]) for r in subset if r["mae"])
        mae = f"{error/restored:.3f}" if restored else "不可用"
        kind_summaries[kind] = {"targets": count, "restored": restored,
                                "coverage": restored/max(1, count), "mae": mae}
        kind_table.append(f"| {kind} | {restored} / {count} | {restored/max(1,count):.2%} | {mae} |")
    detection_table = ["| 注入形态 | M1 严格异常召回率 | 包含结构候选的召回率 |",
                       "| --- | ---: | ---: |"]
    recall_by_kind = {}
    for kind in sorted({r["kind"] for r in detection}):
        subset = [r for r in detection if r["kind"] == kind and r["method"] == "M1" and r["recall"]]
        recall_by_kind[kind] = float(np.mean([float(r['recall']) for r in subset]))
        detection_table.append(f"| {kind} | {recall_by_kind[kind]:.2%} | "
                               f"{np.mean([float(r['suspect_recall']) for r in subset]):.2%} |")
    gallery = []
    for row in runs:
        h = row["heat_id"]
        gallery.append(f"| {h} | [三维图](../../output/q1/figures/{h}_surface.png) | "
                       f"[完整热图](../../output/q1/figures/{h}_heatmap.png) | "
                       f"[局部对比](../../output/q1/figures/{h}_local_evidence.png) | "
                       f"[切片](../../output/q1/figures/{h}_slices.png) |")
    replay_note = ("已独立重跑并逐元素比较：" + "、".join(r["heat_id"] for r in reproduction["heats"]) + "。"
                   if reproduction else "尚未进行独立重跑比较。")
    source = f"""# 第一问：题目分析、方法选择与实验结论

整理日期：{review_date}；实验快照日期：{experiment_date}。本文重新组织已有实验，不代表重新运行了全部实验。

**当前阶段是“分析题目 → 选择方法 → 做实验 → 得出结论”。** 本文供人类理解、判断和验收这些工作，正式论文写作与定稿不在当前任务范围内。人工意见统一记录在 [验收清单](../../../docs/acceptance.md)，本报告不代填“通过”。

## 先看当前判断

| 要判断的事情 | 本轮得到的结论 | 仍需注意 |
| --- | --- | --- |
| 能否形成十炉连续谱图 | 已生成完整观测范围的十炉主图、总览和质量图 | 有 {total_unresolved} 个点支撑不足，保留不可用；曲面仅在有数据支持处求值 |
| 方法选择有没有实验依据 | M1 对相同留出任务的炉均 RMSE 比 B0 低约 {rmse_reduction:.1%}；{coverage_note} | 这是自动筛选背景上的局部遮盖实验，不代表全部原始数据或真实异常的精度 |
| 异常检测是否已充分解决 | 已建立保守检测、原因标记和修复追溯 | 点异常注入严格召回率约 {recall_by_kind['point']:.0%}，仍有明显漏检，不能宣称已清除全部异常 |
| 已发现的误修是否处理 | Q1-ISSUE-01 已修订并做真实片段和回归测试复验 | 没有真实峰高标签，仍需人审局部修复是否合理 |
| 本阶段该验收什么 | 题意理解、方法依据、实验公平性、结果解释和结论边界 | 不以论文格式、文风或定稿作为验收要求 |

只想快速验收，可先读第 2、5、6 节，再看第 4 节的图；第 7 节保留追溯和复现细节。

## 1. 题目理解与数据核查

### 第一问到底要求什么

赛题要求对附件 1–10 的离散光谱去异常、连续重建，并绘制全部十炉的三维谱图。每一炉的数据是一张“时间 × 波长”的强度矩阵，需要构造能在两方向任意有效位置求值的连续曲面。

| 题目要求 | 转换成分析任务 | 怎么判断有没有做对 |
| --- | --- | --- |
| 光谱中有异常点 | 区分孤立尖点、真实窄谱峰、整体过程变化和共同上限记录 | 看双向邻域、原因掩膜和前后对比，而不是把高值一律删除 |
| 离散数据连续重建 | 先修复有支撑的小缺口，再明确时间和波长方向的连续函数 | 检查非原始位置查询、连续性、非负性及不可用区域 |
| 十炉连续三维图 | 用每炉真实坐标覆盖完整流程 | 十炉无遗漏，坐标和单位正确，能追到原始与修复数据 |

本问是离线重建问题，允许使用前后观测；烟气时延和实时融合预测分别留到第二、三问。

### 数据为什么会影响方法

每炉有 2047 个波长通道，时间点数量实际为 775–1555，各炉采样间隔为 0.5 s。前四炉波长范围是 340.535–1027.963 nm，后六炉是 339.390–1023.303 nm，组内坐标相同、组间不同，且间距并不均匀。因此逐炉读取真实表头，不把不同炉次强制拼到同一列坐标。

本次原始光谱没有空值、非有限值、零值或负值；有限正数里依然可能有异常。65535 的重复上限和前三通道时序相同是需要解释的测量模式，单独标记并保留原值。原文及完整技术计划见 [赛题 PDF](../../2026%20APMCM%20Problem%20B.pdf)与 [plan1.md](../../../docs/plan1.md)。

### 实际处理范围

处理全部 {audit['heats']} 炉、{audit['spectral_values']:,} 个光谱观测，使用各炉真实时间和波长坐标。主线是双向稳健判别、整帧变化保护、开发验证选择补值方向及双线性连续曲面，最终配置由开发片段选择为 `{selected}`。

共排除 {total_outliers:,} 个普通异常候选，修复 {total_repaired:,} 个，实际数据中留下 {total_unresolved:,} 个未解决点。所有未排除的观测保持原样，原始附件哈希未改变。结构候选保留原值，其数量不代表确认异常数量。

{chr(10).join(table)}

共同上限 65535 的 {audit['ceiling_count']:,} 个记录和前三通道重复模式均保留质量标记；未估计不可辨识的真实截顶峰高。

## 2. 方法怎样选择，为什么这样选

### 方法组成与选择依据

| 环节 | 本轮选择 | 选择依据与取舍 |
| --- | --- | --- |
| 异常识别 | 时间、波长两方向局部中位数与 MAD，双向同时偏离才作为孤立候选 | 真实窄谱峰可能只在波长方向突出，单方向容易误判；双向规则保守，也会漏掉一部分异常 |
| 整帧与成片变化 | 标记结构候选，保留原始值供复核 | 火焰状态转变也会使一大片波长同步改变，不能直接抹平 |
| 短缺口补点 | 开发实验比较时间优先与波长优先，当前选择波长优先 | 初版时间优先未胜过基线；数据存在快速亮度变化，邻波长在同帧内往往更能提供参照 |
| 持久谱特征 | 用同帧中心/背景比值的时间支撑恢复当前强度 | 避免波长补点削峰，也避免把过去的绝对亮度强加给当前帧 |
| 连续曲面 | 主方案采用双线性；分方向 PCHIP 为对照 | 双线性满足连续性、局部性和非负性，易于核验；更高阶是否值得使用由实验判断 |
| 截顶或支撑不足 | 保留质量标记；缺乏可信支撑就返回不可用 | 不从截顶平台臆造真实峰高，也不跨大缺口强行补出平滑图 |

这里的 MAD 是衡量邻域波动的稳健尺度，不是已知的仪器噪声。阈值和窗口来自开发比较，不能把“超过阈值”直接当成真实异常标签。

当前制图参数来自 `{selected}`：时间半窗 {selected_config['time_half_window_s']:g} s、波长半窗 {selected_config['wavelength_half_window_nm']:g} nm、异常阈值 {selected_config['threshold']:g}、时间修复两侧端点最大跨度 {selected_config['max_time_gap_s']:g} s、波长跨度 {selected_config['max_wavelength_gap_nm']:g} nm。这些是本轮验证过的配置，不是对其他钢厂或新炉次已证明最优的参数。

### 谱特征保护具体在做什么

可以把它理解为：先估计每帧的邻波长背景亮度 C，再观察这个通道相对背景的比例 R=I/C；沿时间插值 R 后，乘以当前帧背景。它保留相对谱形，同时允许整帧亮度快速变化。当前待补中心值不参与背景估计。第 4 节给出实际误修及修订图。

### 用什么对照检验选择

| 标记 | 方法 | 主要检验什么 |
| --- | --- | --- |
| B0 | 无异常检测，线性补点与双线性曲面 | 增加清洗和复杂处理到底有没有收益 |
| B1 | 时间方向检测与线性补点 | 加入波长证据是否有帮助 |
| M1T | 双向检测与相同特征保护，其余点时间优先 | 是否需要改变初始的时间优先假设 |
| M1 | 双向检测、特征保护、开发选定补值顺序与双线性曲面 | 当前主流程的综合表现 |
| M2 | 与 M1 相同的节点修复，改用分方向 PCHIP 曲面 | 更高阶连续函数能否改善非原节点查询 |

## 3. 实验怎么做，结果说明什么

### 实验设计与可比性

验证对十炉逐一留出，每折仅以其他九炉的开发损失选参。开发片段位于前 50%，使用 2026–2030 五个种子；最终确认片段位于最后 40%，使用 {confirmation_seeds} 种子，并排除此前已作为确认目标的 {sum(validation.get('excluded_prior_target_counts', {}).values()):,} 个单元，排除清单随代码保存。局部窗口为 80×120，采样同时含随机波段和自动选择的强谱段；它不是完整光谱全时段的穷尽精度评估。

首轮时间优先实验的主方案炉均 RMSE 为 4994.79，未优于原始基线的 4967.06。该轮结果作为探索性证据保留，之后在开发片段检验了修复方向；下述新确认是同十炉中的新遮盖目标，不能视为来自独立新炉的外部验证。

共比较 {validation['reconstruction_rows']} 组重建结果和 {validation['detection_rows']} 组检测结果。下表先在每炉内按恢复点汇总，再对十炉等权平均；覆盖率必须与误差一起阅读，方法间覆盖范围不完全相同时不能只按误差排序。

另有 {no_reference_cases} 个遮盖案例在剔除既往评分单元、共同上限和自动可疑背景后没有可用参考，已在 cases.json 注明并未计作零误差。验证覆盖率的分母是本次遮盖的可信参考点，不是全部原始光谱单元。

{chr(10).join(metric_table)}

![逐炉方法对照](./validation_comparison.png)

各方法使用同一批留出位置。M1 与 M2 的节点修复相同，因此在原节点遮盖补值上的误差可能相同，未见整行、整列查询才直接检验曲面差异。M2 遇到有未解决缺口的查询网格时统一退回双线性，避免区域切换造成数值接缝。

分组结果见 [group_metrics.csv](./group_metrics.csv)，完整逐炉结果见 [per_heat.csv](../../output/q1/validation/per_heat.csv)。最终制图使用全体开发片段选出的参数，各折确认结果仍使用各折独立选择的参数。

M2 在确认实验中的部分误差指标更低，但确认分数不用于事后更换最终模型；本次交付保留开发流程预先冻结的双线性主模型。若后续采用高阶曲面，应在新的开发与确认流程中检查峰形、边界及稳定性。[验证完整性核查](./validation_integrity.json)记录了逐炉排除和已评分目标的零重叠检查。

### 不同缺口的恢复能力

{chr(10).join(kind_table)}

大块缺失和边界支撑不足时，方法可以拒绝恢复；上表中的拒绝仍计入覆盖率分母。实际附件没有原始缺失，大块遮盖失败不能隐藏，也不能推断实际附件所有异常的修复都准确。

实际处理留下的不可用位置逐一列在 [unresolved.json](./unresolved.json)，包含炉次、原表单元格、时间、波长与原因，可直接定位复核。

### 注入识别与保守保护

{chr(10).join(detection_table)}

严格召回只统计自动排除的异常；含结构候选的召回还统计“提示复核但保留”的单元。整帧扰动可能来自真实过程，保守策略不会自动删除，因而两类召回应分开解读。精确率、F1、背景误报和逐种子波动见 [detection.csv](../../output/q1/validation/detection.csv)。

参考背景由自动规则筛选，尚未逐点人工确认；因此半合成注入指标不是现场异常的真值召回率。峰位、峰高、半高宽和面积的局部对照在 [reconstruction.csv](../../output/q1/validation/reconstruction.csv)，半高宽触及窗口边缘或信息不足时不报数值。

## 4. 结果图与已发现问题

[十炉三维总览](../../output/q1/figures/all_heats_overview.png)

![十炉连续光谱总览](../../output/q1/figures/all_heats_overview.png)

总览用于比较各炉形态，细看峰和异常应打开下面的单炉图。颜色明亮或曲面平滑本身不能证明数值更准确。

| 炉号 | 三维主图 | 原始/修复/质量 | 典型位置前后对照 | 时间与波长切片 |
| --- | --- | --- | --- | --- |
{chr(10).join(gallery)}

各图使用相同的强度范围和观察角度，时间与波长范围按各炉实际坐标展示。三维显示网格预算为约 180×600，并加入部分强峰所在坐标；完整原网格另以热图提供。图注说明截顶与不可用区，显示加密不代表采样时间分辨率高于 0.5 s。

局部对比的位置由规则自动选取，属于待审候选；尤其整帧火焰变化和窄谱峰需要人结合邻域判断。初版曾把附件 5 的一处整帧增强中的点误列为尖点，后加入广泛时间跳变保护并用真实片段与回归测试复核，最终结果按新版重新生成。

波长优先的局部图还暴露了持久窄谱线被削弱的问题。[首轮保护样例（历史记录）](./peak_guard_check.json)保留原始值、当时的保护前后估计和支撑点；当前修订后的数值以 issue_01_replay.json 为准，估计均不是已知真实峰高。

随后回查发现原保护规则把不同帧的通道中位数拼成了假特征，还会把历史绝对强度强加于当前高亮度帧；已用同帧背景比值恢复取代，并以两项先失败后通过的回归测试和真实片段复验。[修订前后对照](./issue_01_replay.json)同时保留原值、旧估计、新估计和背景支撑。

![同一输入与检测掩膜下的修订对照](./issue_01_comparison.png)

## 5. 本阶段结论：什么成立，什么还不成立

| 当前判断 | 支持它的证据 | 结论边界 |
| --- | --- | --- |
| 已建立满足坐标与连续性要求的可复现流程 | 十炉图表、任意位置查询、节点与连续性检查 | 有 {total_unresolved} 个点不能可靠恢复；只在有效域讨论连续曲面 |
| 在本轮局部确认中，M1 重建误差低于简单基线 | 炉均 RMSE 从 {overall['B0']['rmse']:.2f} 降到 {overall['M1']['rmse']:.2f}；{coverage_note} | 衡量的是被遮盖的自动筛选观测，不是真实无噪声光强 |
| 时间优先不应作为未经检验的默认假设 | 同批参考上 M1T RMSE 为 {overall['M1T']['rmse']:.2f}，M1 为 {overall['M1']['rmse']:.2f}；真实样例显示亮度快速变化 | 目前支持本数据与本参数范围，不保证所有工况都应波长优先 |
| M2 是值得继续验证的候选 | 确认 RMSE 为 {overall['M2']['rmse']:.2f}，比 M1 更低 | 不能看过确认结果后直接替换方法，再声称替换后的选择是独立验证过的 |
| 异常检测仍有明显改进空间 | 点异常注入严格召回率约 {recall_by_kind['point']:.0%}，整帧异常主要只标记复核 | 不能验收为“真实异常已全部识别或消除” |
| 长缺口、边界和整行时间恢复是当前弱项 | 5×5 块恢复率 {kind_summaries['block5']['coverage']:.0%}，边界为 {kind_summaries['edge']['coverage']:.0%}；整行留出 MAE 为 {kind_summaries['removed_row']['mae']} | 图上允许保留缺口；不能把未恢复样本从覆盖率分母中抹去 |
| Q1-ISSUE-01 的已知计算机制已修订 | 同帧配对恢复、真实片段前后图、先失败后通过的回归测试 | 缺乏真实峰高标签，仍需人判断局部形状及估计是否合理 |

当前方法选择是：保留 M1 作为本阶段可复现的主流程，以 M2 为下一轮高阶曲面对照；保留结构候选、共同上限及不可用标记，不把不确定观测悄悄变成“正常真值”。

若继续实验，优先顺序建议为：先审查真实窄峰与整体变化的误报和漏检，再用固定样本比较检测判据，随后研究整行恢复与大缺口的能力，最后在新的开发/确认划分中检验是否采用 M2。这些是下一步建议，不是本轮已完成的结果。

本问输入端使用未来时刻信息，结论限定为离线重建；第三问需要另建因果预处理。第二问的烟气时延、第三问的实时预测精度尚不在本报告范围内。

## 6. 人类如何验收本阶段工作

本文应当足以解释整个分析链条。需要填写结论时再打开 [acceptance.md](../../../docs/acceptance.md)；所有人工状态仍以该文件为准。

| 审查问题 | 在本文看哪里 | 人需要判断什么 | 对应验收条目 |
| --- | --- | --- | --- |
| 是否理解了第一问 | 第 1 节的要求拆解与数据差异 | 三项题面要求是否覆盖，真实坐标是否被正确保留 | Q1-01、Q1-02、Q1-16 |
| 方法选择是否有依据 | 第 2 节的环节、取舍和对照方法 | 每个主要选择是否能由数据特点或对照实验解释 | Q1-03、Q1-12、Q1-13 |
| 实验是否支持结论 | 第 3 节的划分、误差、覆盖率和失败情况 | 是否区分选参与确认，是否隐藏失败或使用过度结论 | Q1-09、Q1-10、Q1-11、Q1-12 |
| 修复是否破坏真实结构 | 第 4 节局部图，重点看 209 s 与 4.5 s 两个真实样例 | 原始、旧估计、新估计的差异是否合理，是否仍有削峰或抹平转折 | Q1-04、Q1-05、Q1-06、Q1-15 |
| 十炉图和不可用区是否交代清楚 | 第 4 节图表以及第 3 节不可用列表 | 炉号、轴、单位、质量标记与缺口是否清楚 | Q1-07、Q1-08、Q1-14 |
| 最后结论是否守住证据范围 | 第 5 节逐项判断 | 是否可以接受当前阶段结论，仍需补哪些实验 | Q1-16 |

验收意见可以写成：“我认可哪些分析和结论；哪些方法选择还需依据；哪些样例需要重查；下一轮要补什么实验。”当前不要求论文结构、正式表述、排版或定稿；也不能仅因为代码运行成功就把方法效果判为通过。

## 7. 证据索引与复现（按需查阅）

自动测试共 {test_count} 项通过，失败及错误共 {test_failures} 项，包含直接读取真实附件、谱峰保护、非均匀坐标、缺口边界和选参隔离；原始测试记录见 [tests.xml](../../output/q1/tests.xml)。

每炉检查 2000 个原节点、500 个内部查询和域外行为，并在单元边界两侧逐级减小距离检查连续性；结果见 [numerical_checks_all.json](../../output/q1/numerical_checks_all.json)。这些检查验证实现性质，不替代插值精度实验。

{replay_note}详情见 [reproduction.json](../../output/q1/reproduction.json)。

审计入口：[summary.csv](../../output/q1/audit/summary.csv)、[summary.json](../../output/q1/audit/summary.json)。完整配置、代码哈希、依赖版本、输入哈希和实测运行信息见 [运行清单](../../output/q1/manifest.json)，各折选参依据见 [folds.json](../../output/q1/validation/folds.json)，实际遮盖和注入位置见 [cases.json](../../output/q1/validation/cases.json)。

在仓库根目录使用 64 位 Python 环境运行：

```powershell
uv venv --python cpython-3.12-windows-x86_64-none .venv
uv pip install --python .venv/Scripts/python.exe -r B/q1/requirements.txt
.venv/Scripts/python.exe -m B.q1 audit --config B/q1/config.json
.venv/Scripts/python.exe -m pytest B/q1/tests -q
.venv/Scripts/python.exe -m B.q1 validate --config B/q1/config.json --split leave-one-heat-out
.venv/Scripts/python.exe -m B.q1 run --all --config B/output/q1/validation/selected_config.json
.venv/Scripts/python.exe -m B.q1 verify --heat 6B03205 --config B/q1/config.json
.venv/Scripts/python.exe -m B.q1 report --config B/q1/config.json
```

已有环境直接复用；全部十炉的独立重跑可用 `verify --all` 替换单炉命令。每次命令按真实结果追加 process.md，算法命令不写入人工通过结论。

"""
    from .optimization_report import build_section
    optimization_folder = ROOT / 'B/reports/q1/optimization'
    optimization_folder.mkdir(parents=True, exist_ok=True)
    optimization = build_section(optimization_folder)
    if optimization:
        latest = json.loads((optimization_folder/"optimization_summary.json").read_text(encoding="utf-8"))
        a, b = latest["means"]["baseline"], latest["means"]["selected"]
        headline = ("\n\n**最新优化结论（第 8 节）：** "
                    f"同批确认覆盖率 {a['coverage']:.2%} → {b['coverage']:.2%}，"
                    f"局部注入召回 {a['recall_local']:.2%} → {b['recall_local']:.2%}，"
                    f"整帧含复核召回保持 {b['whole_frame_suspect_recall']:.2%}；"
                    "共同恢复点误差未稳定改善，整行与 wave5 仍是弱项。"
                    "新旧结果均保留，人工验收仍待填写。")
        source = source.replace("\n\n整理日期", headline+"\n\n基线整理日期", 1)
        source = source.replace("## 先看当前判断", "## 基线判断（最新结果见第 8 节）")
        source = source.replace("可先读第 2、5、6 节", "可先读第 8 节，再读第 2、5、6 节")
        source = source.replace("## 5. 本阶段结论", "## 5. 基线阶段结论")
        source = source.replace("当前方法选择是：", "基线阶段的方法选择是：")
        source = source.replace("若继续实验，优先顺序建议为：", "基线结束时的后续实验建议为：")
        source = source.replace("这些是下一步建议，不是本轮已完成的结果。",
                                "这些建议的后续执行与最新结论见第 8 节。")
        source = source.replace("## 1.",
            "> 最新优化结果见第 8 节；第 1–7 节保留基线实验，数值来自不同确认目标。\n\n## 1.", 1)
        source += optimization
    review = ROOT / 'B/reports/q1/review.md'
    source = relocated_markdown(source.rstrip()+"\n", "B/reports/q1/review.md", review)
    review.write_text(source, encoding="utf-8")
    write_json(folder/"summary.json", {"heats": 10, "outliers": total_outliers,
                                      "repaired": total_repaired, "unresolved": total_unresolved,
                                      "selected_candidate": selected,
                                      "selected_config_sha256": hash_file(output/"validation/selected_config.json"),
                                      "exclusion_ledger_sha256": hash_file(ROOT/config["exclude_prior_confirmation"]),
                                      "validation_group_metrics": group_rows,
                                      "optimization_summary": "../optimization/optimization_summary.json" if optimization else None,
                                      "manual_acceptance": "pending"})
    evidence = {
        "Q1-01": "../B/output/q1/audit/summary.csv",
        "Q1-02": "../B/output/q1/audit/summary.json",
        "Q1-03": "../B/output/q1/audit/6C02057.json",
        "Q1-04": "../B/output/q1/figures/6B03205_local_evidence.png",
        "Q1-05": "../B/reports/q1/baseline/known_issues.json",
        "Q1-06": "../B/output/q1/processed/6B03205_repairs.json",
        "Q1-07": "../B/reports/q1/baseline/unresolved.json",
        "Q1-08": "../B/output/q1/numerical_checks_all.json",
        "Q1-09": "../B/output/q1/validation/detection.csv",
        "Q1-10": "../B/output/q1/validation/reconstruction.csv",
        "Q1-11": "../B/output/q1/validation/reconstruction.csv",
        "Q1-12": "../B/output/q1/validation/folds.json",
        "Q1-13": "../B/reports/q1/baseline/validation_comparison.png",
        "Q1-14": "../B/output/q1/figures/all_heats_overview.png",
        "Q1-15": "../B/output/q1/figures/6B03205_heatmap.png",
        "Q1-16": "../B/reports/q1/review.md"}
    checklist = ROOT/"docs/acceptance.md"
    lines = checklist.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) >= 7 and cells[1] in evidence:
            identifier = cells[1]
            if cells[-2] not in ("待提交", "待审"):
                continue  # Existing human conclusions belong to the reviewer.
            path = evidence[identifier]
            cells[-3] = f"[证据]({path})"
            cells[-2] = "待审"
            lines[index] = "| " + " | ".join(cells[1:-1]) + " |"
    text = "\n".join(lines)+"\n"
    text = text.replace("该成果入口及下列算法产物当前尚未生成。",
                         "本次成果入口为 [review.md](../B/reports/q1/review.md)，下列证据已生成并等待人工审查。")
    text = text.replace("所有条目当前均未由人类签署。", "已有人工结论按表保留，新增算法成果等待审查。")
    text = text.replace("| 第一问成果 | 待提交 | 待填写 | 待提交 | 未审 |",
                        "| 第一问成果 | [summary.json](../B/reports/q1/baseline/summary.json) | 待填写 | 待审，逐项待填写 | 未审 |")
    checklist.write_text(text, encoding="utf-8")
    progress("Q1-P7：按题意分析、方法选择、实验设计与结论重整第一问统一阅读报告，明确证据、能力不足及人类验收问题",
             "按统一报告审查本阶段分析与实验结论，依据意见安排下一轮实验；当前不开展论文定稿。")
    print(f"report: {review}", flush=True)
