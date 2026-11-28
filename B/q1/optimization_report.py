"""Append the latest completed optimization evidence to the one human review page."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .io import ROOT, hash_file, write_json


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def build_section(folder):
    output = ROOT/'B/output/q1_optimization_v2'
    native = ROOT/'B/output/q1_optimized'
    if not (output/'summary.json').exists() or not (native/'reproduction.json').exists():
        return ''
    summary = json.loads((output/'summary.json').read_text(encoding='utf-8'))
    case_records = json.loads((output/'confirmation_cases.json').read_text(encoding='utf-8'))
    reconstruction_cases = [r for r in case_records if not r['kind'].startswith('injection_')]
    summary['reference_case_count'] = sum(bool(r.get('reference')) for r in reconstruction_cases)
    summary['unscored_case_count'] = len(reconstruction_cases)-summary['reference_case_count']
    folds = json.loads((output/'folds.json').read_text(encoding='utf-8'))
    runs = json.loads((native/'run_all.json').read_text(encoding='utf-8'))
    reproduction = json.loads((native/'reproduction.json').read_text(encoding='utf-8'))
    assert len(runs) == len(reproduction['heats']) == 10
    assert all(r['source_unchanged'] and r['normal_nodes_unchanged'] for r in runs)
    assert all(r['values_identical'] and r['flags_identical'] for r in reproduction['heats'])
    detection = read_csv(output/'confirmation_detection.csv')
    development = read_csv(output/'development_per_heat.csv')
    fields = ['coverage', 'mae', 'rmse', 'common_mae', 'common_base_mae',
              'recall_local', 'screened_fpr', 'whole_frame_suspect_recall']
    summary['means'] = {m: {k: float(np.mean([r[k] for r in summary['per_heat'] if r['method'] == m]))
                            for k in fields} for m in ('baseline', 'selected')}
    summary['development'] = development
    summary['detection_by_kind'] = []
    for kind in ('point', 'time3', 'wave3', 'block3', 'whole_frame'):
        for m in ('baseline', 'selected'):
            ds = [r for r in detection if r['kind'] == kind and r['method'] == m]
            summary['detection_by_kind'].append({'kind': kind, 'method': m, **{
                k: float(np.mean([float(r[k]) for r in ds if r[k]]))
                for k in ('recall', 'suspect_recall', 'screened_background_fpr')}})
    delta = np.array([r['common_mae']-r['common_base_mae'] for r in summary['per_heat']
                      if r['method'] == 'selected'])
    rng = np.random.default_rng(2080)
    summary['common_mae_difference_95pct'] = np.quantile(
        np.mean(rng.choice(delta, size=(10000,len(delta))), axis=1), [.025,.975]).tolist()
    summary['native_totals'] = {key: sum(r[key] for r in runs) for key in
                                ('outlier', 'repaired_time', 'repaired_wavelength', 'unresolved',
                                 'extended_support', 'one_sided', 'ceiling', 'structure')}
    summary['frozen_manifest_sha256'] = {name: hash_file(output/name) for name in
                                        ('protocol.json', 'development_manifest.json',
                                         'confirmation_manifest.json', 'folds.json', 'exclusions.json')}
    summary['fixed_exclusions_sha256'] = hash_file(ROOT/'B/q1/optimization_exclusions.json')
    # Real cases previously requiring human review remain visible under the new profile.
    summary['real_peak_replay'] = []
    for heat, i, j in [('6C02057', 418, 1337), ('6C02057', 9, 118)]:
        with np.load(ROOT/f'B/output/q1/raw/{heat}.npz', allow_pickle=False) as raw:
            original = float(raw['intensity'][i,j])
        with np.load(native/f'processed/{heat}.npz', allow_pickle=False) as data:
            value = data['intensity_repaired'][i,j]
            summary['real_peak_replay'].append({'heat_id': heat, 'row_index': i,
                'wavelength_index': j, 'time_s': float(data['time_s'][i]),
                'wavelength_nm': float(data['wavelength_nm'][j]), 'original': original,
                'estimate': float(value) if np.isfinite(value) else None,
                'quality': int(data['quality'][i,j]), 'human_status': 'pending'})
    write_json(folder/'optimization_summary.json', summary)
    write_json(folder/'optimization_protocol.json', json.loads((output/'protocol.json').read_text()))
    write_json(folder/'optimization_folds.json', folds)
    for file, new in [('confirmation_per_heat.csv', 'optimization_per_heat.csv'),
                      ('confirmation_reconstruction.csv', 'optimization_cases.csv'),
                      ('confirmation_detection.csv', 'optimization_detection.csv')]:
        (folder/new).write_bytes((output/file).read_bytes())
    for name in ('run_all.json', 'numerical_checks_all.json', 'reproduction.json'):
        (folder/('optimized_'+name)).write_bytes((native/name).read_bytes())
    comparison_plot(summary, folder)
    block_example(output, folder)
    base, opt = summary['means']['baseline'], summary['means']['selected']
    fmt = lambda value: f'{value:.3f}' if value is not None else '不可用'
    get = lambda kind, method: next(r for r in summary['by_kind']
                                    if r['kind'] == kind and r['method'] == method)
    patterns = []
    for kind in ('points', 'time3', 'wave5', 'block5', 'edge', 'removed_row', 'removed_column'):
        a, b = get(kind, 'baseline'), get(kind, 'selected')
        patterns.append(f"| {kind} | {a['restored']}/{a['targets']} | {b['restored']}/{b['targets']} | {fmt(a['mae'])} | {fmt(b['mae'])} |")
    dev_rows = []
    for name in dict.fromkeys(r['method'] for r in development):
        ds = [r for r in development if r['method'] == name]
        eligible = sum(f['development_scores'][name]['eligible'] for f in folds)
        dev_rows.append(f"| {name} | {np.mean([float(r['loss']) for r in ds]):.4f} | "
                        f"{np.mean([float(r['recall_local']) for r in ds]):.2%} | "
                        f"{np.mean([float(r['screened_fpr']) for r in ds]):.3%} | {eligible}/10 |")
    det_rows = []
    for kind in ('point', 'time3', 'wave3', 'block3', 'whole_frame'):
        a, b = [next(r for r in summary['detection_by_kind'] if r['kind'] == kind and r['method'] == m)
                for m in ('baseline','selected')]
        det_rows.append(f"| {kind} | {a['recall']:.2%} | {b['recall']:.2%} | "
                        f"{a['suspect_recall']:.2%} | {b['suspect_recall']:.2%} |")
    heat_rows = []
    for fold in folds:
        a, b = [next(r for r in summary['per_heat'] if r['heat_id'] == fold['test_heat'] and r['method'] == m)
                for m in ('baseline', 'selected')]
        heat_rows.append(f"| {fold['test_heat']} | {a['coverage']:.2%} → {b['coverage']:.2%} | "
                         f"{a['mae']:.2f} → {b['common_mae']:.2f} | {a['rmse']:.2f} → {b['rmse']:.2f} |")
    lo, hi = summary['common_mae_difference_95pct']
    totals = summary['native_totals']
    peak_rows = '\n'.join(f"| {r['time_s']:.1f} s / {r['wavelength_nm']:.3f} nm | {r['original']:.3f} | {fmt(r['estimate'])} | {r['quality']} |"
                          for r in summary['real_peak_replay'])
    return f'''
## 8. 基线后的优化实验与结论（2026-11-26）

本节为最新结果；前文保留提交 `d73305a` 的基线实验，便于比较和追溯。推荐的新离线配置是 [optimized_config.json](../../q1/optimized_config.json)，原配置及原十炉输出保留。指标来自新的配对目标，不能把本节数值与第 3 节旧目标的数值直接相减。

### 8.1 改了什么，为什么这样改

1. **局部检测：** 由“两向都超过 4”增加候选“一向超过 6，另一向超过 3”，保留大连通结构和整帧复核，减少中等单向对比度造成的漏检。
2. **缺口恢复：** 对基线仍无法恢复的点，用 ±4 nm 原始同帧背景和 ±4 s 配对观测估计相对强度；至少四个配对且比值 MAD/中位数 ≤0.25，双侧支撑跨度 ≤4 s，单侧距离 ≤1.5 s。增加 `EXTENDED_SUPPORT`、`ONE_SIDED` 质量位；不估计域外或未知截顶峰高。
3. **连续模型：** 在开发区比较双线性和分方向 PCHIP；残缺网格仍整体退回双线性，避免接缝。节点保持原观测，PCHIP 主要影响移除整行/整列后的查询。

首轮优化出现了负结果：局部召回上升，但整帧复核召回约由 73% 降至 50%。原因是将局部删除阈值和整帧提示阈值绑在一起；这轮输出保留在 [首轮确认](../../output/q1_optimization/confirmation_detection.csv)，未作为最终版本。修订后单独固定整帧提示阈值为 4，并增加“开发区整帧复核召回不得低于基线 1 个百分点”的准入约束。

第二轮重新使用开发种子 2110–2114、确认种子 2120–2124，前 50% 与后 40% 分离；排除所有既往评分目标共 {summary['integrity']['excluded_prior_unique_targets']:,} 个。十折均只用另外九炉选参；确认目标与历史评分位置重叠为 0。候选、阈值、划分和损失见 [协议](./optimization_protocol.json)，逐折选择见 [optimization_folds.json](./optimization_folds.json)。首轮结果没有被作为第二轮的独立确认。

实验仍使用 80×120 局部窗口；`edge` 是窗口端点遮盖模拟，不等于附件真实起止时刻的恢复精度，也不覆盖每个原始单元。

共 {len(reconstruction_cases)} 项重建遮盖任务中，{summary['reference_case_count']} 项有可评分参考，{summary['unscored_case_count']} 项没有自动筛选通过的参考，因此不报误差；遮盖仍执行，只对筛选通过的参考计算覆盖率。表中“100%”限于这些可评分目标。

开发同时约束背景误报率 ≤ min(1%, 基线+0.1个百分点)、共同支撑 MAE ≤基线 1.05 倍，以及整帧复核召回；不满足约束的候选不能因覆盖率高而胜出。

| 开发候选 | 平均损失 | 局部召回 | 背景误报 | 满足准入的折数 |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(dev_rows)}

### 8.2 新确认结果：收益与未解决的问题

| 指标（先逐炉汇总，再炉均） | 同批基线 | 冻结优化方案 |
| --- | ---: | ---: |
| 覆盖率 | {base['coverage']:.3%} | {opt['coverage']:.3%} |
| 各自恢复位置 MAE | {base['mae']:.3f} | {opt['mae']:.3f} |
| 各自恢复位置 RMSE | {base['rmse']:.3f} | {opt['rmse']:.3f} |
| 两者共同恢复位置 MAE | {opt['common_base_mae']:.3f} | {opt['common_mae']:.3f} |
| 局部注入严格召回 | {base['recall_local']:.2%} | {opt['recall_local']:.2%} |
| 自动筛选背景误报率 | {base['screened_fpr']:.4%} | {opt['screened_fpr']:.4%} |
| 整帧扰动含复核召回 | {base['whole_frame_suspect_recall']:.2%} | {opt['whole_frame_suspect_recall']:.2%} |

新增恢复点改变了误差分母，**总体 MAE 降低不能全部解释为同一点的估计更准确**。共同位置炉均 MAE 差异的按炉重采样 95% 探索性区间为 [{lo:.3f}, {hi:.3f}]；只有十炉，区间不是外部泛化证明。主要收益应按覆盖率和局部检测分别验收。

| 遮盖类型 | 基线恢复/目标 | 优化恢复/目标 | 基线 MAE | 优化 MAE |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(patterns)}

这些缺口误差按同类型全部已恢复目标汇总。5×5 块和边界新估计受“短期相对谱形稳定”假设约束，不能外推为任意大缺口可恢复。**本批整行时间恢复的 MAE 与 RMSE 均略升，高阶插值没有表现出稳定收益；wave5 也未因新增回退而自动改善。** 单点等原本可恢复的位置优先沿用原修复，不强行用新模型覆盖。

| 注入形态 | 基线严格召回 | 优化严格召回 | 基线含复核召回 | 优化含复核召回 |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(det_rows)}

整帧变化可能是真实过程，因此保持复核提示并保留观测。局部严格召回仍未达到 100%；自动筛选背景存在标签偏差，不能把本表称为真实异常检出率。逐案例数据见 [重建](./optimization_cases.csv)、[检测](./optimization_detection.csv)。

![新确认的覆盖率、共同支撑误差与检测对照](./optimization_comparison.png)

![按预定顺序选取的有效 5×5 块样例](./optimization_block_example.png)

样例选择规则为炉次、种子顺序中第一个至少 20 个可评分位置的 block5（不足则取第一个非空 block5）；灰色为未作为参考的位置，估计不等于已知无噪声真值。

| 炉次 | 覆盖率：基线→优化 | 共同位置 MAE：基线→优化 | 各自恢复点 RMSE：基线→优化 |
| --- | ---: | ---: | ---: |
{chr(10).join(heat_rows)}

逐炉明细见 [optimization_per_heat.csv](./optimization_per_heat.csv)，两组波长网格分别保留原坐标。

### 8.3 全量落地与人工复核

优化配置已另行处理全部十炉：异常候选 {totals['outlier']:,}，修复 {totals['repaired_time']+totals['repaired_wavelength']:,}，仍不可用 {totals['unresolved']:,}；其中 {totals['extended_support']:,} 点使用扩展支撑、{totals['one_sided']:,} 点使用单侧假设。原附件及非异常观测保持原样，输入哈希相同；全部十炉已独立重跑，数组与质量掩膜逐元素一致。检查记录见 [全量处理](./optimized_run_all.json)、[连续性与节点检查](./optimized_numerical_checks_all.json)、[十炉复现](./optimized_reproduction.json)。

[优化版十炉三维总览](../../output/q1_optimized/figures/all_heats_overview.png)；每炉热图、切片、局部证据和修复记录位于 `B/output/q1_optimized/`，基线版仍在 `B/output/q1/`。质量位及参数完整保存，新增估计不能当作无条件可信观测。

此前两个真实样例在新方案中的数值如下，仍待人判断谱形；原值不是隐藏真值，不能据此计算真实修复误差。

| 6C02057 位置 | 原值 | 新输出 | 质量位（可组合） |
| --- | ---: | ---: | ---: |
{peak_rows}

新行为测试覆盖大块恢复随亮度变化、单侧标记、长缺口拒绝、截顶保留、正常值不改、窄峰/整帧保护、适度谱向对比度检测及整帧阈值解耦；测试结果见 [优化测试记录](../../output/q1_optimized/tests.xml)。真实窄峰、整帧工况和自动参考标签仍需人工审查，本轮不将任何验收项改为“通过”。

复现本轮（先开发再确认，代码变更后不能复用旧开发冻结）：

```powershell
.venv/Scripts/python.exe -m B.q1.optimize development
.venv/Scripts/python.exe -m B.q1.optimize confirmation
.venv/Scripts/python.exe -m pytest B/q1/tests -q --junitxml=B/output/q1_optimized/tests.xml
.venv/Scripts/python.exe -m B.q1 run --all --config B/q1/optimized_config.json
.venv/Scripts/python.exe -m B.q1 verify --all --config B/q1/optimized_config.json
.venv/Scripts/python.exe -m B.q1 report --config B/q1/config.json
```

本轮结论：采用有质量标记的扩展支撑和经约束筛选的局部检测配置，保留整帧复核；开发选中的高阶曲面未在整行确认上产生收益，整行恢复仍保留为研究问题。本轮未开展第二、三问实验或论文定稿。
'''


def comparison_plot(summary, folder):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    kinds = ['points', 'wave5', 'block5', 'edge', 'removed_row', 'removed_column']
    for n, method in enumerate(('baseline', 'selected')):
        rows = [next(r for r in summary['by_kind'] if r['kind'] == kind and r['method'] == method)
                for kind in kinds]
        axes[0].bar(np.arange(len(kinds))+(n-.5)*.36, [r['coverage'] for r in rows],
                    width=.36, label=method)
    axes[0].set_xticks(np.arange(len(kinds)), kinds, rotation=40, ha='right')
    axes[0].set_title('Coverage on identical targets')
    axes[0].legend()
    heats = sorted({r['heat_id'] for r in summary['per_heat']})
    for n, method in enumerate(('baseline', 'selected')):
        rows = [next(r for r in summary['per_heat'] if r['heat_id'] == h and r['method'] == method)
                for h in heats]
        axes[1].plot(heats, [r['common_mae'] for r in rows], marker='o', label=method)
    axes[1].tick_params(axis='x', rotation=65)
    axes[1].set_title('MAE on common restored targets')
    axes[1].set_ylabel('Intensity (problem units)')
    kinds = ['point', 'time3', 'wave3', 'block3', 'whole_frame']
    for n, method in enumerate(('baseline', 'selected')):
        rows = [next(r for r in summary['detection_by_kind'] if r['kind'] == kind and r['method'] == method)
                for kind in kinds]
        axes[2].bar(np.arange(len(kinds))+(n-.5)*.36, [r['suspect_recall'] if r['kind']=='whole_frame'
                    else r['recall'] for r in rows], width=.36, label=method)
    axes[2].set_xticks(np.arange(len(kinds)), kinds, rotation=40, ha='right')
    axes[2].set_title('Local strict / whole-frame review recall')
    fig.suptitle('New paired confirmation | Automatically screened references | Offline')
    fig.savefig(folder/'optimization_comparison.png', dpi=170)
    plt.close(fig)


def block_example(output, folder):
    cases = json.loads((output/'confirmation_cases.json').read_text(encoding='utf-8'))
    usable = [r for r in cases if r['kind']=='block5' and r.get('reference')]
    record = next((r for r in usable if len(r['reference']) >= 20), usable[0])
    hidden, scored = np.array(record['hidden_indices']), np.array(record['scored_indices'])
    low = hidden.min(axis=0)
    with np.load(ROOT/f"B/output/q1/raw/{record['heat_id']}.npz", allow_pickle=False) as raw:
        times = raw['time_s'][record['source_row_start']+low[0]+np.arange(5)]
        waves = raw['wavelength_nm'][record['source_column_start']+low[1]+np.arange(5)]
    arrays = [np.full((5,5), np.nan) for _ in range(3)]
    for (i,j), truth, prediction in zip(scored-low, record['reference'], record['predictions']['selected']):
        arrays[0][i,j] = truth
        if prediction is not None:
            arrays[1][i,j] = prediction
            arrays[2][i,j] = prediction-truth
    fig, axes = plt.subplots(1,3,figsize=(11,3.6),constrained_layout=True)
    lowval, highval = np.nanmin(arrays[0]), np.nanmax(arrays[0])
    bound = max(1., float(np.nanmax(np.abs(arrays[2]))))
    for ax, values, title, limits in zip(axes, arrays,
            ['Hidden reference (screened)', 'Estimated (baseline: unavailable)', 'Estimate - reference'],
            [(lowval,highval), (lowval,highval), (-bound,bound)]):
        cmap = plt.get_cmap('coolwarm' if ax is axes[2] else 'viridis').copy()
        cmap.set_bad('#cccccc')
        im=ax.pcolormesh(waves, times, values, shading='nearest', cmap=cmap,
                        vmin=limits[0], vmax=limits[1])
        fig.colorbar(im,ax=ax,shrink=.8,
                     label='Difference (W/cm²)' if ax is axes[2] else 'Intensity (W/cm²)')
        ax.set_title(title,fontsize=9)
        ax.set_xlabel('Wavelength (nm)')
        ax.set_ylabel('Time (s)')
    fig.suptitle(f"{record['heat_id']} | seed {record['seed']} | source offset "
                 f"({record['source_row_start']}, {record['source_column_start']})")
    fig.savefig(folder/'optimization_block_example.png',dpi=170)
    plt.close(fig)
    write_json(folder/'optimization_block_example.json', record)
