"""Compact stage results and evidence links, including failed gates."""

import json
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from B.q1.io import ROOT, write_json, hash_file
from .data import REPORT, OUT, GASES, source_hashes, input_hashes


def render(audit,development,confirmation=None,real=None):
    summary=confirmation or development
    phase=summary['phase']
    import csv
    with (REPORT/phase/'cases.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    for j,gas in enumerate(GASES):
        for k,field in enumerate(('tau_error_s','T_error_s')):
            ax=axes[j,k]
            arrays=[np.array([float(r[field]) for r in rows if r['gas']==gas and
                              r['group']==group and r['mechanism']=='dynamic'])
                    for group in ('controlled','real_input')]
            ax.boxplot(arrays,tick_labels=['Controlled','Real oxygen shapes'],showfliers=True)
            ax.axhline(10 if k==0 else 5,color='tab:red',linestyle='--',label='10 s tau / 5 s T reference')
            ax.set_ylabel('Mean delay error (s)' if k==0 else 'Absolute T error (s)')
            ax.set_title(f'{gas}: known dynamic-delay cases ({phase})')
            ax.grid(axis='y',alpha=.25)
    fig.savefig(REPORT/'parameter_recovery.svg')
    fig.savefig(OUT/'parameter_recovery.png',dpi=150)
    plt.close(fig)
    lines=['# Q2第五轮：累计氧量时滞与一阶惯性的联合辨识','',
           f'本轮已完成E0、正向实现和E1 {phase}校准；'+('已按合格分支进入E2。' if real else '尚未开展E2真实拟合及E3流量报价。'),'',
           '主模型沿用 [plan2-2](../../../../docs/plan2-2.md)：V逆函数动态时滞，一阶惯性，驱动端二次背景，以曲线平方误差联合估计θ/T/K/β及初态。旧四轮结果保持原样。','',
           '## E0：输入与旧模型的关系','',
           f'十炉八秒节点氧流量的最小值为{min(r["q_min_m3_s"] for r in audit["heats"]):.4f} m³/s，无重建零流区间。累计量反演在该条件下唯一。旧beta=1时钟与V/q_ref等价，配对最大差'+f'{max(r["old_pair_max_difference_s"] for r in audit["heats"]):.3g} s。', '',
           '这不是一个全新运输时钟家族；本轮检查正确的驱动背景积分和联合参数可辨识性。原始累计量持值仍存在，连续重建不代表仪器真值。','',
           '输入支撑、原始持值和旧时钟对照见 [E0审计](e0_audit.json)、[逐炉支撑](e0_input_support.csv)。','',
           '## E1：已知答案恢复','',
           f'{phase}共{summary["cases"]}个案例；受控输入与真实氧量形状分开，CO₂/CO各自评估。生成器用0.1s累计积分和独立梯形ODE，不调用估计器时钟/响应求解；有噪声、持值、零/负时延、共同趋势和失配压力题。','',
           '| 输入组 | 气体 | 动态正例数 | 接受数 | 接受者τ达标 | 接受者T达标 | 全部τ误差中位数/s | 参数门槛 | 流量门槛 |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |']
    for gate in summary['gates']:
        g=next(g for g in summary['groups'] if g['group']==gate['group'] and g['gas']==gate['gas'] and g['mechanism']=='dynamic')
        fmt=lambda v:'不适用' if v is None else f'{v:.1%}'
        lines.append(f'| {g["group"]} | {g["gas"]} | {g["n"]} | {g["accepted"]} | {fmt(g["accepted_tau_recovery_rate"])} | {fmt(g["accepted_T_recovery_rate"])} | {g["all_tau_error_median_s"]:.3f} | {"通过" if gate["parameter_gate_passed"] else ";".join(gate["reasons"])} | {"通过" if gate["flow_gate_passed"] else ";".join(gate["flow_reasons"]+gate["reasons"])} |')
    lines+=['','![参数恢复](parameter_recovery.svg)','',
            'τ达标指平均绝对误差≤10s；T达标为误差≤max(5s,25%真值)。正例接受率≥80%、接受者τ/T恢复各≥80%，各类零/反向/无关/共同趋势负例接受率≤10%；流量规律另检验强支撑动态题和固定/反向误报。全部案例与拒绝均保留。','',
            '| 输入组 | 气体 | 机制 | 数量 | 接受数 | 误报/接受率 | 流量判定数 |','| --- | --- | --- | ---: | ---: | ---: | ---: |']
    for g in summary['groups']:
        if g['mechanism']!='dynamic':
            lines.append(f'| {g["group"]} | {g["gas"]} | {g["mechanism"]} | {g["n"]} | {g["accepted"]} | {g["acceptance_rate"]:.1%} | {g["flow_detected"]} |')
    reasons=Counter(reason for r in rows for reason in r['reasons'].split(';') if reason)
    lines+=['','拒绝原因计数（同例可能多项）：'+json.dumps(dict(reasons),ensure_ascii=False)+'。','',
            f'详表：[汇总]({phase}/summary.json)、[逐案例]({phase}/cases.csv)、[逐输入炉]({phase}/by_heat.csv)。完整拟合参数、联合网格和剖面在B/output/q2_identification/，不提交大型数组。', '',
            '## 结论与停止决定','']
    eligible=[g for g in summary['gates'] if g['group']=='real_input' and g['parameter_gate_passed']]
    if real:
        lines+=['E1合格分支已进入真实数据条件拟合和训练参数共享的留一炉评分；两类结果分表，不能将本炉拟合称折外验证。', '',
                '[真实汇总](real_summary.json) · [炉内参数](real_descriptive.csv) · [参数剖面](real_profiles.json) · [留一炉明细](real_loho_folds.json)','']
        for row in real['scores']:
            if row['degree']==2:
                lines.append(f'- {row["gas"]} {row["family"]}：{row["heats"]}炉，宏平均MAE={row["macro_mae"]} m³/s。')
    else:
        lines+=['本配置没有通过启动真实时延报价所需的E1检查，因此按预登记停止条件暂停E2/E3；十炉状态保留为“E1未通过，未进行真实拟合”，不输出冒充实际时延的秒数。', '',
                '失败仅约束本轮输入、噪声、模型和协议。它不证明设备没有时延，也不证明所有模型都不可辨识；本轮不自动增加FIR、二阶或阶段自由度。']
    lines+=['','剖面范围是已评估参数的近优集合，单点不代表仪器级精度，未经校准不称置信区间。高流低流方向由结构强制时不能当作数据证据；纯运输成分未知。','',
            '## 复现与证据','',
            '```powershell','.venv/Scripts/python.exe -m B.q2.identification --stage audit',
            '.venv/Scripts/python.exe -m B.q2.identification --stage development',
            '.venv/Scripts/python.exe -m B.q2.identification --stage confirmation',
            '.venv/Scripts/python.exe -m B.q2.identification --stage finish',
            '.venv/Scripts/python.exe -m pytest B/q1/tests B/q2/tests B/q2/events/tests B/q2/identification/tests -q',
            '```','',
            '冻结设置和源/输入哈希见 [protocol](protocol.json)。独立确认只在冻结代码后运行；若没有确认结果，本报告仅为开发阶段，不能称已确认。', '',
            '[结论卡](round5_card.md) · [原四轮总报告](../review.md)']
    (REPORT/'review.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    card=['# 第五轮结论卡：联合曲线辨识能否分清等待与惯性','',
          '| 项目 | 内容 |','| --- | --- |',
          '| 要消除的疑问 | 复用L1/L3/L6，固定截图的完整方程后能否同时识别θ和T，而非只提高曲线拟合？ |',
          '| 相比已有实验只改什么 | 主模型固定V逆函数和驱动背景积分，回到完整记录；背景/初态/共同目标及合成机制预登记，旧事件仅历史辅助。 |',
          '| 结果A/结果B | 已知答案恢复合格才进入真实辨识；不合格则界定原因并按配置停止，不自动换模型。 |',
          '| 成功与停止标准 | protocol预登记参数恢复、负例、方向、流量检出及参数剖面门槛，真实分数不回流改标准。 |',
          f'| 实际结果 | E0完成；E1 {phase}实际{summary["cases"]}例，逐项数值见review与summary；'+('已开展合格分支真实分析。' if real else '真实分析未启动。')+' |',
          '| 结论与证据边界 | '+('仅按真实表评价条件拟合与跨炉共享，不等于纯运输辨识。' if real else '当前联合拟合配置未获E1启动支持；不证明真实设备无时延。')+' |',
          '| 经验 | V时钟本身是旧时钟特例，不能以改名算创新；拟合收敛与参数恢复/方向检出必须分开。 |',
          '| 下一步决定 | '+('按真实剖面与流量支撑决定是否可报价，失败分支保留拒绝。' if real else '停止本配置的真实秒数报价；若要修订，先依据失败分层形成新假设，最多一次预登记修订并用新确认集。')+' |']
    (REPORT/'round5_card.md').write_text('\n'.join(card)+'\n',encoding='utf-8')
    files=[p for p in REPORT.rglob('*') if p.is_file() and p.name!='round5_manifest.json']
    write_json(REPORT/'round5_manifest.json',{'sources':source_hashes(),'inputs':input_hashes(),
               'report_sha256':{p.relative_to(ROOT).as_posix():hash_file(p) for p in files},
               'development_complete':True,'confirmation_complete':confirmation is not None,
               'E2_real_run':real is not None,'physical_transport_identified':False})
