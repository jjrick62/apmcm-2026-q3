"""Run the frozen fifth-round stages without modifying previous experiments."""

import argparse
import json
from .data import REPORT, settings, records
from .audit import audit, verify_frozen
from .calibration import calibrate
from .report import render
from .real import run_real


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['audit','development','confirmation','finish','all'],required=True)
    args=parser.parse_args()
    cfg=settings()
    all_records=records(cfg)
    if args.stage in ('audit','all'):
        result=audit(all_records,cfg)
        print(json.dumps({'E0_heats':len(result['heats']),'max_old_clock_pair_difference_s':
                          max(r['old_pair_max_difference_s'] for r in result['heats'])}),flush=True)
    if args.stage in ('development','all'):
        dev=calibrate(all_records,cfg,'development')
        render(json.loads((REPORT/'e0_audit.json').read_text(encoding='utf-8')),dev)
        print(json.dumps(dev['gates']),flush=True)
    if args.stage in ('confirmation','all'):
        # Never launch confirmation without a completed development artifact.
        if not (REPORT/'development/summary.json').exists():
            raise RuntimeError('Complete development first')
        conf=calibrate(all_records,cfg,'confirmation')
        print(json.dumps(conf['gates']),flush=True)
    if args.stage in ('finish','all'):
        verify_frozen()
        dev=json.loads((REPORT/'development/summary.json').read_text(encoding='utf-8'))
        conf=json.loads((REPORT/'confirmation/summary.json').read_text(encoding='utf-8'))
        allowed=any(g['group']=='real_input' and g['parameter_gate_passed'] for g in conf['gates'])
        real=run_real(all_records,cfg,conf) if allowed else None
        if not allowed:
            from B.q2.common import csv_write,log
            csv_write(REPORT/'real_stage_status.csv',[{'heat':h,'gas':gas,'status':'not_run_E1_gate_failed'}
                      for gas,items in all_records.items() for h in items])
            log('第五轮E1完成后按冻结门槛判定无可进入真实辨识的分支，二十个气体炉次明确列未运行状态，停止E2/E3真实秒数报价；保留失败证据并生成结论卡，不自动追加其他模型。')
        render(json.loads((REPORT/'e0_audit.json').read_text(encoding='utf-8')),dev,conf,real)


if __name__=='__main__':
    main()
