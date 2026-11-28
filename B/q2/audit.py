"""Process-only source-coordinate diagnostics; repeats are not anomalies."""

import numpy as np
from .common import OUT, REPORT, config, heats, manifest, csv_write, log, write_json
from .core import CHANNELS, detect, excel_column, finite_number


def audit():
    cfg = config()
    records, run_records, change_records, candidate_records = [], [], [], []
    for heat in heats():
        channels = {}
        for k, name in enumerate(CHANNELS):
            t, x = heat.time_s, heat.process[:, k]
            candidate, bad = detect(t, x, cfg["cleaning"], cumulative=k == 0)
            changes = np.flatnonzero(np.diff(x) != 0) + 1
            bounds = np.r_[0, changes, len(x)]
            for a, b in zip(bounds[:-1], bounds[1:]):
                if b-a >= 2 or x[a] == 0:
                    run_records.append({"heat_id": heat.heat_id, "channel": name,
                                        "start_s": t[a], "end_s": t[b-1], "samples": b-a,
                                        "value": x[a], "zero_run": x[a] == 0,
                                        "source_range": f"{excel_column(2049+k)}{a+2}:{excel_column(2049+k)}{b+1}"})
            for i in changes:
                change_records.append({"heat_id": heat.heat_id, "channel": name,
                                       "time_s": t[i], "delta": x[i]-x[i-1],
                                       "source_cell": f"{excel_column(2049+k)}{i+2}"})
            for i in np.flatnonzero(candidate | bad):
                candidate_records.append({"heat_id": heat.heat_id, "channel": name,
                                          "time_s": t[i], "raw": finite_number(x[i]),
                                          "source_cell": f"{excel_column(2049+k)}{i+2}",
                                          "confirmed_for_repair": bool(bad[i]),
                                          "status": "repair" if bad[i] else "candidate_only_preserved"})
            channels[name] = {
                "unit": "m3" if k == 0 else "m3/s", "source_column": excel_column(2049+k),
                "nonfinite": int((~np.isfinite(x)).sum()), "negative": int((x < 0).sum()),
                "decreases": int((np.diff(x) < 0).sum()), "zero_count": int((x == 0).sum()),
                "constant_channel": bool(np.ptp(x) == 0), "suspect_all_zero": bool(np.all(x == 0)),
                "equal_adjacent_fraction": float(np.mean(np.diff(x) == 0)),
                "longest_run_span_s": float(max(np.diff(bounds)-1)*0.5),
                "change_intervals_s": [float(v) for v in np.percentile(np.diff(t[changes]), [0,50,100])] if len(changes)>1 else None,
                "mad_candidates": int(candidate.sum()), "confirmed_repairs": int(bad.sum()),
            }
        records.append({"heat_id": heat.heat_id, "sheet": heat.heat_id,
                        "source_headers": heat.metadata["source_process_headers"],
                        "source_sha256": heat.metadata["source_sha256"], "samples": len(t),
                        "time_start_s": float(t[0]), "time_end_s": float(t[-1]),
                        "dt_s": np.unique(np.diff(t)).tolist(), "channels": channels})
    result = {"manifest": manifest(".venv/Scripts/python.exe -m B.q2 audit"), "heats": records,
              "interpretation": "MAD flags are candidates, repeated readings are preserved; all-zero first heat is unverified gas information."}
    write_json(OUT / "audit/audit.json", result)
    write_json(REPORT / "audit.json", result)
    csv_write(OUT / "audit/runs.csv", run_records)
    csv_write(OUT / "audit/changes.csv", change_records)
    csv_write(OUT / "audit/candidates.csv", candidate_records)
    csv_write(REPORT / "anomaly_candidates.csv", candidate_records)
    log(f"Q2-P1：完成十炉 {sum(r['samples'] for r in records)} 行正式过程审计，保存平台/零段/跳变源坐标，MAD 候选 {len(candidate_records)} 个且确认修复 {sum(r['confirmed_for_repair'] for r in candidate_records)} 个，首炉全零继续单列。")
    print(f"audit: {len(records)} heats, {len(candidate_records)} candidates; see {REPORT / 'audit.json'}")
