"""Evaluate equal forecast fusion and a total-versus-composition hybrid."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch

from B.q1.io import ROOT
from B.q3 import timing_calibration as timing
from B.q3.capacity_search import export_replay
from B.q3.data import load_records
from B.q3.evaluate import csv_rows, write_csv
from B.q3.lead_ablation import turn_thresholds
from B.q3.predict import replay
from B.q3.q2_alignment import forecast_rows, score, source_grid
from B.q3.train import torch_data, train_model

CALIBRATION_OUT = timing.OUT
MEMBERS = ("old_volume", "fixed_calibrated")
REPLICA_SEED = 41


def combine_pair(volume, fixed):
    co_volume, co2_volume = (float(volume[key]) for key in ("CO_pred", "CO2_pred"))
    co_fixed, co2_fixed = (float(fixed[key]) for key in ("CO_pred", "CO2_pred"))
    total = co_volume + co2_volume
    fraction = co2_fixed / (co_fixed + co2_fixed) if co_fixed + co2_fixed > 1e-8 else 0.5
    stamp = max(float(volume["second_spectrum_s"]), float(fixed["second_spectrum_s"]))
    return [
        dict(fixed, model="equal_fusion", CO_pred=(co_volume + co_fixed) / 2,
             CO2_pred=(co2_volume + co2_fixed) / 2, second_spectrum_s=stamp),
        dict(fixed, model="total_fraction", CO_pred=total * (1 - fraction), CO2_pred=total * fraction,
             second_spectrum_s=stamp),
    ]


def run(source, output):
    groups = {}
    forecasts = []
    names = set()
    for row in csv_rows(source / "predictions.csv"):
        if row["model"] not in ("current", "old_volume", "fixed_calibrated"):
            continue
        names.add(row["heat"])
        forecasts.append(row)
        key = tuple(row[field] for field in ("heat", "lead_s", "issue_s"))
        groups.setdefault(key, {})[row["model"]] = row
    for group in groups.values():
        forecasts.extend(combine_pair(group["old_volume"], group["fixed_calibrated"]))
    comparisons = tuple((member, "current") for member in ("current", "old_volume", "fixed_calibrated"))
    comparisons += tuple((hybrid, member) for hybrid in ("equal_fusion", "total_fraction")
                         for member in ("current", "old_volume", "fixed_calibrated"))
    output.mkdir(parents=True, exist_ok=True)
    score(output, sorted(names), predictions=forecasts, comparisons=comparisons)


def train_members(task):
    held, config, fixed, volume, seed, output = task
    records = timing._RECORDS
    names = sorted(name for name in records if name != held)
    data, scale, normalizers = torch_data(list(records.values()), names, 4, 0.5)
    turn = turn_thresholds(records, names)
    forecasts = []
    for name, family, parameter in ((MEMBERS[0], "volume", volume), (MEMBERS[1], "fixed", fixed)):
        variant = replace(timing.variant(name, config["width"]), seed=seed)
        for heat, block in data.items():
            block["aligned_spectral_source"] = torch.from_numpy(source_grid(records[heat], family, parameter))
        model, _, _, trace = train_model(data, scale, names, variant, config["epochs"])
        payload = dict(state_dict=model.state_dict(), variant=asdict(variant), fitted_normalizers=normalizers,
                       training_heats=names, epochs=config["epochs"], training_log=trace)
        if held == "all_heats":
            destination = output / "deployment" / name
            destination.mkdir(parents=True, exist_ok=True)
            export_replay(destination, payload, next(iter(records.values())).wavelength,
                          alignment_family=family, alignment_parameter=parameter)
        else:
            destination = output / "folds" / held
            destination.mkdir(parents=True, exist_ok=True)
            torch.save(dict(payload, alignment_family=family, alignment_parameter=parameter), destination / f"{name}.pt")
            forecasts.extend(forecast_rows(model, data[held], records[held], scale, turn, name))
    if forecasts:
        write_csv(output / "folds" / held / "members.csv", forecasts)
    return held


def replay_fusion(output, record):
    forecasts = []
    models = [replay(output / "deployment" / name / "deployment.pt", record) for name in MEMBERS]
    for left, right in zip(*models, strict=True):
        issue, target = left["issue_s"], left["arrival_s"]
        if (issue, target) != (right["issue_s"], right["arrival_s"]):
            raise ValueError("Inconsistent member forecast time")
        forecasts.append(dict(heat=record.name, issue_s=issue, target_s=target, lead_s=target - issue,
                              CO=(left["CO"] + right["CO"]) / 2, CO2=(left["CO2"] + right["CO2"]) / 2))
    write_csv(output / f"replay_{record.name}.csv", forecasts)


def replicate(source, output, workers):
    selected = {row["heat"]: int(row["fixed_s"]) for row in csv_rows(source / "selection.csv")}
    configurations = json.loads((source / "run.json").read_text(encoding="utf-8"))
    q2 = json.loads((timing.RETEST / "run.json").read_text(encoding="utf-8"))
    full = next(row for row in csv_rows(timing.CAPACITY / "selection.csv") if row["heat"] == "all_heats")
    records = load_records()
    if configurations["source_sha256"] != {r.name: r.source_sha256 for r in records}:
        raise ValueError("Workbook hashes differ from the selection experiment")
    names = [r.name for r in records]
    tasks = [(heat, configurations["fold_configurations"][heat], selected[heat],
              q2["fold_parameters"][heat]["volume"], REPLICA_SEED, output) for heat in names]
    deploy_volume = float(np.median([q2["fold_parameters"][name]["volume"] for name in names]))
    deployment = dict(width=int(full["width"]), epochs=int(full["epoch"]))
    tasks.insert(0, ("all_heats", deployment, selected["all_heats"], deploy_volume, timing.SEED, output))
    output.mkdir(parents=True, exist_ok=True)
    (output / "run.json").write_text(json.dumps(dict(seed=REPLICA_SEED, weight=0.5, source=str(source.resolve()),
        fixed_by_fold=selected, volume_by_fold={name: q2["fold_parameters"][name]["volume"] for name in names},
        deployment=dict(deployment, seed=timing.SEED, fixed_s=selected["all_heats"], volume_m3=deploy_volume)),
        indent=2), encoding="utf-8")
    with ProcessPoolExecutor(max_workers=workers, initializer=timing.initialize, initargs=(records,)) as pool:
        for future in as_completed([pool.submit(train_members, task) for task in tasks]):
            print(f"Finished {future.result()}", flush=True)
    member_rows = [row for heat in names for row in csv_rows(output / "folds" / heat / "members.csv")]
    groups = {}
    for row in member_rows:
        key = tuple(row[field] for field in ("heat", "lead_s", "issue_s"))
        groups.setdefault(key, {})[row["model"]] = row
    forecasts = [row for row in csv_rows(source / "predictions.csv") if row["model"] == "current"]
    forecasts.extend(member_rows)
    forecasts.extend(combine_pair(group[MEMBERS[0]], group[MEMBERS[1]])[0] for group in groups.values())
    comparisons = tuple((member, member) for member in MEMBERS)
    comparisons += tuple(("equal_fusion", member) for member in MEMBERS)
    score(output, names, predictions=forecasts, comparisons=comparisons)
    torch.set_num_threads(1)
    replay_fusion(output, records[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=CALIBRATION_OUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replicate", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.replicate:
        replicate(args.source, args.output or ROOT / "B/output/q3_timing_fusion_replica", args.workers)
    else:
        run(args.source, args.output or ROOT / "B/output/q3_timing_fusion")


if __name__ == "__main__":
    main()
