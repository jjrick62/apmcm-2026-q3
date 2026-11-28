"""Train CO and CO2 heads with separately chosen optical look-back times."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from B.q1.io import ROOT
from B.q3 import timing_calibration as timing
from B.q3.data import load_records
from B.q3.evaluate import csv_rows, write_csv
from B.q3.lead_ablation import turn_thresholds
from B.q3.q2_alignment import forecast_rows, load_retest_config, score
from B.q3.train import torch_data, train_model

OUT = ROOT / "B/output/q3_gas_specific_timing"
MINIMUM_CORRECTION_GAIN = 0.002
ARMS = ("gas_fixed", "gas_corrected")
GASES = ("CO", "CO2")


def select_from_grid(evaluate):
    fixed, strengths = [], []
    for index in range(len(GASES)):
        def loss(delay, strength=0):
            return evaluate(delay, strength)[index]

        center = min(timing.COARSE, key=lambda delay: (loss(delay), delay))
        fine = range(max(0, center - 8), min(60, center + 8) + 1, 2)
        choice = min(set(timing.COARSE) | set(fine), key=lambda delay: (loss(delay), delay))
        strength = min(timing.STRENGTHS, key=lambda value: (loss(choice, value), value))
        fixed.append(choice)
        strengths.append(strength if loss(choice) - loss(choice, strength) >= MINIMUM_CORRECTION_GAIN else 0)
    return fixed, strengths


def calibrate(names, theta):
    splits = []
    for index in range(3):
        checking = names[index::3]
        fitting = [name for name in names if name not in checking]
        splits.append((timing.encode_inner(fitting, checking, theta), fitting, checking))
    scores = {}

    def evaluate(delay, strength):
        key = (delay, strength)
        if key not in scores:
            values = [value for split in splits for value in timing.split_score(*split, delay, strength, theta, separate=True)]
            scores[key] = np.mean(values, axis=0)
        return scores[key]

    fixed, strengths = select_from_grid(evaluate)
    grid = [dict(fixed_s=delay, strength=strength, CO=loss[0], CO2=loss[1])
            for (delay, strength), loss in sorted(scores.items())]
    return fixed, strengths, grid


def run_fold(task):
    held, config, theta, output = task
    records = timing._RECORDS
    names = sorted(name for name in records if name != held)
    out = output / "folds" / held
    out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        fixed, strengths, grid = calibrate(names, theta)
    write_csv(out / "calibration_grid.csv", grid)
    selection = dict(heat=held, fixed_co_s=fixed[0], fixed_co2_s=fixed[1],
                     strength_co=strengths[0], strength_co2=strengths[1])
    if held == "all_heats":
        return selection
    data, scale, normalizers = torch_data(list(records.values()), names, 4, 0.5)
    turn = turn_thresholds(records, names)
    forecasts = []
    for arm, weights in zip(ARMS, ((0, 0), strengths), strict=True):
        if arm == "gas_corrected" and not any(weights):
            forecasts.extend(dict(row, model=arm) for row in list(forecasts))
            continue
        for name, block in data.items():
            grids = [timing.frame_grid(records[name], delay, weight, theta)
                     for delay, weight in zip(fixed, weights, strict=True)]
            block["aligned_spectral_source"] = torch.from_numpy(np.stack(grids, axis=-1))
        settings = timing.variant(arm, config["width"])
        model, _, _, history = train_model(data, scale, names, settings, config["epochs"])
        forecasts.extend(forecast_rows(model, data[held], records[held], scale, turn, arm))
        torch.save(dict(state_dict=model.state_dict(), variant=asdict(settings), fixed_s=fixed, strength=weights,
                        theta_m3=theta, training_heats=names, epochs=config["epochs"], fitted_normalizers=normalizers,
                        training_log=history), out / f"{arm}.pt")
    write_csv(out / "predictions.csv", forecasts)
    return selection


def combine(output, names, shared):
    rows = [row for heat in names for row in csv_rows(output / "folds" / heat / "predictions.csv")]
    for row in csv_rows(shared / "predictions.csv"):
        rows.append(dict(row, second_spectrum_co_s=row["second_spectrum_s"], second_spectrum_co2_s=row["second_spectrum_s"]))
    comparisons = tuple((arm, "current") for arm in ("current", "old_fixed", "old_volume", "process_ridge",
                                                       "fixed_calibrated", "flow_corrected", *ARMS))
    comparisons += (("gas_fixed", "fixed_calibrated"), ("gas_corrected", "gas_fixed"),
                    ("gas_corrected", "old_volume"), ("gas_corrected", "fixed_calibrated"))
    score(output, names, predictions=rows, comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--shared", type=Path, default=timing.OUT)
    parser.add_argument("--capacity", type=Path, default=timing.CAPACITY)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    records = load_records()
    names = [record.name for record in records]
    if len(names) != 10:
        raise ValueError("Expected ten official heats")
    sources = {record.name: record.source_sha256 for record in records}
    configurations = load_retest_config(args.capacity, sources, timing.SEED)
    shared = json.loads((args.shared / "run.json").read_text(encoding="utf-8"))
    if shared["fold_configurations"] != configurations or shared["source_sha256"] != sources:
        raise ValueError("The shared-timing baseline needs the same workbooks and fold settings")
    theta = float(shared["theta_m3"])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run.json").write_text(json.dumps(dict(shared, minimum_correction_gain=MINIMUM_CORRECTION_GAIN,
        shared_source=str(args.shared.resolve())), indent=2), encoding="utf-8")
    print("Loaded ten heats for gas-specific timing", flush=True)
    tasks = [(heat, configurations.get(heat), theta, args.output) for heat in (*names, "all_heats")]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=timing.initialize, initargs=(records,)) as pool:
        results = []
        for future in as_completed([pool.submit(run_fold, task) for task in tasks]):
            selection = future.result()
            results.append(selection)
            print(selection, flush=True)
    write_csv(args.output / "selection.csv", sorted(results, key=lambda row: row["heat"]))
    combine(args.output, names, args.shared)


if __name__ == "__main__":
    main()
