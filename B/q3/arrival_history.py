"""Replay the existing sparse-gas regression controls on clock-defined targets."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from B.q1.io import ROOT
from B.q3 import arrival_forecast as arrival
from B.q3.data import load_records
from B.q3.evaluate import csv_rows, write_csv
from B.q3.lead_ablation import choose_alpha, fit, history_at_cadence, spectral_blocks
from B.q3.train import strict_history

OUT = ROOT / "B/output/q3_arrival_history"
CADENCES = (5, 30)
MODELS = ("current", "persistence", "gas_ridge", "oxygen_gas_ridge", "fusion_gas_ridge", "fusion_no_gas_ridge")


def fold_predictions(records, held, grids, histories, spectra):
    names = sorted(set(records) - {held})
    x, y, no_gas = {}, {}, {}
    issues = {}
    for name, record in records.items():
        target = grids[name]
        issue = arrival.eligible(record, target, True)
        issue = issue[(histories[name][issue, 4:6] > 0).all(axis=1)]
        past = np.nan_to_num(histories[name][issue])
        process = np.column_stack((record.time[issue] / 600, np.nan_to_num(record.oxygen[4][issue])))
        optical = spectra[name][issue]
        labels = record.gas[target[issue]]
        y[name] = dict(y=labels, anchor=past[:, :2])
        no_gas[name] = dict(y=labels, anchor=np.zeros_like(labels))
        x[name] = (past, np.column_stack((process, past)), np.column_stack((process, past, optical)),
                   np.column_stack((process, optical)))
        issues[name] = issue
    actual = records[held]
    issue = issues[held]
    values = np.zeros((len(actual.time), 2))
    values[issue] = y[held]["anchor"]
    rows = list(arrival.forecast_rows(actual, "persistence", grids[held], values, issue))
    alphas = []
    for index, model in enumerate(MODELS[2:]):
        labels = no_gas if model == "fusion_no_gas_ridge" else y
        features = {name: x[name][index] for name in records}
        alpha = choose_alpha(labels, features, names)
        values[issue] = fit(labels, features, names, alpha)(held)
        rows.extend(arrival.forecast_rows(actual, model, grids[held], values, issue))
        alphas.append(dict(heat=held, model=model, alpha=alpha))
    current = arrival.FULL_OUT / "seed17" / "folds" / held / "predictions.csv"
    rows.extend(row for row in csv_rows(current) if row["model"] == "current")
    return rows, alphas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    config = json.loads((arrival.FULL_OUT / "run.json").read_text(encoding="utf-8"))
    records = {r.name: r for r in load_records()}
    if config["source_sha256"] != {r.name: r.source_sha256 for r in records.values()}:
        raise ValueError("Archive and regression controls must use the same ten heats")
    spectral = {name: spectral_blocks(record) for name, record in records.items()}
    for cadence in CADENCES:
        output = args.output / f"{cadence}s"
        histories = {name: strict_history(history_at_cadence(record, cadence)) for name, record in records.items()}
        choices = []
        for held, parameters in config["parameters"].items():
            grids = {name: arrival.clocks(record, parameters, True)["affine_time"] for name, record in records.items()}
            with threadpool_limits(limits=1):
                rows, alphas = fold_predictions(records, held, grids, histories, spectral)
            choices.extend(alphas)
            folder = output / "seed17" / "folds" / held
            folder.mkdir(parents=True, exist_ok=True)
            write_csv(folder / "predictions.csv", rows)
        write_csv(output / "selection.csv", choices)
        arrival.score(output, sorted(records), MODELS, (17,))
        print(f"Finished regression controls for {cadence} s gas sampling", flush=True)


if __name__ == "__main__":
    main()
