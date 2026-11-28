"""Compare two-frame-group spectral networks with and without frozen Q2 timing."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from B.q1.io import ROOT
from B.q3.data import SAMPLE_INTERVAL, load_records
from B.q3.evaluate import csv_rows, write_csv
from B.q3.lead_ablation import aligned_indices, read_parameters, turn_thresholds
from B.q3.spectral_experiment import GASES, ISSUE_START
from B.q3.train import HORIZONS, Variant, torch_data, train_model

OUT = ROOT / "B/output/q3_q2_alignment"
RETEST_OUT = ROOT / "B/output/q3_q2_alignment_retest"
ARMS = ("current", "fixed", "volume")
PAIRS = (("current", "current"), ("fixed", "current"), ("volume", "current"), ("volume", "fixed"))
LEADS = (0, *HORIZONS)
_RECORDS = None


def initialize(records):
    global _RECORDS
    torch.set_num_threads(1)
    _RECORDS = records


def source_grid(record, family, parameter, leads=LEADS):
    issue = np.arange(len(record.time))
    if family == "current":
        return np.broadcast_to(issue[:, None], (len(issue), len(leads))).copy()
    return np.column_stack([aligned_indices(record, issue, lead, family, parameter) for lead in leads])


def forecast_rows(model, block, actual, scale, turn, arm):
    rows = []
    ages = block["aligned_spectral_source"].numpy()
    for i, lead in enumerate(HORIZONS, 1):
        offset = int(lead / SAMPLE_INTERVAL)
        issue = np.flatnonzero(actual.time >= ISSUE_START)[:-offset]
        target = issue + offset
        valid = np.isfinite(actual.gas[target]).all(axis=1)
        issue, target = issue[valid], target[valid]
        with torch.no_grad():
            predictions = (model(block, torch.from_numpy(issue))[:, i] * scale).numpy()
        flags = np.abs(actual.gas[target] - actual.gas[target - 10]) > turn
        for s, t, predicted, flag in zip(issue, target, predictions, flags, strict=True):
            stamp = actual.time[ages[s, i]]
            rows.append(dict(heat=actual.name, model=arm, lead_s=lead, issue_s=float(actual.time[s]),
                             target_s=float(actual.time[t]), second_spectrum_s=float(np.max(stamp)),
                             CO=float(actual.gas[t, 0]), CO2=float(actual.gas[t, 1]), CO_pred=float(predicted[0]),
                             CO2_pred=float(predicted[1]), CO_turn=int(flag[0]), CO2_turn=int(flag[1])))
            if np.ndim(stamp) and "aligned_spectral_weights" not in block:
                rows[-1].update(second_spectrum_co_s=float(stamp[0]), second_spectrum_co2_s=float(stamp[1]))
    return rows


def run_fold(task):
    held, parameters, epochs, width, seed, arms, output = task
    records = {r.name: r for r in _RECORDS}
    training = sorted(name for name in records if name != held)
    data, scale, normalizers = torch_data(_RECORDS, training, 4, 0.5)
    turn = turn_thresholds(records, training)
    actual = records[held]
    folder = output / "folds" / held
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for arm in arms:
        parameter = parameters.get(arm)
        for name, block in data.items():
            block["aligned_spectral_source"] = torch.from_numpy(source_grid(records[name], arm, parameter))
        variant = Variant(arm, "zero", ("spectra", "oxygen", "time"), horizons=HORIZONS,
                          seed=seed, encoder="dense", dual_spectra=True, spectral_width=width)
        model, _, _, history = train_model(data, scale, training, variant, epochs)
        rows.extend(forecast_rows(model, data[held], actual, scale, turn, arm))
        torch.save(dict(state_dict=model.state_dict(), variant=asdict(variant), training_heats=training,
                        fitted_normalizers=normalizers, alignment_parameter=parameter, epochs=epochs, training_log=history),
                   folder / f"{arm}.pt")
    write_csv(folder / "predictions.csv", rows)
    return held


def score(output, names, *, predictions=None, comparisons=None):
    if predictions is None:
        predictions = [row for heat in names for row in csv_rows(output / "folds" / heat / "predictions.csv")]
    if comparisons is None:
        comparisons = PAIRS
    groups = {}
    for row in predictions:
        key = (row["heat"], int(row["lead_s"]), row["model"])
        if float(row["second_spectrum_s"]) > float(row["issue_s"]):
            raise ValueError(f"Future spectrum for {key}")
        groups.setdefault(key, []).append(row)
    per_heat = {}
    for (heat, lead, arm), rows in groups.items():
        fields = ("issue_s", "target_s", "CO", "CO2", "CO_turn", "CO2_turn")
        grid = [tuple(row[field] for field in fields) for row in rows]
        control = [tuple(row[field] for field in fields) for row in groups[heat, lead, "current"]]
        if grid != control:
            raise ValueError(f"Inconsistent target grid: {heat}/{lead}/{arm}")
        for gas in GASES:
            age = np.array([float(row["issue_s"]) - float(row.get(f"second_spectrum_{gas.lower()}_s", row["second_spectrum_s"]))
                            for row in rows])
            errors = np.array([float(row[f"{gas}_pred"]) - float(row[gas]) for row in rows])
            turn = np.array([row[f"{gas}_turn"] == "1" for row in rows])
            per_heat[heat, lead, gas, arm] = dict(heat=heat, model=arm, lead_s=lead, gas=gas, n=len(rows),
                turn_n=int(turn.sum()), mae=np.abs(errors).mean(), rmse=np.sqrt(np.mean(errors**2)),
                turn_mae=np.abs(errors[turn]).mean() if turn.any() else np.nan, mean_age_s=age.mean(), at_issue=float((age == 0).mean()))
    rng = np.random.default_rng(17)
    summary = []
    for lead in HORIZONS:
        for gas in GASES:
            for arm, reference in comparisons:
                rows = [per_heat[heat, lead, gas, arm] for heat in names]
                differences = np.array([r["mae"] - per_heat[r["heat"], lead, gas, reference]["mae"] for r in rows])
                bounds = np.quantile(rng.choice(differences, size=(2000, len(names))).mean(axis=1), (0.025, 0.975))
                summary.append(dict(lead_s=lead, gas=gas, model=arm, reference=reference, n=sum(r["n"] for r in rows),
                    mae=np.mean([r["mae"] for r in rows]), rmse=np.mean([r["rmse"] for r in rows]),
                    turn_mae=np.nanmean([r["turn_mae"] for r in rows]), mean_age_s=np.mean([r["mean_age_s"] for r in rows]),
                    at_issue=np.mean([r["at_issue"] for r in rows]), improved_heats=int((differences < 0).sum()),
                    delta_mae=differences.mean(), interval_low=bounds[0], interval_high=bounds[1]))
    write_csv(output / "summary.csv", summary)
    write_csv(output / "per_heat.csv", list(per_heat.values()))
    write_csv(output / "predictions.csv", predictions)


def load_retest_config(directory, sources, seed):
    settings = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    if settings["source_sha256"] != sources or settings["leads"] != list(HORIZONS) or settings["seed"] != seed:
        raise ValueError("The capacity-search control must use the same workbooks, horizons and seed")
    folds = {}
    for row in csv_rows(directory / "selection.csv", required=("heat", "width", "epoch")):
        if row["heat"] == "all_heats":
            continue
        heat, width, epochs = row["heat"], int(row["width"]), int(row["epoch"])
        if heat in folds or width not in (32, 64) or epochs < 1:
            raise ValueError(f"Invalid width or epoch selection for {heat}")
        folds[heat] = dict(width=width, epochs=epochs)
    if set(folds) != set(sources):
        raise ValueError("Expected one capacity-search selection per official heat")
    return folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q2-parameters", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--capacity-source", type=Path, help="Reuse per-fold epochs, widths and current-frame predictions")
    args = parser.parse_args()
    args.output = args.output or (RETEST_OUT if args.capacity_source else OUT)
    records = load_records()
    if len(records) != 10:
        raise ValueError("Expected all ten official heats")
    names = [record.name for record in records]
    parameters = read_parameters(args.q2_parameters, names)
    sources = {record.name: record.source_sha256 for record in records}
    arms = ARMS
    if args.capacity_source:
        configurations = load_retest_config(args.capacity_source, sources, args.seed)
        arms = ("fixed", "volume")
    else:
        configurations = {name: dict(width=32, epochs=args.epochs) for name in names}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run.json").write_text(json.dumps(dict(heats=names, leads=LEADS, issue_start_s=ISSUE_START,
        epochs=args.epochs if not args.capacity_source else None, seed=args.seed, fold_parameters=parameters,
        q2_source=str(args.q2_parameters.resolve()), q2_sha256=hashlib.sha256(args.q2_parameters.read_bytes()).hexdigest(),
        source_sha256=sources, fold_configurations=configurations,
        capacity_source=str(args.capacity_source.resolve()) if args.capacity_source else None), indent=2), encoding="utf-8")
    print("Loaded ten heats and frozen fold configurations", flush=True)
    tasks = [(held, parameters[held], configurations[held]["epochs"], configurations[held]["width"],
              args.seed, arms, args.output) for held in names]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(records,)) as pool:
        for future in as_completed([pool.submit(run_fold, task) for task in tasks]):
            print(f"Finished {future.result()}", flush=True)
    if args.capacity_source:
        predictions = [row for heat in names for row in csv_rows(args.output / "folds" / heat / "predictions.csv")]
        for row in csv_rows(args.capacity_source / "predictions.csv"):
            if row["model"] in ("selected", "process_ridge"):
                predictions.append(dict(row, model="current" if row["model"] == "selected" else "process_ridge"))
        comparisons = PAIRS + tuple((arm, "process_ridge") for arm in (*ARMS, "process_ridge"))
        score(args.output, names, predictions=predictions, comparisons=comparisons)
    else:
        score(args.output, names)


if __name__ == "__main__":
    main()
