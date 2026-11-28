"""Cross Q3 clock laws with dense network layouts on the full eligible records."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from B.q1.io import ROOT
from B.q3 import arrival_forecast as arrival, timing_calibration as timing
from B.q3.data import load_records
from B.q3.evaluate import csv_rows, write_csv
from B.q3.lead_ablation import choose_alpha, fit, spectral_blocks
from B.q3.noncumulative_timing import TAPS_S, spectrum_spread
from B.q3.spectral_experiment import physical_arrays
from B.q3.train import stats, torch_data, train_model

OUT = ROOT / "B/output/q3_arrival_matrix"
FINAL_OUT = ROOT / "B/output/q3_arrival_finalists"
CLOCKS = ("current", "fixed_calibrated", "old_volume", "direct_155", "instant_155", "affine_time", "affine_spread")
LAYOUTS = {
    "single32": ("dense", 32, False, False), "single64": ("dense", 64, False, False),
    "dual32": ("dense", 32, True, False), "dual64": ("dense", 64, True, False),
    "physical32": ("physical", 32, False, False),
    "composition32": ("dense", 32, True, True), "composition64": ("dense", 64, True, True),
}
CONTROL_CLOCK = "affine_time"
BASELINES = ("cnn", "process_nn", "process_ridge", "spectral_ridge", "fusion_ridge")
REFERENCE = "full_budget_affine_spread"
LONG_MODELS = tuple(model for model in arrival.MODELS if model not in ("current", "affine_spread"))
SEED = 17


def configure_inputs(data, records, issues, clocks, spread):
    for name, block in data.items():
        target = clocks[name]
        points = np.arange(len(target))[:, None]
        block.pop("aligned_spectral_weights", None)
        if spread:
            points, weights = spectrum_spread(points)
            available = records[name].time[:, None] - records[name].time[0] >= TAPS_S
            weights = available[:, None, :] * weights
            weights /= weights.sum(axis=-1, keepdims=True)
            block["aligned_spectral_weights"] = torch.tensor(weights, dtype=torch.float32)
        block["aligned_spectral_source"] = torch.from_numpy(points)
        block["arrival_target"] = torch.from_numpy(target)
        block["arrival_issue_grid"] = torch.from_numpy(issues[name])


def ridge_baselines(records, training, held, targets, issues):
    labels, process, spectral = {}, {}, {}
    for name, record in records.items():
        issue = issues[name]
        labels[name] = dict(y=record.gas[targets[name][issue]], anchor=np.zeros((len(issue), 2)))
        process[name] = np.column_stack((record.time[issue] / 600, np.nan_to_num(record.oxygen[4][issue])))
        spectral[name] = spectral_blocks(record)[issue]
    fused = {name: np.column_stack((process[name], spectral[name])) for name in records}
    record = records[held]
    rows, choices = [], {}
    for name, features in zip(BASELINES[2:], (process, spectral, fused), strict=True):
        with threadpool_limits(limits=1):
            alpha = choose_alpha(labels, features, training)
            predict = fit(labels, features, training, alpha)
            pred = predict(held)
        values = np.zeros((len(record.time), 2))
        values[issues[held]] = pred
        rows.extend(arrival.forecast_rows(record, name, targets[held], values, issues[held]))
        choices[name] = float(alpha)
    return rows, choices


def fit_layout(data, scale, names, held, variant, epochs):
    model, _, _, _ = train_model(data, scale, names, variant, epochs, cover_training_grid=True)
    return model, arrival.predict_all(model, data[held], scale)


def run_fold(task):
    held, parameters, epochs, output, cells, controls = task
    records = timing._RECORDS
    names = sorted(set(records) - {held})
    record = records[held]
    data, scale, normalizers = torch_data(list(records.values()), names, 4, 0.5)
    physical = physical_arrays(list(records.values()))
    center, scale_physical = stats([physical[name] for name in names])
    for name, block in data.items():
        block["physical"] = torch.as_tensor((physical[name] - center) / scale_physical, dtype=torch.float32)
    folder = output / f"seed{SEED}" / "folds" / held
    folder.mkdir(parents=True, exist_ok=True)
    clocks = {name: arrival.clocks(r, parameters, full_record=True) for name, r in records.items()}
    rows = []
    for clock in CLOCKS:
        available = [layout for selected_clock, layout in cells if selected_clock == clock]
        if not available and (not controls or clock != CONTROL_CLOCK):
            continue
        targets = {name: grids[clock] for name, grids in clocks.items()}
        issues = {name: arrival.eligible(r, targets[name], True) for name, r in records.items()}
        configure_inputs(data, records, issues, targets, clock == "affine_spread")
        for layout in available:
            encoder, width, dual, composition = LAYOUTS[layout]
            name = f"{clock}__{layout}"
            variant = replace(timing.variant(name, width), seed=SEED, horizons=(), encoder=encoder,
                              dual_spectra=dual, composition=composition)
            model, values = fit_layout(data, scale, names, held, variant, epochs)
            rows.extend(arrival.forecast_rows(record, name, targets[held], values, issues[held]))
            torch.save(dict(state_dict=model.state_dict(), variant=asdict(variant), clock=clock,
                            parameters=parameters, epochs=epochs, training_heats=names,
                            fitted_normalizers=normalizers, physical_scaler=(center, scale_physical)), folder / f"{name}.pt")
        if controls and clock == CONTROL_CLOCK:
            for name in BASELINES[:2]:
                branches = ("spectra", "oxygen", "time") if name == "cnn" else ("oxygen", "time")
                variant = replace(timing.variant(name, 32), seed=SEED, horizons=(), encoder="cnn",
                                  dual_spectra=False, branches=branches)
                model, values = fit_layout(data, scale, names, held, variant, epochs)
                rows.extend(arrival.forecast_rows(record, name, targets[held], values, issues[held]))
                torch.save(dict(state_dict=model.state_dict(), variant=asdict(variant), clock=clock,
                                parameters=parameters, epochs=epochs, training_heats=names,
                                fitted_normalizers=normalizers), folder / f"{name}.pt")
            predictions, choices = ridge_baselines(records, names, held, targets, issues)
            rows.extend(predictions)
            (folder / "ridge_selection.json").write_text(json.dumps(choices), encoding="utf-8")
    reference = arrival.FULL_OUT / f"seed{SEED}" / "folds" / held / "predictions.csv"
    for row in csv_rows(reference):
        if row["model"] in ("current", "affine_spread"):
            rows.append(dict(row, model=REFERENCE if row["model"] == "affine_spread" else "current"))
    temp = folder / "predictions.csv.tmp"
    write_csv(temp, rows)
    temp.replace(folder / "predictions.csv")
    return held


def score_matrix(output, heats, cells, controls):
    all_cells = tuple(f"{clock}__{layout}" for clock, layout in cells)
    baselines = BASELINES if controls else ()
    additional = tuple(f"full_budget_{model}" for model in LONG_MODELS)

    def long_reference(seed, heat):
        source = arrival.FULL_OUT / f"seed{seed}" / "folds" / heat / "predictions.csv"
        return (dict(row, model=f"full_budget_{row['model']}") for row in csv_rows(source) if row["model"] in LONG_MODELS)

    all_models = (*all_cells, *baselines, REFERENCE, "current", *additional)
    arrival.score(output, heats, all_models, (SEED,), reference_rows=long_reference)
    settings = {model: model.split("__") for model in all_cells}
    settings.update({model: (CONTROL_CLOCK, model) for model in baselines})
    settings[REFERENCE] = ("affine_spread", REFERENCE)
    settings["current"] = ("current", "full_budget_current")
    settings.update({key: ("old_volume" if model.startswith("residual_") else model, key)
                     for model, key in zip(LONG_MODELS, additional, strict=True)})
    pairs = {}
    for row in csv_rows(output / "summary.csv"):
        if row["protocol"] == "aligned_target":
            pairs.setdefault(row["model"], {})[row["gas"]] = row
    reference = pairs["old_volume__dual32" if controls else "full_budget_old_volume"]
    ranking = []
    for model, (clock, layout) in settings.items():
        rows = pairs[model]
        relative = np.mean([float(rows[gas]["mae"]) / float(reference[gas]["mae"]) for gas in arrival.GASES])
        ranking.append(dict(model=model, clock=clock, layout=layout, normalized_mae=relative,
                            mean_delay_s=float(rows["CO"]["mean_delay_s"]),
                            positive_delay_fraction=float(rows["CO"]["positive_delay_fraction"]),
                            co_mae=float(rows["CO"]["mae"]), co2_mae=float(rows["CO2"]["mae"]),
                            co_mape=float(rows["CO"]["mape_pct"]), co2_mape=float(rows["CO2"]["mape_pct"]),
                            co_wape=float(rows["CO"]["wape_pct"]), co2_wape=float(rows["CO2"]["wape_pct"]),
                            common_points=int(float(rows["CO"]["n_per_seed"]))))
    write_csv(output / "ranking.csv", sorted(ranking, key=lambda row: row["normalized_mae"]))


def select_finalists():
    rows = [row for row in csv_rows(OUT / "ranking.csv") if "__" in row["model"]
            and float(row["positive_delay_fraction"]) == 1.0]
    cells = []
    for prefix, count in (("physical", 2), ("single", 1), ("dual", 1), ("composition", 1)):
        candidates = [row for row in rows if row["layout"].startswith(prefix)][:count]
        if len(candidates) != count:
            raise ValueError(f"Missing short-budget finalists in {prefix}")
        cells.extend((row["clock"], row["layout"]) for row in candidates)
    return tuple(cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=56)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--finalists", action="store_true", help="Retrain leading layouts with the existing longer fold budgets")
    args = parser.parse_args()
    args.output = args.output or (FINAL_OUT if args.finalists else OUT)
    previous = json.loads((arrival.FULL_OUT / "run.json").read_text(encoding="utf-8"))
    heats = sorted(previous["parameters"])
    args.output.mkdir(parents=True, exist_ok=True)
    setup = dict(epochs=args.epochs, seed=SEED, clocks=CLOCKS, layouts=LAYOUTS, baselines=BASELINES,
                 parameters=previous["parameters"], source_sha256=previous["source_sha256"])
    cells = select_finalists() if args.finalists else tuple((clock, layout) for clock in CLOCKS for layout in LAYOUTS)
    epochs = {held: previous["fold_configurations"][held]["epochs"] if args.finalists else args.epochs for held in heats}
    if args.finalists:
        setup.update(epochs=epochs, cells=cells, baselines=())
    metadata = args.output / "run.json"
    if metadata.exists() and json.loads(metadata.read_text(encoding="utf-8")) != json.loads(json.dumps(setup)):
        raise ValueError("Choose a new output directory for a different matrix configuration")
    metadata.write_text(json.dumps(setup, indent=2), encoding="utf-8")
    tasks = [(held, setup["parameters"][held], epochs[held], args.output, cells, not args.finalists) for held in heats if not args.resume or
             not (args.output / f"seed{SEED}" / "folds" / held / "predictions.csv").exists()]
    if tasks:
        records = load_records()
        if setup["source_sha256"] != {r.name: r.source_sha256 for r in records}:
            raise ValueError("The crossing requires the same ten workbooks")
        print(f"Training {len(tasks)} matrix folds with {len(cells)} cells each", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers, initializer=timing.initialize, initargs=(records,)) as pool:
            for future in as_completed([pool.submit(run_fold, task) for task in tasks]):
                print("Finished matrix", future.result(), flush=True)
    score_matrix(args.output, heats, cells, not args.finalists)


if __name__ == "__main__":
    main()
