"""Compare spectral encoders and select causal optical offsets by held-out heat."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from B.q1.io import ROOT
from B.q3.data import load_records
from B.q3.evaluate import csv_rows, plt, write_csv
from B.q3.spectral_features import FEATURES, physical_features
from B.q3.train import HORIZONS, Variant, stats, torch_data, train_model

OUT = ROOT / "B/output/q3_spectral_encoders"
BASELINE = ROOT / "B/output/q3_lead_ablation/predictions.csv"
ISSUE_START = 108
CALIBRATION_LEAD = 20
LAGS = tuple(range(-60, 61, 5))
GASES = ("CO", "CO2")


def physical_arrays(records):
    return {record.name: physical_features(record.wavelength, record.spectra, record.spectral_aux)
            for record in records}


def lag_rows(records, physical):
    rows = {}
    for record in records:
        # This common grid also supports the diagnostic future (negative-lag) controls.
        start = int(ISSUE_START * 2)
        target = np.arange(start + 2 * CALIBRATION_LEAD, len(record.time) - 120)
        dy = record.gas[target] - record.gas[target - 10]
        valid = np.isfinite(dy).all(axis=1)
        target, dy = target[valid], dy[valid]
        issue = target - CALIBRATION_LEAD * 2
        oxygen = record.oxygen[4]
        process = np.nan_to_num(np.column_stack((record.time[issue], oxygen[issue], oxygen[issue - 10, 1])))
        spec = physical[record.name]
        optical = {}
        for lag in LAGS:
            pos = target - 2 * lag
            optical[lag] = np.column_stack((spec[pos] - spec[pos - 4], spec[pos] - spec[pos - 10]))
        rows[record.name] = (process, optical, dy)
    return rows


def lag_scores(rows, train, check, lag=None):
    def matrix(name):
        process, optical, _ = rows[name]
        return process if lag is None else np.column_stack((process, optical[lag]))

    X = np.concatenate([matrix(name) for name in train]).astype(np.float64)
    y = np.concatenate([rows[name][2] for name in train]).astype(np.float64)
    weights = np.concatenate([np.full(len(rows[name][2]), len(X) / (len(train) * len(rows[name][2])))
                              for name in train])
    center = np.average(X, weights=weights, axis=0)
    spread = np.sqrt(np.average((X - center)**2, weights=weights, axis=0))
    spread[spread < 1e-6] = 1
    center_y = np.average(y, weights=weights, axis=0)
    scale_y = np.maximum(np.sqrt(np.average((y - center_y)**2, weights=weights, axis=0)), 0.1)
    Z = (X - center) / spread
    regularizer = 100 * np.eye(Z.shape[1])
    beta = np.linalg.solve(Z.T @ (Z * weights[:, None]) + regularizer, Z.T @ ((y - center_y) * weights[:, None]))
    return np.array([np.mean(np.abs(((matrix(name) - center) / spread @ beta + center_y
                                     - rows[name][2]) / scale_y), axis=0) for name in check])


def select_lag(rows, held):
    train = sorted(name for name in rows if name != held)
    inner = {lag: [] for lag in (None, *LAGS)}
    for i in range(3):
        validation = train[i::3]
        fitting = [name for name in train if name not in validation]
        for lag in inner:
            inner[lag].extend(lag_scores(rows, fitting, validation, lag))
    candidate = min((lag for lag in LAGS if lag >= CALIBRATION_LEAD), key=lambda lag: np.mean(inner[lag]))
    selected = candidate if np.mean(inner[candidate]) < np.mean(inner[None]) else CALIBRATION_LEAD
    results = []
    for lag in inner:
        outer = lag_scores(rows, train, [held], lag)[0]
        results.append(dict(heat=held, lag_s=lag if lag is not None else "process", n=len(rows[held][2]),
                            selected=lag == selected, inner_co=float(np.mean(inner[lag], axis=0)[0]),
                            inner_co2=float(np.mean(inner[lag], axis=0)[1]), outer_co=float(outer[0]), outer_co2=float(outer[1])))
    return selected, results


_RECORDS = None
_PHYSICAL = None
_LAG_ROWS = None


def initialize(records, physical, rows):
    global _RECORDS, _PHYSICAL, _LAG_ROWS
    torch.set_num_threads(1)
    _RECORDS, _PHYSICAL, _LAG_ROWS = records, physical, rows


def train_fold(task):
    held, epochs, seed, output = task
    train = [record.name for record in _RECORDS if record.name != held]
    with threadpool_limits(limits=1):
        selected, lag_profile = select_lag(_LAG_ROWS, held)
    data, scale, normalizers = torch_data(_RECORDS, train, window=4, interval=0.5)
    center, spread = stats([_PHYSICAL[name] for name in train])
    for name, block in data.items():
        block["physical"] = torch.as_tensor((_PHYSICAL[name] - center) / spread, dtype=torch.float32)
    turn = np.nanpercentile(np.concatenate([np.abs(r.gas[10:] - r.gas[:-10]) for r in _RECORDS if r.name in train]),
                            80, axis=0)
    checkpoint = output / "folds" / held
    checkpoint.mkdir(parents=True, exist_ok=True)
    forecasts = []
    for key, encoder, age in (("process_nn", "cnn", 0), ("cnn", "cnn", 0), ("dense", "dense", 0),
                              ("physical", "physical", 0), ("physical_aligned", "physical", selected - CALIBRATION_LEAD)):
        branches = ("oxygen", "time") if key == "process_nn" else ("oxygen", "time", "spectra")
        variant = Variant(key, "zero", branches, horizons=HORIZONS, seed=seed, encoder=encoder)
        for block in data.values():
            block["spectral_source"] = (torch.arange(len(block["time"])) - age * 2).clamp_min(0)
        model, _, _, history = train_model(data, scale, train, variant, epochs)
        block = data[held]
        time = block["time"].numpy()
        gases = block["gas"].numpy()
        for h_index, lead in enumerate(HORIZONS, 1):
            issue = np.arange(ISSUE_START * 2, len(time) - lead * 2)
            target = issue + lead * 2
            keep = np.isfinite(gases[target]).all(axis=1)
            issue, target = issue[keep], target[keep]
            with torch.no_grad():
                values = (model(block, torch.as_tensor(issue))[:, h_index] * scale).numpy()
            flags = np.abs(gases[target] - gases[target - 10]) > turn
            for i, t, observed, predicted, (co_turn, co2_turn) in zip(issue, target, gases[target], values, flags, strict=True):
                forecasts.append(dict(heat=held, model=key, lead_s=lead, issue_s=float(time[i]), target_s=float(time[t]),
                                      spectral_source_s=float(time[i] - age) if key != "process_nn" else None,
                                      CO=float(observed[0]), CO2=float(observed[1]), CO_pred=float(predicted[0]),
                                      CO2_pred=float(predicted[1]), CO_turn=int(co_turn), CO2_turn=int(co2_turn)))
        torch.save(dict(state_dict=model.state_dict(), variant=asdict(variant), training_heats=train,
                        fitted_normalizers=normalizers, physical_normalizer=(center, spread), spectral_age_s=age,
                        spectral_features=FEATURES, selected_effective_lag_s=selected, training_log=history),
                   checkpoint / f"{key}.pt")
    write_csv(checkpoint / "predictions.csv", forecasts)
    write_csv(checkpoint / "lag_profile.csv", lag_profile)
    return held, selected


def merge_outputs(output, names, baseline):
    forecasts = []
    for name in names:
        forecasts.extend(csv_rows(output / "folds" / name / "predictions.csv"))
    reference = {(row["heat"], row["lead_s"], row["issue_s"]): row for row in forecasts if row["model"] == "process_nn"}
    for row in csv_rows(baseline):
        if row["gas_period_s"] != "off" or row["model"] != "process":
            continue
        match = reference.get((row["heat"], row["lead_s"], row["issue_s"]))
        if match is not None:
            if any(float(row[key]) != float(match[key]) for key in ("CO", "CO2", "target_s")):
                raise ValueError("Independent process baseline has a different target")
            forecasts.append(dict(match, model="process_ridge", CO_pred=row["CO_pred"], CO2_pred=row["CO2_pred"]))
    groups = {}
    for row in forecasts:
        key = (row["heat"], int(row["lead_s"]), row["model"])
        groups.setdefault(key, []).append(row)
    models = sorted({key[2] for key in groups})
    metrics = []
    for (heat, lead, model), rows in sorted(groups.items()):
        actual_time = [row["target_s"] for row in rows]
        expected = [row["target_s"] for row in groups[heat, lead, "process_nn"]]
        if actual_time != expected:
            raise ValueError(f"Common target coverage failed for {heat}/{lead}/{model}")
        for gas in GASES:
            actual = np.array([float(row[gas]) for row in rows])
            predicted = np.array([float(row[f"{gas}_pred"]) for row in rows])
            turning = np.array([row[f"{gas}_turn"] == "1" for row in rows])
            error = predicted - actual
            metrics.append(dict(heat=heat, lead_s=lead, gas=gas, model=model, n=len(actual), turn_n=int(turning.sum()),
                                mae=np.abs(error).mean(), rmse=np.sqrt(np.mean(error**2)),
                                turn_mae=np.abs(error[turning]).mean() if turning.any() else np.nan,
                                pred_std=predicted.std(), actual_std=actual.std()))
    index = {(m["heat"], m["lead_s"], m["gas"], m["model"]): m for m in metrics}
    summary = []
    rng = np.random.default_rng(17)
    for lead in HORIZONS:
        for gas in GASES:
            for model in models:
                rows = [index[heat, lead, gas, model] for heat in names]
                reference_model = "cnn" if model in ("dense", "physical") else "physical" if model == "physical_aligned" else "process_ridge"
                paired = np.array([r["mae"] - index[r["heat"], lead, gas, reference_model]["mae"] for r in rows])
                bounds = np.quantile(rng.choice(paired, (2000, len(names))).mean(axis=1), (0.025, 0.975))
                summary.append(dict(lead_s=lead, gas=gas, model=model, n=sum(r["n"] for r in rows),
                                    mae=np.mean([r["mae"] for r in rows]), rmse=np.mean([r["rmse"] for r in rows]),
                                    turn_mae=np.nanmean([r["turn_mae"] for r in rows]),
                                    std_ratio=np.mean([r["pred_std"] / max(r["actual_std"], 1e-6) for r in rows]),
                                    reference=reference_model, improved_heats=int((paired < 0).sum()),
                                    delta_mae=paired.mean(), interval_low=bounds[0], interval_high=bounds[1]))
    profile = [row for name in names for row in csv_rows(output / "folds" / name / "lag_profile.csv")]
    write_csv(output / "lag_profile.csv", profile)
    write_csv(output / "predictions.csv", forecasts)
    write_csv(output / "per_heat.csv", metrics)
    write_csv(output / "summary.csv", summary)


def report_figures(output):
    summary = list(csv_rows(output / "summary.csv"))
    lag = list(csv_rows(output / "lag_profile.csv"))
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    colors = ("#697682", "#3b65a0", "#e18138", "#01837a", "#8f5e9f")
    models = ("process_ridge", "cnn", "dense", "physical", "physical_aligned")
    labels = ("Process ridge", "CNN", "Dense", "Physical", "Physical + alignment")
    for column, gas in enumerate(GASES):
        axis = axes[0, column]
        values = {(int(row["lead_s"]), row["model"]): float(row["mae"]) for row in summary if row["gas"] == gas}
        for index, (model, label, color) in enumerate(zip(models, labels, colors, strict=True)):
            x = np.arange(len(HORIZONS)) + 0.15 * (index - 2)
            axis.bar(x, [values[h, model] for h in HORIZONS], width=0.14, color=color, label=label)
        axis.set_xticks(range(len(HORIZONS)), HORIZONS)
        axis.set(title=f"{gas} fixed-lead forecasts", xlabel="Forecast lead (s)", ylabel="MAE (m³/s)")
        axis.grid(axis="y", alpha=0.25)
        field = "outer_co" if gas == "CO" else "outer_co2"
        baseline = {row["heat"]: float(row[field]) for row in lag if row["lag_s"] == "process"}
        mean_gain = [np.mean([baseline[row["heat"]] - float(row[field]) for row in lag if row["lag_s"] == str(seconds)])
                     for seconds in LAGS]
        axis = axes[1, column]
        axis.axvspan(CALIBRATION_LEAD, max(LAGS), color="#01837a", alpha=0.10, label="Available at issue")
        axis.axhline(0, color="#9a9a9a", linewidth=1)
        axis.plot(LAGS, mean_gain, color="#3b65a0", marker=".")
        axis.set(title=f"{gas} optical lag diagnostics", xlabel="Gas time minus spectrum time (s)",
                 ylabel="Gain in normalized change MAE")
        axis.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8, loc="best")
    axes[1, 0].legend(fontsize=8, loc="best")
    figure.savefig(output / "encoder_and_lag.png", dpi=170)
    plt.close(figure)


def derived_scores(output):
    by_heat = {}
    for row in csv_rows(output / "predictions.csv"):
        co, co2, co_hat, co2_hat = (float(row[key]) for key in ("CO", "CO2", "CO_pred", "CO2_pred"))
        actual, predicted = co + co2, co_hat + co2_hat
        key = (row["heat"], row["lead_s"], row["model"])
        sums, fraction = by_heat.setdefault(key, ([], []))
        sums.append(abs(actual - predicted))
        if actual >= 1.0:
            fraction.append(abs(co2 / actual - co2_hat / max(predicted, 1e-6)))
    means = {}
    for (_, lead, model), (sums, fraction) in by_heat.items():
        means.setdefault((lead, model), []).append((np.mean(sums), np.mean(fraction), len(fraction)))
    write_csv(output / "derived_summary.csv", [dict(lead_s=lead, model=model, heats=len(rows),
                                                      carbon_gas_mae_m3_s=np.mean([r[0] for r in rows]),
                                                      co2_fraction_mae=np.mean([r[1] for r in rows]),
                                                      co2_fraction_rows=sum(r[2] for r in rows))
                                                 for (lead, model), rows in sorted(means.items())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        report_figures(args.output)
        derived_scores(args.output)
        return
    records = load_records(args.data_dir)
    if len(records) != 10:
        raise ValueError("Expected all ten official heats")
    print("Loaded all ten heats", flush=True)
    physical = physical_arrays(records)
    rows = lag_rows(records, physical)
    names = [record.name for record in records]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run.json").write_text(json.dumps(dict(
        heats=names, epochs=args.epochs, seed=args.seed, leads=HORIZONS, lags=LAGS, calibration_lead=CALIBRATION_LEAD,
        physical_features=FEATURES, source_sha256={record.name: record.source_sha256 for record in records},
        baseline=str(args.baseline.resolve())), indent=2), encoding="utf-8")
    tasks = [(held, args.epochs, args.seed, args.output) for held in names]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(records, physical, rows)) as pool:
        for held, selected in pool.map(train_fold, tasks):
            print(f"Finished {held}, selected optical lag {selected}s", flush=True)
    merge_outputs(args.output, names, args.baseline)
    report_figures(args.output)
    derived_scores(args.output)


if __name__ == "__main__":
    main()
