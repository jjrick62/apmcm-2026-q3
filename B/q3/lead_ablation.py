"""Leave-one-heat-out comparison on fixed issue/target grids."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from B.q1.io import ROOT
from B.q3.data import SAMPLE_INTERVAL, _history_features, load_records
from B.q3.evaluate import csv_rows, plt, write_csv

LEADS = (10, 20, 30)
CADENCES = (None, 30.0, 5.0)
ALPHAS = (1.0, 100.0, 10000.0)
GASES = ("CO", "CO2")
BANDS = 32
FIRST_ISSUE = 108.0
MODEL_REFERENCES = {
    "gas_history": "persistence", "process": "gas_history", "spectra_only": "process", "fusion": "process",
    "fixed_alignment": "fusion", "volume_alignment": "fusion",
}


def spectral_blocks(record):
    bands = record.spectra.reshape(len(record.time), BANDS, -1).mean(axis=2)
    shape = bands - bands.mean(axis=1, keepdims=True)
    frame = np.column_stack((shape, record.spectral_aux))
    rows = np.arange(len(frame))
    return np.column_stack((frame, frame - frame[np.maximum(0, rows - 4)],
                            frame - frame[np.maximum(0, rows - 20)]))


def aligned_indices(record, issue, lead, family, value):
    """Estimate the desired spectral stamp using only oxygen through issue."""
    step = SAMPLE_INTERVAL
    if family == "fixed":
        return np.clip(issue + int(np.floor((lead - value) / step)), 0, issue)
    oxygen = record.oxygen[4]
    volume = np.maximum.accumulate(np.where(np.isfinite(oxygen[:, 0]), oxygen[:, 0], -np.inf))
    rate = np.nan_to_num(oxygen[issue, 1], nan=0.0)
    requested = np.minimum(volume[issue], volume[issue] + lead * rate - value)
    lookup = np.searchsorted(volume, requested, side="right") - 1
    return np.clip(lookup, 0, issue)


def rows_for(record, spectral, history, lead, cadence):
    shift = int(round(lead / SAMPLE_INTERVAL))
    issue = np.flatnonzero(record.time >= FIRST_ISSUE)[:-shift]
    target = issue + shift
    oxygen = record.oxygen[4]
    process = np.column_stack((record.time[issue], oxygen[issue],
                               oxygen[issue - 20, 1], oxygen[issue - 60, 1]))
    anchor = np.zeros((len(issue), 2))
    gas_features = np.empty((len(issue), 0))
    if cadence is not None:
        anchor = history[issue, :2]
        gas_features = np.column_stack((history[issue], history[issue - 20, :2], history[issue - 60, :2]))
        process = np.column_stack((process, gas_features))
    valid = np.isfinite(record.gas[target]).all(axis=1) & np.isfinite(anchor).all(axis=1)
    return {
        "issue": issue[valid], "target": target[valid], "anchor": anchor[valid],
        "y": record.gas[target[valid]], "process": np.nan_to_num(process[valid], nan=0.0),
        "gas_features": np.nan_to_num(gas_features[valid], nan=0.0),
        "spectra": spectral[issue[valid]], "eligible": len(issue),
    }


def matrices(rows, chosen):
    return np.column_stack((rows["process"], rows["spectra"], chosen))


def history_at_cadence(record, cadence):
    if cadence in record.history:
        return record.history[cadence]
    acquired = record.history[0.5]
    observations = np.where(acquired[:, 6:8] == 0, acquired[:, :2], np.nan)
    return _history_features(record.time, observations, cadence)


def fit(train, x, names, alpha):
    from sklearn.linear_model import Ridge

    X = np.concatenate([x[name] for name in names])
    y = np.concatenate([train[name]["y"] - train[name]["anchor"] for name in names])
    weights = np.concatenate([np.full(len(x[name]), len(X) / (len(names) * len(x[name])))
                              for name in names])
    mean = np.average(X, axis=0, weights=weights)
    scale = np.sqrt(np.average((X - mean)**2, axis=0, weights=weights))
    scale = np.where(scale <= 1e-8, 1.0, scale)
    model = Ridge(alpha=alpha, solver="cholesky")
    model.fit((X - mean) / scale, y, sample_weight=weights)
    return lambda key: np.maximum(0, model.predict((x[key] - mean) / scale) + train[key]["anchor"])


def choose_alpha(train, x, names):
    names = sorted(names)
    losses = []
    for alpha in ALPHAS:
        scores = []
        for index in range(3):
            validation = names[index::3]
            fitting = [name for name in names if name not in validation]
            predict = fit(train, x, fitting, alpha)
            scale = np.maximum(np.concatenate([train[name]["y"] for name in fitting]).std(axis=0), 0.1)
            scores.extend(np.mean(np.abs(predict(name) - train[name]["y"]) / scale) for name in validation)
        losses.append(np.mean(scores))
    return ALPHAS[int(np.argmin(losses))]


def turn_thresholds(records, names):
    changes = [np.abs(record.gas[10:] - record.gas[:-10])
               for name, record in records.items() if name in names]
    return np.nanpercentile(np.concatenate(changes), 80, axis=0)


def score_fold(records, inputs, spectra, held, lead, cadence, parameters):
    train = [name for name in records if name != held]
    rows = inputs[held]
    process = {name: block["process"] for name, block in inputs.items()}
    reference_stamps = rows["issue"] - int(10 / SAMPLE_INTERVAL)
    fusion = {name: matrices(block, spectra[name][block["issue"] - int(10 / SAMPLE_INTERVAL)])
              for name, block in inputs.items()}
    alpha_process = choose_alpha(inputs, process, train)
    alpha_fusion = choose_alpha(inputs, fusion, train)
    configs = [("process", process, alpha_process, rows["issue"]),
               ("fusion", fusion, alpha_fusion, reference_stamps)]
    if cadence is None:
        spectra_only = {name: np.column_stack((block["spectra"], spectra[name][block["issue"] - 20]))
                        for name, block in inputs.items()}
        configs.append(("spectra_only", spectra_only, choose_alpha(inputs, spectra_only, train), reference_stamps))
    else:
        gas_history = {name: block["gas_features"] for name, block in inputs.items()}
        configs.append(("gas_history", gas_history, choose_alpha(inputs, gas_history, train), rows["issue"]))
    for family, value in parameters[held].items():
        times = {name: aligned_indices(records[name], block["issue"], lead, family, value)
                 for name, block in inputs.items()}
        x = {name: matrices(block, spectra[name][times[name]]) for name, block in inputs.items()}
        configs.append((f"{family}_alignment", x, alpha_fusion, times[held]))

    record = records[held]
    target = rows["target"]
    future_changes = np.abs(record.gas[target] - record.gas[target - 10])
    turns = future_changes > turn_thresholds(records, train)
    predictions = [(model, fit(inputs, x, train, alpha)(held), alpha, stamps)
                   for model, x, alpha, stamps in configs]
    if cadence is not None:
        predictions.append(("persistence", rows["anchor"], None, rows["issue"]))
    common = dict(heat=held, lead_s=lead, gas_period_s=cadence if cadence is not None else "off")
    metrics, forecasts = [], []
    for model, predicted, alpha, stamps in predictions:
        observed = rows["y"]
        absolute = np.abs(predicted - observed)
        for i, gas in enumerate(GASES):
            mask = turns[:, i]
            metrics.append(dict(**common, model=model, gas=gas, n=len(target), eligible=rows["eligible"],
                                coverage=len(target) / rows["eligible"], turn_n=int(mask.sum()),
                                mae=float(absolute[:, i].mean()),
                                rmse=float(np.sqrt(np.mean(absolute[:, i]**2))),
                                turn_mae=float(absolute[mask, i].mean()) if mask.any() else np.nan,
                                predicted_std=float(np.std(predicted[:, i])), observed_std=float(np.std(observed[:, i])),
                                alpha=alpha, mean_spectral_age_s=float(np.mean(rows["issue"] - stamps) * SAMPLE_INTERVAL),
                                fraction_at_issue=float(np.mean(stamps == rows["issue"]))))
        forecasts.extend(dict(**common, model=model, issue_s=record.time[issue], target_s=record.time[dest],
                              selected_spectrum_s=record.time[stamp] if model not in ("process", "persistence", "gas_history") else "",
                              CO=float(actual[0]), CO2=float(actual[1]), CO_pred=float(estimate[0]),
                              CO2_pred=float(estimate[1]), CO_turn=bool(turn[0]), CO2_turn=bool(turn[1]))
                         for issue, dest, stamp, actual, estimate, turn in zip(
                             rows["issue"], target, stamps, observed, predicted, turns, strict=True))
    return metrics, forecasts


def summarize(metrics):
    groups = {}
    for row in metrics:
        key = (row["gas_period_s"], row["lead_s"], row["gas"], row["model"])
        groups.setdefault(key, {})[row["heat"]] = row
    random = np.random.default_rng(20261128)
    summary = []
    for (cadence, lead, gas, model), heats in groups.items():
        rows = list(heats.values())
        item = dict(gas_period_s=cadence, lead_s=lead, gas=gas, model=model,
                    heats=len(rows), rows=sum(row["n"] for row in rows),
                    turn_rows=sum(row["turn_n"] for row in rows))
        for field in ("mae", "rmse", "turn_mae", "coverage", "fraction_at_issue", "mean_spectral_age_s"):
            item[field] = float(np.nanmean([row[field] for row in rows]))
        references = [MODEL_REFERENCES.get(model)]
        if cadence != "off" and model not in ("gas_history", "persistence"):
            references.append("persistence")
        for reference in references:
            comparison = groups.get((cadence, lead, gas, reference), {})
            differences = np.array([heats[name]["mae"] - comparison[name]["mae"]
                                    for name in sorted(heats.keys() & comparison.keys())])
            compared = dict(reference=reference, improved_heats="", delta_mae="", ci95_low="", ci95_high="")
            if len(differences):
                repeats = random.choice(differences, size=(2000, len(differences)), replace=True).mean(axis=1)
                low, high = np.quantile(repeats, [0.025, 0.975])
                compared.update(improved_heats=int((differences < 0).sum()), delta_mae=float(differences.mean()),
                                ci95_low=float(low), ci95_high=float(high))
            summary.append(dict(**item, **compared))
    return summary


def read_parameters(path, names):
    candidates = {}
    for row in csv_rows(path, required=("held_out_heat_id", "family", "parameters")):
        family = row["family"]
        if family in ("fixed_interval", "volume_interval"):
            key = "delay_s" if family == "fixed_interval" else "theta_m3"
            candidates.setdefault(row["held_out_heat_id"], {})[family.split("_")[0]] = json.loads(row["parameters"])[key]
    if set(candidates) != set(names) or any(set(fold) != {"fixed", "volume"} for fold in candidates.values()):
        raise ValueError("Expected one fixed and one volume interval fit per held-out heat")
    return candidates


def plot_sparse_forecasts(output):
    from matplotlib import font_manager

    font = Path("C:/Windows/Fonts/msyh.ttc")
    chinese = font.is_file()
    if chinese:
        font_manager.fontManager.addfont(str(font))
    style = {"font.family": font_manager.FontProperties(fname=str(font)).get_name()} if chinese else {}
    curves = {}
    labels = {"persistence": ("最近实测", "Last observed", "#888888"),
              "gas_history": ("仅历史烟气", "Gas history only", "#3765a0"),
              "process": ("吹氧＋历史烟气", "Oxygen and gas history", "#dc793a"),
              "fusion": ("加入光谱", "With spectra", "#007c83")}
    for row in csv_rows(output / "predictions.csv"):
        if (row["lead_s"] == "20" and row["gas_period_s"] == "30.0" and row["model"] in labels):
            curves.setdefault(row["heat"], {}).setdefault(row["model"], []).append(row)
    with plt.rc_context(style):
        for gas, gas_label in (("CO", "CO"), ("CO2", r"CO$_2$")):
            figure, axes = plt.subplots(5, 2, figsize=(12, 13), layout="constrained")
            for axis, (heat, models) in zip(axes.flat, curves.items(), strict=True):
                observed = models["persistence"]
                axis.plot([float(row["target_s"]) for row in observed], [float(row[gas]) for row in observed],
                          color="#202020", linewidth=1.6, label="实测烟气" if chinese else "Measured gas")
                for model, (zh, en, color) in labels.items():
                    rows = models[model]
                    axis.plot([float(row["target_s"]) for row in rows], [float(row[f"{gas}_pred"]) for row in rows],
                              color=color, linewidth=0.95, alpha=0.9, label=zh if chinese else en)
                axis.set_title(heat)
                axis.grid(alpha=0.18)
            figure.supxlabel("目标时间（秒）" if chinese else "Target time (s)")
            figure.supylabel(f"{gas_label} (m³/s)")
            title = "提前 20 秒预测，烟气每 30 秒采一次" if chinese else "20 s forecast, gas sampled every 30 s"
            figure.suptitle(f"{gas_label}  {title}")
            axes[0, 0].legend(fontsize=8, ncols=2, loc="best")
            figure.savefig(output / f"forecast_20s_sample_30s_{gas.lower()}.png", dpi=155)
            plt.close(figure)


def run(output, parameter_path, data_dir=None):
    records = {record.name: record for record in load_records(data_dir)}
    if len(records) != 10:
        raise ValueError(f"Expected ten official heats, got {len(records)}")
    spectra = {name: spectral_blocks(record) for name, record in records.items()}
    parameters = read_parameters(parameter_path, records)
    metrics, forecasts = [], []
    with threadpool_limits(limits=1):
        for cadence in CADENCES:
            history = {name: history_at_cadence(record, cadence)
                       for name, record in records.items()} if cadence is not None else {}
            for lead in LEADS:
                inputs = {name: rows_for(record, spectra[name], history.get(name), lead, cadence)
                          for name, record in records.items()}
                for held in records:
                    scores, rows = score_fold(records, inputs, spectra, held, lead, cadence, parameters)
                    metrics.extend(scores)
                    forecasts.extend(rows)
                print(f"Completed 10 folds: gas cadence {cadence}, lead {lead}s", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "per_heat.csv", metrics)
    write_csv(output / "summary.csv", summarize(metrics))
    write_csv(output / "predictions.csv", forecasts)
    (output / "run.json").write_text(json.dumps(dict(
        leads_s=LEADS, state_gas_periods_s=CADENCES, first_issue_s=FIRST_ISSUE, bands=BANDS, alphas=ALPHAS,
        training_heats_by_fold={held: [name for name in records if name != held] for held in records},
        source_sha256={name: record.source_sha256 for name, record in records.items()},
        q2_parameter_source=str(parameter_path.resolve()), fold_parameters=parameters), indent=2), encoding="utf-8")
    plot_sparse_forecasts(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "B/output/q3_lead_ablation")
    parser.add_argument("--q2-parameters", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    run(args.output, args.q2_parameters, args.data_dir)


if __name__ == "__main__":
    main()
