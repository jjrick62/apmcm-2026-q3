"""Retrain the Q3 timing comparison with forecasts issued for each clock's arrival."""

import argparse
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from itertools import chain
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from B.q1.io import ROOT
from B.q3 import noncumulative_timing, timing_calibration as timing
from B.q3.data import SAMPLE_INTERVAL, load_records
from B.q3.evaluate import csv_rows, write_csv
from B.q3.oxygen155 import SEEDS, THETA, RESIDUALS, coordinates, correct, fit_residual
from B.q3.q2_alignment import ISSUE_START, GASES
from B.q3.train import torch_data, train_model

OUT = ROOT / "B/output/q3_arrival_forecast"
FULL_OUT = ROOT / "B/output/q3_arrival_forecast_full"
DIRECT = ("current", "old_volume", "fixed_calibrated", "direct_155", "instant_155",
          "affine_time", "affine_spread", "joint_composition")
MODELS = (*DIRECT, *RESIDUALS, "equal_fusion")


def target_indices(time, delay, ready=None):
    raw = time + np.clip(delay, 0, 120)
    if ready is not None:
        raw = np.where(ready, raw, time)
    arrival = np.maximum.accumulate(raw)
    return np.rint((arrival - time[0]) / SAMPLE_INTERVAL).astype(np.int64)


def ready_issues(record, full_record):
    if not full_record:
        return np.flatnonzero(record.time >= ISSUE_START)
    rate = record.oxygen[4][:, 1]
    return np.flatnonzero((record.time >= record.time[0] + 4) & np.isfinite(rate))


def eligible(record, targets, full_record=False):
    ready = ready_issues(record, full_record)
    issue = ready[targets[ready] < len(record.time)]
    return issue[np.isfinite(record.gas[targets[issue]]).all(axis=1)]


def clocks(record, parameters, full_record=False):
    time = record.time
    issue = np.arange(len(time))
    q = np.nan_to_num(record.oxygen[4][:, 1], nan=5.0)
    accumulated = timing.oxygen_clock_delay(record, issue, 0, parameters["volume"])
    accumulated_155 = timing.oxygen_clock_delay(record, issue, 0, THETA)
    instant = np.full(len(time), 120.0)
    np.divide(THETA, q, out=instant, where=q > 0)
    if full_record:
        cumulative = record.oxygen[4][:, 0]
        known = np.flatnonzero(np.isfinite(cumulative))
        grown = cumulative - cumulative[known[0]]
        initial_volume = np.full(len(time), 120.0)
        np.divide(parameters["volume"], q, out=initial_volume, where=q > 0)
        accumulated = np.where(grown >= parameters["volume"], accumulated, initial_volume)
        accumulated_155 = np.where(grown >= THETA, accumulated_155, instant)
    affine = parameters["center"] + parameters["slope"] * (q - 5)
    fixed = parameters["fixed"]
    corrected = fixed + parameters["strength"] * (accumulated_155 - THETA / 5)
    ready = None
    if full_record:
        ready = np.zeros(len(time), dtype=bool)
        ready[ready_issues(record, True)] = True
    grids = {name: target_indices(time, delay, ready) for name, delay in (
        ("current", 0), ("old_volume", accumulated), ("fixed_calibrated", fixed),
        ("direct_155", accumulated_155), ("instant_155", instant), ("affine_time", affine),
        ("centered_155", corrected))}
    grids["affine_spread"] = grids["affine_time"]
    grids["joint_composition"] = np.minimum(grids["old_volume"], grids["fixed_calibrated"])
    return grids


def earlier_origin(clock, targets):
    issue = np.arange(len(targets))
    return np.clip(np.searchsorted(clock, targets, side="right") - 1, 0, issue)


def member_at_target(values, clock, targets, first_issue):
    """Interpolate two forecasts at a common target, using only already-issued predictions."""
    issue = np.arange(len(targets))
    left = earlier_origin(clock, targets)
    right = np.where(clock[left] == targets, left, np.minimum(left + 1, issue))
    width = clock[right] - clock[left]
    weight = np.zeros(len(issue))
    np.divide(targets - clock[left], width, out=weight, where=width > 0)
    supported = (left >= first_issue) & (clock[left] <= targets) & (targets <= clock[right])
    return (1 - weight[:, None]) * values[left] + weight[:, None] * values[right], supported, right


def predict_all(model, block, scale):
    with torch.no_grad():
        return (torch.cat([model(block, part)[:, 0] for part in torch.arange(len(block["time"])).split(384)]) * scale).numpy()


def forecast_rows(record, name, targets, values, issue, latest=None):
    destination = targets[issue]
    latest = issue if latest is None else latest[issue]
    for i, target, last, observed, predicted in zip(issue, destination, latest, record.gas[destination], values[issue], strict=True):
        yield dict(heat=record.name, model=name, issue_s=float(record.time[i]), target_s=float(record.time[target]),
                   last_input_s=float(record.time[last]), delay_s=float(record.time[target] - record.time[i]),
                   CO=float(observed[0]), CO2=float(observed[1]), CO_pred=float(predicted[0]), CO2_pred=float(predicted[1]))


def residual_forecasts(records, data, training, clocks_by_heat, base, old_model, held, full_record):
    encoded = {}
    with torch.no_grad():
        for name, block in data.items():
            points = torch.arange(len(block["time"]))
            encoded[name] = torch.cat([old_model.encode_spectrum(block, part) for part in points.split(384)]).numpy()
    rows, coefficients = [], {}
    for model, alternative in zip(RESIDUALS, ("old_volume", "direct_155", "centered_155"), strict=True):
        features, labels, issues = {}, {}, {}
        for name, record in records.items():
            grid = clocks_by_heat[name]
            target = grid["old_volume"]
            issue = eligible(record, target, full_record)
            anchor = earlier_origin(grid[alternative], target)[:, None]
            x, _ = coordinates(record, encoded[name], data[name]["oxygen"].numpy(), anchor, issue, 0)
            features[name], issues[name] = x, issue
            if name != held:
                labels[name] = record.gas[target[issue]] - base[name][issue]
        params = fit_residual([features[name] for name in training], [labels[name] for name in training])
        coefficients[model] = [a.tolist() for a in params]
        issue = issues[held]
        corrected = base[held].copy()
        corrected[issue] = correct(base[held][issue], features[held], *params)
        rows.extend(forecast_rows(records[held], model, clocks_by_heat[held]["old_volume"], corrected, issue))
    return rows, coefficients


def run_fold(task):
    held, seed, config, parameters, output, full_record = task
    records = timing._RECORDS
    training = sorted(set(records) - {held})
    data, scale, normalizers = torch_data(list(records.values()), training, 4, SAMPLE_INTERVAL)
    clock_maps = {name: clocks(record, parameters, full_record) for name, record in records.items()}
    folder = output / f"seed{seed}" / "folds" / held
    folder.mkdir(parents=True, exist_ok=True)
    rows, held_predictions = [], {}
    record = records[held]
    for name in DIRECT:
        for heat, block in data.items():
            grid = clock_maps[heat]
            target = grid[name]
            points = np.arange(len(target))[:, None]
            block.pop("aligned_spectral_weights", None)
            if name == "affine_spread":
                points, weights = noncumulative_timing.spectrum_spread(points)
                if full_record:
                    available = records[heat].time[:, None] - records[heat].time[0] >= noncumulative_timing.TAPS_S
                    weights = available[:, None, :] * weights
                    weights /= weights.sum(axis=-1, keepdims=True)
                block["aligned_spectral_weights"] = torch.tensor(weights, dtype=torch.float32)
            elif name == "joint_composition":
                points = np.stack([earlier_origin(grid[member], target) for member in ("old_volume", "fixed_calibrated")], axis=-1)[:, None, :]
            issue = eligible(records[heat], target, full_record)
            if len(issue) == 0:
                raise ValueError(f"No arrival targets for {name}/{heat}")
            block["aligned_spectral_source"] = torch.from_numpy(points)
            block["arrival_target"] = torch.from_numpy(target)
            block["arrival_issue_grid"] = torch.from_numpy(issue)
        variant = replace(timing.variant(name, config["width"]), seed=seed, horizons=(),
                          composition=name == "joint_composition")
        model, _, _, _ = train_model(data, scale, training, variant, config["epochs"], cover_training_grid=full_record)
        held_predictions[name] = predict_all(model, data[held], scale)
        rows.extend(forecast_rows(record, name, clock_maps[held][name], held_predictions[name],
                                  data[held]["arrival_issue_grid"].numpy()))
        torch.save(dict(state_dict=model.state_dict(), variant=asdict(variant), parameters=parameters,
                        fitted_normalizers=normalizers, training_heats=training, epochs=config["epochs"]), folder / f"{name}.pt")
        if name == "old_volume":
            base = {heat: predict_all(model, data[heat], scale) for heat in training}
            base[held] = held_predictions[name]
            with threadpool_limits(limits=1):
                residuals, coefficients = residual_forecasts(records, data, training, clock_maps, base, model, held, full_record)
            rows.extend(residuals)
            (folder / "residual_parameters.json").write_text(json.dumps(coefficients), encoding="utf-8")
    held_clock = clock_maps[held]
    shared = held_clock["joint_composition"]
    first_issue = int(ready_issues(record, full_record)[0])
    y1, can1, src1 = member_at_target(held_predictions["old_volume"], held_clock["old_volume"], shared, first_issue)
    y2, can2, src2 = member_at_target(held_predictions["fixed_calibrated"], held_clock["fixed_calibrated"], shared, first_issue)
    issue = eligible(record, shared, full_record)
    issue = issue[(can1 & can2)[issue]]
    rows.extend(forecast_rows(record, "equal_fusion", shared, (y1 + y2) / 2, issue, np.maximum(src1, src2)))
    pending = folder / "predictions.csv.tmp"
    write_csv(pending, rows)
    pending.replace(folder / "predictions.csv")
    return held, seed


def point_metrics(rows, gas):
    observed = np.array([float(row[gas]) for row in rows])
    error = np.abs(np.array([float(row[f"{gas}_pred"]) for row in rows]) - observed)
    valid = observed != 0
    lag = np.array([float(row["delay_s"]) for row in rows])
    spans = np.array([float(row.get("interpolation_span_s", 0)) for row in rows])
    return dict(n=len(rows), zero_actual=int((~valid).sum()), mean_delay_s=lag.mean(), median_delay_s=np.median(lag),
                p10_delay_s=np.quantile(lag, .1), p90_delay_s=np.quantile(lag, .9), positive_delay_fraction=(lag > 0).mean(),
                interpolated_fraction=(spans > 0).mean(), mean_interpolation_span_s=spans.mean(), max_interpolation_span_s=spans.max(),
                mae=error.mean(), mape_pct=100 * (error[valid] / np.abs(observed[valid])).mean() if valid.any() else np.nan,
                wape_pct=100 * error.sum() / np.abs(observed).sum() if valid.any() else np.nan,
                total_abs_error=error.sum(), total_abs_actual=np.abs(observed).sum())


def common_target_grid(joined):
    """Interpolate prediction stamps with two forecasts both issued by the verification time."""
    stamps = {model: sorted(rows) for model, rows in joined.items()}
    aligned = {model: [] for model in joined}
    for target, truth in joined["current"].items():
        aligned_rows = {}
        for model, points in stamps.items():
            right = bisect_left(points, target)
            if right == len(points):
                break
            upper = points[right]
            if upper == target:
                aligned_rows[model] = joined[model][target]
                continue
            if right == 0:
                break
            lower = points[right - 1]
            a, b = joined[model][lower], joined[model][upper]
            issue = max(float(a["issue_s"]), float(b["issue_s"]))
            if issue > target:
                break
            span = upper - lower
            ratio = (target - lower) / span
            row = dict(a, target_s=target, issue_s=issue, last_input_s=max(float(a["last_input_s"]), float(b["last_input_s"])),
                       delay_s=target - issue, interpolation_span_s=span)
            for gas in GASES:
                row[gas] = truth[gas]
                row[f"{gas}_pred"] = (1 - ratio) * float(a[f"{gas}_pred"]) + ratio * float(b[f"{gas}_pred"])
            aligned_rows[model] = row
        if len(aligned_rows) == len(joined):
            for model, row in aligned_rows.items():
                aligned[model].append(row)
    return aligned


def score(output, names, models=MODELS, seeds=SEEDS, reference_rows=None):
    tables, points = [], []
    for seed in seeds:
        for heat in names:
            folder = output / f"seed{seed}" / "folds" / heat
            groups = {name: {} for name in models}
            extra = reference_rows(seed, heat) if reference_rows else ()
            for row in chain(csv_rows(folder / "predictions.csv"), extra):
                t, target, last = (float(row[key]) for key in ("issue_s", "target_s", "last_input_s"))
                if last > t or target < t or not np.isclose(target - t, float(row["delay_s"])):
                    raise ValueError(f"Invalid forecast clock in {heat}/{seed}")
                group = groups[row["model"]]
                if t in group:
                    raise ValueError(f"Duplicate issue in {heat}/{seed}/{row['model']}: {t}")
                group[t] = row
            joined = {model: {float(row["target_s"]): row for _, row in sorted(by_issue.items())}
                      for model, by_issue in groups.items()}
            shared_issues = sorted(set.intersection(*(set(group) for group in groups.values())))
            shared_targets = sorted(set.intersection(*(set(group) for group in joined.values())))
            aligned = common_target_grid(joined)
            for target in shared_targets:
                truth = {tuple(by_target[target][gas] for gas in GASES) for by_target in joined.values()}
                if len(truth) != 1:
                    raise ValueError(f"Target measurements differ at {heat}/{target}")
            for model in models:
                points.extend(dict(seed=seed, **row) for row in groups[model].values())
                grids = (("native", list(groups[model].values())),
                         ("same_issue", [groups[model][key] for key in shared_issues]),
                         ("same_target", [joined[model][key] for key in shared_targets]),
                         ("aligned_target", aligned[model]))
                for protocol, rows in grids:
                    if not rows:
                        raise ValueError(f"Empty {protocol} grid for {heat}/{model}")
                    tables.extend(dict(seed=seed, heat=heat, model=model, protocol=protocol, gas=gas,
                                       **point_metrics(rows, gas)) for gas in GASES)
    write_csv(output / "predictions.csv", points)
    write_csv(output / "per_heat.csv", tables)
    summaries = []
    combined = "mean_" + "_".join(str(seed) for seed in seeds)
    for seed in (*seeds, combined) if len(seeds) > 1 else seeds:
        for protocol in ("native", "same_issue", "same_target", "aligned_target"):
            for model in models:
                for gas in GASES:
                    selected = [row for row in tables if row["protocol"] == protocol and row["model"] == model
                                and row["gas"] == gas and (seed == combined or row["seed"] == seed)]
                    fields = {key: float(np.nanmean([r[key] for r in selected])) for key in (
                        "mean_delay_s", "median_delay_s", "p10_delay_s", "p90_delay_s", "positive_delay_fraction",
                        "interpolated_fraction", "mean_interpolation_span_s", "mae", "mape_pct")}
                    error = sum(r["total_abs_error"] for r in selected)
                    actual = sum(r["total_abs_actual"] for r in selected)
                    divisor = len(seeds) if seed == combined else 1
                    summaries.append(dict(seed=seed, model=model, protocol=protocol, gas=gas,
                        n_per_seed=sum(r["n"] for r in selected) / divisor,
                        zero_actual_per_seed=sum(r["zero_actual"] for r in selected) / divisor,
                        **fields, max_interpolation_span_s=max(r["max_interpolation_span_s"] for r in selected),
                        wape_pct=100 * error / actual if actual else np.nan))
    write_csv(output / "summary.csv", summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--full-record", action="store_true", help="Include the beginning of each heat once features are ready")
    args = parser.parse_args()
    args.output = args.output or (FULL_OUT if args.full_record else OUT)
    records = load_records()
    names = sorted(r.name for r in records)
    previous = json.loads((noncumulative_timing.OUT / "run.json").read_text(encoding="utf-8"))
    original = json.loads((timing.RETEST / "run.json").read_text(encoding="utf-8"))
    if len(names) != 10 or previous["source_sha256"] != {r.name: r.source_sha256 for r in records}:
        raise ValueError("The arrival experiment requires the same ten workbooks as before")
    affine = {r["heat"]: r for r in csv_rows(noncumulative_timing.OUT / "selection.csv")}
    parameters = {name: dict(volume=original["fold_parameters"][name]["volume"],
                  fixed=previous["centered_inputs"][name][0], strength=previous["centered_inputs"][name][1],
                  center=float(affine[name]["center_s"]), slope=float(affine[name]["slope"])) for name in names}
    args.output.mkdir(parents=True, exist_ok=True)
    run = dict(parameters=parameters, seeds=SEEDS, models=MODELS, issue_start_s=ISSUE_START,
               source_sha256=previous["source_sha256"], fold_configurations=previous["fold_configurations"])
    if args.full_record:
        run.update(issue_start_s=4, training_coverage="all_eligible_blocks", early_volume_clock="instantaneous_flow")
    metadata = args.output / "run.json"
    if metadata.exists() and json.loads(metadata.read_text(encoding="utf-8")) != json.loads(json.dumps(run)):
        raise ValueError("Choose a new output directory when changing data, clock parameters or folds")
    metadata.write_text(json.dumps(run, indent=2), encoding="utf-8")
    tasks = [(name, seed, previous["fold_configurations"][name], parameters[name], args.output, args.full_record) for seed in SEEDS for name in names
             if not args.resume or not (args.output / f"seed{seed}" / "folds" / name / "predictions.csv").exists()]
    print(f"Training {len(tasks)} arrival folds from the ten workbooks", flush=True)
    if tasks:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=timing.initialize, initargs=(records,)) as pool:
            for future in as_completed([pool.submit(run_fold, task) for task in tasks]):
                print("Finished", *future.result(), flush=True)
    score(args.output, names)


if __name__ == "__main__":
    main()
