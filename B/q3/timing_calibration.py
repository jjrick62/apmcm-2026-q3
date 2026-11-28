"""Calibrate a fixed optical lag, then a centered cumulative-oxygen correction."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from B.q1.io import ROOT
from B.q3.data import SAMPLE_INTERVAL, load_records
from B.q3.evaluate import csv_rows, plt, write_csv
from B.q3.lead_ablation import turn_thresholds
from B.q3.plot_architecture import configure_fonts
from B.q3.q2_alignment import ISSUE_START, LEADS, forecast_rows, load_retest_config, score, source_grid
from B.q3.train import HORIZONS, Variant, torch_data, train_model

OUT = ROOT / "B/output/q3_timing_calibration"
CAPACITY = ROOT / "B/output/q3_capacity_search_extended"
RETEST = ROOT / "B/output/q3_q2_alignment_retest"
OXYGEN_MODEL = ROOT / "B/results/models/q2_final_delay_model.json"
COARSE = tuple(range(0, 61, 10))
STRENGTHS = (0, 0.25, 0.5, 0.75, 1.0)
ENCODER_EPOCHS = 240
REFERENCE_RATE = 5.0
SEED = 17
_RECORDS = None


def oxygen_clock_delay(record, issue, lead, theta):
    """Compute the clock delay at issue+lead from the observed and extended Q curve."""
    time = record.time
    oxygen = record.oxygen[4]
    volume = np.maximum.accumulate(np.where(np.isfinite(oxygen[:, 0]), oxygen[:, 0], -np.inf))
    rate = np.nan_to_num(oxygen[issue, 1], nan=0.0)
    present = volume[issue]
    desired = present + lead * rate - theta
    left = np.clip(np.searchsorted(volume, np.minimum(desired, present), side="right") - 1, 0, issue)
    right = np.minimum(left + 1, issue)
    width = volume[right] - volume[left]
    ratio = np.zeros(len(issue))
    np.divide(desired - volume[left], width, out=ratio, where=(width > 0) & np.isfinite(width))
    earlier = time[left] + np.clip(ratio, 0, 1) * (time[right] - time[left])
    later = np.zeros(len(issue))
    is_future = desired >= present
    np.divide(desired - present, rate, out=later, where=is_future & (rate > 0))
    source = np.where(is_future, time[issue] + later, earlier)
    return time[issue] + lead - source


def selected_frames(issue, lead, fixed, strength, clock_delay, theta):
    lag = fixed + strength * (clock_delay - theta / REFERENCE_RATE)
    requested = issue + np.floor((lead - lag) / SAMPLE_INTERVAL + 1e-8).astype(np.int64)
    return np.clip(requested, 0, issue)


def frame_grid(record, fixed, strength, theta):
    issue = np.arange(len(record.time))
    return np.column_stack([selected_frames(issue, lead, fixed, strength,
                                           oxygen_clock_delay(record, issue, lead, theta), theta) for lead in LEADS])


def variant(name, width):
    return Variant(name, "zero", ("spectra", "oxygen", "time"), horizons=HORIZONS, seed=SEED,
                   encoder="dense", dual_spectra=True, spectral_width=width)


def initialize(records):
    global _RECORDS
    torch.set_num_threads(1)
    _RECORDS = {record.name: record for record in records}


def encode_inner(fitting, checking, theta):
    group = sorted(set(fitting) | set(checking))
    records = [_RECORDS[name] for name in group]
    data, scale, _ = torch_data(records, fitting, 4, 0.5)
    for record in records:
        data[record.name]["aligned_spectral_source"] = torch.from_numpy(source_grid(record, "current", None))
    encoder, _, _, _ = train_model(data, scale, fitting, variant("inner_current", 32), ENCODER_EPOCHS)
    batches = {}
    for record in records:
        block = data[record.name]
        with torch.no_grad():
            points = torch.arange(len(record.time))
            encoded = torch.cat([encoder.encode_spectrum(block, part) for part in points.split(256)]).numpy()
        process = np.column_stack((record.time / 600, block["oxygen"].numpy()))
        for lead in HORIZONS:
            offset = int(lead / SAMPLE_INTERVAL)
            issue = np.flatnonzero(record.time >= ISSUE_START)[:-offset:2]
            y = record.gas[issue + offset]
            valid = np.isfinite(y).all(axis=1)
            issue, y = issue[valid], y[valid]
            batches[lead, record.name] = (issue, y, np.column_stack((process[issue], encoded[issue])),
                                           encoded, oxygen_clock_delay(record, issue, lead, theta))
    return batches


def readout_error(train_x, train_y, test_x, test_y, *, separate=False):
    X = np.concatenate(train_x).astype(np.float64)
    y = np.concatenate(train_y).astype(np.float64)
    weights = np.concatenate([np.full(len(x), len(X) / (len(train_x) * len(x))) for x in train_x])
    center = np.average(X, axis=0, weights=weights)
    scale = np.sqrt(np.average((X - center)**2, axis=0, weights=weights))
    scale = np.where(scale < 1e-6, 1, scale)
    center_y = np.average(y, axis=0, weights=weights)
    scale_y = np.sqrt(np.average((y - center_y)**2, axis=0, weights=weights)).clip(0.1)
    z = (X - center) / scale
    coef = np.linalg.solve(z.T @ (weights[:, None] * z) + 100 * np.eye(X.shape[1]),
                           z.T @ (weights[:, None] * (y - center_y)))
    return [np.mean(np.abs(np.maximum(0, (x - center) / scale @ coef + center_y) - y) / scale_y,
                    axis=0 if separate else None)
            for x, y in zip(test_x, test_y, strict=True)]


def split_score(batches, fitting, checking, fixed, strength, theta, *, separate=False):
    values = []
    for lead in HORIZONS:
        def matrices(names):
            xs, ys = [], []
            for name in names:
                issue, y, context, spectra, clock = batches[lead, name]
                source = selected_frames(issue, lead, fixed, strength, clock, theta)
                xs.append(np.column_stack((context, spectra[source])))
                ys.append(y)
            return xs, ys

        values.extend(readout_error(*matrices(fitting), *matrices(checking), separate=separate))
    return values


def calibrate(names, theta):
    splits = []
    for index in range(3):
        checking = names[index::3]
        fitting = [name for name in names if name not in checking]
        splits.append((encode_inner(fitting, checking, theta), fitting, checking))
    scores = {}

    def evaluate(fixed, strength):
        key = (fixed, strength)
        if key not in scores:
            values = [value for split in splits for value in split_score(*split, fixed, strength, theta)]
            scores[key] = float(np.mean(values))
        return scores[key]

    center = min(COARSE, key=lambda delay: (evaluate(delay, 0), delay))
    fine = range(max(0, center - 8), min(60, center + 8) + 1, 2)
    fixed = min(sorted(set(COARSE) | set(fine)), key=lambda delay: (evaluate(delay, 0), delay))
    strength = min(STRENGTHS, key=lambda value: (evaluate(fixed, value), value))
    grid = [dict(fixed_s=delay, strength=value, normalized_validation_mae=score_value)
            for (delay, value), score_value in sorted(scores.items())]
    return fixed, strength, grid


def run_fold(task):
    held, config, theta, output = task
    names = sorted(name for name in _RECORDS if name != held)
    out = output / "folds" / held
    out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        fixed, strength, grid = calibrate(names, theta)
    write_csv(out / "calibration_grid.csv", grid)
    summary = dict(heat=held, fixed_s=fixed, strength=strength,
                   fixed_validation_mae=next(r["normalized_validation_mae"] for r in grid if r["fixed_s"] == fixed and r["strength"] == 0),
                   corrected_validation_mae=next(r["normalized_validation_mae"] for r in grid if r["fixed_s"] == fixed and r["strength"] == strength))
    if held == "all_heats":
        return summary
    actual = _RECORDS[held]
    data, scale, normalizers = torch_data(list(_RECORDS.values()), names, 4, 0.5)
    turn = turn_thresholds(_RECORDS, names)
    all_rows = []
    for arm, weight in (("fixed_calibrated", 0), ("flow_corrected", strength)):
        if arm == "flow_corrected" and not weight:
            all_rows.extend(dict(row, model=arm) for row in list(all_rows))
            continue
        for name in data:
            data[name]["aligned_spectral_source"] = torch.from_numpy(frame_grid(_RECORDS[name], fixed, weight, theta))
        settings = variant(arm, config["width"])
        model, _, _, trace = train_model(data, scale, names, settings, config["epochs"])
        all_rows.extend(forecast_rows(model, data[held], actual, scale, turn, arm))
        torch.save(dict(state_dict=model.state_dict(), variant=asdict(settings), fixed_s=fixed, strength=weight,
                        theta_m3=theta, training_heats=names, epochs=config["epochs"], fitted_normalizers=normalizers,
                        training_log=trace), out / f"{arm}.pt")
    write_csv(out / "predictions.csv", all_rows)
    return summary


def merge_scores(output, names, readout):
    predictions = [row for heat in names for row in csv_rows(output / "folds" / heat / "predictions.csv")]
    previous = dict(current="current", fixed="old_fixed", volume="old_volume", process_ridge="process_ridge")
    predictions.extend(dict(row, model=previous[row["model"]]) for row in csv_rows(readout / "predictions.csv"))
    comparisons = (("current", "current"), ("old_fixed", "current"), ("old_volume", "current"),
                   ("process_ridge", "current"), ("fixed_calibrated", "current"), ("fixed_calibrated", "old_fixed"),
                   ("flow_corrected", "current"), ("flow_corrected", "fixed_calibrated"))
    score(output, names, predictions=predictions, comparisons=comparisons)


def plot_calibration(output):
    configure_fonts()
    selections = list(csv_rows(output / "selection.csv"))
    full = next(row for row in selections if row["heat"] == "all_heats")
    fixed, strength = float(full["fixed_s"]), float(full["strength"])
    theta = json.loads((output / "run.json").read_text(encoding="utf-8"))["theta_m3"]
    fixed_grid = [(float(row["fixed_s"]), float(row["normalized_validation_mae"]))
                  for row in csv_rows(output / "folds/all_heats/calibration_grid.csv") if float(row["strength"]) == 0]
    figure, (loss, timing) = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
    xs, ys = zip(*fixed_grid, strict=True)
    loss.plot(xs, ys, marker="o", color="#316fa6")
    loss.axvline(fixed, color="#557791", ls="--", label=f"选定固定时滞 {fixed:g} 秒")
    loss.set(title="十炉内部验证｜固定时滞扫描", xlabel="总时滞（秒）", ylabel="标准化 MAE")
    rates = np.linspace(3, 8, 100)
    tau = fixed + strength * (theta / rates - theta / REFERENCE_RATE)
    timing.axhline(fixed, color="#557791", ls="--", label="固定模型")
    timing.plot(rates, tau, color="#007f71", linewidth=2, label=f"流速修正，强度 {strength:g}")
    timing.scatter([REFERENCE_RATE], [fixed], color="#007f71", zorder=3)
    timing.set(title="恒流下的时滞函数", xlabel="氧枪流量（m³/s）", ylabel="总时滞（秒）")
    for axis in (loss, timing):
        axis.grid(alpha=0.2)
        axis.legend(fontsize=9)
    figure.savefig(output / "timing_calibration.png", dpi=155)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--capacity", type=Path, default=CAPACITY)
    parser.add_argument("--retest", type=Path, default=RETEST)
    parser.add_argument("--oxygen-model", type=Path, default=OXYGEN_MODEL)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        plot_calibration(args.output)
        return
    records = load_records()
    names = [record.name for record in records]
    if len(names) != 10:
        raise ValueError("Expected ten official heats")
    sources = {r.name: r.source_sha256 for r in records}
    configurations = load_retest_config(args.capacity, sources, SEED)
    retest = json.loads((args.retest / "run.json").read_text(encoding="utf-8"))
    if retest["source_sha256"] != sources or retest["fold_configurations"] != configurations:
        raise ValueError("The previous alignment comparison needs the same workbooks and fold settings")
    parameter_payload = args.oxygen_model.read_bytes()
    theta = float(json.loads(parameter_payload)["theta_m3"])
    if not np.isfinite(theta) or theta <= 0:
        raise ValueError("Invalid oxygen clock parameter")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run.json").write_text(json.dumps(dict(theta_m3=theta, reference_flow=REFERENCE_RATE,
        oxygen_model_sha256=hashlib.sha256(parameter_payload).hexdigest(), encoder_epochs=ENCODER_EPOCHS,
        calibration_leads=HORIZONS, calibration_stride_s=1, coarse_seconds=COARSE, strengths=STRENGTHS,
        seed=SEED, fold_configurations=configurations, source_sha256=sources), indent=2), encoding="utf-8")
    print("Loaded official heats and frozen Q2 clock", flush=True)
    tasks = [(heat, configurations.get(heat), theta, args.output) for heat in (*names, "all_heats")]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(records,)) as pool:
        completed = []
        for future in as_completed([pool.submit(run_fold, task) for task in tasks]):
            row = future.result()
            completed.append(row)
            print(f"{row['heat']}: fixed={row['fixed_s']}s, strength={row['strength']}", flush=True)
    write_csv(args.output / "selection.csv", sorted(completed, key=lambda row: row["heat"]))
    merge_scores(args.output, names, args.retest)
    plot_calibration(args.output)


if __name__ == "__main__":
    main()
