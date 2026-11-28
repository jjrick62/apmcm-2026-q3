"""Retest a frozen 155 m3 clock and bounded corrections to the old network."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from B.q1.io import ROOT
from B.q3 import timing_calibration as timing
from B.q3.data import SAMPLE_INTERVAL, load_records
from B.q3.evaluate import csv_rows, write_csv
from B.q3.lead_ablation import turn_thresholds
from B.q3.model import GasNetwork
from B.q3.q2_alignment import ISSUE_START, forecast_rows, score, source_grid
from B.q3.train import HORIZONS, torch_data, train_model

OUT = ROOT / "B/output/q3_oxygen155"
REPLICA = ROOT / "B/output/q3_timing_fusion_replica"
FUSION = ROOT / "B/output/q3_timing_fusion"
THETA = 155.0
SEEDS = (17, 41)
RESIDUALS = ("residual_old", "residual_155", "residual_centered")


def coordinates(record, spec, oxygen, frames, issue, lead_index):
    recent = frames[issue, lead_index]
    offsets = np.array([0, 4, 8])  # 0, 2 and 4 seconds before the time anchor.
    window = spec[np.maximum(0, recent[:, None] - offsets)]
    features = np.column_stack((record.time[issue] / 600, oxygen[issue], spec[issue],
                                window.mean(axis=1) - spec[issue], window[:, 0] - window[:, -1]))
    return features, recent


def fit_residual(features, residuals):
    x = np.concatenate(features).astype(np.float64)
    y = np.concatenate(residuals).astype(np.float64)
    w = np.concatenate([np.full(len(a), len(x) / (len(features) * len(a))) for a in features])
    mean = np.average(x, axis=0, weights=w)
    spread = np.sqrt(np.average((x - mean)**2, axis=0, weights=w))
    spread[spread < 1e-6] = 1
    z = np.column_stack(((x - mean) / spread, np.ones(len(x))))
    penalty = 0.15 * len(x) * np.eye(z.shape[1])
    penalty[-1, -1] = 0
    beta = np.linalg.solve(z.T @ (w[:, None] * z) + penalty, z.T @ (w[:, None] * y))
    cap = 0.5 * np.sqrt(np.average(y**2, axis=0, weights=w))
    return mean, spread, beta, cap


def correct(base, features, mean, spread, beta, cap):
    z = np.column_stack(((features - mean) / spread, np.ones(len(features))))
    return np.maximum(0, base + 0.25 * np.clip(z @ beta, -cap, cap))


def residual_rows(records, data, old, scale, frames, held, turn, folder):
    inputs = {}
    old_rows = forecast_rows(old, data[held], records[held], scale, turn, "old_volume")
    with torch.no_grad():
        for name, record in records.items():
            block = data[name]
            indices = torch.arange(len(record.time))
            spec = torch.cat([old.encode_spectrum(block, part) for part in indices.split(384)]).numpy()
            predicted = (torch.cat([old(block, part) for part in indices.split(384)]) * scale).numpy()
            inputs[name] = (spec, predicted, block["oxygen"].numpy())
    result, coefficients = [], {}
    for arm, grids in frames.items():
        for index, lead in enumerate(HORIZONS, 1):
            training_x, training_y = [], []
            for name, record in records.items():
                if name == held:
                    continue
                shift = int(lead / SAMPLE_INTERVAL)
                issue = np.flatnonzero(record.time >= ISSUE_START)[:-shift]
                values = record.gas[issue + shift]
                valid = np.isfinite(values).all(axis=1)
                issue, values = issue[valid], values[valid]
                spec, predicted, oxygen = inputs[name]
                x, _ = coordinates(record, spec, oxygen, grids[name], issue, index)
                training_x.append(x)
                training_y.append(values - predicted[issue, index])
            parameters = fit_residual(training_x, training_y)
            coefficients[f"{arm}_{lead}"] = [parameter.tolist() for parameter in parameters]
            rows = [row for row in old_rows if row["lead_s"] == lead]
            issue = np.array([round(row["issue_s"] / SAMPLE_INTERVAL) for row in rows], dtype=int)
            record = records[held]
            spec, predicted, oxygen = inputs[held]
            features, anchors = coordinates(record, spec, oxygen, grids[held], issue, index)
            for row, anchor, pair in zip(rows, anchors, correct(predicted[issue, index], features, *parameters), strict=True):
                result.append(dict(row, model=arm, CO_pred=float(pair[0]), CO2_pred=float(pair[1]),
                                   second_spectrum_s=max(row["second_spectrum_s"], float(record.time[anchor]))))
    (folder / "residual_parameters.json").write_text(json.dumps(coefficients), encoding="utf-8")
    return result


def run_fold(task):
    held, seed, config, volume, selection, output = task
    records = timing._RECORDS
    names = sorted(name for name in records if name != held)
    data, scale, normalizers = torch_data(list(records.values()), names, 4, 0.5)
    turn = turn_thresholds(records, names)
    folder = output / f"seed{seed}" / "folds" / held
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = ((timing.RETEST / "folds" / held / "volume.pt") if seed == 17
                  else REPLICA / "folds" / held / "old_volume.pt")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)  # Trusted prior run.
    if (sorted(saved["training_heats"]) != names or saved["variant"]["seed"] != seed
            or saved["alignment_parameter"] != volume or saved["epochs"] != config["epochs"]
            or saved["variant"]["spectral_width"] != config["width"]):
        raise ValueError(f"Incompatible base checkpoint: {held}, {seed}")
    old = GasNetwork("zero", ("spectra", "oxygen", "time"), scale, horizons=4, encoder="dense",
                     dual_spectra=True, spectral_width=config["width"])
    old.load_state_dict(saved["state_dict"])
    old.eval()
    original = {name: source_grid(r, "volume", volume) for name, r in records.items()}
    direct = {name: source_grid(r, "volume", THETA) for name, r in records.items()}
    centered = {name: timing.frame_grid(r, selection[0], selection[1], THETA) for name, r in records.items()}
    for name, block in data.items():
        block["aligned_spectral_source"] = torch.from_numpy(original[name])
    with threadpool_limits(limits=1):
        rows = residual_rows(records, data, old, scale, dict(zip(RESIDUALS, (original, direct, centered), strict=True)),
                             held, turn, folder)
    for name, block in data.items():
        block["aligned_spectral_source"] = torch.from_numpy(direct[name])
    variant = replace(timing.variant("direct_155", config["width"]), seed=seed)
    model, _, _, _ = train_model(data, scale, names, variant, config["epochs"])
    rows.extend(forecast_rows(model, data[held], records[held], scale, turn, variant.name))
    write_csv(folder / "predictions.csv", rows)
    torch.save(dict(state_dict=model.state_dict(), variant=asdict(variant), fitted_normalizers=normalizers,
                    training_heats=names, epochs=config["epochs"], alignment_parameter=THETA), folder / "direct_155.pt")
    return held, seed


def combine(output, names):
    for seed, previous in ((17, FUSION), (41, REPLICA)):
        destination = output / f"seed{seed}"
        rows = [row for name in names for row in csv_rows(destination / "folds" / name / "predictions.csv")]
        refs = ("current", "old_volume", "equal_fusion")
        rows.extend(row for row in csv_rows(previous / "predictions.csv") if row["model"] in refs)
        pairs = tuple((ref, "old_volume") for ref in (*refs, "direct_155", *RESIDUALS))
        pairs += tuple((candidate, "residual_old") for candidate in RESIDUALS[1:])
        score(destination, names, predictions=rows, comparisons=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    records = load_records()
    names = [record.name for record in records]
    calibrate = json.loads((timing.OUT / "run.json").read_text(encoding="utf-8"))
    q2 = json.loads((timing.RETEST / "run.json").read_text(encoding="utf-8"))
    if calibrate["source_sha256"] != {r.name: r.source_sha256 for r in records}:
        raise ValueError("Workbook hashes differ from prior timing calibration")
    selected = {row["heat"]: (float(row["fixed_s"]), float(row["strength"]))
                for row in csv_rows(timing.OUT / "selection.csv")}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run.json").write_text(json.dumps(dict(theta_m3=THETA, seeds=SEEDS, centered_inputs=selected,
        fold_configurations=calibrate["fold_configurations"], source_sha256=calibrate["source_sha256"]), indent=2), encoding="utf-8")
    tasks = [(heat, seed, calibrate["fold_configurations"][heat], q2["fold_parameters"][heat]["volume"],
              selected[heat], args.output) for seed in SEEDS for heat in names]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=timing.initialize, initargs=(records,)) as pool:
        for future in as_completed([pool.submit(run_fold, task) for task in tasks]):
            print(f"Finished {future.result()}", flush=True)
    combine(args.output, names)


if __name__ == "__main__":
    main()
