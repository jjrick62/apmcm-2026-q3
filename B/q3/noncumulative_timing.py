"""Compare source-flow delays in seconds, with and without response spreading."""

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
from B.q3.oxygen155 import OUT as OXYGEN_OUT, SEEDS, THETA
from B.q3.q2_alignment import LEADS, forecast_rows, score
from B.q3.train import HORIZONS, torch_data, train_model

OUT = ROOT / "B/output/q3_noncumulative_timing"
CENTERS = (20, 30, 40, 50, 60)
SLOPES = (0, -2, -4, -8)
SPREAD_S = 10
TAPS_S = np.arange(0, 41, 5)
ARMS = ("instant_155", "affine_time", "affine_spread")


def time_grid(time, flow, center=None, slope=0, theta=THETA):
    """Invert a causal arrival curve on the known prefix, using the latest eligible frame."""
    q = np.asarray(flow, dtype=float)
    q = np.where(np.isfinite(q), q, 5.0)
    if center is None:
        lag = np.full_like(q, 120.0)
        np.divide(theta, q, out=lag, where=q > 0)
    else:
        lag = center + slope * (q - 5.0)
    arrival = np.maximum.accumulate(time + np.clip(lag, 0, 120))
    issued = np.arange(len(time))[:, None]
    candidates = np.searchsorted(arrival, time[:, None] + np.array(LEADS), side="right") - 1
    return np.clip(candidates, 0, issued)


def spectrum_spread(grid):
    taps = np.rint(TAPS_S / SAMPLE_INTERVAL).astype(int)
    weights = np.exp(-TAPS_S / SPREAD_S)
    return np.maximum(0, grid[:, :, None] - taps), weights / weights.sum()


def pick_affine(names, anchor):
    records = timing._RECORDS
    candidates = [(center, slope) for center in sorted(set(CENTERS) | {anchor}) for slope in SLOPES]
    grids = {(center, slope): {name: time_grid(records[name].time, records[name].oxygen[4][:, 1], center, slope)
                               for name in names} for center, slope in candidates}
    scores = {candidate: [] for candidate in candidates}
    for index in range(3):
        checking = names[index::3]
        fitting = [name for name in names if name not in checking]
        batches = timing.encode_inner(fitting, checking, THETA)
        for candidate, maps in grids.items():
            for head, lead in enumerate(HORIZONS, 1):
                features, labels = {}, {}
                for name in names:
                    issue, y, context, spectra, _ = batches[lead, name]
                    features[name] = np.column_stack((context, spectra[maps[name][issue, head]]))
                    labels[name] = y
                scores[candidate].extend(timing.readout_error([features[h] for h in fitting], [labels[h] for h in fitting],
                                                              [features[h] for h in checking], [labels[h] for h in checking]))
    means = {key: float(np.mean(values)) for key, values in scores.items()}
    # Keep zero-slope candidates as the inner reference and test a genuine varying time law outside.
    center, slope = min((key for key in means if key[1] < 0), key=lambda key: (means[key], abs(key[1]), key[0]))
    ledger = [dict(center_s=c, slope=b, normalized_validation_mae=value) for (c, b), value in means.items()]
    return center, slope, ledger


def run_fold(task):
    held, config, anchor, output = task
    records = timing._RECORDS
    names = sorted(name for name in records if name != held)
    with threadpool_limits(limits=1):
        center, slope, ledger = pick_affine(names, anchor)
    calibration = output / "calibration" / held
    calibration.mkdir(parents=True, exist_ok=True)
    write_csv(calibration / "grid.csv", ledger)
    data, scale, normalizers = torch_data(list(records.values()), names, 4, 0.5)
    turn = turn_thresholds(records, names)
    grids = {arm: {name: time_grid(r.time, r.oxygen[4][:, 1], None if arm == "instant_155" else center, slope)
                   for name, r in records.items()} for arm in ARMS[:2]}
    for seed in SEEDS:
        folder = output / f"seed{seed}" / "folds" / held
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for arm in ARMS:
            for name, block in data.items():
                if arm == "affine_spread":
                    points, weights = spectrum_spread(grids["affine_time"][name])
                    block["aligned_spectral_weights"] = torch.as_tensor(weights, dtype=torch.float32)
                else:
                    points = grids[arm][name]
                    block.pop("aligned_spectral_weights", None)
                block["aligned_spectral_source"] = torch.from_numpy(points)
            variant = replace(timing.variant(arm, config["width"]), seed=seed)
            model, _, _, _ = train_model(data, scale, names, variant, config["epochs"])
            rows.extend(forecast_rows(model, data[held], records[held], scale, turn, variant.name))
            torch.save(dict(state_dict=model.state_dict(), variant=asdict(variant), fitted_normalizers=normalizers,
                            training_heats=names, epochs=config["epochs"], theta_m3=THETA if arm == "instant_155" else None,
                            center_s=center, slope=slope, spread_s=SPREAD_S if arm == "affine_spread" else 0), folder / f"{arm}.pt")
        write_csv(folder / "predictions.csv", rows)
    return dict(heat=held, center_s=center, slope=slope,
                zero_slope_best=min(row["normalized_validation_mae"] for row in ledger if row["slope"] == 0),
                varying_best=next(row["normalized_validation_mae"] for row in ledger if (row["center_s"], row["slope"]) == (center, slope)))


def combine(output, names):
    references = ("current", "old_volume", "equal_fusion", "direct_155", "residual_old", "residual_155", "residual_centered")
    for seed in SEEDS:
        folder = output / f"seed{seed}"
        rows = [row for name in names for row in csv_rows(folder / "folds" / name / "predictions.csv")]
        rows.extend(row for row in csv_rows(OXYGEN_OUT / f"seed{seed}" / "predictions.csv") if row["model"] in references)
        source = ROOT / "B/output" / ("q3_timing_fusion" if seed == 17 else "q3_timing_fusion_replica") / "predictions.csv"
        rows.extend(row for row in csv_rows(source) if row["model"] == "fixed_calibrated")
        source = ROOT / "B/output/q3_composition_timing" / f"seed{seed}" / "predictions.csv"
        rows.extend(row for row in csv_rows(source) if row["model"] == "joint_composition")
        comparisons = tuple((name, "old_volume") for name in (*references, "fixed_calibrated", "joint_composition", *ARMS))
        comparisons += (("affine_spread", "affine_time"), ("instant_155", "direct_155"))
        score(folder, names, predictions=rows, comparisons=comparisons)
    rank_models(output, names)


def rank_models(output, heats):
    """Average normalized forecast errors and pair intervals by resampling whole heats."""
    scores = {}
    for seed in SEEDS:
        folder = output / f"seed{seed}"
        rows = {(row["model"], row["heat"], int(row["lead_s"]), row["gas"]): row
                for row in csv_rows(folder / "per_heat.csv")}
        models = sorted({key[0] for key in rows})
        for lead in HORIZONS:
            for gas in ("CO", "CO2"):
                reference = np.array([float(rows["old_volume", heat, lead, gas]["mae"]) for heat in heats])
                for name in models:
                    values = np.array([float(rows[name, heat, lead, gas]["mae"]) for heat in heats])
                    scores.setdefault(name, []).append((values - reference) / reference.mean())
    by_heat = {name: np.mean(values, axis=0) for name, values in scores.items()}
    draws = np.random.default_rng(17).integers(len(heats), size=(10000, len(heats)))
    ranking = []
    for name, deltas in sorted(by_heat.items(), key=lambda item: item[1].mean()):
        low, high = np.quantile(deltas[draws].mean(axis=1), (0.025, 0.975))
        ranking.append(dict(model=name, mean_mae_ratio=1 + deltas.mean(), comparisons=len(scores[name]),
                            improved_heats=int((deltas < 0).sum()), interval_low=low, interval_high=high))
    write_csv(output / "ranking.csv", ranking)
    deltas = by_heat["affine_spread"] - by_heat["affine_time"]
    low, high = np.quantile(deltas[draws].mean(axis=1), (0.025, 0.975))
    write_csv(output / "spread_effect.csv", [dict(model="affine_spread", reference="affine_time",
              normalized_mae_difference=deltas.mean(), improved_heats=int((deltas < 0).sum()),
              interval_low=low, interval_high=high)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    records = load_records()
    names = [r.name for r in records]
    previous = json.loads((OXYGEN_OUT / "run.json").read_text(encoding="utf-8"))
    if previous["source_sha256"] != {r.name: r.source_sha256 for r in records}:
        raise ValueError("Workbook hashes differ from the 155 m3 run")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run.json").write_text(json.dumps(dict(previous, centers=CENTERS, slopes=SLOPES,
                spread_seconds=SPREAD_S, taps_seconds=TAPS_S.tolist()), indent=2), encoding="utf-8")
    tasks = [(name, previous["fold_configurations"][name], previous["centered_inputs"][name][0], args.output) for name in names]
    print("Loaded ten heats for noncumulative time-delay comparison", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=timing.initialize, initargs=(records,)) as pool:
        result = []
        for future in as_completed([pool.submit(run_fold, task) for task in tasks]):
            row = future.result()
            result.append(row)
            print(row, flush=True)
    write_csv(args.output / "selection.csv", sorted(result, key=lambda row: row["heat"]))
    combine(args.output, names)


if __name__ == "__main__":
    main()
