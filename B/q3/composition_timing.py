"""Predict a shared carbon-gas total and CO2 share with two optical time views."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch

from B.q1.io import ROOT
from B.q3 import timing_calibration as timing
from B.q3.data import load_records
from B.q3.evaluate import csv_rows, write_csv
from B.q3.lead_ablation import turn_thresholds
from B.q3.q2_alignment import forecast_rows, score, source_grid
from B.q3.train import torch_data, train_model

OUT = ROOT / "B/output/q3_composition_timing"
SEEDS = (17, 41)


def run_fold(task):
    heat, config, fixed, volume, seed, output = task
    records = timing._RECORDS
    names = sorted(name for name in records if name != heat)
    data, scale, normalizers = torch_data(list(records.values()), names, 4, 0.5)
    for name, block in data.items():
        total_source = source_grid(records[name], "volume", volume)
        share_source = source_grid(records[name], "fixed", fixed)
        block["aligned_spectral_source"] = torch.from_numpy(np.stack((total_source, share_source), axis=-1))
    variant = replace(timing.variant("joint_composition", config["width"]), seed=seed, composition=True)
    model, _, _, history = train_model(data, scale, names, variant, config["epochs"])
    forecasts = forecast_rows(model, data[heat], records[heat], scale, turn_thresholds(records, names), variant.name)
    for row in forecasts:
        del row["second_spectrum_co_s"], row["second_spectrum_co2_s"]
    folder = output / f"seed{seed}" / "folds" / heat
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "predictions.csv", forecasts)
    torch.save(dict(state_dict=model.state_dict(), variant=asdict(variant), training_heats=names,
                    epochs=config["epochs"], fitted_normalizers=normalizers, training_log=history,
                    total_volume_m3=volume, share_fixed_s=fixed), folder / "model.pt")
    return heat, seed


def combine(output, names):
    earlier = {17: "q3_timing_fusion", 41: "q3_timing_fusion_replica"}
    references = ("current", "old_volume", "fixed_calibrated", "equal_fusion")
    for seed, folder in earlier.items():
        destination = output / f"seed{seed}"
        rows = [row for name in names for row in csv_rows(destination / "folds" / name / "predictions.csv")]
        rows.extend(row for row in csv_rows(ROOT / "B/output" / folder / "predictions.csv") if row["model"] in references)
        pairs = tuple((reference, reference) for reference in references)
        pairs += tuple(("joint_composition", reference) for reference in references[1:])
        score(destination, names, predictions=rows, comparisons=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    records = load_records()
    names = [r.name for r in records]
    selected = {row["heat"]: int(row["fixed_s"]) for row in csv_rows(timing.OUT / "selection.csv")}
    config = json.loads((timing.OUT / "run.json").read_text(encoding="utf-8"))
    q2 = json.loads((timing.RETEST / "run.json").read_text(encoding="utf-8"))
    if config["source_sha256"] != {r.name: r.source_sha256 for r in records}:
        raise ValueError("Workbook hashes differ from the selection experiment")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run.json").write_text(json.dumps(dict(seeds=SEEDS, fixed_by_fold=selected,
        volume_by_fold={name: q2["fold_parameters"][name]["volume"] for name in names},
        fold_configurations=config["fold_configurations"], source_sha256=config["source_sha256"]), indent=2), encoding="utf-8")
    print("Loaded ten heats for joint total and composition", flush=True)
    tasks = [(heat, config["fold_configurations"][heat], selected[heat], q2["fold_parameters"][heat]["volume"],
              seed, args.output) for seed in SEEDS for heat in names]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=timing.initialize, initargs=(records,)) as pool:
        for future in as_completed([pool.submit(run_fold, task) for task in tasks]):
            print(f"Finished {future.result()}", flush=True)
    combine(args.output, names)


if __name__ == "__main__":
    main()
