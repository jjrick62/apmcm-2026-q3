"""Nested heat-wise selection of dense width and stopping epoch."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from B.q1.io import ROOT
from B.q3.data import SAMPLE_INTERVAL, load_records
from B.q3.evaluate import csv_rows, plt, write_csv
from B.q3.lead_ablation import turn_thresholds
from B.q3.plot_architecture import configure_fonts
from B.q3.q2_alignment import ISSUE_START, forecast_rows, score, source_grid
from B.q3.train import HORIZONS, Variant, torch_data, train_model

OUT = ROOT / "B/output/q3_capacity_search"
WIDTHS = (32, 64)
EPOCHS = (12, 20, 28, 40, 56, 72, 96, 128, 160)
EXTENSION = (200, 240)
LONG_EPOCHS = tuple(range(320, 961, 80))
MIN_GAIN = 0.002
PATIENCE_CHECKS = 3
SEED = 17
_RECORDS = None


def initialize(records):
    global _RECORDS
    torch.set_num_threads(1)
    _RECORDS = records


def make_variant(width):
    return Variant(f"width{width}", "zero", ("spectra", "oxygen", "time"), horizons=HORIZONS,
                   seed=SEED, encoder="dense", dual_spectra=True, spectral_width=width)


def normalized_mae(model, data, issue, variant):
    offsets = issue.new_tensor([int(h / SAMPLE_INTERVAL) for h in variant.horizons])
    target = data["gas"][issue[:, None] + offsets]
    observed = torch.isfinite(target)
    predicted = model(data, issue)[:, 1:]
    absolute = (predicted - target.nan_to_num() / model.gas_scale).abs() * observed
    return (absolute.sum(dim=0) / observed.sum(dim=0).clamp_min(1)).mean()


def prepare(records, fitting, validation):
    relevant = [r for r in records if r.name in (*fitting, *validation)]
    data, scale, normalizers = torch_data(relevant, fitting, 4, 0.5)
    for record in relevant:
        data[record.name]["aligned_spectral_source"] = torch.from_numpy(source_grid(record, "current", None))
    return data, scale, normalizers


def inner_search(records, names, schedule):
    traces = []
    totals = {(width, epoch): 0.0 for width in WIDTHS for epoch in schedule}
    for split in range(3):
        testing = names[split::3]
        fitting = [name for name in names if name not in testing]
        data, scale, _ = prepare(records, fitting, testing)
        for width in WIDTHS:
            _, _, _, trace = train_model(data, scale, fitting, make_variant(width), max(schedule), testing,
                                          validation_epochs=schedule, validation_metric=normalized_mae)
            for row in trace:
                traces.append(dict(split=split, width=width, validation_heats=";".join(testing), **row))
                if row["validation_loss"] is not None:
                    totals[width, row["epoch"]] += row["validation_loss"] * len(testing) / len(names)
    optimum = {width: min(schedule, key=lambda epoch: (totals[width, epoch], epoch)) for width in WIDTHS}
    winner = min(WIDTHS, key=lambda width: (totals[width, optimum[width]], width))
    return optimum, winner, totals, traces


def continued_search(records, names):
    inputs = []
    for split in range(3):
        testing = names[split::3]
        fitting = [name for name in names if name not in testing]
        data, scale, _ = prepare(records, fitting, testing)
        inputs.append((fitting, testing, data, scale))
    traces, totals, optimum = [], {}, {}
    for width in WIDTHS:
        states = [{}, {}, {}]
        anchor, stale = np.inf, 0
        for schedule in (EPOCHS + EXTENSION, *((epoch,) for epoch in LONG_EPOCHS)):
            totals.update({(width, epoch): 0.0 for epoch in schedule})
            for split, (fitting, testing, data, scale) in enumerate(inputs):
                _, _, _, trace = train_model(data, scale, fitting, make_variant(width), max(schedule), testing,
                                              validation_epochs=schedule, validation_metric=normalized_mae,
                                              continuation=states[split])
                for row in trace:
                    traces.append(dict(split=split, width=width, validation_heats=";".join(testing), **row))
                    if row["validation_loss"] is not None:
                        totals[width, row["epoch"]] += row["validation_loss"] * len(testing) / len(names)
            best = min((key for key in totals if key[0] == width), key=lambda key: (totals[key], key[1]))
            optimum[width] = best[1]
            if anchor - totals[best] >= MIN_GAIN:
                anchor, stale = totals[best], 0
            else:
                stale += 1
            if stale >= PATIENCE_CHECKS:
                break
    winner = min(WIDTHS, key=lambda width: (totals[width, optimum[width]], width))
    return optimum, winner, totals, traces


def fold(task):
    held, output, long_search = task
    names = sorted(r.name for r in _RECORDS if r.name != held)
    out = output / "folds" / held
    out.mkdir(parents=True, exist_ok=True)
    if long_search:
        optimum, winner, totals, traces = continued_search(_RECORDS, names)
        extended = True
    else:
        schedule = EPOCHS
        optimum, winner, totals, traces = inner_search(_RECORDS, names, schedule)
        extended = any(epoch == max(EPOCHS) for epoch in optimum.values())
        if extended:
            write_csv(out / "initial_grid.csv", [dict(width=w, epoch=e, score=value) for (w, e), value in totals.items()])
            schedule += EXTENSION
            optimum, winner, totals, traces = inner_search(_RECORDS, names, schedule)
    write_csv(out / "validation_grid.csv", [dict(width=w, epoch=e, score=value) for (w, e), value in totals.items()])
    write_csv(out / "validation_curves.csv", traces)
    actual = next((record for record in _RECORDS if record.name == held), None)
    data, scale, normalizers = prepare(_RECORDS, names, [held] if actual is not None else [])
    turn = turn_thresholds({record.name: record for record in _RECORDS}, names)
    predictions = []
    for width in WIDTHS if actual is not None else (winner,):
        config = make_variant(width)
        epochs = optimum[width]
        model, _, _, history = train_model(data, scale, names, config, epochs)
        path = out / (f"width{width}.pt" if actual is not None else "selected.pt")
        torch.save(dict(state_dict=model.state_dict(), variant=asdict(config), fitted_normalizers=normalizers,
                        training_heats=names, epochs=epochs, training_log=history), path)
        if actual is not None:
            rows = forecast_rows(model, data[held], actual, scale, turn, config.name)
            predictions.extend(rows)
            if width == winner:
                predictions.extend(dict(row, model="selected") for row in rows)
    if predictions:
        write_csv(out / "predictions.csv", predictions)
    selection = dict(heat=held, width=winner, epoch=optimum[winner], width32_epoch=optimum[32],
                     width64_epoch=optimum[64], extended=extended, width32_validation=totals[32, optimum[32]],
                     width64_validation=totals[64, optimum[64]],
                     width32_checked_to=max(e for w, e in totals if w == 32),
                     width64_checked_to=max(e for w, e in totals if w == 64))
    (out / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    return selection


def combine(output, names):
    predictions = [row for name in names for row in csv_rows(output / "folds" / name / "predictions.csv")]
    previous = ROOT / "B/output/q3_q2_alignment/predictions.csv"
    predictions.extend(row for row in csv_rows(previous) if row["model"] == "current")
    spectral_round = ROOT / "B/output/q3_spectral_encoders/predictions.csv"
    fields = tuple(predictions[0])
    for row in csv_rows(spectral_round):
        if row["model"] == "process_ridge":
            predictions.append({field: row["issue_s"] if field == "second_spectrum_s" else row[field]
                                for field in fields})
    comparisons = (("current", "current"), ("process_ridge", "process_ridge"), ("width32", "current"),
                   ("width64", "current"), ("width64", "width32"), ("selected", "current"), ("selected", "process_ridge"))
    score(output, names, predictions=predictions, comparisons=comparisons)


def export_replay(output, selected, wavelength, *, alignment_family="current", alignment_parameter=None):
    normalizers = {k: [np.asarray(x).tolist() for x in v] if isinstance(v, tuple) else np.asarray(v).tolist()
                   for k, v in selected["fitted_normalizers"].items()}
    target = output / "deployment.pt"
    torch.save(dict(state=selected["state_dict"], variant=selected["variant"], normalizers=normalizers,
                    train_heats=selected["training_heats"], epoch=selected["epochs"], window_s=4,
                    issue_start_s=ISSUE_START, alignment_family=alignment_family, alignment_parameter=alignment_parameter,
                    wavelength_nm=wavelength.tolist()), target)


def plot_selection(output):
    configure_fonts()
    grid = list(csv_rows(output / "folds/all_heats/validation_grid.csv"))
    selections = list(csv_rows(output / "selection.csv"))
    held = [row for row in selections if row["heat"] != "all_heats"]
    figure, (loss_axis, epoch_axis) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for width, color in ((32, "#276497"), (64, "#c86b3a")):
        points = [(int(row["epoch"]), float(row["score"])) for row in grid if int(row["width"]) == width]
        xs, ys = zip(*points, strict=True)
        loss_axis.plot(xs, ys, marker="o", color=color, label=f"{width} 个神经元")
        best = min(points, key=lambda point: point[1])
        loss_axis.scatter(*best, s=115, facecolors="none", edgecolors=color, linewidths=1.8)
    loss_axis.axvline(28, color="#778292", linestyle="--", label="原固定 28 轮")
    loss_axis.set(title="十炉三折验证曲线", xlabel="训练轮次", ylabel="验证 MAE（标准化）")
    loss_axis.legend()
    epoch_axis.barh([row["heat"] for row in held], [int(row["epoch"]) for row in held],
                    color=["#276497" if int(row["width"]) == 32 else "#c86b3a" for row in held])
    epoch_axis.invert_yaxis()
    epoch_axis.set(title="每个留炉折选出的轮次", xlabel="选定训练轮次")
    for axis in (loss_axis, epoch_axis):
        axis.grid(alpha=0.18)
    figure.savefig(output / "validation.png", dpi=155)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        plot_selection(args.output)
        return
    records = load_records()
    names = [record.name for record in records]
    if len(names) != 10:
        raise ValueError("Expected all ten heats")
    print("Loaded all ten heats", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run.json").write_text(json.dumps(dict(heats=names, widths=WIDTHS,
        epochs=EPOCHS, extended_epochs=EXTENSION, seed=SEED, inner_folds=3, leads=HORIZONS,
        longer_schedule=LONG_EPOCHS if args.extended else [], min_gain=MIN_GAIN, patience_checks=PATIENCE_CHECKS,
        source_sha256={r.name: r.source_sha256 for r in records}), indent=2), encoding="utf-8")
    tasks = [(name, args.output, args.extended) for name in (*names, "all_heats")]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(records,)) as pool:
        results = []
        for future in as_completed([pool.submit(fold, task) for task in tasks]):
            selection = future.result()
            results.append(selection)
            print(f"{selection['heat']}: width {selection['width']}, epoch {selection['epoch']}", flush=True)
    write_csv(args.output / "selection.csv", sorted(results, key=lambda row: row["heat"]))
    combine(args.output, names)
    # This file was written by a worker in the same run and contains NumPy normalizers.
    selected = torch.load(args.output / "folds/all_heats/selected.pt", map_location="cpu", weights_only=False)
    export_replay(args.output, selected, records[0].wavelength)
    plot_selection(args.output)


if __name__ == "__main__":
    main()
