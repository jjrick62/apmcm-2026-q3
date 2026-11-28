"""Refit deployment weights from frozen folds, or replay a saved forecast model."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from .data import load_records
from .model import GasNetwork
from .train import OUT, arrival_path, strict_history, torch_data, train_model, variants, write_rows


def train_deployment(records, directory, names):
    by_name = {variant.name: variant for variant in variants(True)}
    selections = []
    for record in records:
        path = directory / "folds" / record.name / "inner.json"
        if not path.exists():
            raise ValueError(f"Deployment fit needs the inner validation table for {record.name}")
        ranking = json.loads(path.read_text(encoding="utf-8"))
        picked = min((4, 8, 16), key=lambda w: np.mean([r["loss"] for r in ranking if r["window_s"] == w]))
        rounds = max(6, int(np.median([r["best_epoch"] for r in ranking if r["window_s"] == picked])))
        selections.append((picked, rounds))
    frequencies = Counter(window for window, _ in selections)
    window = min(frequencies, key=lambda value: (-frequencies[value], abs(value - 8), value))
    epochs = int(np.median([rounds for _, rounds in selections]))
    for name in names:
        variant = by_name[name]
        heats = [record.name for record in records]
        data, scale, normalizers = torch_data(records, heats, window, variant.interval)
        model, _, _, trace = train_model(data, scale, heats, variant, epochs)
        path = directory / "deployment" / f"{name}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        stored = {k: [np.asarray(x).tolist() for x in v] if isinstance(v, tuple)
                  else np.asarray(v).tolist() for k, v in normalizers.items()}
        torch.save(dict(state=model.state_dict(), variant=asdict(variant), window_s=window,
                        trace=trace, normalizers=stored, train_heats=heats,
                        wavelength_nm=records[0].wavelength.tolist(),
                        source_sha256={r.name: r.source_sha256 for r in records}), path)
        print(path, flush=True)


def replay(state_path, record):
    saved = torch.load(state_path, map_location="cpu", weights_only=True)
    options = saved["variant"]
    if "wavelength_nm" in saved and not np.array_equal(record.wavelength, saved["wavelength_nm"]):
        raise ValueError("Replay wavelength coordinate differs from training")
    normalizers = saved["normalizers"]
    window = saved["window_s"]

    def normalize(value, key):
        center, scale = map(np.asarray, normalizers[key])
        return torch.from_numpy(np.nan_to_num((value-center)/scale, nan=0).astype(np.float32))

    flow = record.oxygen[window][:, 1]
    warmup = max(record.time[0] + window + 2, saved.get("issue_start_s", record.time[0]))
    ready = np.flatnonzero((record.time >= warmup) & np.isfinite(flow))
    if not len(ready) or not np.isfinite(flow[ready[0]:]).all():
        raise ValueError("Replay requires contiguous valid oxygen flow after warmup")
    data = {
        "start": int(ready[0]),
        "time": torch.from_numpy(record.time.astype(np.float32)),
        "flow": torch.from_numpy(flow),
        "spectra": normalize(record.spectra, "spectra"),
        "aux": normalize(record.spectral_aux, "aux"),
        "oxygen": normalize(record.oxygen[window], "oxygen"),
        "history": normalize(strict_history(record.history[options["interval"]]), "history"),
    }
    scale = torch.tensor(normalizers["gas_scale"], dtype=torch.float32)
    dual_spectra = options.get("dual_spectra", False)
    if dual_spectra:
        from .q2_alignment import source_grid

        alignment_family = saved.get("alignment_family")
        if alignment_family not in ("current", "fixed", "volume"):
            raise ValueError("Replay requires the trained alignment rule for the second spectral input")
        source = source_grid(record, alignment_family, saved.get("alignment_parameter"), (0, *options["horizons"]))
        data["aligned_spectral_source"] = torch.from_numpy(source)
    model = GasNetwork(options["family"], options["branches"], scale, options["upper"],
                       options["initial"], 1+len(options["horizons"]), encoder=options.get("encoder", "cnn"),
                       dual_spectra=dual_spectra, spectral_width=options.get("spectral_width", 32),
                       composition=options.get("composition", False))
    model.load_state_dict(saved["state"])
    model.eval()
    with torch.no_grad():
        points = torch.arange(data["start"], len(record.time))
        gas = torch.cat([model(data, chunk) for chunk in points.split(256)]) * scale
        time, raw, arrival = arrival_path(model, data, options["spacing"])
    for issue, delay, due, values in zip(time.tolist(), raw.tolist(), arrival.tolist(), gas.tolist()):
        yield dict(heat=record.name, model=options["name"], issue_s=issue, arrival_s=due,
                   raw_delay_s=delay, issued_delay_s=due-issue, CO=values[0][0], CO2=values[0][1])
        for horizon, value in zip(options["horizons"], values[1:]):
            yield dict(heat=record.name, model=f'{options["name"]}-{horizon}s', issue_s=issue,
                       arrival_s=issue+horizon, raw_delay_s=horizon, issued_delay_s=horizon,
                       CO=value[0], CO2=value[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--directory", type=Path, default=OUT)
    parser.add_argument("--fit", nargs="+")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--heat")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.fit and not (args.checkpoint and args.heat and args.output):
        parser.error("Use --fit MODEL or specify --checkpoint, --heat and --output")
    torch.set_num_threads(1)
    records = load_records(args.data_dir)
    if args.fit:
        train_deployment(records, args.directory, args.fit)
    if args.checkpoint:
        record = next((r for r in records if r.name == args.heat), None)
        if record is None:
            parser.error("Unknown heat")
        write_rows(args.output, list(replay(args.checkpoint, record)))


if __name__ == "__main__":
    main()
