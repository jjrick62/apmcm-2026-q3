"""Train heat-disjoint folds and export replayable models and forecasts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from B.q1.io import ROOT, write_json
from .data import load_records
from .model import GasNetwork, alignment, ordered_arrivals

OUT = ROOT / "B/output/q3"
HORIZONS = (10, 20, 30)
CORE = ("spectra", "oxygen")


@dataclass(frozen=True)
class Variant:
    name: str
    family: str
    branches: tuple
    interval: float = 0.5
    initial: float = 30
    upper: float = 60
    horizons: tuple = ()
    run: str = "main"
    seed: int = 17
    spacing: float = 0.05
    encoder: str = "cnn"
    dual_spectra: bool = False
    spectral_width: int = 32
    composition: bool = False


def variants(extended):
    result = [Variant(family + suffix, family, CORE + branch)
              for family in ("zero", "fixed", "free", "monotone")
              for suffix, branch in (("", ()), ("+gas", ("gas",)))]
    result += [
        Variant("monotone+gas-5s", "monotone", CORE + ("gas",), interval=5),
        Variant("gas+oxygen", "fixed", ("gas", "oxygen")),
        Variant("oxygen+time", "fixed", ("oxygen", "time")),
        Variant("spectra", "fixed", ("spectra",)),
        Variant("fixed-horizons", "zero", CORE, horizons=HORIZONS),
    ]
    if extended:
        result += [Variant(f"delay-{delay}s", "zero" if delay == 0 else "frozen", CORE,
                           initial=max(delay, 1), run="profile")
                   for delay in (0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55)]
        result += [Variant(f"free-init-{initial}", "free", CORE, initial=initial, run="initial")
                   for initial in (10, 50)]
        result += [Variant(f"free-seed-{seed}", "free", CORE, seed=seed, run="seed")
                   for seed in (41, 73)]
        result += [Variant("free-upper-90", "free", CORE, upper=90, run="upper"),
                   Variant("free-spacing-01", "free", CORE, run="spacing", spacing=0.01),
                   Variant("free-spacing-10", "free", CORE, run="spacing", spacing=0.10)]
    return result


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stats(parts):
    flat = np.concatenate(parts)
    with np.errstate(invalid="ignore"):
        center = np.nanmean(flat, axis=0)
        scale = np.nanstd(flat, axis=0)
    return np.nan_to_num(center, nan=0), np.where(scale > 1e-5, scale, 1)


def torch_data(records, train_names, window, interval):
    training = [r for r in records if r.name in train_names]
    sampled = [r.spectra[::8].flatten()[::8] for r in training]
    spec_stats = stats(sampled)
    oxygen_stats = stats([r.oxygen[window] for r in training])
    aux_stats = stats([r.spectral_aux for r in training])
    histories = {r.name: strict_history(r.history[interval]) for r in records}
    hist_stats = stats([histories[r.name] for r in training])
    gas_scale = stats([r.gas for r in training])[1]
    turn = np.nanquantile(np.abs(np.concatenate([np.diff(r.gas, axis=0) for r in training])), .8, axis=0)

    def normalize(arr, scale):
        return torch.as_tensor(np.nan_to_num((arr - scale[0]) / scale[1], nan=0),
                               dtype=torch.float32)

    data = {}
    for r in records:
        flow = r.oxygen[window][:, 1]
        rel_time = r.time - r.time[0]
        valid = np.isfinite(flow) & (rel_time >= window + 2)
        if not valid.any():
            raise ValueError(f"{r.name}: no valid origin times")
        start = int(valid.argmax())
        if not np.isfinite(flow[start:]).all():
            raise ValueError(f"{r.name}: invalid flow after initialization")
        data[r.name] = {
            "time": torch.as_tensor(r.time, dtype=torch.float32),
            "flow": torch.as_tensor(flow, dtype=torch.float32),
            "start": start,
            "spectra": normalize(r.spectra, spec_stats),
            "aux": normalize(r.spectral_aux, aux_stats),
            "oxygen": normalize(r.oxygen[window], oxygen_stats),
            "history": normalize(histories[r.name], hist_stats),
            "latest_gas": r.history[.5][:, :2].copy(),
            "gas": torch.as_tensor(r.gas, dtype=torch.float32),
            "turn": np.vstack([np.zeros(2, dtype=bool), np.abs(np.diff(r.gas, axis=0)) > turn]),
        }
    normalizers = dict(spectra=spec_stats, oxygen=oxygen_stats, aux=aux_stats, history=hist_stats,
                       gas_scale=gas_scale, turn_threshold=turn)
    return data, torch.as_tensor(gas_scale, dtype=torch.float32), normalizers


def strict_history(history):
    """Disallow same-timestamp gas, including in the zero-delay control."""
    past = np.vstack((np.full((1, history.shape[1]), np.nan), history[:-1])).copy()
    past[0, 4:6] = 0
    past[1:, 6:8] += .5
    return past


def common_grid(data):
    time = data["time"]
    return torch.where((time >= time[0] + 108) & (time <= time[-1]))[0]


def arrival_path(model, data, spacing):
    start = data["start"]
    time = data["time"][start:]
    delay = model.delay(data["flow"][start:])
    return time, delay, ordered_arrivals(time, delay, spacing)


def predict_grid(model, data, targets, spacing):
    source, _, arrival = arrival_path(model, data, spacing)
    times = data["time"][targets]
    left, right, weight, supported = alignment(arrival, times, source)
    unique, inverse = torch.unique(torch.cat((left, right)), sorted=True, return_inverse=True)
    values = model(data, unique + data["start"])[:, 0, :]
    low, high = values[inverse].chunk(2)
    prediction = torch.lerp(low, high, weight[:, None]) * model.gas_scale
    issue = torch.where(weight <= 0, source[left], source[right])
    return prediction, times - issue, supported


def huber(prediction, observed, scale, support=None):
    mask = torch.isfinite(observed)
    if support is not None:
        mask &= support.unsqueeze(-1)
    per_gas = mask.reshape(-1, 2).sum(0)
    if not mask.any():
        raise ValueError("No valid supervision in sampled block")
    error = (prediction - observed.nan_to_num()) / scale
    losses = F.huber_loss(error, torch.zeros_like(error), reduction="none")
    per_gas_loss = (losses * mask).reshape(-1, 2).sum(0) / per_gas.clamp_min(1)
    return per_gas_loss[per_gas > 0].mean()


def batch_loss(model, data, block, variant):
    if "arrival_target" in data:
        prediction = model(data, block)[:, 0] * model.gas_scale
        return huber(prediction, data["gas"][data["arrival_target"][block]], model.gas_scale)
    if variant.horizons:
        offsets = block.new_tensor([0] + [int(h / .5) for h in variant.horizons])
        labels = data["gas"][block[:, None] + offsets]
        return huber(model(data, block) * model.gas_scale, labels, model.gas_scale)
    prediction, _, support = predict_grid(model, data, block, variant.spacing)
    return huber(prediction, data["gas"][block], model.gas_scale, support)


def train_model(data, scale, names, variant, limit, validate=(), block_size=112, *,
                validation_epochs=None, validation_metric=None, continuation=None, cover_training_grid=False):
    torch.manual_seed(variant.seed)
    rng = random.Random(variant.seed)
    n_outputs = 1 + len(variant.horizons)
    model = GasNetwork(variant.family, variant.branches, scale,
                       variant.upper, variant.initial, n_outputs, encoder=variant.encoder,
                       dual_spectra=variant.dual_spectra, spectral_width=variant.spectral_width,
                       composition=variant.composition)
    weights = [p for name, p in model.named_parameters() if not name.startswith("delay.")]
    delays = [p for p in model.delay.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam([{"params": weights, "lr": .001},
                                  {"params": delays, "lr": .012}])
    start = 1
    if continuation:
        start = continuation["epoch"] + 1
        model.load_state_dict(continuation["model"])
        optimizer.load_state_dict(continuation["optimizer"])
        rng.setstate(continuation["sampler"])
        torch.set_rng_state(continuation["torch_rng"])
    grids = {name: common_grid(data[name]) for name in (*names, *validate)}
    grids = {name: data[name].get("arrival_issue_grid", grid) for name, grid in grids.items()}
    if variant.horizons:
        grids = {name: indices[:-int(max(variant.horizons) / .5)]
                 for name, indices in grids.items()}
    if cover_training_grid and any(len(grids[name]) > limit * block_size for name in names):
        raise ValueError("The training budget must cover every eligible sample at least once")
    best = (float("inf"), 0, None)
    trace = []
    metric = validation_metric or batch_loss
    unused_blocks = {name: [] for name in names}
    for epoch in range(start, limit + 1):
        model.train()
        order = list(names)
        rng.shuffle(order)
        losses = []
        for name in order:
            indices = grids[name]
            if cover_training_grid:
                blocks = unused_blocks[name]
                if not blocks:
                    blocks.extend(indices.split(block_size))
                    blocks[-1] = indices[-block_size:]
                    rng.shuffle(blocks)
                block = blocks.pop()
            else:
                offset = rng.randrange(max(1, len(indices) - block_size + 1))
                block = indices[offset:offset+block_size]
            optimizer.zero_grad()
            loss = batch_loss(model, data[name], block, variant)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(loss.item())
        score = None
        if validate and (validation_epochs is None or epoch in validation_epochs):
            model.eval()
            with torch.no_grad():
                score = float(np.mean([metric(model, data[name], grids[name], variant).item()
                                       for name in validate]))
            if score < best[0]:
                best = (score, epoch, {k: v.clone() for k, v in model.state_dict().items()})
        trace.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_loss": score})
        if validate and validation_epochs is None and epoch - best[1] >= 15:
            break
    if continuation is not None:
        continuation.update(epoch=trace[-1]["epoch"], model={k: v.clone() for k, v in model.state_dict().items()},
                            optimizer=optimizer.state_dict(), sampler=rng.getstate(), torch_rng=torch.get_rng_state())
    if validate:
        model.load_state_dict(best[2])
    return model.eval(), best[0], best[1] if validate else limit, trace


def make_forecast(model, data, variant, heat):
    grid = common_grid(data)
    time, observed = data["time"], data["gas"]
    with torch.no_grad():
        if variant.horizons:
            prediction = model(data, grid)[:, 0, :] * model.gas_scale
            lead = torch.zeros(len(grid))
            supported = torch.ones(len(grid), dtype=torch.bool)
        else:
            prediction, lead, supported = predict_grid(model, data, grid, variant.spacing)
        source, raw_delay, arrival = arrival_path(model, data, variant.spacing)
        actual = observed[grid].numpy()
        predicted = prediction.numpy()
        predicted[~supported.numpy()] = np.nan
        rows = []
        for t, y, guess, ahead, turn in zip(time[grid].numpy(), actual, predicted,
                                           lead.numpy(), data["turn"][grid]):
            rows.append(dict(model=variant.name, heat=heat, time_s=t, CO=y[0], CO2=y[1],
                             CO_pred=guess[0], CO2_pred=guess[1],
                             lead_s=ahead if np.isfinite(guess).all() else np.nan,
                             CO_turn=int(turn[0]), CO2_turn=int(turn[1])))
        horizons = []
        if variant.run == "main":
            for j, h in enumerate(HORIZONS):
                offset = int(h / .5)
                # The issue-time grid is common across models and horizons.
                issue_grid = grid[grid <= len(time) - 1 - max(HORIZONS) / .5]
                destination = issue_grid + offset
                if variant.horizons:
                    forecast = model(data, issue_grid)[:, j+1, :] * model.gas_scale
                    ok = torch.ones(len(issue_grid), dtype=torch.bool)
                else:
                    forecast, lead_h, ok = predict_grid(model, data, destination, variant.spacing)
                    ok &= lead_h >= h - 1e-4
                values = forecast.numpy()
                values[~ok.numpy()] = np.nan
                for t, y, guess in zip(time[destination].numpy(), observed[destination].numpy(), values):
                    horizons.append(dict(model=variant.name, heat=heat, time_s=t, horizon_s=h,
                                         CO=y[0], CO2=y[1], CO_pred=guess[0], CO2_pred=guess[1]))
        delay_rows = [dict(model=variant.name, heat=heat, time_s=t, q=q, delay_s=d,
                           issued_delay_s=published)
                      for t, q, d, published in zip(source.numpy(), data["flow"][data["start"]:].numpy(),
                                                    raw_delay.numpy(), (arrival-source).numpy())]
    return rows, horizons, delay_rows


def persistence(data, heat):
    grid = common_grid(data)
    time = data["time"].numpy()
    labels = data["gas"].numpy()
    values = data["latest_gas"]
    rows, horizons = [], []
    for i in grid.tolist():
        val = values[i-1]
        rows.append(dict(model="persistence", heat=heat, time_s=time[i], CO=labels[i, 0], CO2=labels[i, 1],
                         CO_pred=val[0], CO2_pred=val[1], lead_s=.5,
                         CO_turn=int(data["turn"][i, 0]), CO2_turn=int(data["turn"][i, 1])))
        if i + 60 < len(time):
            for h in HORIZONS:
                destination = i + h * 2
                val = values[i]
                horizons.append(dict(model="persistence", heat=heat, time_s=time[destination], horizon_s=h,
                                     CO=labels[destination, 0], CO2=labels[destination, 1],
                                     CO_pred=val[0], CO2_pred=val[1]))
    return rows, horizons


_RECORDS = None


def initialize(data_dir, threads):
    global _RECORDS
    torch.set_num_threads(threads)
    _RECORDS = load_records(data_dir)


def run_fold(task):
    held, directory, limit, extended = task
    records = _RECORDS
    names = [r.name for r in records if r.name != held]
    config = Variant("inner", "monotone", CORE)
    ranking = []
    for window in (4, 8, 16):
        for group in range(3):
            validation = names[group::3]
            training = [n for n in names if n not in validation]
            fold, scale, _ = torch_data(records, training, window, 0.5)
            _, score, epoch, trace = train_model(fold, scale, training, config, limit, validation)
            ranking.append(dict(window_s=window, group=group, loss=score, best_epoch=epoch,
                                train=training, validation=validation, trace=trace))
    window = min((4, 8, 16), key=lambda w: np.mean([r["loss"] for r in ranking if r["window_s"] == w]))
    epochs = max(6, int(np.median([r["best_epoch"] for r in ranking if r["window_s"] == window])))
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "inner.json", ranking)
    print(f"{held} inner selection complete, window {window}s, {epochs} epochs", flush=True)
    prepared = {}
    rows, horizons, delays, fits = [], [], [], []
    for variant in variants(extended):
        if variant.interval not in prepared:
            prepared[variant.interval] = torch_data(records, names, window, variant.interval)
        data, scale, normalizers = prepared[variant.interval]
        model, _, _, trace = train_model(data, scale, names, variant, epochs)
        fold_predictions, fold_horizons, fold_delays = make_forecast(model, data[held], variant, held)
        rows.extend(fold_predictions)
        horizons.extend(fold_horizons)
        delays.extend(fold_delays)
        fits.append(dict(model=variant.name, heat=held, seed=variant.seed, initial_s=variant.initial,
                         upper_s=variant.upper, window_s=window, a=float(model.delay.a.detach()),
                         b=float(model.delay.b.detach()), epochs=epochs, run=variant.run))
        torch.save(dict(state=model.state_dict(), variant=asdict(variant), window_s=window, trace=trace,
                        normalizers={k: [np.asarray(x).tolist() for x in v] if isinstance(v, tuple)
                                     else np.asarray(v).tolist() for k, v in normalizers.items()},
                        train_heats=names), directory / f"{variant.name}.pt")
    baseline, ahead = persistence(prepared[.5][0][held], held)
    rows.extend(baseline)
    horizons.extend(ahead)
    for filename, values in (("predictions", rows), ("horizons", horizons), ("delays", delays), ("fits", fits)):
        write_rows(directory / f"{filename}.csv", values)
    print(f"{held} completed, oxygen window {window}s, {epochs} epochs, {len(fits)} models", flush=True)
    return held


def combine(directory, names):
    for basename in ("predictions", "horizons", "delays", "fits"):
        with (directory / f"{basename}.csv").open("w", encoding="utf-8", newline="") as merged:
            writer = csv.writer(merged)
            for i, name in enumerate(names):
                with (directory / "folds" / name / f"{basename}.csv").open(encoding="utf-8", newline="") as stream:
                    reader = csv.reader(stream)
                    header = next(reader)
                    if i == 0:
                        writer.writerow(header)
                    writer.writerows(reader)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--max-epochs", type=int, default=150)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--core-only", action="store_true")
    parser.add_argument("--heat", action="append")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.max_epochs < 6 or args.workers < 1 or args.threads < 1:
        parser.error("Need at least 6 epochs and positive worker/thread counts")
    initialize(args.data_dir, args.threads)
    names = [r.name for r in _RECORDS if not args.heat or r.name in args.heat]
    if not names or (args.heat and set(names) != set(args.heat)):
        parser.error("Unknown held-out heat")
    settings = dict(heats=names, max_epochs=args.max_epochs, extended=not args.core_only,
                    workers=args.workers, threads=args.threads, torch=torch.__version__,
                    source={r.name: r.source_sha256 for r in _RECORDS},
                    rows={r.name: len(r.time) for r in _RECORDS},
                    wavelength_nm=[float(_RECORDS[0].wavelength[0]), float(_RECORDS[0].wavelength[-1])])
    configuration = args.output / "run.json"
    if args.resume:
        import json
        if not configuration.exists():
            parser.error("No existing run to resume")
        previous = json.loads(configuration.read_text(encoding="utf-8"))
        if any(previous[k] != settings[k] for k in settings if k not in ("workers", "threads")):
            parser.error("Existing output configuration differs")
    elif configuration.exists():
        parser.error("Output already exists, provide --resume or choose a new directory")
    write_json(configuration, settings)
    tasks = [(name, args.output / "folds" / name, args.max_epochs, not args.core_only) for name in names]
    tasks = [task for task in tasks if not args.resume or not (task[1] / "fits.csv").exists()]
    if args.workers == 1:
        for task in tasks:
            run_fold(task)
    elif tasks:
        with ProcessPoolExecutor(args.workers, initializer=initialize,
                                 initargs=(args.data_dir, args.threads)) as pool:
            list(pool.map(run_fold, tasks))
    combine(args.output, names)


if __name__ == "__main__":
    main()
