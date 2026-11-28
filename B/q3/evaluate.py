"""Evaluate fold-out gas forecasts and frozen delay heads on Q2 events."""

import argparse
import csv
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


B_DIR = Path(__file__).resolve().parents[1]
GASES = ("CO", "CO2")
LEADS = (10, 20, 30)
MAIN_MODELS = (
    "zero", "fixed", "free", "monotone", "zero+gas", "fixed+gas",
    "free+gas", "monotone+gas", "monotone+gas-5s", "gas+oxygen", "oxygen+time", "spectra", "persistence",
)
DELAY_MODELS = ("fixed", "free", "monotone", "fixed+gas", "free+gas", "monotone+gas", "monotone+gas-5s")
PLOT_MODELS = (
    ("fixed", "#0072b2", "-"),
    ("monotone", "#d55e00", "--"),
    ("monotone+gas", "#009e73", "-"),
    ("gas+oxygen", "#cc79a7", ":"),
)
FORECAST_FIELDS = ("time_s", "CO", "CO2", "CO_pred", "CO2_pred", "lead_s", "CO_turn", "CO2_turn")
Q2_EVENT_FILES = ("q2_arrival_law_events.csv", "q2_arrival_law_loo.csv", "q2_final_event_validation.csv")


def csv_rows(path, required=()):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        source = csv.DictReader(handle)
        missing = set(required).difference(source.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        yield from source


def write_csv(path, rows, fields=None):
    if fields is None:
        if not rows:
            return
        fields = rows[0].keys()
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: "" if isinstance(value, (float, np.floating)) and not np.isfinite(value) else value
                for key, value in row.items()
            })


def number(value):
    return float(value) if value not in ("", None) else np.nan


def average(values):
    return float(np.mean(values)) if len(values) else np.nan


def quantile(values, probability):
    return float(np.quantile(values, probability)) if len(values) else np.nan


def ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def group_rows(rows, fields):
    key = lambda row: tuple(row[field] for field in fields)
    for values, group in groupby(sorted(rows, key=key), key=key):
        yield dict(zip(fields, values)), list(group)


def load_prediction_grids(path, fixed_horizons):
    """One array per model, keyed by (heat, horizon in seconds)."""
    grids = {}
    extra_fields = ("horizon_s",) if fixed_horizons else FORECAST_FIELDS[5:]
    required = ("heat", "model", *FORECAST_FIELDS[:5], *extra_fields)
    for row in csv_rows(path, required):
        horizon = number(row["horizon_s"]) if fixed_horizons else 0.0
        if not np.isfinite(horizon) or horizon < 0:
            raise ValueError(f"{path}: invalid horizon {row['horizon_s']!r}")
        models = grids.setdefault((row["heat"], horizon), {})
        models.setdefault(row["model"], []).append(tuple(number(row.get(field)) for field in FORECAST_FIELDS))
    if not grids:
        raise ValueError(f"{path}: no predictions")
    for grid, models in grids.items():
        for model, rows in models.items():
            array = np.array(rows)
            array = array[np.argsort(array[:, 0])]
            if not np.isfinite(array[:, 0]).all() or np.any(np.diff(array[:, 0]) <= 0):
                raise ValueError(f"{path}: duplicate or invalid times for {grid}, {model}")
            models[model] = array
    return grids


def align_grid(models, gas_index):
    """Use the union of explicitly supplied target times as the scoring grid."""
    times = np.unique(np.concatenate([array[:, 0] for array in models.values()]))
    observed = np.full(len(times), np.nan)
    predictions = {}
    leads = {}
    turns = {}
    for model, array in models.items():
        indices = np.searchsorted(times, array[:, 0])
        values = array[:, 1 + gas_index]
        labeled = np.isfinite(values)
        previous = observed[indices]
        conflict = labeled & np.isfinite(previous) & ~np.isclose(values, previous, rtol=1e-8, atol=1e-8)
        if np.any(conflict):
            raise ValueError(f"Conflicting target labels on the same grid for {model}")
        observed[indices[labeled]] = values[labeled]
        prediction = np.full(len(times), np.nan)
        lead = np.full(len(times), np.nan)
        turn = np.zeros(len(times), dtype=bool)
        prediction[indices] = array[:, 3 + gas_index]
        lead[indices] = array[:, 5]
        turn[indices] = array[:, 6 + gas_index] == 1
        predictions[model] = prediction
        leads[model] = lead
        turns[model] = turn
    return times, observed, predictions, leads, turns


def forecast_scores(times, observed, prediction, lead, turn, mask):
    labeled = np.isfinite(observed)
    label_times = times[labeled]
    scored_times = times[mask]
    error = prediction[mask] - observed[mask]
    lead = lead[mask & np.isfinite(lead)]
    turn_error = error[turn[mask]]
    n_label = int(labeled.sum())
    scores = {
        "n_label": n_label,
        "n": len(error),
        "n_turn_label": int((turn & labeled).sum()),
        "n_turn": len(turn_error),
        "coverage": ratio(len(error), n_label),
        "first_label_time_s": label_times[0] if n_label else np.nan,
        "last_label_time_s": label_times[-1] if n_label else np.nan,
        "first_scored_time_s": scored_times[0] if len(error) else np.nan,
        "last_scored_time_s": scored_times[-1] if len(error) else np.nan,
        "mae": average(np.abs(error)),
        "rmse": np.sqrt(average(error ** 2)),
        "turn_mae": average(np.abs(turn_error)),
        "n_lead": len(lead),
        "lead_p10_s": quantile(lead, 0.1),
        "lead_median_s": quantile(lead, 0.5),
        "lead_p90_s": quantile(lead, 0.9),
    }
    for threshold in LEADS:
        count = int(np.sum(lead >= threshold))
        scores[f"n_lead_ge_{threshold}"] = count
        scores[f"coverage_lead_ge_{threshold}"] = ratio(count, n_label)
    return scores


def grid_scores(grids, fixed_horizons):
    per_heat, comparisons = [], []
    for (heat, horizon), models in sorted(grids.items()):
        for index, gas in enumerate(GASES):
            times, observed, predictions, leads, turns = align_grid(models, index)
            supported = {model: np.isfinite(observed) & np.isfinite(prediction)
                         for model, prediction in predictions.items()}
            main = list(models) if fixed_horizons else [model for model in MAIN_MODELS if model in models]
            common = np.logical_and.reduce([supported[model] for model in main or models])
            profiles = [model for model in models if model.startswith("delay-")]
            profile_common = np.logical_and.reduce([supported[model] for model in profiles]) if profiles else None
            identifiers = {"heat": heat, "gas": gas, "horizon_s": horizon if fixed_horizons else ""}
            for model, prediction in predictions.items():
                lead = leads[model]
                if fixed_horizons:
                    lead = np.full(len(observed), horizon)
                turn = turns[model]
                scopes = [("supported", supported[model]), ("common", supported[model] & common)]
                if model in profiles:
                    scopes.append(("profile_common", profile_common))
                for scope, mask in scopes:
                    per_heat.append({
                        **identifiers, "model": model, "scope": scope,
                        **forecast_scores(times, observed, prediction, lead, turn, mask),
                    })
                references = ("fixed-horizons", "persistence") if fixed_horizons else forecast_references(model)
                for reference in references:
                    if reference == model or reference not in supported:
                        continue
                    shared = supported[model] & supported[reference]
                    comparisons.append(paired_scores(
                        identifiers, model, reference, prediction, predictions[reference], observed, shared,
                    ))
    return per_heat, comparisons


def forecast_references(model):
    if model == "monotone+gas-5s":
        return ("monotone+gas", "fixed+gas", "gas+oxygen", "persistence")
    if model.endswith("+gas"):
        return ("fixed+gas", "zero+gas", "gas+oxygen", "persistence")
    return ("fixed", "zero", "oxygen+time", "spectra", "persistence")


def paired_scores(identifiers, model, reference, prediction, baseline, observed, shared):
    model_error = (prediction - observed)[shared]
    reference_error = (baseline - observed)[shared]
    model_mae = average(np.abs(model_error))
    reference_mae = average(np.abs(reference_error))
    n_label = int(np.count_nonzero(np.isfinite(observed)))
    return {
        **identifiers, "model": model, "reference": reference, "n_label": n_label,
        "n": int(shared.sum()), "coverage": ratio(int(shared.sum()), n_label), "model_mae": model_mae,
        "reference_mae": reference_mae, "mae_delta": model_mae - reference_mae,
        "model_rmse": np.sqrt(average(model_error ** 2)),
        "reference_rmse": np.sqrt(average(reference_error ** 2)),
    }


def macro_forecasts(per_heat, extra_keys=()):
    counts = ("n_label", "n", "n_turn_label", "n_turn", "n_lead", *(f"n_lead_ge_{lead}" for lead in LEADS))
    metrics = ("coverage", "mae", "rmse", "turn_mae", "lead_p10_s", "lead_median_s", "lead_p90_s",
               *(f"coverage_lead_ge_{lead}" for lead in LEADS))
    summaries = []
    for key, rows in group_rows(per_heat, ("model", "gas", "horizon_s", "scope", *extra_keys)):
        summaries.append({
            **key, "n_heats": len(rows), "n_heats_scored": sum(row["n"] > 0 for row in rows),
            **{field: sum(row[field] for row in rows) for field in counts},
            **{field: average([row[field] for row in rows if np.isfinite(row[field])]) for field in metrics},
        })
    return summaries


def macro_pairs(per_heat, other_keys):
    summaries = []
    rng = np.random.default_rng(17)
    for key, rows in group_rows(per_heat, ("model", "reference", *other_keys)):
        scored = [row for row in rows if np.isfinite(row["mae_delta"])]
        deltas = np.array([row["mae_delta"] for row in scored])
        bootstrap = rng.choice(deltas, size=(5000, len(deltas))).mean(axis=1) if len(deltas) >= 2 else []
        summaries.append({
            **key, "n_heats": len(rows), "n_heats_paired": len(deltas),
            "n_heats_improved": int(np.sum(deltas < 0)), "n_label": sum(row["n_label"] for row in rows),
            "n": sum(row["n"] for row in rows),
            "coverage": average([row["coverage"] for row in rows if np.isfinite(row["coverage"])]),
            "model_mae": average([row["model_mae"] for row in scored]),
            "reference_mae": average([row["reference_mae"] for row in scored]), "mae_delta": average(deltas),
            "model_rmse": average([row["model_rmse"] for row in scored]),
            "reference_rmse": average([row["reference_rmse"] for row in scored]),
            "ci95_low": quantile(bootstrap, 0.025), "ci95_high": quantile(bootstrap, 0.975),
        })
    return summaries


def plot_forecasts(grids, output):
    output.mkdir(exist_ok=True)
    for (heat, _), models in sorted(grids.items()):
        figure, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, layout="constrained")
        figure.suptitle(f"{heat}  |  Held-out gas forecasts", x=0.02, ha="left", weight="bold")
        for index, axis in enumerate(axes):
            times, observed, _, _, _ = align_grid(models, index)
            axis.plot(times, observed, color="#232323", lw=1.7, label="Observed")
            for model, color, style in PLOT_MODELS:
                if model in models:
                    array = models[model]
                    axis.plot(array[:, 0], array[:, 3 + index], label=model, color=color, ls=style, lw=1.1)
            axis.set_ylabel(f"{('CO', 'CO₂')[index]} (m³/s)")
            axis.grid(alpha=0.2)
        axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=0,
                       ncol=min(5, len(axes[0].lines)), frameon=False)
        axes[-1].set_xlabel("Analyzer time (s)")
        figure.savefig(output / f"{heat}.png", dpi=150)
        plt.close(figure)


def delay_profile(per_heat, summary, output):
    profile = [{**row, "fixed_delay_s": int(row["model"].removeprefix("delay-").removesuffix("s"))}
               for row in summary if row["scope"] == "profile_common"]
    if not profile:
        return
    write_csv(output / "delay_profile_summary.csv", profile)
    delays = {row["model"]: row["fixed_delay_s"] for row in profile}
    figure, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True, layout="constrained")
    figure.suptitle("Fixed-delay retraining profile", x=0.04, ha="left", weight="bold")
    for axis, gas in zip(axes, GASES):
        gas_rows = [row for row in per_heat if row["scope"] == "profile_common" and row["gas"] == gas]
        for _, rows in group_rows(gas_rows, ("heat",)):
            rows.sort(key=lambda row: delays[row["model"]])
            axis.plot([delays[row["model"]] for row in rows], [row["mae"] for row in rows],
                      color="#6a7f8b", alpha=.28, lw=.8)
        final = sorted((row for row in profile if row["gas"] == gas), key=lambda row: row["fixed_delay_s"])
        axis.plot([row["fixed_delay_s"] for row in final], [row["mae"] for row in final],
                  marker="o", markersize=3, color="#0072b2", lw=1.8, label="Heat mean")
        axis.set_title("CO₂" if gas == "CO2" else gas)
        axis.set_xlabel("Fixed delay (s)")
        axis.set_ylabel("MAE on common times (m³/s)")
        axis.grid(alpha=.2)
    axes[0].legend(frameon=False)
    figure.savefig(output / "plots" / "delay_profile.png", dpi=150)
    plt.close(figure)


def load_delays(path):
    fields = ("time_s", "q", "delay_s", "issued_delay_s")
    traces = {}
    for row in csv_rows(path, ("model", "heat", *fields)):
        key = (row["model"], row["heat"])
        time, flow, raw, issued = (number(row[field]) for field in fields)
        trace = traces.setdefault(key, {})
        if not np.isfinite(time) or time in trace:
            raise ValueError(f"{path}: duplicate or invalid time {time} for {key}")
        trace[time] = (flow, raw, issued)
    return traces


def delay_diagnostics(traces):
    rows = []
    for (model, heat), trace in sorted(traces.items()):
        flow, raw, issued = np.array(list(trace.values())).T
        flow = flow[np.isfinite(flow)]
        raw_finite = raw[np.isfinite(raw)]
        issued_finite = issued[np.isfinite(issued)]
        change = (issued - raw)[np.isfinite(raw) & np.isfinite(issued)]
        rows.append({
            "model": model, "heat": heat, "n": len(trace), "q_n": len(flow),
            "q_p05": quantile(flow, 0.05), "q_p50": quantile(flow, 0.50), "q_p95": quantile(flow, 0.95),
            "raw_p10_s": quantile(raw_finite, 0.10), "raw_p50_s": quantile(raw_finite, 0.50),
            "raw_p90_s": quantile(raw_finite, 0.90), "issued_p10_s": quantile(issued_finite, 0.10),
            "issued_p50_s": quantile(issued_finite, 0.50), "issued_p90_s": quantile(issued_finite, 0.90),
            "n_with_both_delays": len(change), "n_order_adjusted": int(np.sum(change > 1e-4)),
            "fraction_order_adjusted": ratio(int(np.sum(change > 1e-4)), len(change)),
            "max_order_adjustment_s": float(np.max(change)) if len(change) else np.nan,
        })
    return rows


def fit_delay_curves(path, diagnostics):
    fields = ("model", "heat", "seed", "initial_s", "upper_s", "window_s", "a", "b", "epochs", "run")
    coverage = {(row["model"], row["heat"]): (row["q_p05"], row["q_p95"]) for row in diagnostics}
    rows = []
    for row in csv_rows(path, fields):
        upper, a, b = (number(row[field]) for field in ("upper_s", "a", "b"))
        q_low, q_high = coverage.get((row["model"], row["heat"]), (np.nan, np.nan))
        for flow in (3, 4, 5, 6, 7):
            logit = a - b * (flow - 5) / 5
            delay = upper / (1 + np.exp(-np.clip(logit, -100, 100)))
            if row["model"] in ("zero", "zero+gas", "delay-0s", "fixed-horizons"):
                delay = 0.0
            rows.append({
                **row, "q_m3_s": flow, "raw_delay_s": delay,
                "held_out_q_p05": q_low, "held_out_q_p95": q_high,
                "within_held_out_q_p05_p95": int(q_low <= flow <= q_high) if np.isfinite(q_low) else "",
            })
    return rows


def summarize_delay_curves(curves):
    rows = []
    for key, fits in group_rows(curves, ("model", "run", "q_m3_s")):
        delay = [fit["raw_delay_s"] for fit in fits if np.isfinite(fit["raw_delay_s"])]
        rows.append({
            **key, "n_heats": len(fits), "n_with_delay": len(delay),
            "raw_delay_p10_s": quantile(delay, 0.1), "raw_delay_median_s": quantile(delay, 0.5),
            "raw_delay_p90_s": quantile(delay, 0.9),
            "n_within_held_out_q_p05_p95": sum(fit["within_held_out_q_p05_p95"] == 1 for fit in fits),
        })
    return rows


def load_events(directory):
    """Restore Q2 reference times and fold predictions without refitting them."""
    wide = {}
    labels = ("event_id", "heat_id", "event_time_s", "flow_after_m3_s")
    event_labels, event_loo, selected_events = (directory / name for name in Q2_EVENT_FILES)
    for row in csv_rows(event_labels, labels):
        wide[(row["heat_id"], row["event_id"])] = row
    events = {}
    loo_fields = ("held_out_heat_id", "event_id", "family", "observed_delay_s", "predicted_delay_s")
    for row in csv_rows(event_loo, loo_fields):
        key = (row["held_out_heat_id"], row["event_id"])
        label = wide[key]
        event, baselines = events.setdefault(
            ("wide", *key), (event_fields("wide", label, row["observed_delay_s"]), {}),
        )
        if number(row["observed_delay_s"]) != event["observed_delay_s"]:
            raise ValueError(f"Inconsistent Q2 observed delay for {key}")
        baselines[f"q2-{row['family']}"] = number(row["predicted_delay_s"])
    selected = ("loo_fixed_prediction_s", "loo_volume_prediction_s", "loo_free_prediction_s")
    for row in csv_rows(selected_events, (*labels, "observed_delay_s", *selected)):
        key = ("selected", row["heat_id"], row["event_id"])
        baselines = {f"q2-{family}": number(row[field]) for family, field in zip(("fixed", "volume", "free"), selected)}
        events[key] = event_fields("selected", row, row["observed_delay_s"]), baselines
    return events


def event_fields(cohort, row, observed):
    time = number(row["event_time_s"])
    flow = number(row["flow_after_m3_s"])
    delay = number(observed)
    return {
        "cohort": cohort, "heat": row["heat_id"], "event_id": row["event_id"], "event_time_s": time,
        "q2_flow_after_m3_s": flow, "observed_delay_s": delay, "observed_arrival_s": time + delay,
        "stage": "first_120_s" if time <= 120 else "after_120_s",
        "flow_band": "lt_4" if flow < 4 else "4_to_lt_5" if flow < 5 else "ge_5",
    }


def event_predictions(events, traces):
    rows = []
    available = {model for model, _ in traces}
    cohorts = {}
    for event, _ in events.values():
        cohorts.setdefault(event["cohort"], []).append(event)
    for (cohort, heat, _), (event, baselines) in sorted(events.items()):
        time = event["event_time_s"]
        training = [row for row in cohorts[cohort] if row["heat"] != heat]
        train_arrivals = [row["observed_arrival_s"] for row in training]
        train_stage_delays = [row["observed_delay_s"] for row in training if row["stage"] == event["stage"]]
        models = {model: (np.nan, np.nan, predicted) for model, predicted in baselines.items()}
        models["phase"] = (np.nan, np.nan, quantile(train_arrivals, 0.5) - time)
        models["phase-delay"] = (np.nan, np.nan, quantile(train_stage_delays, 0.5))
        for model in DELAY_MODELS:
            if model in available:
                trace = traces.get((model, heat), {})
                models[model] = trace.get(time, (np.nan, np.nan, np.nan))
        for model, (flow, raw, predicted) in models.items():
            rows.append({
                **event, "model": model, "q3_flow_m3_s": flow, "raw_predicted_delay_s": raw,
                "predicted_delay_s": predicted, "predicted_arrival_s": time + predicted,
                "error_s": predicted - event["observed_delay_s"],
                "support": "supported" if np.isfinite(predicted) else "unavailable",
                "predicted_arrival_before_event": int(predicted < 0) if np.isfinite(predicted) else "",
            })
    return rows


def event_scores(rows):
    scored = [row for row in rows if np.isfinite(row["error_s"])]
    errors = np.array([row["error_s"] for row in scored])
    absolute = np.abs(errors)
    heats = sorted({row["heat"] for row in scored})
    heat_mae = [average([abs(row["error_s"]) for row in scored if row["heat"] == heat]) for heat in heats]
    hits = int(np.sum(absolute <= 10))
    return {
        "n_events": len(rows), "n_scored": len(errors), "n_heats_scored": len(heats),
        "n_predicted_arrival_before_event": sum(row["predicted_arrival_before_event"] for row in scored),
        "coverage": ratio(len(errors), len(rows)), "signed_bias_s": average(errors),
        "median_absolute_error_s": quantile(absolute, 0.5), "mae_s": average(absolute),
        "heat_macro_mae_s": average(heat_mae), "rmse_s": np.sqrt(average(errors ** 2)),
        "p90_absolute_error_s": quantile(absolute, 0.9), "n_within_10_s": hits,
        "fraction_within_10_s": ratio(hits, len(errors)),
    }


def common_event_support(rows):
    models = {}
    supported = {}
    for row in rows:
        cohort = row["cohort"]
        models.setdefault(cohort, set()).add(row["model"])
        if np.isfinite(row["error_s"]):
            key = (cohort, row["heat"], row["event_id"])
            supported.setdefault(key, set()).add(row["model"])
    return {key for key, selected in supported.items() if selected == models[key[0]]}


def event_summaries(rows, strata):
    result = []
    fields = ("cohort", "model", *strata)
    shared = common_event_support(rows)
    for key, events in group_rows(rows, fields):
        common = [
            event if (event["cohort"], event["heat"], event["event_id"]) in shared
            else {**event, "error_s": np.nan}
            for event in events
        ]
        for scope, source in (("supported", events), ("common", common)):
            result.append({**key, "scope": scope, **event_scores(source)})
    return result


def event_pairs(rows):
    paired = []
    for key, group in group_rows(rows, ("cohort", "heat")):
        event_ids = sorted({row["event_id"] for row in group})
        mapping = {(row["model"], row["event_id"]): row for row in group}
        observed = np.array([mapping[("phase", event)]["observed_delay_s"] for event in event_ids])
        model_delays = {}
        for model in sorted({row["model"] for row in group}):
            events = [mapping[(model, event)] for event in event_ids]
            model_delays[model] = np.array([row["predicted_delay_s"] for row in events])
        for model, prediction in model_delays.items():
            references = ["phase", "phase-delay", "q2-fixed", "q2-volume"]
            if model in DELAY_MODELS:
                references.append("fixed+gas" if "+gas" in model else "fixed")
            for reference in references:
                if reference == model or reference not in model_delays:
                    continue
                baseline = model_delays[reference]
                shared = np.isfinite(prediction) & np.isfinite(baseline)
                paired.append(paired_scores(key, model, reference, prediction, baseline, observed, shared))
    return paired


def run(output, events_dir):
    grids = load_prediction_grids(output / "predictions.csv", fixed_horizons=False)
    heats = sorted({heat for heat, _ in grids})
    plots = output / "plots"
    plot_forecasts(grids, plots)
    for name, source, fixed_horizons in (
        ("predictions", grids, False),
        ("horizons", None, True),
    ):
        if source is None:
            source = load_prediction_grids(output / "horizons.csv", fixed_horizons=True)
        per_heat, pairs = grid_scores(source, fixed_horizons)
        summary = macro_forecasts(per_heat)
        groups = [{**row, "wavelength_group": row["heat"][:2]} for row in per_heat]
        write_csv(output / f"{name}_per_heat.csv", per_heat)
        write_csv(output / f"{name}_summary.csv", summary)
        write_csv(output / f"{name}_by_wavelength_group.csv", macro_forecasts(groups, ("wavelength_group",)))
        write_csv(output / f"{name}_pairs_per_heat.csv", pairs)
        write_csv(output / f"{name}_pairs_summary.csv", macro_pairs(pairs, ("gas", "horizon_s")))
        if not fixed_horizons:
            delay_profile(per_heat, summary, output)
    del grids, source
    traces = load_delays(output / "delays.csv")
    diagnostics = delay_diagnostics(traces)
    curves = fit_delay_curves(output / "fits.csv", diagnostics)
    write_csv(output / "delay_diagnostics.csv", diagnostics)
    write_csv(output / "fit_delay_curves.csv", curves)
    write_csv(output / "fit_delay_curves_summary.csv", summarize_delay_curves(curves))
    event_source_hashes = {}
    if events_dir is not None:
        rows = event_predictions(load_events(events_dir), traces)
        event_source_hashes = {name: sha256((events_dir / name).read_bytes()).hexdigest() for name in Q2_EVENT_FILES}
        write_csv(output / "q2_events.csv", rows)
        write_csv(output / "q2_event_summary.csv", event_summaries(rows, ()))
        write_csv(output / "q2_event_per_heat.csv", event_summaries(rows, ("heat",)))
        write_csv(output / "q2_event_by_stage.csv", event_summaries(rows, ("stage",)))
        write_csv(output / "q2_event_by_flow.csv", event_summaries(rows, ("flow_band",)))
        event_comparisons = event_pairs(rows)
        write_csv(output / "q2_event_pairs_per_heat.csv", event_comparisons)
        write_csv(output / "q2_event_pairs_summary.csv", macro_pairs(event_comparisons, ("cohort",)))
    metadata = {
        "heats": heats, "gas_error_unit": "m³/s", "event_error_unit": "s",
        "coverage_denominator": "finite labels on the union of supplied target-time rows per heat and gas",
        "forecast_summary": "unweighted heat means of per-heat metrics, omitting undefined values",
        "common_forecasts": "intersection across main models per gas and heat, and the evaluated model",
        "common_horizons": "intersection across all available models per gas, heat and horizon",
        "profile_common": "intersection across fixed-delay profile models per gas and heat",
        "wavelength_group": "6B (attachments 1-4) and 6C (attachments 5-10)",
        "pairwise": "intersection of the model and its reference, with per-heat error differences",
        "bootstrap": {"unit": "heat", "resamples": 5000, "seed": 17},
        "order_adjustment_epsilon_s": 1e-4,
        "q2_events_dir": str(events_dir.resolve()) if events_dir is not None else None,
        "q2_event_source_sha256": event_source_hashes,
        "q2_forecast_time": "exact oxygen event time, with issued delay as the primary Q3 prediction",
        "q2_phase_baseline": "median observed arrival time from other heats in each event cohort",
        "q2_phase_delay_baseline": "median observed lag from other heats in the same cohort and stage",
        "q2_stage_boundary_s": 120,
        "q2_flow_band_edges_m3_s": [4, 5],
    }
    (output / "evaluation.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Evaluated {len(heats)} heats. Outputs: {output.resolve()}")
    if events_dir is None:
        print("Q2 event data unavailable. Pass --events-dir with the archived Q2 tables.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", "--output-dir", type=Path, default=B_DIR / "output" / "q3")
    parser.add_argument("--events-dir", type=Path, help="Directory holding the three archived Q2 event CSVs")
    args = parser.parse_args()
    events_dir = args.events_dir
    local_events = B_DIR / "results" / "tables"
    if events_dir is None and all((local_events / name).is_file() for name in Q2_EVENT_FILES):
        events_dir = local_events
    run(args.output, events_dir)


if __name__ == "__main__":
    main()
