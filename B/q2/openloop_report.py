"""Render and independently audit the completed Q2 open-loop experiment."""

import ast
from collections import Counter, defaultdict
import csv
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from B.q1.io import ROOT, discover, hash_file, write_json
from B.report_layout import relocated_markdown
from B.q2.common import csv_write, heats
from B.q2.openloop import make_features
from B.q2.openloop_experiment import CONFIG_PATH, FAMILIES, GASES, OUT, REPORT, prepare_heats
from B.q1.io import read_config


DEV = REPORT / "development"
CONF = REPORT / "confirmation"
RAW = OUT / "confirmation"
REPORT_OUTPUT = OUT / "report"
HIGH_HEAT = "6C02057"
LABELS = {
    "baseline": "无 q", "zero": "零时移", "fixed": "固定",
    "clock_free": "自由时钟", "clock_nonincreasing": "非增时钟",
}
COLORS = dict(zip(FAMILIES, ("#8d98a2", "#6384a3", "#c28347", "#2a7467", "#705b94")))
SCENARIOS = ("fixed", "flow", "reverse_flow", "zero_delay", "leading", "independent", "shared_stage", "all_zero")


def _read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _group(rows, columns):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[col] for col in columns)].append(row)
    return groups


def _key(row):
    return row["gas"], row["nuisance"], row["heat_id"], row["family"]


def _scored(rows):
    return [row for row in rows if row["status"] == "scored"]


def _mean(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def _fmt(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def _pct(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def _gain(base, candidate):
    return (base - candidate) / base if base is not None and candidate is not None and base > 0 else None


def _table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        "",
    ]


def _check(condition, message):
    if not condition:
        raise RuntimeError(message)


def _same(actual, expected, label):
    np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=2e-8, err_msg=label)


def _fit_independent(flow, query):
    """Integrate the saved linear knot ordinates without TransportClock."""
    knots, q = np.asarray(flow.knots), np.asarray(flow.coefficients)
    widths = np.diff(knots)
    integral = np.r_[0., np.cumsum(widths * (q[1:] + q[:-1]) / 2)]
    index = np.searchsorted(knots[1:-1], query, side="right")
    elapsed = query - knots[index]
    slopes = np.diff(q) / widths
    return integral[index] + elapsed * (q[index] + elapsed * slopes[index] / 2)


def _manifests(cfg):
    development = read_config(REPORT / "development_manifest.json")
    confirmation = read_config(REPORT / "confirmation_manifest.json")
    verified = read_config(REPORT / "verification.json")
    for key in ("inputs", "code_sha256", "config"):
        _check(development[key] == confirmation[key] == verified["manifest"][key], f"Freeze mismatch: {key}")
    _check(cfg == confirmation["config"], "Current configuration differs from freeze")
    _check(verified["main_fold_models_match_development_and_confirmation"], "Runner verification incomplete")
    current_inputs = {h: hash_file(p) for _, h, p in discover(ROOT / "B/Data")}
    _check(current_inputs == confirmation["inputs"], "Current workbook hashes differ from freeze")
    for path, expected in confirmation["code_sha256"].items():
        _check(hash_file(ROOT / path) == expected, f"Current model dependency differs from freeze: {path}")
    notice = (ROOT / "B/docs/OFFICIAL_DATA_CORRECTION.md").read_text(encoding="utf-8")
    digest = re.search(r"`([a-f0-9]{64})`", notice)
    _check(digest is not None and current_inputs["6B03205"] == digest.group(1), "Attachment 1 official hash mismatch")
    module = ast.parse((CONFIG_PATH.parent / "openloop.py").read_text(encoding="utf-8"))
    features = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "make_features")
    parameters = [arg.arg for arg in features.args.args]
    _check(parameters == ["time_s", "flow", "d_ref", "beta", "response_s", "initial_mode", "q_ref"],
           "Unexpected feature parameters")
    return confirmation, verified, parameters


def _prediction_audit(cfg, folds, predictions, prepared):
    groups = _group(predictions, ("gas", "nuisance", "heat_id", "family"))
    scored = {_key(row): row for row in _scored(folds)}
    _check(groups.keys() == scored.keys(), "Prediction groups and scored folds differ")
    common_targets = {}
    checked_targets = 0
    maximum_residual = Counter()
    for key, model in scored.items():
        gas, nuisance, heat, family = key
        rows = groups[key]
        prep = prepared[heat]
        clock = prep["signals"][0]
        time = prep["time_s"]
        s = np.array([float(row["s_s"]) for row in rows])
        y = np.array([float(row["y"]) for row in rows])
        prediction = np.array([float(row["prediction"]) for row in rows])
        idx = np.searchsorted(time, s)
        _check(np.all(idx < len(time)) and np.array_equal(time[idx], s), f"Targets are not exact raw samples: {key}")
        _check(len(np.unique(s)) == len(s) == model["n"], f"Duplicate or missing targets: {key}")
        _check(np.all((s >= cfg["main_grid_s"][0]) & (s <= time[-1] - cfg["main_grid_s"][1])),
               f"Targets outside frozen scoring window: {key}")
        _check(not np.any(prep["influence"][idx, GASES.index(gas) + 1]), f"Repaired target found: {key}")
        _same(y, prep["raw"][idx, GASES.index(gas) + 1], f"Original label {key}")
        _same(len(s) / model["nominal_n"], model["coverage"], f"Coverage {key}")
        previous = common_targets.setdefault((gas, heat), (s, y))
        _check(np.array_equal(s, previous[0]) and np.array_equal(y, previous[1]),
               f"Unequal target set across families or nuisances {key}")
        _check(all(row["candidate_id"] == model["candidate_id"] for row in rows), f"Candidate mismatch {key}")

        oxygen = _fit_independent(clock, s)
        progress = oxygen / 1000 if nuisance == "oxygen" else s / 600
        T = model["response_s"]
        initial_mode = np.exp(-s / T) if T else np.zeros_like(s)
        design = [np.ones_like(s), progress, progress**2, initial_mode]
        if model["include_input"]:
            t = np.array([float(row["t_s"]) for row in rows])
            q_input = np.array([float(row["input_q_m3_s"]) for row in rows])
            delay = np.array([float(row["delay_s"]) for row in rows])
            q_ref = cfg["q_ref_m3_s"]
            beta = model["beta"]
            _check(np.all((t >= time[0]) & (t <= s)), f"Timing outside observed causal direction {key}")
            _same(delay, s - t, f"Effective delay {key}")
            distance = (1 - beta) * (s - t) + beta * (oxygen - _fit_independent(clock, t)) / q_ref
            _same(distance, model["d_ref_s"], f"Independent clock integral {key}")
            _same(q_input, np.interp(t, clock.knots, clock.coefficients), f"Independent input flow {key}")
            rebuilt = make_features(time, clock, model["d_ref_s"], beta, T, model["initial_mode"], q_ref)
            _same(t, rebuilt["input_t_s"][idx], f"Rebuilt input time {key}")
            design.append(rebuilt["response"][idx])
            checked_targets += len(s)
            maximum_residual["clock_s"] = max(maximum_residual["clock_s"], float(np.max(abs(distance - model["d_ref_s"]))))
        else:
            _check(all(not (row["t_s"] or row["delay_s"] or row["input_q_m3_s"]) for row in rows),
                   f"Baseline has an input time: {key}")
        estimate = np.column_stack(design) @ model["coefficients"]
        _same(estimate, prediction, f"Latent state and design rebuild {key}")
        residual = estimate - y
        _same([np.mean(abs(residual)), np.sqrt(np.mean(residual**2)), np.mean(prediction < 0)],
              [model["mae"], model["rmse"], model["negative_prediction_fraction"]], f"Scores {key}")
        maximum_residual["prediction_m3_s"] = max(
            maximum_residual["prediction_m3_s"], float(np.max(abs(prediction - estimate))))

    return {"raw_label_rows": len(predictions), "clock_rows": checked_targets, "checked_model_groups": len(groups),
            "common_gas_heat_targets": len(common_targets), "maximum_absolute_residual": dict(maximum_residual)}


def _training_audit(cfg, folds, profiles, inner_rows):
    scored = {_key(row): row for row in _scored(folds)}
    outer = {key[:3]: row["train_heat_ids"] for key, row in scored.items()}
    eligible = defaultdict(set)
    for gas, nuisance, heat in outer:
        eligible[gas, nuisance].add(heat)
    for key, row in scored.items():
        _check(set(row["train_heat_ids"]) == eligible[key[:2]] - {key[2]}, f"Outer fit split mismatch {key}")
    scores = defaultdict(dict)
    for row in inner_rows:
        key = row["gas"], row["nuisance"], row["heat_id"], row["candidate_id"]
        training = set(outer[key[:3]])
        inner_test = row["validation_heat_id"]
        inner_train = ast.literal_eval(row["train_heat_ids"])
        _check(inner_test in training and set(inner_train) == training - {inner_test},
               f"Inner fit split mismatch {key}")
        _check(inner_test not in scores[key], f"Repeated inner validation {key}")
        scores[key][inner_test] = float(row["mae"])
    means = {}
    for key, values in scores.items():
        _check(set(values) == set(outer[key[:3]]), f"Incomplete inner candidate CV {key}")
        means[key] = _mean(values.values())
    groups = _group(profiles, ("gas", "nuisance", "heat_id", "family"))
    _check(groups.keys() == scored.keys(), "Profile families and scored folds differ")
    for key, rows in groups.items():
        losses = [means[(*key[:3], row["candidate_id"])] for row in rows]
        _same(losses, [float(row["inner_mae"]) for row in rows], f"Training-only profile mean {key}")
        best = min(losses)
        best_set = {row["candidate_id"] for row, loss in zip(rows, losses)
                    if np.isclose(loss, best, rtol=1e-11, atol=1e-13)}
        model = scored[key]
        _check(model["candidate_id"] in best_set, f"Selected family model misses training CV minimum {key}")
        near = [row for row, loss in zip(rows, losses) if loss <= best * (1 + cfg["profile_relative_loss"])]
        _check({row["candidate_id"] for row in near} ==
               {row["candidate_id"] for row in rows if row["near_optimal"] == "True"},
               f"Near-optimal profile and training losses differ {key}")
        _check(len(near) == model["profile_near_n"], f"Wrong near-optimal count {key}")
    return {"inner_validation_rows": len(inner_rows), "candidate_cv_groups": len(means),
            "profile_rows": len(profiles), "training_only_profile_families": len(groups)}


def audit_outputs(cfg, folds, predictions, profiles):
    confirmation, verification, signature = _manifests(cfg)
    _check(folds == read_config(DEV / "real_main_folds.json"), "Main fold records differ across phases")
    _check(verification["checked_folds"] == len(folds)
           and verification["checked_predictions_recomputed"] == len(predictions), "Runner verification counts disagree")
    prediction = _prediction_audit(cfg, folds, predictions, prepare_heats(heats(), cfg))
    training = _training_audit(cfg, folds, profiles, _read_csv(RAW / "real_main_inner.csv"))
    return {
        "status": "passed", "checked_folds": len(folds), **prediction, **training,
        "model_freeze_code_sha256": confirmation["code_sha256"], "official_input_sha256": confirmation["inputs"],
        "render_source_sha256": {Path(__file__).relative_to(ROOT).as_posix(): hash_file(Path(__file__))},
        "make_features_parameters": signature, "model_reproduced_across_phases_and_verify": True,
        "attachment_1_official_correction_hash_match": True,
    }


def _aggregates(rows, nuisances, families):
    complete = []
    for nuisance in nuisances:
        for gas in GASES:
            groups = {family: [row for row in rows if row["nuisance"] == nuisance and row["gas"] == gas
                               and row["family"] == family] for family in families}
            for family, selected in groups.items():
                if not selected:
                    continue
                scored = _scored(selected)
                mae = _mean(row["mae"] for row in scored)
                beta = Counter(np.sign(row["beta"]) for row in scored if row["include_input"])
                base = _mean(row["mae"] for row in _scored(groups.get("baseline", [])))
                fixed = _mean(row["mae"] for row in _scored(groups.get("fixed", [])))
                complete.append({
                    "gas": gas, "nuisance": nuisance, "family": family, "attempted": len(selected),
                    "scored": len(scored), "mae": mae,
                    "rmse": _mean(row["rmse"] for row in scored),
                    "coverage": _mean(row["coverage"] for row in selected),
                    "negative_prediction_fraction": _mean(row["negative_prediction_fraction"] for row in scored),
                    "gain_vs_baseline": _gain(base, mae), "gain_vs_fixed": _gain(fixed, mae),
                    "beta_negative": beta[-1], "beta_zero": beta[0], "beta_positive": beta[1],
                    "range_boundary_folds": sum(row["profile_touches_delay_boundary"] for row in scored),
                    "max_response_boundary_folds": sum(row["profile_touches_max_response"] for row in scored),
                    "mae_high_heat": _mean(row["mae"] for row in scored if row["heat_id"] == HIGH_HEAT),
                    "mae_other_heats": _mean(row["mae"] for row in scored if row["heat_id"] != HIGH_HEAT),
                })
    return complete


def _controls(path):
    source = _read_csv(path)
    result = []
    error_columns = ("known_delay_mae_s", "known_delay_median_abs_s", "abs_d_ref_error_s",
                     "abs_response_error_s", "steady_delay_curve_mae_s")
    for scenario in SCENARIOS:
        for gas in GASES:
            rows = [r for r in source if r["scenario"] == scenario and r["gas"] == gas
                    and r["nuisance"] == "oxygen" and r["family"] == "clock_free"]
            scored = _scored(rows)
            result.append({
                "scenario": scenario, "gas": gas, "attempted": len(rows), "scored": len(scored),
                "accepted_delay": sum(r["accepted_delay"] == "True" for r in rows),
                "accepted_decreasing": sum(r["accepted_decreasing"] == "True" for r in rows),
                "beta_sign_correct": sum(r["beta_sign_correct"] == "True" for r in scored),
                "beta_sign_n": sum(bool(r["beta_sign_correct"]) for r in scored),
                **{col: _mean(float(r[col]) for r in scored if r[col]) for col in error_columns},
                **{f"{col}_folds": sum(bool(r[col]) for r in scored) for col in error_columns},
                "known_delay_rows": sum(int(r["known_error_n"]) for r in scored),
            })
    return result


def _curves(cfg, real_results):
    result = []
    for row in _read_csv(CONF / "real_main_curves.csv"):
        if row["family"] not in FAMILIES:
            continue
        matching = next((item for item in real_results
                         if (item["gas"], item["nuisance"], item["family"]) ==
                         (row["gas"], row["nuisance"], row["family"])), {})
        support = int(row["support_n"])
        width = float(row["near_width_s"])
        eligible = (support >= cfg["reliability"]["minimum_valid_heats"]
                    and width <= cfg["reliability"]["maximum_profile_width_s"])
        result.append({
            **row, "support_n": support, "near_width_s": width,
            "support_width_eligible": eligible,
            "conditional_delay_s": float(row["delay_s"]),
            "conditional_reportable_under_effective_gate": bool(eligible and matching.get("supports_effective_delay")),
            "physical_delay_s": None,
        })
    return result


def _coverage(cfg, folds, main_predictions):
    evidence = read_config(REPORT / "input_summary.json")
    early = read_config(DEV / "real_early_folds.json")
    early_predictions = _read_csv(OUT / "development/real_early_predictions.csv")

    def windows(predictions):
        selected = [r for r in predictions if r["nuisance"] == "oxygen"
                    and r["family"] == "baseline" and r["gas"] == "CO2"]
        return {key[0]: np.array([float(r["s_s"]) for r in rows])
                for key, rows in _group(selected, ("heat_id",)).items()}

    rows = []
    actual = {"main": windows(main_predictions), "early": windows(early_predictions)}
    durations = {r["heat_id"]: r["duration_s"] for r in evidence["per_heat"]}
    for case in evidence["selected_examples"]:
        h, time = case["heat_id"], case["center_s"]
        support = []
        for kind, subset in (("main", folds), ("early", early)):
            fold = next(row for row in subset if row["heat_id"] == h and row["nuisance"] == "oxygen"
                        and row["gas"] == "CO2" and row["family"] == "baseline")
            start, guard = cfg[f"{kind}_grid_s"]
            stop = durations[h] - guard
            scored = actual[kind].get(h, np.array([]))
            support.append({
                "driver": kind, "nominal_start_s": start, "nominal_end_s": stop,
                "event_inside_nominal_window": start <= time <= stop,
                "actual_scored_bounds_s": [float(scored.min()), float(scored.max())] if scored.size else None,
                "nearest_actual_scored_target_s": float(scored[np.argmin(abs(scored - time))]) if scored.size else None,
                "event_is_actual_scored_target": bool(np.any(scored == time)),
                "status": fold["status"], "coverage": fold["coverage"],
            })
        rows.append({"heat_id": h, "time_s": time, "kind": case["kind"], "target_windows": support})
    return rows


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(REPORT / f"{name}.png", dpi=145)
    plt.close(fig)


def _plot_mae(main):
    fig, axes = plt.subplots(2, 2, figsize=(14, 7), squeeze=False)
    for i, nuisance in enumerate(("oxygen", "time")):
        for j, gas in enumerate(GASES):
            ax = axes[i, j]
            selected = [r for r in main if r["gas"] == gas and r["nuisance"] == nuisance]
            x = np.arange(len(selected))
            ax.bar(x - .2, [r["mae_other_heats"] or 0 for r in selected], .39, label="Other heats, equally weighted")
            ax.bar(x + .2, [r["mae_high_heat"] or 0 for r in selected], .39, label=f"{HIGH_HEAT} alone")
            ax.set_xticks(x, ["No q", "Zero delay", "Fixed", "Free clock", "Nonincreasing"], rotation=12)
            ax.set_ylabel("OOF MAE (m³/s)")
            ax.set_title(f"{gas} · {nuisance} trend", loc="left")
            ax.grid(axis="y", alpha=.2)
    axes[0, 0].legend(fontsize=8)
    _save(fig, "report_oof_mae")


def _plot_td(profiles, first_heat):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    summaries = []
    for gas, ax in zip(GASES, axes):
        all_rows = [r for r in profiles if r["gas"] == gas and r["nuisance"] == "oxygen"
                    and r["heat_id"] == first_heat and r["family"] == "clock_free"]
        if not all_rows:
            ax.text(.1, .6, "No scored profile", transform=ax.transAxes)
            continue
        groups = _group(all_rows, ("response_s", "d_ref_s"))
        response = sorted({float(t) for t, _ in groups})
        delay = sorted({float(d) for _, d in groups})
        minima = {(float(t), float(d)): min(float(r["inner_mae"]) for r in rows) for (t, d), rows in groups.items()}
        matrix = np.array([[minima[t, d] for d in delay] for t in response])
        best = matrix.min()
        image = ax.imshow(100 * (matrix / best - 1) if best else matrix,
                          origin="lower", aspect="auto", cmap="magma_r")
        for ri, t in enumerate(response):
            for di, d in enumerate(delay):
                if minima[t, d] <= best * 1.01:
                    ax.scatter(di, ri, facecolors="none", edgecolors="#39b8df", s=65, linewidths=1.4)
        ax.set_xticks(np.arange(len(delay)), [f"{d:g}" for d in delay])
        ax.set_yticks(np.arange(len(response)), [f"{t:g}" for t in response])
        ax.set_xlabel("Reference displacement d (s)")
        ax.set_ylabel("Latent response T (s)")
        ax.set_title(f"{gas} · training CV, held out {first_heat}")
        fig.colorbar(image, ax=ax, label="Relative inner MAE increase (%)" if best else "Inner MAE (m³/s)")
        summaries.append({"gas": gas, "excluded": first_heat, "nuisance": "oxygen",
                          "near_T_d_count": int((matrix <= best * 1.01).sum())})
    _save(fig, "report_training_td_profile")
    return summaries


def _plot_curves(curves, main):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for i, gas in enumerate(GASES):
        left, right = axes[i]
        selected = [r for r in curves if r["gas"] == gas and r["nuisance"] == "oxygen"
                    and r["family"] == "clock_free"]
        ids = sorted({r["heat_id"] for r in selected})
        for r in selected:
            q = float(r["q_m3_s"])
            j = ids.index(r["heat_id"])
            x = q + (j - (len(ids) - 1) / 2) * .035
            good = r["support_width_eligible"]
            color = "#27776a" if good else "#a4a7aa"
            left.vlines(x, float(r["near_min_s"]), float(r["near_max_s"]), color=color, alpha=.65)
            left.scatter(x, r["conditional_delay_s"], s=10, color=color, zorder=3)
        left.scatter([], [], color="#27776a", label="Training support and width pass")
        left.scatter([], [], color="#a4a7aa", label="Unsupported or broad")
        left.set_xlabel("Steady oxygen flow (m³/s)")
        left.set_ylabel("Conditional delay (s)")
        left.set_title(f"{gas} · selected and within 1% training CV")
        left.legend(fontsize=8)
        groups = [r for r in main if r["gas"] == gas and r["family"] in ("clock_free", "clock_nonincreasing")]
        locations = np.arange(len(groups))
        for field, c in (("beta_negative", "#a06960"), ("beta_zero", "#a5adb4"), ("beta_positive", "#3b7c6f")):
            bottom = [sum(r[f] for f in ("beta_negative", "beta_zero", "beta_positive")[:(
                ("beta_negative", "beta_zero", "beta_positive").index(field))]) for r in groups]
            right.bar(locations, [r[field] for r in groups], bottom=bottom, color=c, label=field.split("_")[1])
        right.set_xticks(locations, [f'{r["nuisance"]}\n{"free" if r["family"] == "clock_free" else "nonincreasing"}'
                                    for r in groups], fontsize=8)
        right.set_ylabel("Scored outer folds")
        right.legend(title="Selected beta", fontsize=7)
    _save(fig, "report_clock_support")


def _plot_controls(controls):
    fig, axes = plt.subplots(2, 2, figsize=(15, 7), squeeze=False)
    for i, gas in enumerate(GASES):
        rows = [r for r in controls if r["gas"] == gas]
        x = np.arange(len(rows))
        left, right = axes[i]
        left.bar(x - .2, [r["accepted_delay"] for r in rows], .4, label="Delay accepted")
        left.bar(x + .2, [r["accepted_decreasing"] for r in rows], .4, label="Decreasing accepted")
        left.set_ylabel("Outer control folds")
        left.set_title(f"{gas} · acceptance")
        left.legend(fontsize=8)
        for key, label in (("known_delay_mae_s", "Dynamic delay"),
                           ("steady_delay_curve_mae_s", "Steady curve"),
                           ("abs_response_error_s", "Response parameter")):
            right.plot(x, [r[key] for r in rows], marker="o", label=label)
        right.set_ylabel("Mean absolute error (s)")
        right.set_title(f"{gas} · all scored folds with known truth")
        right.legend(fontsize=8)
        for ax in (left, right):
            ax.set_xticks(x, [r["scenario"] for r in rows], rotation=23, ha="right")
            ax.grid(axis="y", alpha=.2)
    _save(fig, "report_control_validation")


def _plot_sensitivity(rows):
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), squeeze=False)
    for i, nuisance in enumerate(("oxygen", "time")):
        for j, gas in enumerate(GASES):
            ax = axes[i, j]
            data = [r for r in rows if r["nuisance"] == nuisance and r["gas"] == gas
                    and r["family"] in ("clock_free", "clock_free_steady", "clock_free_zero")]
            labels = [r["variant"] if r["variant"] != "initial" else r["family"].removeprefix("clock_free_")
                      for r in data]
            gains = [100 * r["gain_vs_fixed"] if r["gain_vs_fixed"] is not None else np.nan for r in data]
            ax.bar(np.arange(len(data)), gains, color="#52897d")
            ax.axhline(0, color="#6b6f73", linewidth=.8)
            ax.set_xticks(np.arange(len(data)), [f'{label}\n(n={r["scored"]})' for label, r in zip(labels, data)],
                          rotation=18, ha="right", fontsize=8)
            ax.set_ylabel("MAE gain over matched fixed (%)")
            ax.set_title(f"{gas} · {nuisance} trend")
            ax.grid(axis="y", alpha=.2)
    _save(fig, "report_sensitivity")


def _plot_predictions(predictions):
    selected = [r for r in predictions if r["nuisance"] == "oxygen" and r["family"] in
                ("baseline", "fixed", "clock_free")]
    groups = _group(selected, ("heat_id", "gas", "family"))
    ids = sorted({r["heat_id"] for r in selected})
    fig, axes = plt.subplots(len(ids), 2, figsize=(14, 2 * len(ids)), squeeze=False)
    for i, heat in enumerate(ids):
        for j, gas in enumerate(GASES):
            ax = axes[i, j]
            for family, label in (("baseline", "No q"), ("fixed", "Fixed"), ("clock_free", "Free clock")):
                rows = groups.get((heat, gas, family), [])
                if not rows:
                    continue
                t = [float(r["s_s"]) for r in rows]
                if family == "baseline":
                    ax.plot(t, [float(r["y"]) for r in rows], color="#111820", label="Raw scored rows", lw=.9)
                ax.plot(t, [float(r["prediction"]) for r in rows], color=COLORS[family], label=label, lw=1.1)
            ax.set_title(f"{heat} · {gas}", loc="left", fontsize=9)
            ax.set_ylabel("m³/s")
            ax.set_xlabel("Observation time (s)")
            ax.grid(axis="y", alpha=.2)
    if ids:
        axes[0, 0].legend(fontsize=7, ncol=4)
    _save(fig, "report_oof_series")

def _sensitivity(cfg, main):
    init_families = ("baseline", "fixed_steady", "clock_free_steady", "fixed_zero", "clock_free_zero")
    initial = _aggregates(main, cfg["nuisances"], init_families)
    for row in initial:
        if row["family"] in ("clock_free_steady", "clock_free_zero"):
            matched = row["family"].replace("clock_free", "fixed")
            fixed = next(r for r in initial if r["gas"] == row["gas"] and r["nuisance"] == row["nuisance"]
                         and r["family"] == matched)
            row["gain_vs_fixed"] = _gain(fixed["mae"], row["mae"])
    rows = [{**row, "variant": "initial"} for row in initial if row["family"] != "baseline"]
    for variant, path in [("early", DEV / "real_early_folds.json"), *[
            (f"omit {heat}", DEV / f"real_omit_{heat}_folds.json")
            for heat in cfg["omitted_heat_sensitivities"]]]:
        rows.extend({**row, "variant": variant}
                    for row in _aggregates(read_config(path), cfg["nuisances"], FAMILIES))
    return rows


def _real_tables(cfg, main, folds, signed):
    lines = []
    for nuisance in cfg["nuisances"]:
        lines.extend([f'### {"氧耗进程" if nuisance == "oxygen" else "记录时间"}趋势', ""])
        rows = [row for row in main if row["nuisance"] == nuisance]
        lines.extend(_table(
            ("气体", "模型", "有效炉", "MAE", "RMSE", "覆盖率", "负预测", "较无 q", "较固定", "高流炉 MAE"),
            [(r["gas"], LABELS[r["family"]], f'{r["scored"]}/{r["attempted"]}',
              _fmt(r["mae"]), _fmt(r["rmse"]), _pct(r["coverage"]), _pct(r["negative_prediction_fraction"]),
              _pct(r["gain_vs_baseline"]), _pct(r["gain_vs_fixed"]), _fmt(r["mae_high_heat"])) for r in rows],
        ))
        lines.extend(_table(
            ("炉次", "气体", "状态", "有效 / 名义", "覆盖率", *LABELS.values()),
            [(heat, gas, members[0]["status"], f'{members[0]["n"]}/{members[0]["nominal_n"]}',
              _pct(members[0]["coverage"]), *(
                  f'{_fmt(row.get("mae"))}/{_fmt(row.get("rmse"))}/{_pct(row.get("negative_prediction_fraction"))}'
                  for family in FAMILIES for row in members if row["family"] == family))
             for (heat, gas), members in sorted(_group(
                 [r for r in folds if r["nuisance"] == nuisance and r["family"] in FAMILIES],
                 ("heat_id", "gas")).items())],
        ))
    signed_groups = _group(_scored(signed), ("gas", "nuisance", "heat_id"))
    veto = cfg["reliability"]["direction_veto_gain"]
    veto_rows = defaultdict(list)
    for (gas, nuisance, heat), items in signed_groups.items():
        by_sign = {item["family"]: item["mae"] for item in items}
        if {"positive", "negative"} <= by_sign.keys():
            veto_rows[gas, nuisance].append((heat, (_gain(by_sign["positive"], by_sign["negative"]) or 0) >= veto))
    lines.extend(["### 正负方向对照", "",
                  "候选使用同一目标网格比较正负方向。负向相对正向达到预设收益则否决正向解释。", ""])
    lines.extend(_table(("气体", "趋势", "可比炉数", "触发否决炉"),
                        [(gas, nuisance, len(valid), "、".join(h for h, reject in valid if reject) or "—")
                         for (gas, nuisance), valid in sorted(veto_rows.items())]))
    return lines


def _profile_tables(rows, folds, td, curves, cfg):
    lines = [
        "## 训练近优剖面与流量支持",
        "",
        f'近优集合为训练内层炉等权 MAE 超过最优值的比例不大于 {cfg["profile_relative_loss"]:.0%}。'
        "它只描述已搜索网格中的损失敏感性。T 的响应弛豫和 d 的平移都能改变烟气转折时刻，"
        "同一近优集合含多个 T/d 组合时无法仅凭最优一组参数分开解释。",
        "",
        "剖面图预先选择按炉号排序的第一个外层留出炉。每个格取训练内 β、初态候选的最低 MAE，"
        "圆圈标记训练近优格。外层留出炉不进入这些值的计算。",
        "",
        "![训练内 T/d 剖面](report_training_td_profile.png)",
        "",
    ]
    lines.extend(_table(("气体", "排除炉", "近优 T/d 格数"),
                        [(r["gas"], r["excluded"], r["near_T_d_count"]) for r in td]))
    for nuisance in cfg["nuisances"]:
        selected = [r for r in rows if r["nuisance"] == nuisance and r["family"] in
                    ("fixed", "clock_free", "clock_nonincreasing")]
        lines.extend(_table(
            ("气体", "趋势", "模型", "β 负/零/正", "d 触搜索边界折", "T 触上界折", "训练近优 d 全折范围",
             "训练近优 T 全折范围", "训练近优 β 全折范围"),
            [(r["gas"], nuisance, LABELS[r["family"]], f'{r["beta_negative"]}/{r["beta_zero"]}/{r["beta_positive"]}',
              r["range_boundary_folds"], r["max_response_boundary_folds"],
              *(f'{min(m[f"profile_{p}_min{unit}"] for m in sub):g}–'
                f'{max(m[f"profile_{p}_max{unit}"] for m in sub):g}' if sub else "—"
                for p, unit in (("delay", "_s"), ("response", "_s"), ("beta", ""))))
             for r in selected
             for sub in [[m for m in _scored(folds) if (m["nuisance"], m["gas"], m["family"]) ==
                          (nuisance, r["gas"], r["family"])]]],
        ))
    curve_groups = _group([r for r in curves if r["family"] == "clock_free"], ("gas", "nuisance", "q_m3_s"))
    lines.extend([
        f'稳态候选流量须在训练折内有至少 {cfg["reliability"]["minimum_valid_heats"]} 炉、'
        f'流量落在候选 ±{cfg["q_support_radius_m3_s"]:g} m³/s 内，'
        f'且近优时延范围宽度不超过 {cfg["reliability"]["maximum_profile_width_s"]:g} s。'
        "炉内任一有效输入点落入流量带即计入样本支持。观测持续时间和独立激励次数须另核查。"
        "合格的支持与宽度仍需和整体有效时延门槛共同成立。"
        "下表保留所有模型条件结果及支持，不作流量外推。训练近优范围没有置信区间含义。",
        "",
    ])
    lines.extend(_table(
        ("气体", "趋势", "q (m³/s)", "选中条件时延跨折范围 (s)", "训练炉支持数范围",
         "支持及宽度合格折", "整体门槛下可报条件值折", "物理时延"),
        [(gas, nuisance, q, f'{min(r["conditional_delay_s"] for r in group):.1f}–'
                             f'{max(r["conditional_delay_s"] for r in group):.1f}',
          f'{min(r["support_n"] for r in group)}–{max(r["support_n"] for r in group)}',
          f'{sum(r["support_width_eligible"] for r in group)}/{len(group)}',
          sum(r["conditional_reportable_under_effective_gate"] for r in group), "未辨识")
         for (gas, nuisance, q), group in sorted(curve_groups.items())],
    ))
    lines.extend([
        "非增模型中的 β≥0 属于所施加的模型约束。递减证据由自由模型、折外收益及训练支持决定。",
        "",
        "![条件稳态时延、训练范围和 beta](report_clock_support.png)",
        "",
        "逐折结果见 [稳态条件值与支持](report_steady_values.csv)。",
        "",
    ])
    return lines


def _control_tables(cfg, controls, summaries):
    lines = [
        "## 合成控制的确认结果",
        "",
        "两个气体分别核查氧耗趋势下的自由时钟。每个场景的误差只对有真值且可评分的折求平均，"
        "包含超过门槛与未超过门槛的折。动态时延以模拟的保持采样真值为基准。"
        "不存在相应真值或评分行时留空。",
        "",
    ]
    lines.extend(_table(
        ("场景", "气体", "可评分 / 尝试", "接受时延", "接受递减", "动态 MAE (s)",
         "中位绝对误差 (s)", "d 误差 (s)", "T 误差 (s)", "稳态曲线 MAE (s)", "β 符号正确 / 可判"),
        [(r["scenario"], r["gas"], f'{r["scored"]}/{r["attempted"]}', r["accepted_delay"], r["accepted_decreasing"],
          *(_fmt(r[col], 2) + (f' / {r[f"{col}_folds"]} 折' if r[col] is not None else "")
            for col in ("known_delay_mae_s", "known_delay_median_abs_s", "abs_d_ref_error_s",
                        "abs_response_error_s", "steady_delay_curve_mae_s")),
          f'{r["beta_sign_correct"]}/{r["beta_sign_n"]}') for r in controls],
    ))
    lines.append("固定真值及反向流量依赖真值中的递减接受均属于误报。下面同时交代接受分母和各气体门槛结果。")
    lines.append("")
    lines.extend(_table(
        ("阶段", "气体", "负对照接受", "固定误报递减", "反向误报递减", "正对照接受",
         "接受中误差在容限内", "气体门槛"),
        [(stage, gas, f'{gate["negative_accepts"]}/{gate["negative_n"]}',
          f'{gate["fixed_accepted_decreasing"]}/{gate["fixed_n"]}',
          f'{gate["reverse_accepted_decreasing"]}/{gate["reverse_n"]}',
          f'{gate["positive_accepted_n"]}/{gate["positive_n"]}',
          f'{gate["accepted_within_tolerance_n"]}/{gate["positive_accepted_n"]}'
          if gate["positive_accepted_n"] else "无接受，准确率未定义",
          "通过" if gate["passed"] else "未通过")
         for stage, summary in summaries.items() for gas, gate in summary["synthetic_gate"]["by_gas"].items()],
    ))
    lines.extend([
        f'已接受正对照的登记误差容限为 {cfg["reliability"]["known_delay_tolerance_s"]:g} s。'
        "合成控制验证算法在已知机制下的行为，无法提供真实炼钢设备的运输真值。",
        "",
        "![分气体控制实验](report_control_validation.png)",
        "",
    ])
    return lines


def _main_report(cfg, summaries, main, folds, signed, sensitivities, curves, controls, coverage, audit, td):
    real = summaries["确认"]["real"]
    effective = [(r["gas"], r["nuisance"], r["family"]) for r in real if r["supports_effective_delay"]]
    decreasing = [(r["gas"], r["nuisance"], r["family"]) for r in real if r["supports_decreasing_delay"]]
    control_pass = summaries["确认"]["synthetic_gate"]["passed"]
    input_summary = read_config(REPORT / "input_summary.json")
    statuses = input_summary["update_status_counts"]
    primary = [r for r in main if r["nuisance"] == "oxygen" and r["family"] == "clock_free"]
    gains = "，".join(f'{r["gas"]} 较无 q {_pct(r["gain_vs_baseline"])}、较固定 {_pct(r["gain_vs_fixed"])}'
                    for r in primary)
    time_clock = [r for r in main if r["nuisance"] == "time" and r["family"] == "clock_free"]
    time_gains = "，".join(f'{r["gas"]} {_pct(r["gain_vs_baseline"])}' for r in time_clock)
    decisions = _table(
        ("气体", "趋势", "模型", "MAE 改善炉占比", "窄且不触边界折", "方向门槛", "有效时延", "递减关系"),
        [(r["gas"], r["nuisance"], LABELS[r["family"]], _pct(r["improved_fraction"]),
          f'{r["interior_narrow_profiles_n"]}/{r["scored_n"]}',
          "通过" if r["direction_ok"] else "未通过",
          "通过" if r["supports_effective_delay"] else "未通过",
          "通过" if r["supports_decreasing_delay"] else "未通过") for r in real],
    )
    conclusion = (
        f"确认结果有 {len(effective)} 个气体、趋势与模型组合达到有效响应时延门槛，"
        f"{len(decreasing)} 个达到流量递减门槛。"
        if effective or decreasing else
        "确认结果仍不足以可靠辨识有效响应时延或流量递减关系，第二问的分流量时延要求仍未满足。"
    )
    lines = [
        "# 第二问第三轮开环时延辨识",
        "",
        f"{conclusion}合成控制总门槛{'通过' if control_pass else '未通过'}。"
        f"主氧耗趋势模型的自由时钟折外收益为 {gains}。"
        "前两轮已交付十炉连续信号、六类曲线和累计氧耗关系。"
        "第三轮增加去烟气历史、固定与流量时钟的可比输出误差实验及受控方向检验。",
        "",
        "第二问既有曲线和关系图见 [统一实验报告](../review.md)。"
        "前两轮模型详见 [首轮](../initial_review.md)、[第二轮](../optimization.md)。",
        "",
        "## 数据、输入审查和模型",
        "",
        f'更正版附件 1 进入全部实验。输入审查共记录 {sum(statuses.values()):,} 次正向累计氧量更新，'
        f'{statuses.get("suspicious_accumulated_update", 0)} 次超过待审阈值。'
        "这些记录用作复核与敏感性分析依据，官方观测和正式重建均保留。同步记录变点不能单独确定运输方向。"
        "详情见 [输入证据审查](input_review.md)、[更新和骤降图](input_joint_events.png)、"
        "[分炉流量支持图](input_support.png)。",
        "",
        "以 t 表示氧输入时刻、s 表示烟气观测时刻。使用严格正速率的混合时钟以及一阶潜在响应。"
        "两种模型共享二次趋势和初态衰减项，趋势自变量分别取目标时刻氧耗进程或记录时间。"
        "流量移位由以下时钟距离定义。",
        "",
        "$$",
        "d=(1-\\beta)(s-t)+\\frac{\\beta}{5}\\{Q_{fit}(s)-Q_{fit}(t)\\}.",
        "$$",
        "",
        "固定模型取 β=0，零时移还取 d=0。自由时钟允许 β 的正、零、负值，非增模型限制 β≥0。"
        "β 可解释为正速率时钟对流量的敏感性。恒流条件下有 "
        "$\\tau(q)=d/[1+\\beta(q/5-1)]$。动态情况下实际延迟为 s−t，取决于整个配对区间的氧量积分。"
        "T 为潜在一阶响应时间尺度。稳态初态和零初态均为记录前的边界假设，"
        "初态衰减系数由训练炉拟合，实验不把早期目标烟气用作初态标签。",
        "",
        "开环预测只使用氧侧和时间信息。第二轮一步 ARX 接收烟气历史，两轮误差的预测任务和比较基线不同。"
        "本轮动态时钟和氧耗趋势使用目标时刻 Q，且积分流量采用全炉拟合，因此实验为离线辨识。"
        "有效时延同时可能反映反应、运输与采样保持或刷新，同一组拟合参数不能分离这些来源。",
        "",
        "## 十炉折外结果",
        "",
        f'主评分目标从 {cfg["main_grid_s"][0]} s 到记录结束前 {cfg["main_grid_s"][1]} s，'
        f'步长 {cfg["target_stride_s"]} s，仅使用各候选共同支持的原始烟气标签。'
        "外层留一炉，内层仅在外层训练炉间留一炉选择。MAE、RMSE 和负预测比例先逐炉计算再等权汇总，"
        "覆盖率按各炉名义网格算比例后平均。逐炉模型单元依次是 MAE / RMSE / 负预测比例。"
        "MAE 和 RMSE 的单位均为 m³/s。正收益表示误差下降。",
        "",
        *_real_tables(cfg, main, folds, signed),
        f"记录时间趋势下自由时钟较无 q 基线的折外收益分别为 {time_gains}。"
        "替换为氧耗进程趋势后的收益变化表明，吹氧与反应进程的共变会影响模型比较。",
        "",
        "一个模型内的反例是设固定氧量距离 V，使 Q(t)=Q(s)−V。若烟气仅由 Q(t) 的"
        "自由二次多项式描述，代入后多项式仍为 Q(s) 的二次式，任何 V 的影响都可由系数吸收。"
        "这个反例说明单独的多项式进程回归无法确定氧量距离，"
        "进程基线收益也无法确定真实时延是否为零。分离反应进程与时延仍依赖动态事件或独立测量。",
        "",
        f'有效响应时延门槛要求无 q 基线收益至少 {cfg["reliability"]["minimum_no_input_gain"]:.0%}，'
        f'改善炉占比至少 {cfg["reliability"]["minimum_improved_fraction"]:.0%}，'
        "同时通过方向、训练近优剖面和双气体控制门槛。"
        f'递减关系另要求自由时钟较固定模型收益至少 {cfg["reliability"]["minimum_fixed_gain"]:.0%}，'
        "并满足自由 β 方向与候选流量覆盖要求。",
        "",
        *decisions,
        "![折外误差与高流炉](report_oof_mae.png)",
        "",
        "![逐炉逐气体评分区间内的原始标签和开环预测](report_oof_series.png)",
        "",
        *_profile_tables(main, folds, td, curves, cfg),
        "## 初态、早段及剔炉敏感性",
        "",
        "初态变化使用主网格，收益对照相同初态的固定模型。"
        f'早段网格从 {cfg["early_grid_s"][0]} s 开始，d 上限为 {cfg["early_max_delay_s"]} s。'
        "剔炉分别重跑，用该子集的固定模型和无 q 模型作对照。"
        "表中保留每行分母，早段和剔炉使用开发阶段产物，确认阶段复现主折。"
        "评分区间的变化与留出炉构成的变化均影响误差，不能从敏感性比较宣称全程预测。",
        "",
    ]
    for variant in dict.fromkeys(r["variant"] for r in sensitivities):
        shown = [r for r in sensitivities if r["variant"] == variant]
        lines.extend([f"### {variant}", ""])
        lines.extend(_table(
            ("气体", "趋势", "模型", "有效 / 尝试炉", "MAE", "RMSE", "覆盖率", "较无 q", "较匹配固定"),
            [(r["gas"], r["nuisance"], LABELS.get(r["family"], r["family"]), f'{r["scored"]}/{r["attempted"]}',
              _fmt(r["mae"]), _fmt(r["rmse"]), _pct(r["coverage"]), _pct(r["gain_vs_baseline"]),
              _pct(r["gain_vs_fixed"])) for r in shown],
        ))
    lines.extend([
        "![初态、早段与剔炉敏感性](report_sensitivity.png)",
        "",
        "以下输入事件与 **烟气目标** 名义评分窗比较。时钟可能使用更早的氧输入，"
        "因此目标窗外的事件仍可能影响某些内部状态。图件只显示评分过的烟气样本。",
        "",
        *_table(("炉次", "输入事件 (s)", "目标网格", "名义区间 (s)", "实际目标首末 (s)", "最近目标 (s)", "事件恰为评分点", "炉状态"),
                [(r["heat_id"], f'{r["time_s"]:g}', w["driver"],
                  f'{w["nominal_start_s"]:g}–{w["nominal_end_s"]:g}',
                   "–".join(f"{t:g}" for t in (w["actual_scored_bounds_s"] or [])) or "—",
                  _fmt(w["nearest_actual_scored_target_s"], 1),
                  "是" if w["event_is_actual_scored_target"] else "否", w["status"])
                 for r in coverage for w in r["target_windows"]]),
        *_control_tables(cfg, controls, summaries),
        "## 独立复现与第三问接口",
        "",
        f'独立审计复核 {audit["raw_label_rows"]:,} 行主预测、'
        f'{audit["clock_rows"]:,} 行输入时钟、'
        f'{audit["inner_validation_rows"]:,} 条内层验证和 {audit["profile_rows"]:,} 条训练剖面。'
        "审计比对了原始气体标签、共有网格、积分时钟、独立插值得到的 q(t)、"
        "潜在状态与系数重组、逐模型分数、留出炉隔离和训练近优集合。"
        "开发、确认与验证主折记录一致，官方更正哈希及冻结源码已核对。"
        "详见 [独立审计清单](report_audit.json)。",
        "",
        "新分支的实时流量和有效时延接口均为空。整炉重建用到预测时刻以后的氧观测，"
        "时钟方程和氧耗趋势直接依赖目标时刻氧量。候选时延和初态设定仅随离线实验报告。"
        "见 [第三问接口](report_q3_interface.json)。",
        "",
        "## 复现",
        "",
        "```powershell",
        ".venv/Scripts/python.exe -m B.q2.openloop_experiment --phase development",
        ".venv/Scripts/python.exe -m B.q2.openloop_experiment --phase confirmation",
        ".venv/Scripts/python.exe -m B.q2.openloop_experiment --phase verify",
        ".venv/Scripts/python.exe -m B.q2.input_evidence_report",
        ".venv/Scripts/python.exe -m B.q2.openloop_report",
        ".venv/Scripts/python.exe -m pytest B/q1/tests B/q2/tests -q",
        "```",
        "",
        "实验限制包括同一十炉多轮再分析、短炉高流覆盖与炉次/阶段混杂、"
        "真实设备缺少时钟与运输标定、初态和冻结搜索网格限制。"
        "全部候选和训练剖面的逐行记录留在输出目录，附 [报告来源清单](report_manifest.json)。",
        "",
    ])
    return "\n".join(lines)


def main():
    cfg = read_config(CONFIG_PATH)
    summaries = {"开发": read_config(DEV / "summary.json"), "确认": read_config(CONF / "summary.json")}
    folds = read_config(CONF / "real_main_folds.json")
    signed = read_config(CONF / "real_signed_folds.json")
    predictions = _read_csv(RAW / "real_main_predictions.csv")
    profiles = _read_csv(RAW / "real_main_profiles.csv")
    audit = audit_outputs(cfg, folds, predictions, profiles)
    main_rows = _aggregates(folds, cfg["nuisances"], FAMILIES)
    sensitivity = _sensitivity(cfg, folds)
    controls = _controls(CONF / "synthetic_acceptance.csv")
    curves = _curves(cfg, summaries["确认"]["real"])
    coverage = _coverage(cfg, folds, predictions)
    _plot_mae(main_rows)
    td = _plot_td(profiles, min(row["heat_id"] for row in folds))
    _plot_curves(curves, main_rows)
    _plot_controls(controls)
    _plot_sensitivity(sensitivity)
    _plot_predictions(predictions)
    csv_write(REPORT / "report_steady_values.csv", curves)
    csv_write(REPORT / "report_model_summary.csv", main_rows)
    csv_write(REPORT / "report_sensitivity.csv", sensitivity)
    csv_write(REPORT / "report_control_summary.csv", controls)
    write_json(REPORT / "report_audit.json", audit)
    write_json(REPORT / "report_q3_interface.json", {
        "mode": "offline_openloop_reanalysis",
        "flow": None, "dynamic_history": None, "effective_delay_function": None, "physical_delay": None,
        "reason": "Full-heat oxygen reconstruction and evaluation-time oxygen are unavailable at prediction time.",
        "initial_state": "Training coefficient uses steady or zero pre-record flow assumptions.",
    })
    write_json(REPORT_OUTPUT / "report_target_window_coverage.json", coverage)
    report = _main_report(cfg, summaries, main_rows, folds, signed, sensitivity, curves, controls, coverage, audit, td)
    report = relocated_markdown(report, "B/reports/q2/openloop/review.md", REPORT / "review.md")
    (REPORT / "review.md").write_text(report, encoding="utf-8")
    artifacts = sorted([*REPORT.glob("report_*.csv"), *REPORT.glob("report_*.png"), REPORT / "review.md",
                        REPORT / "report_audit.json", REPORT / "report_q3_interface.json"])
    write_json(REPORT / "report_manifest.json", {
        "model_source_sha256": audit["model_freeze_code_sha256"],
        "render_source_sha256": audit["render_source_sha256"],
        "input_sha256": audit["official_input_sha256"],
        "artifacts_sha256": {p.relative_to(ROOT).as_posix(): hash_file(p) for p in artifacts},
        "phase_summaries_sha256": {p.relative_to(ROOT).as_posix(): hash_file(p)
                                   for p in (DEV / "summary.json", CONF / "summary.json")},
    })


if __name__ == "__main__":
    main()
