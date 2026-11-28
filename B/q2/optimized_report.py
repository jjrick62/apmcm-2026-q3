"""Render and independently audit the frozen Q2 optimization results.

This module never refits the main models or changes frozen selections. Its only
new fits are the predeclared early-window fixed-delay sensitivity. Renderer
hashes are stored separately and do not enter the frozen model manifest.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import detrend
from scipy.stats import spearmanr

from B.q1.io import ROOT, hash_file, load_heat
from B.report_layout import relocated_markdown
from .common import csv_write, write_json
from .dynamic import prepare_common_targets
from .optimized import frozen_hashes, nested_evaluate, prepare_real
from .robust import robust_signals

OUT = ROOT / "B/output/q2_optimized"
FIG = OUT / "figures"
REPORT = ROOT / "B/reports/q2/dynamic"
COMMAND = ".venv/Scripts/python.exe -m B.q2.optimized_report"
FAMILIES = ("history_only", "history_trend", "zero", "fixed", "linear", "nonincreasing")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    import csv
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def maybe_float(value):
    return float(value) if value not in (None, "") else None


def official_paths():
    # Excel lock files (~$...) are not official attachments and are never read.
    paths = sorted((ROOT / "B/Data").glob("Attachment *.xlsb"))
    assert len(paths) == 10
    return paths


def source_heats():
    return [load_heat(path, {"sample_interval_s": 0.5}, ROOT / "B/output/q1/raw")
            for path in official_paths()]


def source_input_hashes():
    return {path.stem.split("Heat No. ")[1]: hash_file(path) for path in official_paths()}


def independent_audit():
    development = read_json(REPORT / "optimization_development.json")
    confirmation = read_json(REPORT / "optimization_confirmation.json")
    verification = read_json(REPORT / "optimization_verification.json")
    assert development["manifest"]["code_sha256"] == frozen_hashes()
    assert confirmation["manifest"]["code_sha256"] == frozen_hashes()
    current_inputs = source_input_hashes()
    assert development["manifest"]["inputs"] == current_inputs == confirmation["manifest"]["inputs"]
    first_round = read_json(OUT.parent / "q2/run.json")
    assert first_round["manifest"]["inputs"] == current_inputs
    assert verification["all_passed"] and confirmation["development_folds_reproduced"]
    dev_models = read_json(REPORT / "optimization_fold_models_development.json")
    conf_models = read_json(REPORT / "optimization_fold_models_confirmation.json")
    assert dev_models == conf_models

    all_heats = {heat.heat_id: heat for heat in source_heats()}
    metadata = {heat_id: read_json(OUT / f"processed/{heat_id}_metadata.json")
                for heat_id in all_heats}
    prediction_count = 0
    target_group_count = 0
    max_label_error = 0.0
    max_prediction_error = 0.0
    max_clock_error = 0.0
    per_heat = []
    for phase, models in (("development", dev_models), ("confirmation", conf_models)):
        predictions = read_csv(OUT / f"{phase}_predictions.csv")
        score_rows = read_csv(REPORT / f"optimization_scores_{phase}.csv")
        model_map = {(m["held_out_heat_id"], m["gas"], m["family"]): m for m in models}
        score_map = {(r["heat_id"], r["gas"], r["family"]): r for r in score_rows}
        groups = defaultdict(list)
        for row in predictions:
            heat_id, gas, family = row["held_out_heat_id"], row["gas"], row["family"]
            groups[(heat_id, gas)].append(row)
            fit = model_map[(heat_id, gas, family)]
            beta = np.asarray(fit["coefficients"], dtype=float)
            s = float(row["target_s_s"])
            t = float(row["input_t_s"]) if row["input_t_s"] else np.nan
            heat = all_heats[heat_id]
            target_index = int(np.searchsorted(heat.time_s, s))
            history_index = int(np.searchsorted(heat.time_s, s-5))
            assert heat.time_s[target_index] == s and heat.time_s[history_index] == s-5
            raw_y = float(heat.process[target_index, 1 if gas == "CO2" else 2])
            history = float(heat.process[history_index, 1 if gas == "CO2" else 2])
            max_label_error = max(max_label_error, abs(raw_y-float(row["raw_label_m3_s"])))
            u = s/600
            if family == "history_only":
                recomputed = beta[0]+beta[1]*history
            elif family == "history_trend":
                recomputed = beta[0]+beta[1]*history+beta[2]*u+beta[3]*u*u
            else:
                assert np.isfinite(t)
                info = metadata[heat_id]
                knots = np.asarray(info["knots_s"], dtype=float)
                coefficients = np.asarray(info["coefficients_m3_s"], dtype=float)
                assert knots[0] <= t <= knots[-1]
                q = float(np.interp(t, knots, coefficients))
                candidate = fit["selected_candidate"]
                lag = candidate["center_s"] if candidate["kind"] == "fixed" else (
                    candidate["center_s"]+candidate["slope"]*(q-5))
                max_clock_error = max(max_clock_error, abs(s-t-lag),
                                      abs(q-float(row["q_m3_s"])),
                                      abs(lag-float(row["model_delay_s"])))
                recomputed = beta[0]+beta[1]*history+beta[2]*u+beta[3]*u*u+beta[4]*q
            max_prediction_error = max(max_prediction_error,
                                       abs(recomputed-float(row["prediction_m3_s"])))
            prediction_count += 1
        for (heat_id, gas), rows in groups.items():
            target_group_count += 1
            target_sets = []
            for family in FAMILIES:
                selected = [r for r in rows if r["family"] == family]
                target_sets.append(np.array([float(r["target_s_s"]) for r in selected]))
                assert len(selected) == len(target_sets[0])
                assert np.array_equal(target_sets[-1], target_sets[0])
                errors = np.array([float(r["prediction_m3_s"])-float(r["raw_label_m3_s"])
                                   for r in selected])
                score = score_map[(heat_id, gas, family)]
                mae = float(np.mean(np.abs(errors)))
                rmse = float(np.sqrt(np.mean(errors**2)))
                assert abs(mae-float(score["mae"])) < 1e-10
                assert abs(rmse-float(score["rmse"])) < 1e-10
                per_heat.append({"phase": phase, "heat_id": heat_id, "gas": gas,
                                 "family": family, "n": len(errors), "mae": mae, "rmse": rmse})
        for fit in models:
            assert fit["held_out_heat_id"] not in fit["train_heat_ids"]
        inner = read_csv(OUT / f"{phase}_selection_scores.csv")
        for row in inner:
            assert row["held_out_heat_id"] not in row["train_heat_ids"].split(";")
            assert row["validation_heat_id"] not in row["train_heat_ids"].split(";")

    assert max_label_error < 1e-10 and max_prediction_error < 1e-8 and max_clock_error < 1e-8
    historical = set()
    for filename, key in (("development_protocol.json", "development_positions"),
                          ("confirmation.json", "confirmation_positions")):
        historical.update(tuple(x) for x in read_json(REPORT.parent / "baseline" / filename)[key])
    dev_masks = {tuple(x[:3]) for x in read_json(OUT / "development_reconstruction_positions.json")}
    conf_masks = {tuple(x[:3]) for x in read_json(OUT / "confirmation_reconstruction_positions.json")}
    assert not (dev_masks & conf_masks) and not (dev_masks & historical) and not (conf_masks & historical)
    q3 = read_json(OUT / "q3_interface.json")
    assert q3["flow"] is None and q3["dynamic_history"] is None and q3["effective_delay_function"] is None
    result = {
        "command": COMMAND,
        "renderer_sha256": hash_file(ROOT / "B/q2/optimized_report.py"),
        "frozen_model_hashes_match": True, "current_and_first_round_input_hashes_match": True,
        "confirmation_development_fold_models_identical": True,
        "prediction_rows_recomputed": prediction_count, "common_target_groups": target_group_count,
        "per_heat_family_metrics_recomputed": len(per_heat),
        "inner_selection_rows_checked": sum(len(read_csv(OUT / f"{phase}_selection_scores.csv"))
                                             for phase in ("development", "confirmation")),
        "development_mask_count": len(dev_masks), "confirmation_mask_count": len(conf_masks),
        "historical_mask_count": len(historical), "mask_intersections": 0,
        "max_raw_label_abs_error": max_label_error,
        "max_prediction_abs_error": max_prediction_error, "max_clock_q_lag_abs_error": max_clock_error,
        "q3_interface_explicitly_null": True, "all_passed": True,
        "per_heat_metrics": per_heat,
    }
    write_json(REPORT / "optimization_independent_audit.json", result)
    return result


def early_window(prepared, cfg):
    early_cfg = dict(cfg, affine_centers_s=[], affine_slopes_s_per_m3_s=[],
                     fixed_delays_s=list(range(0, 61, 10)), delay_bounds_s=[0, 60],
                     target_start_s=80, target_end_guard_s=32, target_stride_s=2)
    scores, models, predictions, selections = [], [], [], []
    keep = {"history_only", "history_trend", "zero", "fixed"}
    for gas_index, gas in enumerate(("CO2", "CO")):
        items = []
        for item in prepared:
            data = prepare_common_targets(item["processed"], early_cfg)[gas_index]
            items.append({"heat_id": item["heat"].heat_id, "data": data})
        nested = nested_evaluate(items, early_cfg, detailed=True)
        for row in nested["scores"]:
            if row["family"] in keep:
                row["boundary_0_or_60_s"] = row.get("center_s") in (0.0, 60.0, "0", "60")
                row["scope"] = "predeclared early-window sensitivity; no new gate or retuning"
                scores.append(row)
        models.extend(nested["fold_models"])
        predictions.extend(row for row in nested["predictions"] if row["family"] in keep)
        selections.extend(nested["selection_scores"])
    csv_write(OUT / "early_window_scores.csv", scores)
    write_json(OUT / "early_window_models.json", models)
    csv_write(OUT / "early_window_predictions.csv", predictions)
    csv_write(OUT / "early_window_selection_scores.csv", selections)
    compact = [{"heat_id": r["heat_id"], "gas": r["gas"], "family": r["family"],
                "candidate_id": r.get("candidate_id"), "status": r["status"],
                "coverage": r["coverage"], "mae": r.get("mae"), "rmse": r.get("rmse"),
                "boundary_0_or_60_s": r["boundary_0_or_60_s"]} for r in scores]
    csv_write(REPORT / "optimization_early_window.csv", compact)
    summary = []
    for gas in ("CO2", "CO"):
        for family in ("history_only", "history_trend", "zero", "fixed"):
            selected = [r for r in scores if r["gas"] == gas and r["family"] == family]
            valid = [r for r in selected if r["status"] == "scored"]
            summary.append({"gas": gas, "family": family, "valid_heats": len(valid),
                            "mae": float(np.mean([float(r["mae"]) for r in valid])) if valid else None,
                            "rmse": float(np.sqrt(np.mean([float(r["rmse"])**2 for r in valid]))) if valid else None,
                            "mean_coverage": float(np.mean([float(r["coverage"]) for r in selected]))})
    write_json(REPORT / "optimization_early_window.json", {
        "protocol": {"fixed_delays_s": early_cfg["fixed_delays_s"], "delay_bounds_s": [0, 60],
                     "target_start_s": 80, "target_end_guard_s": 32, "target_stride_s": 2,
                     "affine_grids": "empty", "purpose": "test exclusion of early excitation by main 152s grid"},
        "scores": summary, "new_gate_claim": False, "main_results_changed": False})
    return scores, summary


def correlation(x, y, method="spearman"):
    x, y = np.asarray(x), np.asarray(y)
    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() < 3 or np.ptp(x[good]) < 1e-12 or np.ptp(y[good]) < 1e-12:
        return None
    if method == "pearson":
        return float(np.corrcoef(x[good], y[good])[0, 1])
    value = spearmanr(x[good], y[good]).statistic
    return float(value) if np.isfinite(value) else None


def relationship_metrics(prepared):
    rows = []
    pooled = defaultdict(lambda: [[], [], [], [], [], []])
    for item in prepared:
        heat, p = item["heat"], item["processed"]
        t = p["time_s"]
        fitted_q = p["signals"][0](t)
        dq = fitted_q-fitted_q[0]
        h = 16
        for k, gas in enumerate(("CO2", "CO"), start=1):
            g = p["clean_observations"][:, k]
            e = p["signals"][k].integral(t)
            de = np.r_[np.full(h, np.nan), e[h:]-e[:-h]]
            dd = np.r_[np.full(h, np.nan), dq[h:]-dq[:-h]]
            detrended_q = detrend(p["flow"]) if np.std(p["flow"]) > 1e-12 else np.full(len(t), np.nan)
            for stage, mask in (("all", np.ones(len(t), bool)),
                                ("early", t/t[-1] < 1/3),
                                ("middle", (t/t[-1] >= 1/3) & (t/t[-1] < 2/3)),
                                ("late", t/t[-1] >= 2/3)):
                row = {"heat_id": heat.heat_id, "gas": gas, "stage": stage,
                       "rho_deltaQ_rate": correlation(dq[mask], g[mask]),
                       "rho_deltaQ_emission": correlation(dq[mask], e[mask]),
                       "rho_8s_deltaQ_deltaE": correlation(dd[h:][mask[h:]], de[h:][mask[h:]]),
                       "detrended_q_rate_pearson": correlation(detrended_q[mask], g[mask], "pearson"),
                       "interpretation": "record-time thirds, not physical stages; cumulative correlation is not causation"}
                rows.append(row)
                if not np.all(p["raw"][:, k] == 0):
                    for target, values in zip(pooled[(gas, stage)], (dq, g, e, dd, de, detrended_q)):
                        target.extend(np.asarray(values)[mask].tolist())
    for (gas, stage), values in pooled.items():
        dq, g, e, dd, de, detrended_q = values
        rows.append({"heat_id": "ALL_NONZERO_HEATS", "gas": gas, "stage": stage,
                     "rho_deltaQ_rate": correlation(dq, g),
                     "rho_deltaQ_emission": correlation(dq, e),
                     "rho_8s_deltaQ_deltaE": correlation(dd[h:], de[h:]),
                     "detrended_q_rate_pearson": correlation(detrended_q, g, "pearson"),
                     "interpretation": "descriptive pooled nonzero-heat relationship; no causal or stage claim"})
    csv_write(REPORT / "optimization_relationships.csv", rows)
    return rows


def save_figure(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def heat_figures(prepared):
    flow_rows = []
    for item in prepared:
        heat, p = item["heat"], item["processed"]
        t = p["time_s"]
        model = p["signals"][0]
        fitted = model(t)
        emissions = [p["signals"][k].integral(t) for k in (1, 2)]
        pchip_q = PchipInterpolator(t, p["clean_observations"][:, 0], extrapolate=False)(t, 1)
        flow_rows.append({"heat_id": heat.heat_id,
                          "integral_q_p50": float(np.percentile(p["flow"], 50)),
                          "integral_q_p99": float(np.percentile(p["flow"], 99)),
                          "pchip_raw_Q_derivative_p50": float(np.percentile(pchip_q, 50)),
                          "pchip_raw_Q_derivative_p99": float(np.percentile(pchip_q, 99)),
                          "Q_residual_rmse_m3": float(np.sqrt(np.mean(model.residuals**2))),
                          "Q_residual_max_abs_m3": float(np.max(np.abs(model.residuals))),
                          "note": "PCHIP raw-Q derivative is comparison only, not true flow"})
        fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True)
        axes[0, 0].plot(t, p["flow"], color="navy", lw=1.2, label="Integral-fit q (offline)")
        axes[0, 0].set_ylabel("Oxygen flow (m3/s)")
        axes[0, 1].plot(t, p["raw"][:, 0], ".", ms=1.5, color="0.55", label="Original Q observations")
        axes[0, 1].plot(t, fitted, color="darkred", lw=1.1, label="Fitted cumulative Q")
        axes[0, 1].set_ylabel("Cumulative oxygen (m3)")
        for ax, k, name, color in ((axes[1, 0], 1, "CO2", "teal"), (axes[1, 1], 2, "CO", "darkorange")):
            ax.plot(t, p["clean_observations"][:, k], color=color, lw=1.0,
                    label=("All-zero source: unverified" if np.all(p["raw"][:, k] == 0) else "Cleaned observations"))
            ax.set_ylabel(f"{name} flow (m3/s)")
        for ax, e, name, color in ((axes[2, 0], emissions[0], "CO2", "teal"),
                                   (axes[2, 1], emissions[1], "CO", "darkorange")):
            ax.plot(t, e, color=color, lw=1.1,
                    label=("Formal integral; physical zero unverified" if np.all(e == 0) else "Analytic gas integral"))
            ax.set_ylabel(f"Integrated {name} (m3)")
            ax.set_xlabel("Record time (s)")
        for ax in axes.ravel():
            ax.legend(loc="best", fontsize=8)
            ax.grid(alpha=0.2)
        fig.suptitle(f"Heat {heat.heat_id}: offline oxygen/gas reconstruction")
        save_figure(fig, FIG / f"{heat.heat_id}_six_panels.png")

        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        dq = fitted-fitted[0]
        for ax, y, name, unit in ((axes[0, 0], p["clean_observations"][:, 1], "CO2 rate", "m3/s"),
                                  (axes[0, 1], p["clean_observations"][:, 2], "CO rate", "m3/s"),
                                  (axes[1, 0], emissions[0], "Integrated CO2", "m3"),
                                  (axes[1, 1], emissions[1], "Integrated CO", "m3")):
            points = ax.scatter(dq, y, c=t, s=5, cmap="viridis", alpha=0.75)
            ax.set_xlabel("Delta cumulative oxygen (m3)")
            ax.set_ylabel(f"{name} ({unit})")
            ax.grid(alpha=0.2)
            fig.colorbar(points, ax=ax, label="Record time (s)")
        fig.suptitle(f"Heat {heat.heat_id}: oxygen-gas relationships (descriptive)")
        save_figure(fig, FIG / f"{heat.heat_id}_relationships.png")
    csv_write(REPORT / "optimization_real_flow_definitions.csv", flow_rows)
    return flow_rows


def overview_figure(prepared):
    fig, axes = plt.subplots(len(prepared), 3, figsize=(14, 20), sharex=False)
    for row, item in enumerate(prepared):
        p = item["processed"]
        t = p["time_s"]
        for col, (values, label, color) in enumerate(((p["flow"], "q (m3/s)", "navy"),
                                                     (p["clean_observations"][:, 1], "CO2 (m3/s)", "teal"),
                                                     (p["clean_observations"][:, 2], "CO (m3/s)", "darkorange"))):
            ax = axes[row, col]
            ax.plot(t, values, lw=0.7, color=color)
            ax.set_ylabel(f"{item['heat'].heat_id}\n{label}", fontsize=8)
            ax.grid(alpha=0.15)
            if row == len(prepared)-1:
                ax.set_xlabel("Record time (s)")
    fig.suptitle("All ten heats: offline flow and observed gas channels")
    save_figure(fig, REPORT / "optimization_overview.png")


def flow_figure(flow_rows):
    labels = [r["heat_id"] for r in flow_rows]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    width = 0.36
    axes[0].bar(x-width/2, [r["integral_q_p99"] for r in flow_rows], width, label="Integral-fit q p99")
    axes[0].bar(x+width/2, [r["pchip_raw_Q_derivative_p99"] for r in flow_rows], width,
                label="PCHIP raw-Q derivative p99 (comparison)")
    axes[0].set_ylabel("Flow (m3/s)")
    axes[0].legend()
    axes[1].bar(x, [r["Q_residual_max_abs_m3"] for r in flow_rows], color="darkred")
    axes[1].set_ylabel("Max |raw clean Q - fitted Q| (m3)")
    axes[1].set_xticks(x, labels, rotation=45)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Real flow definitions and cumulative-fit residuals")
    save_figure(fig, REPORT / "optimization_flow_definitions.png")


def oof_figure(summary):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, gas in zip(axes, ("CO2", "CO")):
        rows = [r for r in summary["families"] if r["gas"] == gas and r["family"] in FAMILIES]
        values = [r["equal_heat_mae"] for r in rows]
        bars = ax.bar(range(len(rows)), values, color=plt.cm.Set2(np.arange(len(rows))))
        ax.set_xticks(range(len(rows)), [r["family"] for r in rows], rotation=35, ha="right")
        ax.set_ylabel("Equal-heat OOF MAE (m3/s)")
        ax.set_title(f"{gas}; n={rows[0]['valid_heats']} effective heats")
        for bar, row in zip(bars, rows):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(), f"n={row['valid_heats']}",
                    ha="center", va="bottom", fontsize=8)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Frozen main comparison: identical targets within each heat/gas")
    save_figure(fig, REPORT / "optimization_oof_mae.png")


def profile_figure():
    rows = read_csv(REPORT / "optimization_profiles_confirmation.csv")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for col, gas in enumerate(("CO2", "CO")):
        gas_rows = [r for r in rows if r["gas"] == gas]
        fixed = [r for r in gas_rows if r["family"] == "fixed"]
        best = min(float(r["equal_heat_loss"]) for r in gas_rows)
        axes[0, col].plot([float(r["center_s"]) for r in fixed],
                          [float(r["equal_heat_loss"]) for r in fixed], "o-", label="Fixed delays")
        affine = [r for r in gas_rows if r["family"] == "linear" and r["slope"] not in ("0.0", "0")]
        axes[0, col].scatter([float(r["center_s"]) for r in affine],
                             [float(r["equal_heat_loss"]) for r in affine],
                             c=[float(r["slope"]) for r in affine], cmap="coolwarm", s=35,
                             label="Affine center; color=slope")
        axes[0, col].axhline(best*1.01, color="black", ls="--", lw=1, label="1% near-optimal threshold")
        axes[0, col].set(xlabel="Nominal delay/center (s)", ylabel="Full-data equal-heat loss",
                         title=f"{gas}: descriptive delay profile")
        axes[0, col].legend(fontsize=8)
        near = [r for r in gas_rows if r["near_optimal_1pct"] == "True"
                and all(maybe_float(r[k]) is not None for k in ("center_s", "time_constant_s", "a"))]
        axes[1, col].scatter([float(r["center_s"]) for r in near],
                             [float(r["time_constant_s"]) for r in near],
                             c=[float(r["a"]) for r in near], cmap="viridis", s=45)
        axes[1, col].set(xlabel="Near-optimal nominal delay/center (s)",
                         ylabel="Fitted AR time constant (s)",
                         title=f"{gas}: delay / AR confounding (not CI)")
    for ax in axes.ravel():
        ax.grid(alpha=0.2)
    save_figure(fig, REPORT / "optimization_delay_profiles.png")


def flow_group_figure():
    groups = read_csv(REPORT / "optimization_flow_groups_confirmation.csv")
    profiles = read_csv(REPORT / "optimization_profiles_confirmation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, gas in zip(axes, ("CO2", "CO")):
        selected = [r for r in groups if r["gas"] == gas and r["scope"] == "full_data_descriptive"]
        x = np.array([(float(r["q_support_min_m3_s"])+float(r["q_support_max_m3_s"]))/2 for r in selected])
        y = np.array([float(r["model_delay_s"]) for r in selected])
        low = np.array([float(r["model_delay_min_s"]) for r in selected])
        high = np.array([float(r["model_delay_max_s"]) for r in selected])
        ax.errorbar(x, y, yerr=[y-low, high-y], fmt="o", capsize=5, label="Conditional group median/range")
        near = [r for r in profiles if r["gas"] == gas and r["family"] == "linear" and r["near_optimal_1pct"] == "True"]
        qmin, qmax = min(float(r["q_support_min_m3_s"]) for r in selected), max(float(r["q_support_max_m3_s"]) for r in selected)
        q = np.linspace(qmin, qmax, 100)
        curves = []
        for r in near:
            center, slope = float(r["center_s"]), float(r["slope"])
            curves.append(center+slope*(q-5))
        if curves:
            ax.fill_between(q, np.min(curves, axis=0), np.max(curves, axis=0), alpha=0.18,
                            label="1% near-optimal envelope (NOT CI)")
        ax.set(xlabel="Supported oxygen flow (m3/s)", ylabel="Conditional model delay (s)",
               title=f"{gas}: no physical delay estimate")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    save_figure(fig, REPORT / "optimization_flow_groups.png")


def controlled_figure():
    detectors = read_csv(REPORT / "optimization_detectors_confirmation.csv")
    synthetic = read_csv(REPORT / "optimization_synthetic_confirmation.csv")
    masks = read_csv(REPORT / "optimization_reconstruction_confirmation.csv")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    kinds = sorted({r["kind"] for r in detectors})
    for method, offset in (("legacy", -0.18), ("short_block", 0.18)):
        recall, fp = [], []
        for kind in kinds:
            selected = [r for r in detectors if r["kind"] == kind and r["method"] == method]
            tp = sum(int(r["tp"]) for r in selected)
            truth = sum(int(r["truth_n"]) for r in selected)
            recall.append(tp/truth if truth else np.nan)
            fp.append(sum(int(r["fp"]) for r in selected))
        axes[0].bar(np.arange(len(kinds))+offset, recall, 0.36, label=f"{method}; FP={sum(fp)}")
    axes[0].set_xticks(range(len(kinds)), kinds, rotation=55, ha="right")
    axes[0].set_ylabel("Controlled recall")
    axes[0].legend(fontsize=8)
    scenarios = sorted({r["scenario"] for r in synthetic})
    rates = [np.mean([r["accepted"] == "True" for r in synthetic if r["scenario"] == scenario]) for scenario in scenarios]
    colors = ["darkred" if scenario in {"independent", "shared_trend", "leading_response", "stage_confounding", "all_zero"} else "teal" for scenario in scenarios]
    axes[1].bar(range(len(scenarios)), rates, color=colors)
    axes[1].set_xticks(range(len(scenarios)), scenarios, rotation=55, ha="right")
    axes[1].set_ylabel("Acceptance rate")
    for method in ("linear", "PCHIP"):
        selected = [r for r in masks if r["method"] == method]
        axes[2].bar(method, np.mean([float(r["coverage"]) for r in selected]), alpha=0.75)
    axes[2].set_ylabel("Mask reconstruction coverage")
    axes[2].set_ylim(0, 1.05)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Controlled detection, signed synthetic acceptance and mask coverage")
    save_figure(fig, REPORT / "optimization_controlled_validation.png")


def summarize_flow_errors():
    rows = read_csv(REPORT / "optimization_flow_confirmation.csv")
    summary = []
    for scenario in ("fixed_delay", "repeated_readings"):
        for method in sorted({r["method"] for r in rows}):
            selected = [r for r in rows if r["scenario"] == scenario and r["method"] == method]
            summary.append({"scenario": "clean_Q" if scenario == "fixed_delay" else "held_quantized_Q",
                            "method": method, "n": len(selected),
                            "rmse_m3_s": float(np.mean([float(r["rmse_m3_s"]) for r in selected])),
                            "mae_m3_s": float(np.mean([float(r["mae_m3_s"]) for r in selected]))})
    csv_write(REPORT / "optimization_flow_error_summary.csv", summary)
    return summary


def aggregate_fixed():
    rows = read_csv(REPORT / "optimization_fixed_only_sensitivity.csv")
    result = []
    for gas in ("CO2", "CO"):
        for family in ("history_only", "history_trend", "zero", "fixed"):
            selected = [r for r in rows if r["gas"] == gas and r["family"] == family]
            valid = [r for r in selected if r["status"] == "scored"]
            result.append({"gas": gas, "family": family, "valid_heats": len(valid),
                           "mae": float(np.mean([float(r["mae"]) for r in valid])) if valid else None,
                           "rmse": float(np.sqrt(np.mean([float(r["rmse"])**2 for r in valid]))) if valid else None})
    return rows, result


def fmt(value, digits=4):
    return "—" if value is None else f"{float(value):.{digits}f}"


def markdown_report(prepared, audit, early_scores, early_summary):
    summary = read_json(REPORT / "optimization_summary_confirmation.json")
    fixed_rows, fixed_summary = aggregate_fixed()
    flow_errors = summarize_flow_errors()
    groups = [r for r in read_csv(REPORT / "optimization_flow_groups_confirmation.csv")
              if r["scope"] == "full_data_descriptive"]
    synthetic = read_csv(REPORT / "optimization_synthetic_confirmation.csv")
    detectors = read_csv(REPORT / "optimization_detectors_confirmation.csv")
    masks = read_csv(REPORT / "optimization_reconstruction_confirmation.csv")
    main_rows = read_csv(REPORT / "optimization_scores_confirmation.csv")
    repairs = sum(len(read_json(OUT / f"processed/{item['heat'].heat_id}_metadata.json")["repairs"])
                  for item in prepared)
    main_valid = max(r["valid_heats"] for r in summary["families"])
    fixed_valid = max(r["valid_heats"] for r in fixed_summary)
    exclusions = sorted({(r["heat_id"], r["status"]) for r in main_rows
                         if r["family"] == "fixed" and r["status"] != "scored"})
    exclusion_text = ("；".join(f"{heat}={status}" for heat, status in exclusions)
                      if exclusions else "无")
    lines = [
        "# 第二问第二轮优化：烟气重建、动态响应与条件时延",
        "",
        "## 1. 结论先行",
        "",
        "**不同氧枪流量下的可靠物理/有效响应时延仍未获得支持，本题这一项要求仍有明确缺口。** 固定、流量仿射和非增约束模型在当前留一炉比较中没有显示流量依赖收益；条件模型输出的 0/120 s 边界或近优集合都不是实测运输时延。",
        "",
        f"主共同支撑有 {main_valid} 个有效炉，未计分状态为 {exclusion_text}。固定时延补充覆盖 {fixed_valid} 个有效炉，早窗补充覆盖 {max(r['valid_heats'] for r in early_summary)} 个有效炉。真实数据实际确认修复 {repairs} 点；这不等于证明真实异常不存在。",
        "",
        f"独立渲染审计重算 {audit['prediction_rows_recomputed']} 行预测、{audit['common_target_groups']} 个共同目标组，原始标签、物理时钟、预测、逐炉指标、ID 隔离和遮盖排除均通过。开发 3201–3205 与最终确认 4301–4305 的负对照接受均为 0/25，接受正对照均为 25/30 且接受者误差均不超过 10 s；这些是经验压力测试，不是正式 p 值或外部独立验证。",
        "",
        "## 2. 题目要求覆盖与边界",
        "",
        "| 要求 | 本轮交付 | 状态/限制 |",
        "| --- | --- | --- |",
        "| 异常处理与连续重构 | 短块判据、可追溯掩膜、非负连续积分流量、十炉烟气模型 | 已完成数值交付；真实异常无真值 |",
        "| 六类曲线 | 每炉 q、Q、CO₂、CO、累计 CO₂、累计 CO 图 | 十炉齐全；排放积分以记录起点为零点 |",
        "| 氧耗与烟气关系 | 四关系图、全程/时间三等分、增量和去趋势相关 | 共同趋势不证明因果，三等分不是物理阶段 |",
        "| 不同流量时延 | 固定/仿射/非增条件模型、方向否决、流量分组和敏感性 | **可靠有效响应及运输时延未辨识，不能宣称完成科学要求** |",
        "| 第三问接口 | 新输出明确为空 | 全炉 q 与 y(s−5) 都是离线诊断，不能作输入 t 的实时特征 |",
        "",
        "## 3. 方法、单位与时间定义",
        "",
        "累计氧量 Q 与排放积分 E 单位为 m³，氧枪流量 q 和烟气流量为 m³/s，时间为 s。响应测量时刻定义为 s=t+τ(q(t))；负滞后只用于方向诊断。流量是连续非负分段线性帽函数系数的积分拟合，拟合 Q 会偏离未改动的清洁观测，残差单列；原始 Q 的 PCHIP 导数只作对照。动态响应为 y(s)=c+a·y(s−5)+d₁(s/600)+d₂(s/600)²+b·q(t)，a∈[0,0.999]，每炉拟合总权重相同。",
        "",
        "真实运输时延、有效响应时延、仪器采样保持/偏移和预测步长是不同概念。本轮仅评估条件有效响应；没有独立标定，不能把任一模型滞后解释成纯管路运输时间。",
        "",
        "## 4. 留一炉结果与逐炉状态",
        "",
        f"### 主网格（{main_valid} 个有效炉）",
        "",
        "| 气体 | 模型族 | 有效炉 | 炉等权 MAE | 炉等权 RMSE |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for gas in ("CO2", "CO"):
        for r in [r for r in summary["families"] if r["gas"] == gas and r["family"] in FAMILIES]:
            lines.append(f"| {gas} | {r['family']} | {r['valid_heats']} | {fmt(r['equal_heat_mae'])} | {fmt(r['equal_heat_rmse'])} |")
    lines += ["", "流量仿射与非增模型的折外结果在这里与固定模型一致，说明内层未选出有增益的流量变化，**不是对‘流量越大时延越小’的验证**；逐气体符号方向否决数见第 5 节。",
              "", f"### 固定时延补充（{fixed_valid} 个有效炉）", "",
              "| 气体 | 模型族 | 有效炉 | MAE | RMSE |", "| --- | --- | ---: | ---: | ---: |"]
    for r in fixed_summary:
        lines.append(f"| {r['gas']} | {r['family']} | {r['valid_heats']} | {fmt(r['mae'])} | {fmt(r['rmse'])} |")
    lines += ["", "### 预登记早窗敏感性（80 s 起，固定 0–60 s）", "",
              "| 气体 | 模型族 | 有效炉 | MAE | RMSE | 平均覆盖率 |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for r in early_summary:
        lines.append(f"| {r['gas']} | {r['family']} | {r['valid_heats']} | {fmt(r['mae'])} | {fmt(r['rmse'])} | {fmt(r['mean_coverage'], 3)} |")
    lines += ["", "早窗只检查主网格排除初期激励的影响，0/60 s 为搜索边界；不据此重调主模型或增加门控结论。", "",
              "| 炉次 | 主 CO₂ | 主 CO | 固定补充 CO₂ | 固定补充 CO | 早窗 CO₂ | 早窗 CO |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for item in prepared:
        heat_id = item["heat"].heat_id
        def status(rows, gas):
            found = [r for r in rows if r["heat_id"] == heat_id and r["gas"] == gas and r["family"] == "fixed"]
            return found[0]["status"] if found else "—"
        lines.append(f"| {heat_id} | {status(main_rows, 'CO2')} | {status(main_rows, 'CO')} | {status(fixed_rows, 'CO2')} | {status(fixed_rows, 'CO')} | {status(early_scores, 'CO2')} | {status(early_scores, 'CO')} |")
    lines += ["", "## 5. 条件流量时延与证据拒绝", "",
              "下表仅为全数据描述性条件模型；有效时延和物理时延估计均为空。分组范围为训练流量支持，近优包络不是置信区间。", "",
              "| 气体 | 组 | q 支撑范围 (m³/s) | 条件时延中位数 (s) | 条件范围 (s) | 来源炉数 | 有效/物理估计 |", "| --- | ---: | --- | ---: | --- | ---: | --- |"]
    for r in groups:
        lines.append(f"| {r['gas']} | {r['flow_group']} | {fmt(r['q_support_min_m3_s'], 3)}–{fmt(r['q_support_max_m3_s'], 3)} | {fmt(r['model_delay_s'], 2)} | {fmt(r['model_delay_min_s'], 2)}–{fmt(r['model_delay_max_s'], 2)} | {r['source_heat_count']} | null |")
    assessments = [r for r in summary["families"] if r["family"] == "effective_response_assessment"]
    lines += ["", "可靠性检查："]
    for r in assessments:
        lines.append(f"- {r['gas']}：相对最佳无 q 基线的炉等权增益 {100*r['equal_heat_gain_over_best_no_q']:.2f}%，相对固定模型增益 {100*r['equal_heat_gain_over_fixed']:.2f}%，方向否决 {r['signed_direction_veto_count']} 炉；有效响应支持={r['effective_response_supported']}，流量依赖支持={r['flow_dependence_supported']}。")
    lines += ["", "修复前反向领先对照曾 5/5 误接受；当前开发/确认经符号方向诊断后负对照均 0/25 接受。仿射候选边界、剖面宽度与节点/时间/搜索敏感性不构成运输时延置信区间。", "",
              "## 6. 流量重构、检测与遮盖验证", "",
              "### 清洁 Q 与保持/量化 Q 分开报告", "",
              "| 合成累计量 | 方法 | 确认种子 RMSE (m³/s) |", "| --- | --- | ---: |"]
    for r in flow_errors:
        lines.append(f"| {r['scenario']} | {r['method']} | {fmt(r['rmse_m3_s'])} |")
    lines += ["", "平滑并不保证每种累计观测的导数都更准确；清洁 Q 与保持/量化 Q 必须分开解释，不能把积分拟合宣传为一致优于其他方法。真实拟合残差和 PCHIP 对照见流量定义图。", "",
              "### 受控检测与遮盖", "",
              "| 类型 | 新方法 TP | 新方法 FP | 真值数 |", "| --- | ---: | ---: | ---: |"]
    for kind in sorted({r["kind"] for r in detectors}):
        selected = [r for r in detectors if r["kind"] == kind and r["method"] == "short_block"]
        lines.append(f"| {kind} | {sum(int(r['tp']) for r in selected)} | {sum(int(r['fp']) for r in selected)} | {sum(int(r['truth_n']) for r in selected)} |")
    lines += ["", "| 遮盖形状 | 方法 | 平均 MAE | 平均 RMSE | 平均覆盖率 |", "| --- | --- | ---: | ---: | ---: |"]
    for shape in ("single", "three_point"):
        for method in ("linear", "PCHIP"):
            selected = [r for r in masks if r["shape"] == shape and r["method"] == method and r["mae"]]
            lines.append(f"| {shape} | {method} | {fmt(np.mean([float(r['mae']) for r in selected]))} | {fmt(np.mean([float(r['rmse']) for r in selected]))} | {fmt(np.mean([float(r['coverage']) for r in selected]), 3)} |")
    lines += ["", "受控 TP/FP 不是实际异常精确率；600 个开发遮盖与 600 个确认遮盖彼此及历史目标均零交集，旧边界点未重复使用。", "",
              "## 7. 图件与可追溯证据", "",
              "- [十炉总览](optimization_overview.png)；[真实流量定义与残差](optimization_flow_definitions.png)；[折外 MAE](optimization_oof_mae.png)。",
              "- [时延/AR 剖面](optimization_delay_profiles.png)；[条件流量分组](optimization_flow_groups.png)；[受控验证](optimization_controlled_validation.png)。",
              "- 每炉六面板和四关系图位于 `B/output/q2_optimized/figures/`；[关系指标](optimization_relationships.csv)。",
              "- [独立审计](optimization_independent_audit.json)、[冻结确认](optimization_confirmation.json)、[十炉数值复现](optimization_verification.json)、[渲染清单](optimization_render_manifest.json)。",
              "- [主评分](optimization_scores_confirmation.csv)、[固定补充](optimization_fixed_only_sensitivity.csv)、[早窗](optimization_early_window.csv)、[全部合成正例误差](optimization_synthetic_confirmation.csv)。",
              "",
              "## 8. 复现命令与尚缺证据", "",
              "在仓库根目录执行：", "", "```powershell",
              ".venv/Scripts/python.exe -m B.q2.optimized --phase development",
              ".venv/Scripts/python.exe -m B.q2.optimized --phase confirmation",
              ".venv/Scripts/python.exe -m B.q2.optimized --phase verify",
              COMMAND,
              ".venv/Scripts/python.exe -m pytest B/q1/tests B/q2/tests -q", "```", "",
              "模型源码与输入哈希由冻结清单约束，渲染器哈希另存，不因报告重绘改变模型结果。同一十炉已被反复研究，本轮是再分析而非新外部验证。", "",
              "**剩余科学缺口：** 需要独立运输示踪/事件标记、设备采样与管路标定、更多具有共同流量支撑的新炉次，以及能区分反应动态和传输时间的观测；在这些证据出现前，不填写不同流量下的‘可靠时延秒数’。"]
    text = relocated_markdown("\n".join(lines)+"\n", "B/reports/q2/optimization.md",
                              REPORT / "optimization.md")
    (REPORT / "optimization.md").write_text(text, encoding="utf-8")


def render_manifest(audit, prepared):
    files = []
    for path in sorted(REPORT.glob("optimization_*.png")) + sorted(FIG.glob("*.png")):
        files.append({"path": str(path.relative_to(ROOT)).replace("\\", "/"),
                      "sha256": hash_file(path)})
    payload = {"command": COMMAND,
               "model_hashes": frozen_hashes(), "renderer_sha256": hash_file(ROOT / "B/q2/optimized_report.py"),
               "generated_figures": files, "six_panel_count": len(list(FIG.glob("*_six_panels.png"))),
               "relationship_figure_count": len(list(FIG.glob("*_relationships.png"))),
               "heat_count": len(prepared), "audited_prediction_rows": audit["prediction_rows_recomputed"],
               "early_window_files": [str(path.relative_to(ROOT)).replace("\\", "/")
                                      for path in sorted(OUT.glob("early_window*"))],
               "separate_from_frozen_model_manifest": True}
    write_json(REPORT / "optimization_render_manifest.json", payload)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    development = read_json(REPORT / "optimization_development.json")
    assert development["manifest"]["code_sha256"] == frozen_hashes()
    cfg = development["config"]
    audit = independent_audit()
    prepared = prepare_real(source_heats(), cfg, development["selected_knot_s"])
    early_scores, early_summary = early_window(prepared, cfg)
    relationship_metrics(prepared)
    flow_rows = heat_figures(prepared)
    overview_figure(prepared)
    flow_figure(flow_rows)
    oof_figure(read_json(REPORT / "optimization_summary_confirmation.json"))
    profile_figure()
    flow_group_figure()
    controlled_figure()
    markdown_report(prepared, audit, early_scores, early_summary)
    render_manifest(audit, prepared)
    print(f"optimized_report: audit {audit['prediction_rows_recomputed']} predictions; "
          f"10 six-panels, 10 relationship plots, early-window sensitivity and report complete")


if __name__ == "__main__":
    main()
