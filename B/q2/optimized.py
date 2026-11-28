"""Second-round offline Q2 experiments, frozen confirmation and reproduction.

All flow reconstruction and dynamic identification use whole-heat information.
The reused ten real heats support reanalysis, not external confirmation. Dynamic
gas history is unavailable at input t and is never exported as a causal Q3 feature.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.interpolate import PchipInterpolator

from B.q1.io import ROOT, discover, hash_file
from .common import csv_write, heats, write_json
from .core import ContinuousSignal, detect, finite_number
from .dynamic import (FAMILIES, candidate_grid, fit_dynamic, heat_mae, mapping_id,
                      predict_dynamic, prepare_common_targets, rows_for)
from .experiments import NULLS, POSITIVES, synthetic
from .robust import IntegralFlow, detect_blocks, robust_signals

OUT = ROOT / "B/output/q2_optimized"
REPORT = ROOT / "B/reports/q2/dynamic"
CONFIG_PATH = ROOT / "B/q2/optimized_config.json"


def load_config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def frozen_hashes():
    paths = [ROOT / f"B/q2/{name}" for name in
             ("robust.py", "core.py", "dynamic.py", "optimized.py", "optimized_config.json",
              "experiments.py", "common.py")]
    paths.append(ROOT / "B/q1/io.py")
    return {str(path.relative_to(ROOT)).replace("\\", "/"): hash_file(path)
            for path in paths}


def input_hashes():
    return {heat: hash_file(path) for _, heat, path in discover(ROOT / "B/Data")}


def manifest(command, cfg):
    return {"command": command, "python": sys.version, "numpy": np.__version__,
            "scipy": scipy.__version__, "development_seeds": cfg["development_seeds"],
            "confirmation_seeds": cfg["confirmation_seeds"],
            "code_sha256": frozen_hashes(), "inputs": input_hashes(),
            "scope": "offline whole-heat reanalysis; not external independent confirmation"}


def check_frozen(protocol, cfg, command):
    expected = manifest(command, cfg)
    if protocol["manifest"]["code_sha256"] != expected["code_sha256"]:
        raise RuntimeError("Frozen robust/core/dynamic/optimized/config/io hash mismatch")
    if protocol["manifest"]["inputs"] != expected["inputs"]:
        raise RuntimeError("Official input hash mismatch")


def flow_development(cfg, seeds=None, knots=None, select=True):
    rows = []
    seeds = cfg["development_seeds"] if seeds is None else seeds
    knots = cfg["knot_candidates_s"] if knots is None else knots
    for seed in seeds:
        for scenario in ("fixed_delay", "repeated_readings"):
            heat, known_q, _ = synthetic(seed, scenario, duration_s=cfg["synthetic_duration_s"])
            t, oxygen = heat.time_s, heat.process[:, 0]
            locations = np.arange(8, len(t)-8, 4)
            targets = t[locations]
            pchip = PchipInterpolator(t, oxygen, extrapolate=False)
            estimates = {"PCHIP_derivative": pchip(targets, 1),
                         "finite_volume_8s": (oxygen[locations+8]-oxygen[locations-8])/8.0}
            for knot in knots:
                model = IntegralFlow(t, oxygen, knot_s=knot, penalty=cfg["flow_penalty"])
                estimates[f"IntegralFlow_{knot}s"] = model(targets, derivative=1)
            for method, estimate in estimates.items():
                error = estimate-known_q[locations]
                rows.append({"seed": seed, "scenario": scenario, "method": method,
                             "n": len(locations), "rmse_m3_s": float(np.sqrt(np.mean(error**2))),
                             "mae_m3_s": float(np.mean(np.abs(error))),
                             "locations": "identical 2s-strided locations with full 8s flank support"})
    means = {str(knot): float(np.mean([r["rmse_m3_s"] for r in rows
                                      if r["method"] == f"IntegralFlow_{knot}s"])) for knot in knots}
    selected = float(min(means, key=means.get)) if select else float(knots[0])
    return rows, {"selected_knot_s": selected, "mean_rmse_m3_s": means,
                  "selection_rule": "minimum known-q development synthetic RMSE only" if select else "frozen development knot; confirmation never reselects",
                  "comparison": "PCHIP derivative and 8s finite volume scored on identical locations"}


def processed_with_knot(processed, knot, cfg):
    if processed["signals"][0].knot_s == knot:
        return processed
    result = dict(processed)
    model = IntegralFlow(processed["time_s"], processed["clean_observations"][:, 0],
                         knot_s=knot, penalty=cfg["flow_penalty"])
    result["signals"] = [model] + processed["signals"][1:]
    result["flow"] = model(processed["time_s"], derivative=1)
    return result


def prepare_real(all_heats, cfg, knot):
    result = []
    for heat in all_heats:
        processed = robust_signals(heat, cfg["cleaning"], knot_s=knot)
        gases = prepare_common_targets(processed, cfg)
        result.append({"heat": heat, "processed": processed, "gases": gases})
    return result


def save_processed(prepared, cfg, knot):
    folder = OUT / "processed"
    folder.mkdir(parents=True, exist_ok=True)
    numerical = []
    for item in prepared:
        heat, p = item["heat"], item["processed"]
        model = p["signals"][0]
        fitted_q = model(p["time_s"])
        gas_integrals = np.column_stack([signal.integral(p["time_s"]) for signal in p["signals"][1:]])
        np.savez_compressed(folder / f"{heat.heat_id}.npz", time_s=p["time_s"], raw=p["raw"],
                            clean_observations=p["clean_observations"], fitted_Q_m3=fitted_q,
                            q_m3_s=p["flow"], Q_residual_m3=model.residuals,
                            candidates=p["candidates"], bad=p["bad"], repaired=p["repaired"],
                            influence=p["influence"], gas_integrals_m3=gas_integrals)
        write_json(folder / f"{heat.heat_id}_metadata.json", {
            "heat_id": heat.heat_id, "mode": "offline_full_heat_not_causal",
            "units": {"time": "s", "Q": "m3", "q_and_gas": "m3/s", "gas_integrals": "m3"},
            "knot_s": knot, "penalty": cfg["flow_penalty"], "knots_s": model.knots.tolist(),
            "coefficients_m3_s": model.coefficients.tolist(), "flow_metadata": model.metadata,
            "repairs": p["repairs"],
            "source_process_headers": heat.metadata["source_process_headers"],
            "source_path": heat.metadata.get("source_path"),
            "source_sha256": heat.metadata.get("source_sha256"),
            "source_row": "sequence + 1; detailed repaired cells include source and support coordinates",
            "target_grid": "raw s=152..record_end-32, stride 2s; gas target and s-5 history exclude influence"})
        dense = np.linspace(p["time_s"][0], p["time_s"][-1], 20001)
        q = model(dense, derivative=1)
        integral = float(np.trapezoid(q, dense))
        delta = float(model(p["time_s"][-1])-model(p["time_s"][0]))
        numerical.append({"heat_id": heat.heat_id, "dense_min_q_m3_s": float(np.min(q)),
                          "independent_q_integral_m3": integral, "fitted_delta_Q_m3": delta,
                          "absolute_difference_m3": abs(integral-delta),
                          "endpoint_raw_delta_Q_m3": float(p["clean_observations"][-1, 0]-p["clean_observations"][0, 0])})
    csv_write(REPORT / "optimization_processed_checks.csv", numerical)


def _rows_cache(data_by_id, candidate):
    return {heat_id: rows_for(data, candidate) for heat_id, data in data_by_id.items()}


def nested_evaluate(prepared, cfg, detailed=True):
    """Outer LOHO; inner LOHO is strictly inside each outer training set."""
    data_by_id = {item["heat_id"]: item["data"] for item in prepared}
    ids = list(data_by_id)
    score_rows, selection_scores, fold_models, predictions = [], [], [], []
    for test_id in ids:
        train_ids = [heat_id for heat_id in ids if heat_id != test_id and
                     data_by_id[heat_id]["status"] == "ok"]
        assert test_id not in train_ids
        test = data_by_id[test_id]
        if not train_ids:
            for family in FAMILIES:
                score_rows.append({"heat_id": test_id, "gas": test["gas"], "family": family,
                                   "status": "insufficient_training_heats", "mae": None,
                                   "coverage": test["coverage"], "n": 0})
            continue
        family_results = {}
        for family in FAMILIES:
            candidates = candidate_grid(cfg, family)
            candidate_summaries = []
            for candidate in candidates:
                cache = _rows_cache(data_by_id, candidate)
                inner_losses = []
                for validation_id in train_ids:
                    inner_train = [heat_id for heat_id in train_ids if heat_id != validation_id]
                    assert test_id not in inner_train and validation_id not in inner_train
                    fit = fit_dynamic([cache[heat_id] for heat_id in inner_train], candidate, cfg)
                    loss = heat_mae(fit, cache[validation_id], cfg)
                    inner_losses.append(loss)
                    if detailed:
                        selection_scores.append({
                            "held_out_heat_id": test_id, "validation_heat_id": validation_id,
                            "gas": test["gas"], "family": family, "candidate_id": candidate["id"],
                            "center_s": candidate["center_s"], "slope": candidate["slope"],
                            "mae": loss, "train_heat_ids": ";".join(inner_train)})
                candidate_summaries.append({"candidate": candidate,
                                            "inner_mae": float(np.mean(inner_losses)),
                                            "inner_losses": inner_losses})
            chosen = min(candidate_summaries,
                         key=lambda row: (row["inner_mae"], row["candidate"]["id"]))
            candidate = chosen["candidate"]
            cache = _rows_cache(data_by_id, candidate)
            fit = fit_dynamic([cache[heat_id] for heat_id in train_ids], candidate, cfg)
            row = {"heat_id": test_id, "gas": test["gas"], "family": family,
                   "candidate_id": candidate["id"], "center_s": candidate["center_s"],
                   "slope": candidate["slope"], "inner_mae": chosen["inner_mae"],
                   "train_heat_ids": ";".join(train_ids), "coverage": test["coverage"],
                   "original_grid_n": test["original_grid_n"], "n": test["valid_n"],
                   "a": fit["a"], "time_constant_s": fit["time_constant_s"],
                   "a_constrained": fit["a_constrained"]}
            if test["status"] == "ok" and test["coverage"] >= cfg["minimum_coverage"]:
                test_rows = cache[test_id]
                prediction = predict_dynamic(fit, test_rows, cfg)
                error = prediction-test_rows["y"]
                row.update(status="scored", mae=float(np.mean(np.abs(error))),
                           rmse=float(np.sqrt(np.mean(error**2))),
                           conditional_delay_median_s=float(np.median(test_rows["lag_s"]))
                           if candidate["family"] not in ("history_only", "history_trend") else None,
                           effective_delay_estimate_s=None)
                for s, t, lag, q, y, yhat in zip(test_rows["s"], test_rows["t"],
                                                 test_rows["lag_s"], test_rows["q"],
                                                 test_rows["y"], prediction):
                    predictions.append({"phase_fold_id": test_id, "held_out_heat_id": test_id,
                                        "gas": test["gas"], "family": family,
                                        "candidate_id": candidate["id"], "target_s_s": float(s),
                                        "input_t_s": finite_number(t), "model_delay_s": finite_number(lag),
                                        "q_m3_s": finite_number(q), "raw_label_m3_s": float(y),
                                        "prediction_m3_s": float(yhat),
                                        "label_source": "raw_uninfluenced_target_and_history"})
            else:
                row.update(status=test["status"], mae=None, rmse=None,
                           conditional_delay_median_s=None, effective_delay_estimate_s=None)
            fit_record = {"held_out_heat_id": test_id, "gas": test["gas"], "family": family,
                          "train_heat_ids": train_ids, "selected_candidate": candidate,
                          "inner_mae": chosen["inner_mae"], "coefficients": fit["coefficients"].tolist(),
                          "a": fit["a"], "time_constant_s": fit["time_constant_s"],
                          "a_constrained": fit["a_constrained"]}
            fold_models.append(fit_record)
            family_results[family] = row
            score_rows.append(row)
        no_q = min((family_results[name] for name in ("history_only", "history_trend")),
                   key=lambda row: row["inner_mae"])
        baseline = no_q["mae"]
        fixed = family_results["fixed"]["mae"]
        for family, row in family_results.items():
            row["best_no_q_family"] = no_q["family"]
            row["paired_gain_vs_best_no_q"] = ((baseline-row["mae"])/baseline
                                                if baseline and row["mae"] is not None else None)
            row["paired_gain_vs_fixed"] = ((fixed-row["mae"])/fixed
                                            if fixed and row["mae"] is not None else None)
    return {"scores": score_rows, "selection_scores": selection_scores,
            "fold_models": fold_models, "predictions": predictions}


def full_profiles(prepared, cfg):
    rows, selected = [], {}
    data_by_id = {item["heat_id"]: item["data"] for item in prepared}
    valid_ids = [heat_id for heat_id, data in data_by_id.items() if data["status"] == "ok"]
    for family in FAMILIES:
        for candidate in candidate_grid(cfg, family):
            cache = _rows_cache(data_by_id, candidate)
            fit = fit_dynamic([cache[heat_id] for heat_id in valid_ids], candidate, cfg)
            losses = [heat_mae(fit, cache[heat_id], cfg) for heat_id in valid_ids]
            rows.append({"gas": data_by_id[valid_ids[0]]["gas"], "family": family,
                         "candidate_id": candidate["id"], "center_s": candidate["center_s"],
                         "slope": candidate["slope"], "equal_heat_loss": float(np.mean(losses)),
                         "a": fit["a"], "time_constant_s": fit["time_constant_s"],
                         "scope": "full-data descriptive profile, not OOF prediction"})
        family_rows = [row for row in rows if row["family"] == family]
        best = min(family_rows, key=lambda row: row["equal_heat_loss"])
        near = [row for row in family_rows if
                row["equal_heat_loss"] <= best["equal_heat_loss"]*(1+cfg["profile_near_optimal_fraction"])]
        for row in family_rows:
            row["near_optimal_1pct"] = row in near
        selected[family] = {"best": best, "near": near}
    linear = selected["linear"]
    delays = []
    for row in linear["near"]:
        candidate = next(c for c in candidate_grid(cfg, "linear") if c["id"] == row["candidate_id"])
        for data in data_by_id.values():
            if data["status"] == "ok":
                delays.extend(data["maps"][mapping_id(candidate)]["lag_s"][data["common"]].tolist())
    profile = {"best_linear_candidate": linear["best"],
               "near_optimal_delay_low_s": float(np.min(delays)) if delays else None,
               "near_optimal_delay_high_s": float(np.max(delays)) if delays else None,
               "profile_width_s": float(np.ptp(delays)) if delays else None,
               "away_from_search_boundaries": bool(delays and min(delays) > 0 and max(delays) < 120),
               "interval_type": "1% near-optimal support, NOT a confidence interval",
               "confounding": "near-optimal delay candidates are reported jointly with fitted a and response time constant"}
    return rows, selected, profile


def flow_groups(prepared, selected, nested, cfg):
    rows = []
    data_by_id = {item["heat_id"]: item["data"] for item in prepared}
    valid = [heat_id for heat_id in data_by_id if data_by_id[heat_id]["status"] == "ok"]
    best = selected["linear"]["best"]
    candidate = next(c for c in candidate_grid(cfg, "linear") if c["id"] == best["candidate_id"])

    def add(scope, fold_id, train_ids, chosen):
        key = mapping_id(chosen)
        q = np.concatenate([data_by_id[heat_id]["maps"][key]["q"][data_by_id[heat_id]["common"]]
                            for heat_id in train_ids])
        lag = np.concatenate([data_by_id[heat_id]["maps"][key]["lag_s"][data_by_id[heat_id]["common"]]
                              for heat_id in train_ids])
        boundaries = np.unique(np.quantile(q, [1/3, 2/3]))
        for group in range(len(boundaries)+1):
            membership = np.searchsorted(boundaries, q, side="right") == group
            source = [heat_id for heat_id in train_ids if np.any(
                np.searchsorted(boundaries, data_by_id[heat_id]["maps"][key]["q"][data_by_id[heat_id]["common"]],
                                side="right") == group)]
            rows.append({"scope": scope, "fold_id": fold_id, "gas": data_by_id[train_ids[0]]["gas"],
                         "candidate_id": chosen["id"], "flow_group": group,
                         "training_boundaries_m3_s": ";".join(map(str, boundaries)),
                         "q_support_min_m3_s": float(np.min(q[membership])) if membership.any() else None,
                         "q_support_max_m3_s": float(np.max(q[membership])) if membership.any() else None,
                         "n": int(membership.sum()), "source_heat_count": len(source),
                         "model_delay_s": float(np.median(lag[membership])) if membership.any() else None,
                         "model_delay_min_s": float(np.min(lag[membership])) if membership.any() else None,
                         "model_delay_max_s": float(np.max(lag[membership])) if membership.any() else None,
                         "effective_delay_estimate_s": None,
                         "interpretation": "conditional model delay; constrained shape cannot verify physics"})
    add("full_data_descriptive", "all", valid, candidate)
    for fold in nested["fold_models"]:
        if fold["family"] == "linear" and fold["train_heat_ids"]:
            add("outer_fold", fold["held_out_heat_id"], fold["train_heat_ids"],
                fold["selected_candidate"])
    return rows


def prepare_signed_direction(item, cfg):
    """Common raw support for fixed lags -120..120; negative is diagnostic only."""
    p = item["processed"]
    t = p["time_s"]
    gas_index = item["gas_index"]
    targets = np.arange(cfg["target_start_s"], t[-1]-cfg["target_start_s"]+1e-9,
                        cfg["target_stride_s"])
    target_indices = np.searchsorted(t, targets)
    history_indices = np.searchsorted(t, targets-cfg["history_lag_s"])
    lags = np.arange(-120, 121, 10, dtype=float)
    maps = {}
    common = np.ones(len(targets), bool)
    for lag in lags:
        input_t = targets-lag
        q = p["signals"][0](input_t, derivative=1)
        maps[lag] = (input_t, q)
        common &= np.isfinite(q)
    y = p["raw"][target_indices, gas_index]
    history = p["raw"][history_indices, gas_index]
    common &= np.isfinite(y) & np.isfinite(history)
    common &= ~p["influence"][target_indices, gas_index]
    common &= ~p["influence"][history_indices, gas_index]
    all_zero = bool(np.all(p["raw"][:, gas_index] == 0))
    if all_zero:
        common[:] = False
    coverage = float(common.sum()/max(1, len(targets)))
    return {"heat_id": item["heat_id"], "targets_s": targets, "y": y,
            "history": history, "maps": maps, "common": common, "lags": lags,
            "coverage": coverage, "all_zero": all_zero,
            "status": "all_zero" if all_zero else ("ok" if coverage >= cfg["minimum_coverage"] else "coverage_below_0.8")}


def signed_direction(items, cfg):
    """Select each sign by training-fit loss only, then score held-out labels."""
    data = {item["heat_id"]: prepare_signed_direction(item, cfg) for item in items}
    fold_rows, training_rows = [], []
    for test_id, test in data.items():
        train_ids = [heat_id for heat_id, rows in data.items()
                     if heat_id != test_id and rows["status"] == "ok"]
        if not train_ids:
            fold_rows.append({"heat_id": test_id, "status": "direction_unavailable",
                              "coverage": test["coverage"], "direction_veto": True})
            continue
        outcomes = {}
        for direction, wanted in (("negative", data[test_id]["lags"] < 0),
                                  ("nonnegative", data[test_id]["lags"] >= 0)):
            candidates = []
            for lag in data[test_id]["lags"][wanted]:
                candidate = {"id": f"signed:{lag:g}", "family": "fixed", "kind": "fixed",
                             "center_s": float(lag), "slope": 0.0}
                cache = {}
                for heat_id in train_ids:
                    rows = data[heat_id]
                    input_t, q = rows["maps"][lag]
                    cache[heat_id] = {"s": rows["targets_s"][rows["common"]],
                                      "y": rows["y"][rows["common"]],
                                      "history": rows["history"][rows["common"]],
                                      "t": input_t[rows["common"]], "q": q[rows["common"]],
                                      "lag_s": np.full(rows["common"].sum(), lag)}
                fit = fit_dynamic([cache[heat_id] for heat_id in train_ids], candidate, cfg)
                losses = [heat_mae(fit, cache[heat_id], cfg) for heat_id in train_ids]
                training_loss = float(np.mean(losses))
                candidates.append((training_loss, lag, candidate, cache, fit))
                training_rows.append({"heat_id": test_id, "direction": direction,
                                      "lag_s": float(lag), "training_equal_heat_mae": training_loss,
                                      "train_heat_ids": ";".join(train_ids),
                                      "selection": "training fit loss diagnostic only; no test selection"})
            training_loss, lag, candidate, cache, fit = min(candidates, key=lambda row: (row[0], row[1]))
            row = {"heat_id": test_id, "direction": direction, "selected_lag_s": float(lag),
                   "training_equal_heat_mae": training_loss, "coverage": test["coverage"],
                   "train_heat_ids": ";".join(train_ids), "status": test["status"],
                   "negative_lag_is_never_physical": True}
            if test["status"] == "ok":
                input_t, q = test["maps"][lag]
                test_rows = {"s": test["targets_s"][test["common"]], "y": test["y"][test["common"]],
                             "history": test["history"][test["common"]], "t": input_t[test["common"]],
                             "q": q[test["common"]], "lag_s": np.full(test["common"].sum(), lag)}
                prediction = predict_dynamic(fit, test_rows, cfg)
                error = prediction-test_rows["y"]
                row.update(status="scored", mae=float(np.mean(np.abs(error))),
                           rmse=float(np.sqrt(np.mean(error**2))), n=len(error))
            outcomes[direction] = row
            fold_rows.append(row)
        if all(row["status"] == "scored" for row in outcomes.values()):
            veto = bool(outcomes["negative"]["mae"] < 0.95*outcomes["nonnegative"]["mae"])
            for row in outcomes.values():
                row["direction_veto"] = veto
        else:
            for row in outcomes.values():
                row["direction_veto"] = True
    return fold_rows, training_rows


def synthetic_phase(cfg, seeds, knot):
    rows, all_predictions, signed_folds, signed_training = [], [], [], []
    for scenario in (*POSITIVES, *NULLS):
        prepared, truths, signed_items = [], {}, []
        for seed in seeds:
            heat, qtrue, tau = synthetic(seed, scenario, duration_s=cfg["synthetic_duration_s"])
            processed = robust_signals(heat, cfg["cleaning"], knot_s=knot)
            data = prepare_common_targets(processed, cfg)[0]
            prepared.append({"heat_id": heat.heat_id, "data": data})
            signed_items.append({"heat_id": heat.heat_id, "processed": processed, "gas_index": 1})
            truths[heat.heat_id] = (heat.time_s, tau)
        nested = nested_evaluate(prepared, cfg, detailed=False)
        direction_rows, direction_training = signed_direction(signed_items, cfg)
        signed_folds.extend(dict(row, scenario=scenario) for row in direction_rows)
        signed_training.extend(dict(row, scenario=scenario) for row in direction_training)
        direction_by_heat = {}
        for heat_id in {row["heat_id"] for row in direction_rows}:
            pair = [row for row in direction_rows if row["heat_id"] == heat_id]
            available = len(pair) == 2 and all(row["status"] == "scored" for row in pair)
            direction_by_heat[heat_id] = (available, not available or bool(pair[0]["direction_veto"]))
        if any(item["data"]["status"] == "ok" for item in prepared):
            _, selected, profile = full_profiles(prepared, cfg)
        else:
            profile = {"profile_width_s": None, "away_from_search_boundaries": False}
        profile_ok = (profile["profile_width_s"] is not None and
                      profile["profile_width_s"] <= 30 and profile["away_from_search_boundaries"])
        linear = {row["heat_id"]: row for row in nested["scores"] if row["family"] == "linear"}
        for item in prepared:
            heat_id = item["heat_id"]
            row = linear[heat_id]
            gain = row.get("paired_gain_vs_best_no_q")
            direction_available, direction_veto = direction_by_heat[heat_id]
            accepted = bool(row["status"] == "scored" and gain is not None and
                            gain >= cfg["reliability"]["minimum_gain_over_best_no_q"] and
                            profile_ok and direction_available and not direction_veto)
            error = None
            predictions = [p for p in nested["predictions"] if
                           p["held_out_heat_id"] == heat_id and p["family"] == "linear"]
            if row["status"] == "scored" and scenario in POSITIVES:
                t, tau = truths[heat_id]
                generation_s = t+tau
                estimated_t = np.array([p["input_t_s"] for p in predictions], dtype=float)
                target_s = np.array([p["target_s_s"] for p in predictions])
                true_t = np.interp(target_s, generation_s, t)
                error = float(np.median(np.abs(estimated_t-true_t)))
                all_predictions.extend(dict(p, scenario=scenario, true_input_t_s=float(tt))
                                       for p, tt in zip(predictions, true_t))
            rows.append({"scenario": scenario, "heat_id": heat_id, "kind": "positive" if scenario in POSITIVES else "negative",
                         "accepted": accepted, "coverage": row["coverage"],
                         "mae": row["mae"], "gain_vs_best_no_q": row.get("paired_gain_vs_best_no_q"),
                         "selected_candidate": row.get("candidate_id"), "profile_width_s": profile["profile_width_s"],
                         "direction_available": direction_available, "direction_veto": direction_veto,
                         "known_inverse_map_median_abs_error_s": error,
                         "accepted_known_inverse_map_median_abs_error_s": error if accepted else None,
                         "within_10s": bool(error <= 10) if error is not None else None,
                         "truth_use": "post-scoring only; estimator never inspects truth; all scored positive errors saved"})
        print(f"synthetic {scenario}: complete", flush=True)
    negatives = [row for row in rows if row["kind"] == "negative"]
    positives = [row for row in rows if row["kind"] == "positive"]
    accepted_positives = [row for row in positives if row["accepted"]]
    negative_acceptance = float(np.mean([row["accepted"] for row in negatives]))
    within = [row["within_10s"] for row in accepted_positives]
    positive_accuracy = float(np.mean(within)) if within else 0.0
    scored_errors = [row["within_10s"] for row in positives if row["within_10s"] is not None]
    gate = {"negative_acceptance": negative_acceptance,
            "accepted_positive_n": len(accepted_positives),
            "accepted_positives_within_10s_fraction": positive_accuracy,
            "all_scored_positives_within_10s_fraction": float(np.mean(scored_errors)) if scored_errors else 0.0,
            "passed": bool(negative_acceptance <= cfg["controlled_gate"]["maximum_negative_acceptance"] and
                           positive_accuracy >= cfg["controlled_gate"]["minimum_accepted_positive_within_10s"]),
            "interpretation": "empirical stress test with generator/grid mismatch; not formal p-values",
            "variable_truth": "estimated input t(s) compared with inverse TRUE generation map on its own clock"}
    return rows, all_predictions, gate, signed_folds, signed_training


def detector_comparison(cfg, seeds):
    rows = []
    t = np.arange(0, 720, 0.5)
    kinds = ("positive_single", "negative_single", "positive_three_point", "negative_three_point",
             "cumulative_positive_long", "cumulative_negative_long", "cumulative_reset",
             "smooth_peak", "step", "plateau")
    for seed in seeds:
        for kind in kinds:
            rng = np.random.default_rng(seed + 1009*len(rows))
            noise_sd = float(rng.uniform(0.01, 0.08))
            phase = float(rng.uniform(0, 2*np.pi))
            onset = int(rng.integers(400, 1000))
            amplitude = float(rng.uniform(12, 24))
            base = 10+0.1*np.sin(t/4+phase)+noise_sd*rng.normal(size=len(t))
            x = base.copy()
            truth = np.zeros(len(t), bool)
            cumulative = kind.startswith("cumulative")
            length = 3 if "three_point" in kind or "long" in kind else 1
            if kind.startswith(("positive", "negative")):
                sign = 1 if kind.startswith("positive") else -1
                x[onset:onset+length] += sign*amplitude
                truth[onset:onset+length] = True
            elif kind in ("cumulative_positive_long", "cumulative_negative_long"):
                x = 2+5*t
                sign = 1 if "positive" in kind else -1
                x[onset:onset+3] += sign*amplitude
                truth[onset:onset+3] = True
            elif kind == "cumulative_reset":
                x = 2+5*t
                x[onset:] -= amplitude
            elif kind == "smooth_peak":
                x = 10+4*np.exp(-0.5*((t-t[onset])/2.5)**2)+noise_sd*rng.normal(size=len(t))
            elif kind == "step":
                x[onset:] += 4
            elif kind == "plateau":
                x[onset:onset+60] = 10
            for method, detector in (("legacy", detect), ("short_block", detect_blocks)):
                _, bad = detector(t, x, cfg["cleaning"], cumulative=cumulative)
                refused = False
                if cumulative:
                    try:
                        ContinuousSignal(t, x, bad, 2, cumulative=True)
                    except ValueError:
                        refused = True
                tp = int((bad & truth).sum())
                fp = int((bad & ~truth).sum())
                rows.append({"seed": seed, "kind": kind, "method": method, "tp": tp, "fp": fp,
                             "truth_n": int(truth.sum()), "reset_refused": refused,
                             "recall": tp/truth.sum() if truth.any() else None,
                             "realized_onset": onset, "realized_amplitude": amplitude,
                             "realized_background_noise_sd": noise_sd, "realized_phase": phase})
    return rows


def historical_positions():
    result = set()
    for filename, key in (("development_protocol.json", "development_positions"),
                          ("confirmation.json", "confirmation_positions")):
        path = REPORT.parent / "baseline" / filename
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            result.update(tuple(position) for position in payload.get(key, []))
    return result


def real_reconstruction(all_heats, cfg, seeds, prior_positions):
    excluded = historical_positions() | set(prior_positions)
    details, positions = [], []
    rng = np.random.default_rng(seeds[0]+991)
    for heat in all_heats:
        t = heat.time_s
        for k, channel in enumerate(("oxygen_m3", "CO2", "CO")):
            original = heat.process[:, k]
            for shape, length in (("single", 1), ("three_point", 3)):
                for seed in seeds:
                    available = []
                    for start in range(20, len(t)-20-length):
                        indices = tuple(range(start, start+length))
                        if not any((heat.heat_id, k, int(i)) in excluded for i in indices):
                            available.append(start)
                    if not available:
                        continue
                    start = int(rng.choice(available))
                    indices = np.arange(start, start+length)
                    hidden = original.copy()
                    hidden[indices] = np.nan
                    _, bad = detect_blocks(t, hidden, cfg["cleaning"], cumulative=k == 0)
                    valid = np.flatnonzero(~bad & np.isfinite(hidden))
                    linear = np.interp(t[indices], t[valid], hidden[valid], left=np.nan, right=np.nan)
                    signal = ContinuousSignal(t, hidden, bad, cfg["cleaning"]["max_gap_s"], cumulative=k == 0)
                    pchip = signal(t[indices])
                    for method, prediction in (("linear", linear), ("PCHIP", pchip)):
                        good = np.isfinite(prediction)
                        error = prediction[good]-original[indices][good]
                        details.append({"heat_id": heat.heat_id, "channel": channel, "shape": shape,
                                        "seed": seed, "method": method, "start_index": start,
                                        "hidden_n": length, "coverage": float(good.mean()),
                                        "mae": float(np.mean(np.abs(error))) if len(error) else None,
                                        "rmse": float(np.sqrt(np.mean(error**2))) if len(error) else None})
                    for i in indices:
                        position = (heat.heat_id, k, int(i))
                        positions.append(position)
                        excluded.add(position)
    aggregate = []
    keys = sorted({(r["heat_id"], r["channel"], r["shape"], r["method"]) for r in details})
    for key in keys:
        selected = [r for r in details if (r["heat_id"], r["channel"], r["shape"], r["method"]) == key]
        errors_mae = [r["mae"] for r in selected if r["mae"] is not None]
        errors_rmse = [r["rmse"] for r in selected if r["rmse"] is not None]
        aggregate.append({"heat_id": key[0], "channel": key[1], "shape": key[2], "method": key[3],
                          "n": len(selected), "coverage": float(np.mean([r["coverage"] for r in selected])),
                          "mae": float(np.mean(errors_mae)) if errors_mae else None,
                          "rmse": float(np.mean(errors_rmse)) if errors_rmse else None})
    return details, aggregate, positions


def temporal_stability(prepared, cfg):
    rows = []
    fixed = next(c for c in candidate_grid(cfg, "fixed") if c["center_s"] == 60)
    history = candidate_grid(cfg, "history_trend")[0]
    for item in prepared:
        for data in item["gases"]:
            if data["status"] != "ok":
                rows.append({"heat_id": item["heat"].heat_id, "gas": data["gas"],
                             "status": data["status"], "purge_s": cfg["temporal_purge_s"]})
                continue
            s = data["targets_s"]
            midpoint = float(np.median(s[data["common"]]))
            train_mask = data["common"] & (s <= midpoint-cfg["temporal_purge_s"])
            test_mask = data["common"] & (s >= midpoint+cfg["temporal_purge_s"])
            if train_mask.sum() < 30 or test_mask.sum() < 30:
                rows.append({"heat_id": item["heat"].heat_id, "gas": data["gas"],
                             "status": "insufficient_contiguous_ranges_after_120s_purge",
                             "train_n": int(train_mask.sum()), "test_n": int(test_mask.sum()),
                             "purge_s": cfg["temporal_purge_s"]})
                continue
            for candidate in (history, fixed):
                train = rows_for(data, candidate, train_mask)
                test = rows_for(data, candidate, test_mask)
                fit = fit_dynamic([train], candidate, cfg)
                rows.append({"heat_id": item["heat"].heat_id, "gas": data["gas"],
                             "candidate_id": candidate["id"], "status": "scored",
                             "train_start_s": float(np.min(train["s"])), "train_end_s": float(np.max(train["s"])),
                             "test_start_s": float(np.min(test["s"])), "test_end_s": float(np.max(test["s"])),
                             "train_n": len(train["s"]), "test_n": len(test["s"]),
                             "test_mae": heat_mae(fit, test, cfg), "purge_s": cfg["temporal_purge_s"],
                             "scope": "gas-label temporal stability only; q remains global OFFLINE"})
    return rows


def knot_sensitivity(prepared, cfg):
    rows = []
    for knot in cfg["knot_candidates_s"]:
        changed = []
        for item in prepared:
            p = processed_with_knot(item["processed"], knot, cfg)
            changed.append({"heat_id": item["heat"].heat_id,
                            "gases": prepare_common_targets(p, cfg)})
        for gas_index, gas in enumerate(("CO2", "CO")):
            valid = [item for item in changed if item["gases"][gas_index]["status"] == "ok"]
            for candidate in candidate_grid(cfg, "fixed"):
                cache = {item["heat_id"]: rows_for(item["gases"][gas_index], candidate) for item in valid}
                fit = fit_dynamic(list(cache.values()), candidate, cfg)
                loss = float(np.mean([heat_mae(fit, rows, cfg) for rows in cache.values()]))
                rows.append({"knot_s": knot, "gas": gas, "candidate_id": candidate["id"],
                             "fixed_delay_s": candidate["center_s"], "equal_heat_loss": loss,
                             "boundary_120_unresolved": candidate["center_s"] == 120,
                             "scope": "full-data fixed-delay profile sensitivity"})
    return rows


def fixed_only_sensitivity(prepared, cfg):
    """Separate fixed-candidate supplement; the main affine comparison is unchanged."""
    fixed_cfg = dict(cfg, affine_centers_s=[], affine_slopes_s_per_m3_s=[])
    scores, models, predictions, selections = [], [], [], []
    for gas_index, gas in enumerate(("CO2", "CO")):
        items = []
        for item in prepared:
            data = prepare_common_targets(item["processed"], fixed_cfg)[gas_index]
            items.append({"heat_id": item["heat"].heat_id, "data": data})
        nested = nested_evaluate(items, fixed_cfg, detailed=True)
        keep = {"history_only", "history_trend", "zero", "fixed"}
        scores.extend(dict(row, supplement="fixed_only_no_physical_delay_claim")
                      for row in nested["scores"] if row["family"] in keep)
        models.extend(nested["fold_models"])
        predictions.extend(row for row in nested["predictions"] if row["family"] in keep)
        selections.extend(nested["selection_scores"])
    return scores, models, predictions, selections


def summarize(nested, profile, synthetic_gate, direction_rows, cfg):
    summary = []
    for gas in sorted({row["gas"] for row in nested["scores"]}):
        gas_rows = [row for row in nested["scores"] if row["gas"] == gas]
        for family in FAMILIES:
            selected = [row for row in gas_rows if row["family"] == family]
            valid = [row for row in selected if row["status"] == "scored"]
            summary.append({"gas": gas, "family": family, "valid_heats": len(valid),
                            "equal_heat_mae": float(np.mean([row["mae"] for row in valid])) if valid else None,
                            "equal_heat_rmse": float(np.sqrt(np.mean([row["rmse"]**2 for row in valid]))) if valid else None,
                            "mean_coverage": float(np.mean([row["coverage"] for row in selected])) if selected else None,
                            "mean_gain_vs_best_no_q": float(np.mean([row["paired_gain_vs_best_no_q"] for row in valid])) if valid else None,
                            "mean_gain_vs_fixed": float(np.mean([row["paired_gain_vs_fixed"] for row in valid])) if valid and family not in ("history_only", "history_trend") else None})
        linear = [row for row in gas_rows if row["family"] == "linear" and row["status"] == "scored"]
        baseline = np.mean([row["mae"]/(1-row["paired_gain_vs_best_no_q"]) for row in linear]) if linear else np.nan
        gain = float((baseline-np.mean([row["mae"] for row in linear]))/baseline) if linear and baseline else 0.0
        improved = float(np.mean([row["paired_gain_vs_best_no_q"] > 0 for row in linear])) if linear else 0.0
        fixed = [row for row in gas_rows if row["family"] == "fixed" and row["status"] == "scored"]
        linear_mean = float(np.mean([row["mae"] for row in linear])) if linear else np.nan
        fixed_mean = float(np.mean([row["mae"] for row in fixed])) if fixed else np.nan
        fixed_gain = float((fixed_mean-linear_mean)/fixed_mean) if linear and fixed and fixed_mean else 0.0
        slope_fraction = float(np.mean([row["slope"] <= 0 for row in linear])) if linear else 0.0
        direction_pairs = []
        for row in linear:
            pair = [r for r in direction_rows if r["heat_id"] == row["heat_id"]]
            if len(pair) == 2 and all(r["status"] == "scored" for r in pair):
                direction_pairs.append(pair)
        direction_available = bool(linear and len(direction_pairs) == len(linear))
        direction_veto = any(pair[0]["direction_veto"] for pair in direction_pairs)
        reliability = cfg["reliability"]
        checks = {"gain_over_best_no_q": gain >= reliability["minimum_gain_over_best_no_q"],
                  "improved_heat_fraction": improved >= reliability["minimum_improved_heat_fraction"],
                  "valid_heats": len(linear) >= reliability["minimum_valid_heats"],
                  "profile_width": profile["profile_width_s"] is not None and profile["profile_width_s"] <= reliability["maximum_profile_width_s"],
                  "away_from_boundaries": profile["away_from_search_boundaries"],
                  "controlled_gate": synthetic_gate["passed"],
                  "signed_direction_available": direction_available,
                  "signed_direction_not_vetoed": not direction_veto}
        flow_checks = {"gain_over_fixed": fixed_gain >= reliability["minimum_gain_over_fixed_for_flow_dependence"],
                       "nonpositive_unconstrained_slope_folds": slope_fraction >= reliability["minimum_nonpositive_unconstrained_slope_fold_fraction"]}
        summary.append({"gas": gas, "family": "effective_response_assessment", "valid_heats": len(linear),
                        "equal_heat_gain_over_best_no_q": gain, "improved_heat_fraction": improved,
                        "equal_heat_gain_over_fixed": fixed_gain,
                        "nonpositive_unconstrained_slope_fold_fraction": slope_fraction,
                        "signed_direction_available": direction_available,
                        "signed_direction_veto_count": sum(pair[0]["direction_veto"] for pair in direction_pairs),
                        "reliability_checks": checks, "flow_dependence_checks": flow_checks,
                        "effective_response_supported": bool(all(checks.values())),
                        "flow_dependence_supported": bool(all(checks.values()) and all(flow_checks.values())),
                        "effective_delay_estimate_s": None if not all(checks.values()) else
                        float(np.median([row["conditional_delay_median_s"] for row in linear])),
                        "physical_transport_claim": False,
                        "note": "conditional effective response only; negative lag is diagnostic and no constrained trend verifies physics"})
    return summary


def run_phase(phase, cfg):
    seeds = cfg[f"{phase}_seeds"]
    development_protocol = None
    if phase == "confirmation":
        development_protocol = json.loads((REPORT / "optimization_development.json").read_text(encoding="utf-8"))
        check_frozen(development_protocol, cfg, ".venv/Scripts/python.exe -m B.q2.optimized --phase confirmation")
    all_heats = heats()
    if phase == "development":
        flow_rows, flow_choice = flow_development(cfg)
        csv_write(REPORT / "optimization_flow_development.csv", flow_rows)
        write_json(REPORT / "optimization_flow_selection.json", flow_choice)
    else:
        knot = development_protocol["selected_knot_s"]
        external_choice = json.loads((REPORT / "optimization_flow_selection.json").read_text(encoding="utf-8"))
        if external_choice["selected_knot_s"] != knot:
            raise RuntimeError("External flow choice differs from frozen development knot")
        flow_rows, flow_choice = flow_development(cfg, seeds=seeds, knots=[knot], select=False)
        csv_write(REPORT / "optimization_flow_confirmation.csv", flow_rows)
        write_json(REPORT / "optimization_flow_confirmation.json", flow_choice)
    knot = flow_choice["selected_knot_s"]
    prepared = prepare_real(all_heats, cfg, knot)
    if phase == "development":
        save_processed(prepared, cfg, knot)

    phase_scores, phase_models, phase_predictions, phase_selection_scores = [], [], [], []
    phase_summaries, phase_profiles, phase_groups = [], [], []
    phase_direction, phase_direction_training = [], []
    for gas_index, gas in enumerate(("CO2", "CO")):
        items = [{"heat_id": item["heat"].heat_id, "data": item["gases"][gas_index]}
                 for item in prepared]
        nested = nested_evaluate(items, cfg, detailed=True)
        profile_rows, selected, profile = full_profiles(items, cfg)
        direction_items = [{"heat_id": item["heat"].heat_id, "processed": item["processed"],
                            "gas_index": gas_index+1} for item in prepared]
        direction_rows, direction_training = signed_direction(direction_items, cfg)
        phase_scores.extend(nested["scores"])
        phase_models.extend(nested["fold_models"])
        phase_predictions.extend(nested["predictions"])
        phase_selection_scores.extend(nested["selection_scores"])
        phase_profiles.extend(profile_rows)
        phase_groups.extend(flow_groups(items, selected, nested, cfg))
        phase_direction.extend(dict(row, gas=gas) for row in direction_rows)
        phase_direction_training.extend(dict(row, gas=gas) for row in direction_training)
        phase_summaries.append((gas, nested, profile, direction_rows))
        print(f"real {gas}: nested LOHO and signed direction complete", flush=True)
    development_folds_reproduced = None
    if phase == "confirmation":
        development_models = json.loads((REPORT / "optimization_fold_models_development.json").read_text(encoding="utf-8"))
        if phase_models != development_models:
            raise RuntimeError("Confirmation did not reproduce development fold choices, train IDs and coefficients")
        development_folds_reproduced = True
    csv_write(REPORT / f"optimization_scores_{phase}.csv", phase_scores)
    csv_write(REPORT / f"optimization_profiles_{phase}.csv", phase_profiles)
    csv_write(REPORT / f"optimization_flow_groups_{phase}.csv", phase_groups)
    csv_write(REPORT / f"optimization_signed_direction_{phase}.csv", phase_direction)
    write_json(REPORT / f"optimization_fold_models_{phase}.json", phase_models)
    csv_write(OUT / f"{phase}_predictions.csv", phase_predictions)
    csv_write(OUT / f"{phase}_selection_scores.csv", phase_selection_scores)
    csv_write(OUT / f"{phase}_signed_direction_training.csv", phase_direction_training)

    synthetic_rows, synthetic_predictions, synthetic_gate, synthetic_direction, synthetic_direction_training = synthetic_phase(cfg, seeds, knot)
    csv_write(REPORT / f"optimization_synthetic_{phase}.csv", synthetic_rows)
    csv_write(REPORT / f"optimization_signed_direction_synthetic_{phase}.csv", synthetic_direction)
    csv_write(OUT / f"{phase}_synthetic_predictions.csv", synthetic_predictions)
    csv_write(OUT / f"{phase}_signed_direction_synthetic_training.csv", synthetic_direction_training)
    combined_summary = []
    for gas, nested, profile, direction_rows in phase_summaries:
        gas_summary = summarize(nested, profile, synthetic_gate, direction_rows, cfg)
        combined_summary.extend(row for row in gas_summary if row["gas"] == gas)
    summary = {"phase": phase, "selected_knot_s": knot, "synthetic_gate": synthetic_gate,
               "development_folds_reproduced": development_folds_reproduced,
               "families": combined_summary, "real_heat_scope": "same ten heats reused; reanalysis only",
               "dynamic_history": "offline identification diagnostic unavailable at input t for Q3",
               "no_q_baseline": "best inner-selected history-only/history+trend per fold",
               "common_targets": "identical raw target/history support for all six families"}
    write_json(REPORT / f"optimization_summary_{phase}.json", summary)
    selection_rows = [{"held_out_heat_id": model["held_out_heat_id"], "gas": model["gas"],
                       "family": model["family"], "candidate_id": model["selected_candidate"]["id"],
                       "inner_mae": model["inner_mae"],
                       "train_heat_ids": ";".join(model["train_heat_ids"])}
                      for model in phase_models]
    csv_write(REPORT / f"optimization_selections_{phase}.csv", selection_rows)

    detector_rows = detector_comparison(cfg, seeds)
    csv_write(REPORT / f"optimization_detectors_{phase}.csv", detector_rows)
    prior = []
    if phase == "confirmation":
        prior = json.loads((OUT / "development_reconstruction_positions.json").read_text(encoding="utf-8"))
        prior = [tuple(row[:3]) for row in prior]
    details, aggregate, positions = real_reconstruction(all_heats, cfg, seeds, prior)
    if phase == "confirmation" and set(map(tuple, positions)) & set(prior):
        raise RuntimeError("Development/confirmation reconstruction positions overlap")
    csv_write(OUT / f"{phase}_reconstruction_details.csv", details)
    csv_write(REPORT / f"optimization_reconstruction_{phase}.csv", aggregate)
    write_json(OUT / f"{phase}_reconstruction_positions.json", positions)
    if phase == "development":
        csv_write(REPORT / "optimization_temporal_stability.csv", temporal_stability(prepared, cfg))
        csv_write(REPORT / "optimization_knot_sensitivity.csv", knot_sensitivity(prepared, cfg))
        fixed_scores, fixed_models, fixed_predictions, fixed_selections = fixed_only_sensitivity(prepared, cfg)
        csv_write(REPORT / "optimization_fixed_only_sensitivity.csv", fixed_scores)
        write_json(REPORT / "optimization_fixed_only_models.json", fixed_models)
        csv_write(OUT / "development_fixed_only_predictions.csv", fixed_predictions)
        csv_write(OUT / "development_fixed_only_selection_scores.csv", fixed_selections)
        write_json(OUT / "q3_interface.json", {
            "flow": None, "dynamic_history": None, "effective_delay_function": None,
            "status": "offline_only_no_causal_q3_feature",
            "reason": "IntegralFlow uses the full heat and y(s-5) is unavailable at input t",
            "conditional_delay_outputs": "optimization scores/groups only; not Q3 alignment",
            "profile_support": "near-optimal support, not confidence intervals",
            "negative_lag": "signed diagnostic only, never a physical estimate"})

    protocol = {"phase": phase, "manifest": manifest(
        f".venv/Scripts/python.exe -m B.q2.optimized --phase {phase}", cfg),
        "config": cfg, "selected_knot_s": knot, "seeds": seeds,
        "synthetic_gate": synthetic_gate,
        "development_folds_reproduced": development_folds_reproduced,
        "reconstruction_exclusions": {"historical_position_count": len(historical_positions()),
                                      "new_position_count": len(positions),
                                      "development_confirmation_overlap": 0,
                                      "boundary_masks": "unsupported; old endpoints not reused"},
        "limitations": ["offline full-heat flow", "dynamic history unavailable at input t",
                        "empirical synthetic stress, not formal p-values",
                        "conditional model delays are not proven transport times"]}
    write_json(REPORT / f"optimization_{phase}.json", protocol)
    print(f"{phase} complete; selected knot {knot:g}s; controlled gate={synthetic_gate['passed']}", flush=True)
    return protocol


def verify(cfg):
    protocol = json.loads((REPORT / "optimization_development.json").read_text(encoding="utf-8"))
    check_frozen(protocol, cfg, ".venv/Scripts/python.exe -m B.q2.optimized --phase verify")
    knot = protocol["selected_knot_s"]
    rows = []
    for heat in heats():
        p = robust_signals(heat, cfg["cleaning"], knot_s=knot)
        path = OUT / "processed" / f"{heat.heat_id}.npz"
        with np.load(path) as saved:
            arrays = {"raw": p["raw"], "clean_observations": p["clean_observations"],
                      "fitted_Q_m3": p["signals"][0](p["time_s"]), "q_m3_s": p["flow"],
                      "Q_residual_m3": p["signals"][0].residuals, "bad": p["bad"],
                      "influence": p["influence"],
                      "gas_integrals_m3": np.column_stack([s.integral(p["time_s"]) for s in p["signals"][1:]])}
            reproduced = {name: bool(np.array_equal(value, saved[name], equal_nan=True))
                          for name, value in arrays.items()}
        dense = np.linspace(p["time_s"][0], p["time_s"][-1], 20001)
        q = p["signals"][0](dense, derivative=1)
        independent = float(np.trapezoid(q, dense))
        endpoint = float(p["signals"][0](p["time_s"][-1])-p["signals"][0](p["time_s"][0]))
        gas_checks = []
        for signal in p["signals"][1:]:
            for start, end, pp in signal.segments:
                analytic = float(pp.integrate(start, end))
                grid = np.linspace(start, end, 10001)
                numeric = float(np.trapezoid(pp(grid), grid))
                gas_checks.append(abs(analytic-numeric) < 1e-5*max(1, abs(analytic)))
        passed = bool(all(reproduced.values()) and np.min(q) >= -1e-12 and
                      abs(independent-endpoint) < 1e-6*max(1, abs(endpoint)) and all(gas_checks))
        if not passed:
            raise RuntimeError(f"Independent reproduction failed for {heat.heat_id}: {reproduced}")
        rows.append({"heat_id": heat.heat_id, "arrays_exactly_reproduced": reproduced,
                     "min_dense_q_m3_s": float(np.min(q)),
                     "q_integral_minus_delta_Q_m3": independent-endpoint,
                     "gas_integral_checks": len(gas_checks), "passed": passed})
    result = {"manifest": manifest(".venv/Scripts/python.exe -m B.q2.optimized --phase verify", cfg),
              "official_input_hashes_unchanged": True, "heats": rows,
              "all_passed": all(row["passed"] for row in rows)}
    write_json(REPORT / "optimization_verification.json", result)
    print("verify: ten heats, independent q/gas integrals and frozen hashes passed", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=("development", "confirmation", "verify"))
    args = parser.parse_args()
    cfg = load_config()
    if args.phase == "verify":
        verify(cfg)
    else:
        run_phase(args.phase, cfg)


if __name__ == "__main__":
    main()
