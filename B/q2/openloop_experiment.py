"""Frozen nested-heat evaluation of the offline oxygen-response models."""

import argparse
from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import scipy

from B.q1.io import ROOT, discover, hash_file, load_heat, write_json
from .common import csv_write
from .input_evidence import audit_inputs
from .openloop import TransportClock, design_matrix, make_features
from .robust import robust_signals


SOURCE = Path(__file__).parent
OUT = ROOT / "B/output/q2_openloop"
REPORT = ROOT / "B/reports/q2/openloop"
CONFIG_PATH = SOURCE / "openloop_config.json"
GASES = ("CO2", "CO")
FAMILIES = ("baseline", "zero", "fixed", "clock_free", "clock_nonincreasing")


@dataclass(frozen=True)
class Candidate:
    response_s: float
    d_ref_s: float
    beta: float
    initial_mode: str
    include_input: bool = True

    @property
    def id(self):
        if not self.include_input:
            return f"baseline:T{self.response_s:g}"
        return f"T{self.response_s:g}:d{self.d_ref_s:g}:b{self.beta:g}:{self.initial_mode}"


def candidates(cfg, kind, admissible_betas):
    delays = cfg["delays_ref_s"]
    if kind == "signed":
        positive = [d for d in delays if d > 0]
        delays = positive + [-d for d in positive]
    elif kind == "early":
        delays = [d for d in delays if d <= cfg["early_max_delay_s"]]
    result = [] if kind == "signed" else [
        Candidate(t, 0, 0, "unused", False) for t in cfg["response_s"]
    ]
    for d in delays:
        betas = [0] if d == 0 or kind == "signed" else admissible_betas
        result.extend(Candidate(t, d, b, mode) for b in betas
                      for t in cfg["response_s"] for mode in cfg["initial_modes"])
    return result


def family_candidates(grid, kind, initial_mode=None):
    dynamic = [c for c in grid if c.include_input and
               (initial_mode is None or c.initial_mode == initial_mode)]
    if kind == "signed":
        return {name: [c for c in dynamic if c.d_ref_s * sign > 0]
                for name, sign in (("positive", 1), ("negative", -1))}
    return {
        "baseline": [c for c in grid if not c.include_input],
        "zero": [c for c in dynamic if c.d_ref_s == 0 and c.beta == 0],
        "fixed": [c for c in dynamic if c.beta == 0],
        "clock_free": dynamic,
        "clock_nonincreasing": [c for c in dynamic if c.beta >= 0],
    }


def prepare_heats(raw_heats, cfg):
    return {heat.heat_id: robust_signals(heat, cfg["cleaning"], knot_s=cfg["oxygen_knot_s"])
            for heat in raw_heats}


def prepare_targets(processed, cfg, kind, grid):
    """Give every candidate the same original gas rows within each heat and gas."""
    result = {}
    start, end_guard = cfg[f"{kind}_grid_s"]
    for heat_id, heat in processed.items():
        time = heat["time_s"]
        nominal = np.arange(start, time[-1] - end_guard + 1e-9, cfg["target_stride_s"])
        indices = np.searchsorted(time, nominal)
        exact = time[indices] == nominal
        idx = indices[exact]
        flow = heat["signals"][0]
        oxygen = flow(time[idx]) - float(flow(time[0]))
        common = np.ones(len(idx), dtype=bool)
        features = {}
        rejected = {}
        for beta in sorted({c.beta for c in grid if c.include_input}):
            try:
                TransportClock(flow, beta, cfg["q_ref_m3_s"])
            except ValueError as exc:
                rejected[beta] = str(exc)
        for c in grid:
            if not c.include_input or rejected:
                continue
            full = make_features(time, flow, c.d_ref_s, c.beta, c.response_s,
                                 c.initial_mode, cfg["q_ref_m3_s"])
            common &= full["clock_support"][idx] & np.isfinite(full["response"][idx])
            features[c] = {key: full[key][idx] for key in
                           ("response", "input_t_s", "effective_delay_s", "input_flow")}
            features[c]["minimum_speed"] = full["metadata"]["minimum_speed"]
            features[c]["maximum_speed"] = float(np.max(
                1 + c.beta * (flow.coefficients / cfg["q_ref_m3_s"] - 1)))
        for gas_k, gas in enumerate(GASES, 1):
            y = heat["raw"][idx, gas_k]
            trusted = common & np.isfinite(y) & ~heat["influence"][idx, gas_k]
            coverage = float(trusted.sum() / max(len(nominal), 1))
            all_zero = bool(np.all(heat["raw"][:, gas_k] == 0))
            status = "scored"
            if rejected:
                status, coverage = "inadmissible_clock_common_support", 0.
                trusted[:] = False
            elif all_zero:
                status = "all_zero"
            elif coverage < cfg["minimum_coverage"] or not trusted.any():
                status = "insufficient_coverage"
            result.setdefault(gas, {})[heat_id] = {
                "s": time[idx][trusted], "oxygen": oxygen[trusted], "y": y[trusted],
                "features": {c: {key: value[trusted] if isinstance(value, np.ndarray) else value
                                 for key, value in feat.items()} for c, feat in features.items()},
                "coverage": coverage, "status": status, "nominal_n": len(nominal),
                "inadmissible_betas": rejected,
            }
    return result


def qr_compress(x, y):
    q, r = np.linalg.qr(x / np.sqrt(len(y)), mode="reduced")
    return r, q.T @ (y / np.sqrt(len(y)))


def fit_qr(blocks, train_ids):
    """Equal-heat weighted LS on stacked thin QR blocks, including rank loss."""
    x, y = zip(*(blocks[heat_id] for heat_id in train_ids))
    return np.linalg.lstsq(np.vstack(x), np.concatenate(y), rcond=None)[0]


def _metric(y, prediction):
    error = prediction - y
    return {
        "mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error**2))),
        "negative_prediction_fraction": float(np.mean(prediction < 0)),
    }


def profile_rows(scores, family_grid, cfg):
    best = min(scores[c] for c in family_grid)
    near = {c for c in family_grid if scores[c] <= best * (1 + cfg["profile_relative_loss"])}
    delays = [c.d_ref_s for c in near]
    limits = [c.d_ref_s for c in family_grid]
    summary = {
        "profile_delay_min_s": float(min(delays)), "profile_delay_max_s": float(max(delays)),
        "profile_width_s": float(max(delays) - min(delays)),
        "profile_touches_delay_boundary": min(delays) == min(limits) or max(delays) == max(limits),
        "profile_response_min_s": min(c.response_s for c in near),
        "profile_response_max_s": max(c.response_s for c in near),
        "profile_beta_min": min(c.beta for c in near),
        "profile_beta_max": max(c.beta for c in near),
        "profile_touches_max_response": (
            max(c.response_s for c in near) == max(c.response_s for c in family_grid)),
        "profile_near_n": len(near),
    }
    return near, summary


def _make_designs(data, candidate, nuisance):
    records = {}
    for heat_id, rows in data.items():
        if rows["status"] != "scored":
            continue
        feat = rows["features"].get(candidate)
        design = design_matrix(rows["s"], rows["oxygen"],
                               feat["response"] if feat else None, candidate.response_s,
                               nuisance, candidate.include_input)
        records[heat_id] = (design, qr_compress(design, rows["y"]))
    return records


def _predictions(rows, selected, predicted, fields):
    feat = rows["features"].get(selected, {})
    for i, (s, y, pred) in enumerate(zip(rows["s"], rows["y"], predicted)):
        yield {**fields, "candidate_id": selected.id, "s_s": float(s), "y": float(y),
               "prediction": float(pred), "t_s": float(feat["input_t_s"][i]) if feat else None,
               "delay_s": float(feat["effective_delay_s"][i]) if feat else None,
               "input_q_m3_s": float(feat["input_flow"][i]) if feat else None}


def nested_evaluate(data, grid, cfg, nuisance, kind, gas, collect_inner=True,
                    init_sensitivities=False):
    """Hold a heat out before combining any QR block or constructing a profile."""
    ids = sorted(data)
    eligible = [i for i in ids if data[i]["status"] == "scored"]
    families = family_candidates(grid, kind)
    if init_sensitivities:
        for mode in cfg["initial_modes"]:
            families.update({f"{name}_{mode}": members for name, members in
                             family_candidates(grid, kind, mode).items() if name != "baseline"})
    inner_rows, folds, predictions, profiles, curves = [], [], [], [], []
    designs = {c: _make_designs(data, c, nuisance) for c in grid}
    # Outer/inner exclusions are an unordered pair, so each training fit is reusable.
    pair_losses = {}
    for c, design in designs.items():
        blocks = {h: record[1] for h, record in design.items()}
        for i, a in enumerate(eligible):
            for b in eligible[i+1:]:
                train = [h for h in eligible if h not in (a, b)]
                if not train:
                    continue
                coefficients = fit_qr(blocks, train)
                for outer, inner in ((a, b), (b, a)):
                    y = data[inner]["y"]
                    pred = design[inner][0] @ coefficients
                    pair_losses[outer, inner, c] = float(np.mean(np.abs(y - pred)))
    for outer in ids:
        rows = data[outer]
        train = [h for h in eligible if h != outer]
        fields = {"kind": kind, "gas": gas, "nuisance": nuisance, "heat_id": outer}
        status = rows["status"]
        if status == "scored" and len(train) < 2:
            status = "insufficient_training_heats"
        common = {**fields, "status": status, "coverage": rows["coverage"],
                  "n": len(rows["y"]), "nominal_n": rows["nominal_n"],
                  "inadmissible_betas": rows["inadmissible_betas"], "train_heat_ids": train}
        if status != "scored":
            folds.extend({**common, "family": family} for family in families)
            continue
        scores = {c: float(np.mean([pair_losses[outer, inner, c] for inner in train])) for c in grid}
        if collect_inner:
            inner_rows.extend({**fields, **asdict(c), "candidate_id": c.id,
                               "validation_heat_id": inner, "mae": pair_losses[outer, inner, c],
                               "train_heat_ids": [h for h in train if h != inner]}
                              for c in grid for inner in train)
        for family, members in families.items():
            selected = min(members, key=lambda c: scores[c])
            near, profile = profile_rows(scores, members, cfg)
            blocks = {h: rec[1] for h, rec in designs[selected].items()}
            coefficients = fit_qr(blocks, train)
            predicted = designs[selected][outer][0] @ coefficients
            dynamic = rows["features"].get(selected, {})
            details = {**fields, "family": family}
            folds.append({**common, **asdict(selected), "family": family,
                          "candidate_id": selected.id, "inner_mae": scores[selected],
                          "coefficients": coefficients.tolist(), **_metric(rows["y"], predicted),
                          **profile, "clock_minimum_speed": dynamic.get("minimum_speed"),
                          "clock_maximum_speed": dynamic.get("maximum_speed")})
            predictions.extend(_predictions(rows, selected, predicted, details))
            profiles.extend({**details, **asdict(c), "candidate_id": c.id, "inner_mae": scores[c],
                             "near_optimal": c in near} for c in members)
            if selected.include_input and kind != "signed":
                for q in cfg["report_q_m3_s"]:
                    q_ref = cfg["q_ref_m3_s"]
                    delay = selected.d_ref_s / (1 + selected.beta * (q / q_ref - 1))
                    interval = [c.d_ref_s / (1 + c.beta * (q / q_ref - 1)) for c in near]
                    q_radius = cfg["q_support_radius_m3_s"]
                    supported = [h for h in train if np.any(
                        np.abs(data[h]["features"][selected]["input_flow"] - q) <= q_radius)]
                    curves.append({**details, "q_m3_s": q, "delay_s": delay,
                                   "near_min_s": min(interval), "near_max_s": max(interval),
                                   "near_width_s": max(interval) - min(interval),
                                   "supporting_training_heats": supported, "support_n": len(supported),
                                   "interpretation": "steady-clock model; near-optimal range, not CI"})
    return {"folds": folds, "inner": inner_rows, "predictions": predictions,
            "profiles": profiles, "curves": curves}


def evaluate_suite(processed, cfg, kind, initial_sensitivities=False, collect_inner=True,
                   nuisances=None):
    grid = candidates(cfg, kind, cfg["betas"])
    target = prepare_targets(processed, cfg, kind, grid)
    merged = {key: [] for key in ("folds", "inner", "predictions", "profiles", "curves")}
    for gas in GASES:
        for nuisance in cfg["nuisances"] if nuisances is None else nuisances:
            result = nested_evaluate(target[gas], grid, cfg, nuisance, kind, gas,
                                     collect_inner, initial_sensitivities)
            for key, rows in result.items():
                merged[key].extend(rows)
    return merged


def save_suite(suite, phase, name):
    for key, rows in suite.items():
        external = key in ("inner", "predictions", "profiles")
        folder = OUT if external else REPORT
        csv_write(folder / phase / f"{name}_{key}.csv", rows)
    # Models and metrics retain typed coefficients and training IDs for reproducibility.
    write_json(REPORT / phase / f"{name}_folds.json", suite["folds"])


def _gain(baseline, proposed):
    return (baseline - proposed) / baseline if baseline > 0 else 0.


def _direction(signed, cfg):
    pairs = {}
    for row in signed["folds"]:
        key = (row["gas"], row["nuisance"], row["heat_id"])
        if row["status"] == "scored":
            pairs.setdefault(key, {})[row["family"]] = row["mae"]
    result = {}
    threshold = cfg["reliability"]["direction_veto_gain"]
    for key, pair in pairs.items():
        if "positive" in pair and "negative" in pair:
            result[key] = _gain(pair["positive"], pair["negative"]) >= threshold
    return result


def acceptance_rows(suite, signed, cfg):
    """Fold decisions depend on held-out errors and training-only profiles."""
    direction = _direction(signed, cfg)
    groups = {}
    for row in suite["folds"]:
        if row["family"] in FAMILIES:
            key = (row["gas"], row["nuisance"], row["heat_id"])
            groups.setdefault(key, {})[row["family"]] = row
    thresholds = cfg["reliability"]
    output = []
    for (gas, nuisance, heat_id), families in groups.items():
        for family in ("fixed", "clock_free", "clock_nonincreasing"):
            active = families[family]
            row = {"gas": gas, "nuisance": nuisance, "heat_id": heat_id,
                   "family": family, "status": active["status"], "accepted_delay": False,
                   "accepted_decreasing": False}
            if active["status"] != "scored":
                output.append(row)
                continue
            base = families["baseline"]
            fixed = families["fixed"]
            veto = direction.get((gas, nuisance, heat_id))
            no_input_gain = _gain(base["mae"], active["mae"])
            fixed_gain = _gain(fixed["mae"], active["mae"])
            profile_ok = (active["profile_width_s"] <= thresholds["maximum_profile_width_s"]
                          and not active["profile_touches_delay_boundary"])
            valid = (profile_ok and veto is False and active["d_ref_s"] > 0 and
                     no_input_gain >= thresholds["minimum_no_input_gain"])
            row.update(accepted_delay=valid, accepted_decreasing=bool(
                valid and family != "fixed" and active["beta"] > 0
                and fixed_gain >= thresholds["minimum_fixed_gain"]),
                no_input_gain=no_input_gain, fixed_gain=fixed_gain,
                profile_ok=profile_ok, direction_available=veto is not None,
                direction_veto=veto, beta=active["beta"], d_ref_s=active["d_ref_s"],
                response_s=active["response_s"], candidate_id=active["candidate_id"])
            output.append(row)
    return output


def assessment(suite, signed, cfg):
    accepted = acceptance_rows(suite, signed, cfg)
    thresholds = cfg["reliability"]
    result = []
    for gas in GASES:
        for nuisance in cfg["nuisances"]:
            for family in ("fixed", "clock_free", "clock_nonincreasing"):
                scored = [r for r in accepted if r["gas"] == gas and r["nuisance"] == nuisance
                          and r["family"] == family and r["status"] == "scored"]
                if not scored:
                    continue
                folds = [r for r in suite["folds"] if r["gas"] == gas and r["nuisance"] == nuisance
                         and r["status"] == "scored"]
                selected = [r for r in folds if r["family"] == family]
                floor = thresholds["minimum_valid_heats"]
                n = len(scored)
                base_mae = float(np.mean([r["mae"] for r in folds if r["family"] == "baseline"]))
                fixed_mae = float(np.mean([r["mae"] for r in folds if r["family"] == "fixed"]))
                mae = float(np.mean([r["mae"] for r in selected]))
                support = {}
                for q in cfg["report_q_m3_s"]:
                    curves = [r for r in suite["curves"] if r["gas"] == gas and
                              r["nuisance"] == nuisance and r["family"] == family and
                              r["q_m3_s"] == q and r["support_n"] >= floor and
                              r["near_width_s"] <= thresholds["maximum_profile_width_s"]]
                    support[str(q)] = [r["heat_id"] for r in curves]
                gain = _gain(base_mae, mae)
                gain_fixed = _gain(fixed_mae, mae)
                fraction_improved = sum(r["no_input_gain"] > 0 for r in scored) / n
                positive_beta = sum(r["beta"] > 0 for r in scored) / n
                direction_ok = all(r["direction_available"] and not r["direction_veto"] for r in scored)
                profile_n = sum(r["profile_ok"] for r in scored)
                valid = (n >= floor and profile_n >= floor and direction_ok and
                         gain >= thresholds["minimum_no_input_gain"] and
                         fraction_improved >= thresholds["minimum_improved_fraction"])
                other = [r["mae"] for r in selected if r["heat_id"] != "6C02057"]
                high = [r["mae"] for r in selected if r["heat_id"] == "6C02057"]
                result.append({
                    "gas": gas, "nuisance": nuisance, "family": family, "scored_n": n,
                    "mae": mae, "baseline_mae": base_mae, "fixed_mae": fixed_mae,
                    "mae_6C02057": high[0] if high else None,
                    "mae_other_heats": float(np.mean(other)) if other else None,
                    "gain_vs_baseline": gain, "gain_vs_fixed": gain_fixed,
                    "improved_fraction": fraction_improved, "direction_ok": direction_ok,
                    "interior_narrow_profiles_n": profile_n, "positive_beta_fraction": positive_beta,
                    "steady_flow_supported_narrow_profile_folds": support,
                    "supports_effective_delay": valid,
                    "supports_decreasing_delay": bool(
                        valid and family == "clock_free" and
                        gain_fixed >= thresholds["minimum_fixed_gain"] and
                        positive_beta >= thresholds["minimum_positive_beta_fraction"] and
                        all(len(h) >= floor for h in support.values())),
                })
    return accepted, result


def flow_support(processed):
    output = []
    for heat_id, heat in processed.items():
        t, flow = heat["time_s"], heat["signals"][0]
        q = flow(t, derivative=1)
        progress = flow(t) - float(flow(t[0]))
        fraction = progress / progress[-1] if progress[-1] > 0 else np.zeros_like(progress)
        groups = [("all", np.ones(len(q), dtype=bool)), ("low", fraction < 1/3),
                  ("middle", (fraction >= 1/3) & (fraction < 2/3)), ("high", fraction >= 2/3)]
        for segment, mask in groups:
            values = q[mask]
            row = {"heat_id": heat_id, "oxygen_progress_segment": segment, "n": len(values)}
            if len(values):
                quantiles = np.quantile(values, [.1, .5, .9, .99])
                row.update(dict(zip(("q10", "q50", "q90", "q99"), map(float, quantiles))))
                row["maximum"] = float(np.max(values))
                row["q_gt_8_count"] = int(np.sum(values > 8))
            output.append(row)
    return output


def save_input_evidence(raw_heats, prepared):
    evidence = audit_inputs(raw_heats, [prepared[h.heat_id] for h in raw_heats])
    write_json(OUT / "input_evidence_full.json", evidence)
    compact = {key: value for key, value in evidence.items() if key != "heats"}
    compact["heats"] = [{key: row[key] for key in (
        "heat_id", "repeat_fraction_valid_adjacent_pairs", "top_oxygen_increments",
        "suspicious_oxygen_updates", "joint_gas_drops", "descriptive_gas_anchors")}
        for row in evidence["heats"]]
    write_json(REPORT / "input_evidence_summary.json", compact)


def _synthetic_error(selected_predictions, truth, time):
    if truth["true_input_t_s"] is None or not selected_predictions:
        return {"known_error_n": 0, "known_delay_mae_s": None, "known_delay_median_abs_s": None}
    gas = selected_predictions[0]["gas"]
    label_time = np.array([p["s_s"] for p in selected_predictions])
    indices = np.searchsorted(time, label_time)
    estimate = np.array([p["t_s"] for p in selected_predictions], dtype=float)
    held_truth = truth["held_true_input_t_s"][gas][indices]
    error = np.abs(estimate - held_truth)
    error = error[np.isfinite(error)]
    return {
        "known_error_n": len(error),
        "known_delay_mae_s": float(np.mean(error)) if len(error) else None,
        "known_delay_median_abs_s": float(np.median(error)) if len(error) else None,
    }


def _synthetic_parameter_errors(row, truth, cfg):
    gas = row["gas"]
    true_d_ref, true_beta = truth["d_ref"], truth["beta"]
    true_response = truth["response_s"][gas]
    result = {"true_d_ref_s": true_d_ref, "true_beta": true_beta, "true_response_s": true_response,
              "abs_d_ref_error_s": None, "abs_response_error_s": None,
              "steady_delay_curve_mae_s": None, "beta_sign_correct": None}
    if row["status"] != "scored":
        return result
    if true_response is not None:
        result["abs_response_error_s"] = abs(row["response_s"] - true_response)
    if true_d_ref is not None:
        result["abs_d_ref_error_s"] = abs(row["d_ref_s"] - true_d_ref)
    if true_beta is not None:
        result["beta_sign_correct"] = bool(np.sign(row["beta"]) == np.sign(true_beta))
    if true_d_ref is not None and true_beta is not None:
        start, end, count = cfg["synthetic_curve_q_grid"]
        q = np.linspace(start, end, count)
        offset = q / cfg["q_ref_m3_s"] - 1
        predicted = row["d_ref_s"] / (1 + row["beta"] * offset)
        expected = true_d_ref / (1 + true_beta * offset)
        result["steady_delay_curve_mae_s"] = float(np.mean(np.abs(predicted - expected)))
    return result


def evaluate_synthetic(cfg, phase):
    from .openloop_synthetic import SCENARIOS, synthetic_heat

    summaries = []
    for scenario in SCENARIOS:
        cases = [synthetic_heat(seed, scenario, cfg["synthetic_duration_s"])
                 for seed in cfg[f"{phase}_seeds"]]
        truth = {heat.heat_id: (value, heat.time_s) for heat, value in cases}
        prepared = prepare_heats([heat for heat, _ in cases], cfg)
        main = evaluate_suite(prepared, cfg, "main")
        signed = evaluate_suite(prepared, cfg, "signed")
        save_suite(main, phase, f"synthetic_{scenario}")
        save_suite(signed, phase, f"synthetic_{scenario}_signed")
        accepted, assessment_rows = assessment(main, signed, cfg)
        write_json(REPORT / phase / f"synthetic_{scenario}_assessment.json", assessment_rows)
        predictions = {}
        for p in main["predictions"] + signed["predictions"]:
            key = (p["gas"], p["nuisance"], p["heat_id"], p["family"])
            predictions.setdefault(key, []).append(p)
        diagnostics = [{"gas": r["gas"], "nuisance": r["nuisance"], "heat_id": r["heat_id"],
                        "family": r["family"], "status": r["status"], "beta": r.get("beta"),
                        "d_ref_s": r.get("d_ref_s"), "response_s": r.get("response_s"),
                        "accepted_delay": False, "accepted_decreasing": False,
                        "diagnostic_only": True}
                       for r in main["folds"] + signed["folds"]
                       if r["family"] in ("zero", "positive", "negative")]
        for row in accepted + diagnostics:
            value, time = truth[row["heat_id"]]
            key = tuple(row[field] for field in ("gas", "nuisance", "heat_id", "family"))
            error = _synthetic_error(predictions.get(key, []), value, time)
            parameters = _synthetic_parameter_errors(row, value, cfg)
            summaries.append({**row, **error, **parameters, "scenario": scenario})
        print(f"Synthetic {scenario} complete", flush=True)
    csv_write(REPORT / phase / "synthetic_acceptance.csv", summaries)
    return summaries


def _gas_control_gate(primary, cfg):
    thresholds = cfg["reliability"]
    negative = [r for r in primary if r["scenario"] in
                ("leading", "independent", "shared_stage", "all_zero", "zero_delay")]
    reverse = [r for r in primary if r["scenario"] == "reverse_flow"]
    fixed = [r for r in primary if r["scenario"] == "fixed"]
    positive = [r for r in primary if r["scenario"] in ("fixed", "flow", "reverse_flow")]
    accepted = [r for r in positive if r["accepted_delay"]]
    correct = [r for r in accepted if r["known_delay_median_abs_s"] is not None and
               r["known_delay_median_abs_s"] <= thresholds["known_delay_tolerance_s"]]
    false_accepts = sum(r["accepted_delay"] for r in negative)
    reverse_false_accepts = sum(r["accepted_decreasing"] for r in reverse)
    fixed_false_accepts = sum(r["accepted_decreasing"] for r in fixed)
    rate = false_accepts / len(negative) if negative else None
    fixed_rate = fixed_false_accepts / len(fixed) if fixed else None
    accuracy = len(correct) / len(accepted) if accepted else None
    passed = (rate is not None and rate <= thresholds["maximum_negative_acceptance"] and
              accuracy is not None and accuracy >= thresholds["minimum_accepted_positive_within_tolerance"]
              and fixed_rate is not None and fixed_rate <= thresholds["maximum_fixed_false_decreasing"]
              and bool(reverse) and reverse_false_accepts == 0)
    return {
        "negative_n": len(negative), "negative_accepts": false_accepts,
        "negative_acceptance_rate": rate, "reverse_n": len(reverse),
        "reverse_accepted_decreasing": reverse_false_accepts, "fixed_n": len(fixed),
        "fixed_accepted_decreasing": fixed_false_accepts,
        "fixed_false_decreasing_rate": fixed_rate, "positive_n": len(positive),
        "positive_accepted_n": len(accepted), "accepted_within_tolerance_n": len(correct),
        "accepted_within_tolerance_fraction": accuracy, "passed": passed,
    }


def synthetic_gate(rows, cfg):
    """Both paired gas channels must pass their own control checks."""
    primary = [r for r in rows if r["nuisance"] == "oxygen" and r["family"] == "clock_free"]
    by_gas = {gas: _gas_control_gate([r for r in primary if r["gas"] == gas], cfg)
              for gas in GASES}
    return {"by_gas": by_gas, "passed": all(gate["passed"] for gate in by_gas.values()),
            "interpretation": "Paired gas measurements within each synthetic heat; gates checked separately"}


def manifest(cfg, phase):
    q2_names = ("openloop.py", "openloop_config.json", "openloop_experiment.py",
                "openloop_synthetic.py", "input_evidence.py", "robust.py", "core.py",
                "common.py", "config.json")
    dependencies = [SOURCE / name for name in q2_names] + [ROOT / "B/q1/io.py"]
    return {
        "command": f".venv/Scripts/python.exe -m B.q2.openloop_experiment --phase {phase}",
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
        "python_calamine": version("python-calamine"),
        "config": cfg,
        "code_sha256": {p.relative_to(ROOT).as_posix(): hash_file(p) for p in dependencies},
        "inputs": {h: hash_file(p) for _, h, p in discover(ROOT / "B/Data")},
        "scope": "offline reanalysis of ten previously inspected heats",
    }


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_manifest(frozen, current):
    for key in ("config", "code_sha256", "inputs"):
        if frozen[key] != current[key]:
            raise RuntimeError(f"Frozen {key} differs from the current experiment")


def _check_models(reference_phase, current_folds):
    expected = _read_json(REPORT / reference_phase / "real_main_folds.json")
    # JSON canonicalizes nullable and integer metadata in the same manner as the saved artifact.
    if expected != json.loads(json.dumps(current_folds, allow_nan=False)):
        raise RuntimeError(f"Real main fold models differ from {reference_phase}")


def run_phase(phase, cfg):
    current = manifest(cfg, phase)
    if phase != "development":
        check_manifest(_read_json(REPORT / "development_manifest.json"), current)
    raw_heats = [load_heat(path, {"sample_interval_s": .5}, ROOT / "B/output/q1/raw")
                 for _, _, path in discover(ROOT / "B/Data")]
    prepared = prepare_heats(raw_heats, cfg)
    main = evaluate_suite(prepared, cfg, "main", initial_sensitivities=True,
                          collect_inner=phase != "verify")
    print("Real main evaluation complete", flush=True)
    if phase != "development":
        _check_models("development", main["folds"])
    if phase == "verify":
        check_manifest(_read_json(REPORT / "confirmation_manifest.json"), current)
        _check_models("confirmation", main["folds"])
        write_json(REPORT / "verification.json", {
            "manifest": current, "main_fold_models_match_development_and_confirmation": True,
            "checked_folds": len(main["folds"]), "checked_predictions_recomputed": len(main["predictions"]),
        })
        print(f"Verified {len(main['folds'])} real fold models", flush=True)
        return
    signed = evaluate_suite(prepared, cfg, "signed")
    save_suite(main, phase, "real_main")
    save_suite(signed, phase, "real_signed")
    if phase == "development":
        save_input_evidence(raw_heats, prepared)
        save_suite(evaluate_suite(prepared, cfg, "early"), phase, "real_early")
        print("Real early sensitivity complete", flush=True)
        csv_write(REPORT / phase / "flow_support.csv", flow_support(prepared))
        for omit in cfg["omitted_heat_sensitivities"]:
            subset = {h: p for h, p in prepared.items() if h != omit}
            omitted = evaluate_suite(subset, cfg, "main")
            omitted_signed = evaluate_suite(subset, cfg, "signed")
            save_suite(omitted, phase, f"real_omit_{omit}")
            save_suite(omitted_signed, phase, f"real_omit_{omit}_signed")
            _, omitted_summary = assessment(omitted, omitted_signed, cfg)
            write_json(REPORT / phase / f"real_omit_{omit}_summary.json", omitted_summary)
            print(f"Real omit-{omit} sensitivity complete", flush=True)
    accepted, real_summary = assessment(main, signed, cfg)
    csv_write(REPORT / phase / "real_acceptance.csv", accepted)
    synthetic = synthetic_gate(evaluate_synthetic(cfg, phase), cfg)
    for row in real_summary:
        row["controlled_gate_passed"] = synthetic["passed"]
        row["controlled_gas_gate_passed"] = synthetic["by_gas"][row["gas"]]["passed"]
        row["supports_effective_delay"] &= synthetic["passed"]
        row["supports_decreasing_delay"] &= synthetic["passed"]
    write_json(REPORT / phase / "summary.json", {"real": real_summary, "synthetic_gate": synthetic})
    write_json(REPORT / f"{phase}_manifest.json", current)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("development", "confirmation", "verify"), required=True)
    args = parser.parse_args()
    run_phase(args.phase, _read_json(CONFIG_PATH))


if __name__ == "__main__":
    main()
