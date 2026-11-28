"""Reconcile nested event results with raw observations and independent fits."""

from collections import defaultdict

import numpy as np


GASES = ("CO2", "CO")
ATOL = 1e-7
RTOL = 1e-7


class _AuditFailure(ValueError):
    pass


def _require(condition, message):
    if not condition:
        raise _AuditFailure(message)


def _close(actual, expected, message):
    actual, expected = np.asarray(actual), np.asarray(expected)
    _require(actual.shape == expected.shape and np.allclose(actual, expected, atol=ATOL, rtol=RTOL),
             message)


def _fold_key(row):
    return row["held_out_heat_id"], row["gas"], row["family"]


def _option_key(row):
    return row["candidate_id"], row["ridge"]


def _index(rows, reject_duplicates=True):
    indexed = defaultdict(list)
    for row in rows:
        indexed[_fold_key(row)].append(row)
    if reject_duplicates:
        _require(all(len(group) == 1 for group in indexed.values()), "duplicate fold identity")
        return {key: group[0] for key, group in indexed.items()}
    return indexed


def _original_labels(records, prepared, summary):
    data, targets = prepared["data"], prepared["targets"]
    source = {row["heat_id"]: row for row in records}
    _require(len(source) == len(records), "duplicate heat in raw records")
    _require(source.keys() == data.keys() and targets.keys() <= data.keys(), "raw/prepared heat mismatch")
    labels = {}
    for heat, values in data.items():
        rows = targets.get(heat, ())
        indices = [row["raw_index"] for row in rows]
        raw_time = np.asarray(source[heat]["time_s"])
        raw_gas = np.asarray(source[heat]["gas"], dtype=float)
        _require(all(isinstance(i, (int, np.integer)) and 0 <= i < len(raw_time) for i in indices),
                 f"{heat}: raw index outside record")
        _require(len({(row["event_id"], row["raw_index"]) for row in rows}) == len(rows),
                 f"{heat}: repeat raw index within an event")
        _require(np.array_equal(raw_time[indices], [row["observation_s"] for row in rows]),
                 f"{heat}: observation time differs from raw time")
        _require(np.array_equal(raw_gas[indices], np.asarray(values["y"])),
                 f"{heat}: prepared labels differ from raw labels")
        labels[heat] = raw_gas[indices]
        summary["raw_target_rows"] += len(indices)
    return labels


def _least_squares(blocks, targets, ridge):
    """Fit stacked raw designs with explicit observation weights and ridge rows."""
    design = np.vstack(blocks)
    weights = np.concatenate([np.repeat(1 / len(block), len(block)) for block in blocks])
    features = design[:, 1:]
    reference = features[0]
    mean = reference + np.average(features - reference, axis=0, weights=weights)
    scale = np.sqrt(np.average((features - mean)**2, axis=0, weights=weights))
    scale[scale == 0] = 1
    standardized = np.column_stack([design[:, 0], (features - mean) / scale])
    root_weight = np.sqrt(weights)[:, None]
    weighted_design = standardized * root_weight
    weighted_y = np.vstack(targets) * root_weight
    if ridge:
        penalty = np.diag(np.r_[0.0, np.full(len(mean), np.sqrt(ridge))])
        weighted_design = np.vstack([weighted_design, penalty])
        weighted_y = np.vstack([weighted_y, np.zeros((len(penalty), len(GASES)))])
    coefficients, _, rank, _ = np.linalg.lstsq(weighted_design, weighted_y, rcond=None)
    coefficients[1:] /= scale[:, None]
    coefficients[0] -= mean @ coefficients[1:]
    return coefficients, np.r_[0.0, mean], np.r_[1.0, scale], rank


def _audit(records, prepared, result, summary):
    labels = _original_labels(records, prepared, summary)
    candidates = prepared["candidates"]
    families = {family for candidate in candidates for family in candidate["families"]}
    folds = _index(result["folds"])
    predictions = _index(result["predictions"])
    inner = _index(result["inner"], reject_duplicates=False)
    profiles = _index(result["profiles"], reject_duplicates=False)
    expected_folds = {(heat, gas, family) for heat in labels for gas in GASES for family in families}
    _require(folds.keys() == expected_folds, "fold coverage differs from heats, gases and model families")
    _require(all(table.keys() <= expected_folds for table in (predictions, inner, profiles)),
             "result table contains an unknown fold")
    ridges = prepared.get("ridge_values", {row["ridge"] for row in result["inner"]})
    relative_loss = prepared.get("profile_relative_loss", .01)
    active = {heat for heat, target in labels.items() if len(target)}
    designs = {}
    for heat, values in prepared["data"].items():
        for candidate in candidates:
            supplied = values["X"].get(candidate["id"])
            if supplied is not None and np.isfinite(supplied).all():
                design = np.asarray(supplied, dtype=float)
                _require(design.ndim == 2 and design.shape[0] == len(labels[heat]),
                         f"{heat}: design does not share the common target rows")
                designs[heat, candidate["id"]] = design

    fit_cache = {}

    def independently_fit(train, candidate_id, ridge):
        key = (train, candidate_id, ridge)
        if key not in fit_cache:
            fit_cache[key] = _least_squares([designs[heat, candidate_id] for heat in train],
                                            [labels[heat] for heat in train], ridge)
        return fit_cache[key]

    for key, fold in folds.items():
        held, gas, family = key
        train = tuple(sorted(active - {held}))
        reported_train = fold["train_heat_ids"]
        _require(tuple(sorted(reported_train)) == train, f"{key}: invalid outer training heats")
        scores = inner.get(key, [])
        expected_status = "no_events" if held not in active else "insufficient_training_heats"
        if held not in active or len(train) < 4:
            _require(fold["status"] == expected_status and fold["selected_candidate_id"] is None
                     and not scores and not profiles.get(key) and key not in predictions,
                     f"{key}: fit reported despite insufficient nested support")
            summary["checked_fold_count"] += 1
            continue

        expected_options = {(candidate["id"], ridge) for candidate in candidates
                            if family in candidate["families"] for ridge in ridges}
        actual_options = {_option_key(row): row for row in scores}
        _require(bool(expected_options) and actual_options.keys() == expected_options
                 and len(scores) == len(expected_options), f"{key}: incomplete/duplicate inner options")
        supported_scores = {}
        for option, row in actual_options.items():
            unavailable = {heat for heat in train if (heat, option[0]) not in designs}
            _require(set(row["unsupported_heat_ids"]) == unavailable, f"{key}: incorrect inner support")
            if unavailable:
                _require(row["status"] == "unsupported_training_design" and row["cv_loss"] is None,
                         f"{key}: inner score excludes an unsupported training heat")
            else:
                _require(row["status"] == "ok" and row["cv_loss"] is not None
                         and np.isfinite(row["cv_loss"]) and row["cv_loss"] >= 0,
                         f"{key}: supported inner score is absent or invalid")
                supported_scores[option] = row["cv_loss"]

        if not supported_scores:
            _require(fold["status"] == "no_supported_candidate" and fold["selected_candidate_id"] is None
                     and not profiles.get(key) and key not in predictions,
                     f"{key}: family returned a fit without a supported candidate")
            summary["checked_fold_count"] += 1
            continue

        best = min(supported_scores.values())
        chosen = candidate_id, ridge = fold["selected_candidate_id"], fold["ridge"]
        _require(chosen in supported_scores and supported_scores[chosen] == best,
                 f"{key}: outer choice is not a training-only inner minimizer")
        _close(fold["inner_best_mae"], best, f"{key}: inner best score differs from saved inner search")
        expected_profile = {option for option, loss in supported_scores.items()
                            if loss <= best * (1 + relative_loss)}
        profile = profiles.get(key, [])
        _require({_option_key(row) for row in profile} == expected_profile and len(profile) == len(expected_profile)
                 and all(row == actual_options[_option_key(row)] for row in profile),
                 f"{key}: near-optimal profile differs from training-only scores")

        gas_index = GASES.index(gas)
        inner_losses = []
        for validation in train:
            subset = tuple(heat for heat in train if heat != validation)
            coefficients, *_ = independently_fit(subset, candidate_id, ridge)
            error = designs[validation, candidate_id] @ coefficients[:, gas_index] - labels[validation][:, gas_index]
            inner_losses.append(np.mean(np.abs(error)))
        _close(fold["inner_best_mae"], np.mean(inner_losses), f"{key}: independent inner score differs")
        summary["independent_selected_inner_fits"] += len(inner_losses)

        coefficients, mean, scale, rank = independently_fit(train, candidate_id, ridge)
        saved_coef = np.asarray(fold["coef_raw"])
        independent_coef = coefficients[:, gas_index]
        _close(fold["feature_mean"], mean, f"{key}: training means differ")
        _close(fold["feature_scale"], scale, f"{key}: training scales differ")
        if rank == len(independent_coef):
            _close(saved_coef, independent_coef, f"{key}: full-rank coefficients differ")
        else:
            stacked_train = np.vstack([designs[heat, candidate_id] for heat in train])
            _close(stacked_train @ saved_coef, stacked_train @ independent_coef,
                   f"{key}: rank-deficient training predictions differ")

        test_design = designs.get((held, candidate_id))
        if test_design is None:
            _require(fold["status"] == "unsupported_test_design" and key not in predictions
                     and all(fold[name] is None for name in ("mae", "rmse", "negative_fraction")),
                     f"{key}: unsupported outer design was scored or replaced")
        else:
            _require(fold["status"] == "ok" and key in predictions, f"{key}: missing outer prediction")
            entry = predictions[key]
            _require((entry["selected_candidate_id"], entry["ridge"]) == chosen,
                     f"{key}: prediction candidate differs from fold choice")
            predicted = test_design @ saved_coef
            independent = test_design @ independent_coef
            _close(entry["prediction"], predicted, f"{key}: saved prediction differs from X @ coef")
            _close(predicted, independent, f"{key}: independent outer prediction differs")
            residual = max(np.max(np.abs(predicted - entry["prediction"])),
                           np.max(np.abs(predicted - independent)))
            summary["max_prediction_residual"] = max(summary["max_prediction_residual"], float(residual))
            error = predicted - labels[held][:, gas_index]
            for metric, actual in (("mae", np.mean(np.abs(error))), ("rmse", np.sqrt(np.mean(error**2))),
                                   ("negative_fraction", np.mean(predicted < 0))):
                _close(fold[metric], actual, f"{key}: {metric} differs from raw-label score")
            summary["checked_prediction_rows"] += len(predicted)
        summary["checked_fold_count"] += 1
    summary["independent_unique_fits"] = len(fit_cache)


def audit_result(records, prepared, result):
    """Return audit counts and the first mismatch, if any."""
    summary = {
        "checked_fold_count": 0,
        "raw_target_rows": 0,
        "checked_prediction_rows": 0,
        "independent_selected_inner_fits": 0,
        "independent_unique_fits": 0,
        "max_prediction_residual": 0.0,
        "all_passed": False,
    }
    try:
        _audit(records, prepared, result, summary)
    except _AuditFailure as failure:
        summary["failure_reason"] = str(failure)
    else:
        summary["all_passed"] = True
    return summary
