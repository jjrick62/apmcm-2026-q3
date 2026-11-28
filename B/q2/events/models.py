"""Nested leave-one-heat-out comparison for fixed event designs."""

import numpy as np


GASES = ("CO2", "CO")
MIN_TRAIN_HEATS = 3


def _compress(design, target):
    """Keep equal-heat moments and an equivalent reduced least-squares system."""
    features = design[:, 1:]
    feature_mean = features[0] + np.mean(features - features[0], axis=0)
    target_mean = target[0] + np.mean(target - target[0], axis=0)
    centered = features - feature_mean
    weighted = np.column_stack([centered, target - target_mean]) / np.sqrt(len(target))
    return feature_mean, target_mean, np.mean(centered**2, axis=0), np.linalg.qr(weighted, mode="r")


def _fit_family(blocks, ridge_values):
    """Fit both gases and all penalties using one SVD on the training heats."""
    means, targets, variances, reductions = zip(*blocks)
    means = np.asarray(means)
    targets = np.asarray(targets)
    mean = means[0] + np.mean(means - means[0], axis=0)
    target_mean = targets[0] + np.mean(targets - targets[0], axis=0)
    offsets = means - mean
    scale = np.sqrt(np.mean(np.asarray(variances) + offsets**2, axis=0))
    scale[scale == 0] = 1
    between = np.column_stack([offsets, targets - target_mean])
    reduced = np.vstack([*reductions, between])
    split = len(mean)
    standardized = reduced[:, :split] / scale
    left, singular, right = np.linalg.svd(standardized, full_matrices=False)
    projected = left.T @ reduced[:, split:]
    result = []
    for ridge in ridge_values:
        if ridge == 0:
            cutoff = np.finfo(float).eps * max(standardized.shape) * singular.max(initial=0)
            shrink = np.divide(1, singular, out=np.zeros_like(singular), where=singular > cutoff)
        else:
            shrink = singular / (singular**2 + ridge)
        slopes = (right.T @ (shrink[:, None] * projected)) / scale[:, None]
        coefficients = np.vstack([target_mean - mean @ slopes, slopes])
        result.append((coefficients, np.r_[0.0, mean], np.r_[1.0, scale]))
    return result


def _validate(data, candidates, ridge_values, profile_relative_loss):
    ridges = np.asarray(ridge_values, dtype=float)
    if (ridges.ndim != 1 or not ridges.size or (ridges < 0).any() or not np.isfinite(ridges).all()
            or len(set(ridges)) != len(ridges)):
        raise ValueError("ridge_values must be finite, unique and nonnegative")
    if not np.isfinite(profile_relative_loss) or profile_relative_loss < 0:
        raise ValueError("profile_relative_loss must be finite and nonnegative")
    candidate_ids = [candidate["id"] for candidate in candidates]
    if not candidate_ids or len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("candidates must have unique ids")
    if any(not candidate["families"] for candidate in candidates):
        raise ValueError("each candidate must belong to at least one family")
    labels = {}
    for heat_id, heat in data.items():
        target = np.asarray(heat["y"], dtype=float)
        if target.ndim != 2 or target.shape[1] != len(GASES) or not np.isfinite(target).all():
            raise ValueError(f"heat {heat_id} must have finite Nx2 labels")
        labels[heat_id] = target
    return labels, ridges.tolist()


def nested_compare(data, candidates, ridge_values=(0, .1, 1), profile_relative_loss=.01):
    """Score every family on common raw labels using nested leave-one-heat-out.

    Each training heat contributes unit weight. The ridge penalty applies to
    standardized slopes. Its scale and the coefficients come from the stated
    training heats. Designs with missing/nonfinite values are unsupported
    as a whole. Held-out design support is checked after candidate selection.
    """
    labels, ridges = _validate(data, candidates, ridge_values, profile_relative_loss)
    heat_ids = sorted(labels)
    active = tuple(heat for heat in heat_ids if len(labels[heat]))
    outer_train = {held: tuple(heat for heat in active if heat != held) for held in heat_ids}
    # The inner validation heat is also excluded from each tuning fit.
    eligible = [held for held in active if len(outer_train[held]) > MIN_TRAIN_HEATS]
    families = list(dict.fromkeys(family for item in candidates for family in item["families"]))
    result = {key: [] for key in ("folds", "predictions", "profiles", "inner")}
    options = {(held, gas, family): [] for held in eligible for gas in GASES for family in families}
    designs_by_id, fits_by_id = {}, {}

    for candidate in candidates:
        candidate_id = candidate["id"]
        designs, blocks, fits = {}, {}, {}
        feature_count = None
        for heat in active:
            supplied = data[heat]["X"].get(candidate_id)
            if supplied is None:
                continue
            design = np.asarray(supplied, dtype=float)
            if design.ndim != 2 or design.shape[0] != len(labels[heat]) or not design.shape[1]:
                raise ValueError(f"invalid design shape for {candidate_id} on heat {heat}")
            if not np.isfinite(design).all():
                continue
            if (design[:, 0] != 1).any() or feature_count not in (None, design.shape[1]):
                raise ValueError(f"invalid intercept or feature count for {candidate_id} on heat {heat}")
            feature_count = design.shape[1]
            designs[heat] = design
            blocks[heat] = _compress(design, labels[heat])
        designs_by_id[candidate_id] = designs
        fits_by_id[candidate_id] = fits

        for held in eligible:
            train = outer_train[held]
            unsupported = [heat for heat in train if heat not in blocks]
            losses = None
            if not unsupported:
                inner_losses = []
                for validation in train:
                    subset = tuple(heat for heat in train if heat != validation)
                    if subset not in fits:
                        fits[subset] = _fit_family([blocks[heat] for heat in subset], ridges)
                    prediction = designs[validation] @ np.stack([fit[0] for fit in fits[subset]])
                    inner_losses.append(np.mean(np.abs(prediction - labels[validation]), axis=1))
                if train not in fits:
                    fits[train] = _fit_family([blocks[heat] for heat in train], ridges)
                losses = np.mean(inner_losses, axis=0)
            for gas_index, gas in enumerate(GASES):
                for family in dict.fromkeys(candidate["families"]):
                    key = (held, gas, family)
                    for index, ridge in enumerate(ridges):
                        row = {
                            **candidate,
                            "candidate_id": candidate_id,
                            "held_out_heat_id": held,
                            "gas": gas,
                            "family": family,
                            "ridge": ridge,
                            "cv_loss": None if losses is None else float(losses[index, gas_index]),
                            "status": "unsupported_training_design" if unsupported else "ok",
                            "unsupported_heat_ids": unsupported,
                        }
                        result["inner"].append(row)
                        if losses is not None:
                            options[key].append((row, index))

    for held in heat_ids:
        train = outer_train[held]
        for gas_index, gas in enumerate(GASES):
            for family in families:
                key = (held, gas, family)
                fold = {
                    "held_out_heat_id": held,
                    "gas": gas,
                    "family": family,
                    "status": "no_events",
                    "train_heat_ids": list(train),
                    "selected_candidate_id": None,
                    "ridge": None,
                    "coef_raw": None,
                    "feature_mean": None,
                    "feature_scale": None,
                    "mae": None,
                    "rmse": None,
                    "negative_fraction": None,
                    "inner_best_mae": None,
                }
                result["folds"].append(fold)
                if held not in active:
                    continue
                if held not in eligible:
                    fold["status"] = "insufficient_training_heats"
                    continue
                if not options[key]:
                    fold["status"] = "no_supported_candidate"
                    continue
                selected, index = min(options[key], key=lambda item: item[0]["cv_loss"])
                best = selected["cv_loss"]
                result["profiles"].extend(
                    row.copy() for row, _ in options[key]
                    if row["cv_loss"] <= best * (1 + profile_relative_loss)
                )
                candidate_id = selected["candidate_id"]
                coefficients, mean, scale = fits_by_id[candidate_id][train][index]
                coef = coefficients[:, gas_index]
                fold.update(
                    selected_candidate_id=candidate_id, ridge=selected["ridge"],
                    coef_raw=coef.tolist(), feature_mean=mean.tolist(), feature_scale=scale.tolist(),
                    inner_best_mae=best,
                )
                design = designs_by_id[candidate_id].get(held)
                if design is None:
                    fold["status"] = "unsupported_test_design"
                    continue
                prediction = design @ coef
                error = prediction - labels[held][:, gas_index]
                fold.update(status="ok", mae=float(np.mean(np.abs(error))),
                            rmse=float(np.sqrt(np.mean(error**2))),
                            negative_fraction=float(np.mean(prediction < 0)))
                result["predictions"].append({
                    "held_out_heat_id": held, "gas": gas, "family": family,
                    "selected_candidate_id": candidate_id, "ridge": selected["ridge"],
                    "prediction": prediction.tolist(),
                })
    return result
