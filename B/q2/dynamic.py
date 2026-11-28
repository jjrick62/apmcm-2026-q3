"""Offline dynamic identification with explicit inverse delay maps.

Gas history is an identification diagnostic only: y(s-5) is not available at
input time t and these models are not causal Q3 prediction features.
"""

import numpy as np


FAMILIES = ("history_only", "history_trend", "zero", "fixed", "linear", "nonincreasing")


def candidate_grid(cfg, family=None):
    """Return the predeclared candidate list, including fixed in affine families."""
    families = FAMILIES if family is None else (family,)
    result = []
    for name in families:
        if name in ("history_only", "history_trend"):
            result.append({"id": name, "family": name, "kind": name,
                           "center_s": None, "slope": None})
            continue
        delays = [0.0] if name == "zero" else cfg["fixed_delays_s"]
        for delay in delays:
            result.append({"id": f"{name}:fixed:{delay:g}", "family": name,
                           "kind": "fixed", "center_s": float(delay), "slope": 0.0})
        if name in ("linear", "nonincreasing"):
            slopes = cfg["affine_slopes_s_per_m3_s"]
            if name == "nonincreasing":
                slopes = [s for s in slopes if s < 0]
            for center in cfg["affine_centers_s"]:
                for slope in slopes:
                    result.append({"id": f"{name}:affine:{center:g}:{slope:g}",
                                   "family": name, "kind": "affine",
                                   "center_s": float(center), "slope": float(slope)})
    return result


def delay_value(candidate, q):
    q = np.asarray(q, dtype=float)
    if candidate["kind"] == "fixed":
        return np.full(q.shape, candidate["center_s"])
    return candidate["center_s"] + candidate["slope"] * (q - 5.0)


def mapping_id(candidate):
    if candidate["kind"] == "fixed":
        return f"fixed:{candidate['center_s']:g}"
    return f"affine:{candidate['center_s']:g}:{candidate['slope']:g}"


def inverse_map(flow, targets, candidate, cfg):
    """Invert s=t+tau(q(t)) on every linear-q knot interval.

    All roots are enumerated. Folded maps, multiple roots, out-of-domain roots
    and delays outside [0,120] are rejected rather than clipped or sorted.
    """
    targets = np.asarray(targets, dtype=float)
    shape = targets.shape
    flat = targets.ravel()
    n = len(flat)
    t_out = np.full(n, np.nan)
    lag_out = np.full(n, np.nan)
    q_out = np.full(n, np.nan)
    statuses = np.full(n, "no_root", dtype=object)
    knots = flow.knots
    q_knots = np.asarray(flow.coefficients)
    interval_slope = np.diff(q_knots) / np.diff(knots)
    lo, hi = cfg["delay_bounds_s"]

    for row, s in enumerate(flat):
        if candidate["kind"] == "fixed":
            lag = float(candidate["center_s"])
            t = s - lag
            if t < knots[0] or t > knots[-1] or lag < lo or lag > hi:
                continue
            t_out[row], lag_out[row] = t, lag
            q_out[row] = float(flow(t, derivative=1))
            statuses[row] = "ok"
            continue

        center, slope = candidate["center_s"], candidate["slope"]
        f = knots + center + slope * (q_knots - 5.0) - s
        roots = []
        folded = False
        for j in range(len(knots) - 1):
            map_derivative = 1.0 + slope * interval_slope[j]
            if f[j] == 0:
                root = knots[j]
            elif f[j] * f[j + 1] < 0:
                root = knots[j] - f[j] * (knots[j + 1] - knots[j]) / (f[j + 1] - f[j])
            else:
                continue
            folded |= map_derivative <= 0
            if not roots or abs(root - roots[-1]) > 1e-8:
                roots.append(root)
        if f[-1] == 0:
            folded |= 1.0 + slope * interval_slope[-1] <= 0
            if not roots or abs(knots[-1] - roots[-1]) > 1e-8:
                roots.append(knots[-1])
        if len(roots) > 1:
            statuses[row] = "multiple_roots"
            continue
        if len(roots) != 1:
            continue
        if folded:
            statuses[row] = "nonpositive_map_derivative"
            continue
        t = roots[0]
        q = float(flow(t, derivative=1))
        lag = float(center + slope * (q - 5.0))
        if lag < lo or lag > hi:
            statuses[row] = "lag_outside_bounds"
            continue
        t_out[row], lag_out[row], q_out[row] = t, lag, q
        statuses[row] = "ok"

    return {"t": t_out.reshape(shape), "lag_s": lag_out.reshape(shape),
            "q": q_out.reshape(shape), "status": statuses.reshape(shape)}


def prepare_common_targets(processed, cfg):
    """Construct one input-only common support for every candidate and gas."""
    t = np.asarray(processed["time_s"])
    raw = processed["raw"]
    influence = processed["influence"]
    start = cfg["target_start_s"]
    stop = t[-1] - cfg["target_end_guard_s"]
    targets = np.arange(start, stop + 1e-9, cfg["target_stride_s"])
    target_indices = np.searchsorted(t, targets)
    history_indices = np.searchsorted(t, targets - cfg["history_lag_s"])
    exact = (target_indices < len(t)) & (history_indices < len(t))
    exact &= np.isclose(t[np.minimum(target_indices, len(t)-1)], targets)
    exact &= np.isclose(t[np.minimum(history_indices, len(t)-1)],
                        targets - cfg["history_lag_s"])
    maps = {}
    for candidate in candidate_grid(cfg, "fixed") + candidate_grid(cfg, "linear"):
        key = mapping_id(candidate)
        if key in maps:
            continue
        maps[key] = inverse_map(processed["signals"][0], targets, candidate, cfg)
    common = exact.copy()
    for mapping in maps.values():
        common &= np.isfinite(mapping["t"]) & np.isfinite(mapping["q"])
        common &= np.isfinite(mapping["lag_s"])

    result = []
    for gas_k, gas in enumerate(("CO2", "CO"), start=1):
        y = raw[target_indices, gas_k]
        history = raw[history_indices, gas_k]
        valid = common & np.isfinite(y) & np.isfinite(history)
        valid &= ~influence[target_indices, gas_k]
        valid &= ~influence[history_indices, gas_k]
        all_zero = bool(np.all(raw[:, gas_k] == 0))
        if all_zero:
            valid[:] = False
        result.append({
            "gas": gas, "gas_index": gas_k, "targets_s": targets,
            "target_indices": target_indices, "history_indices": history_indices,
            "y": y, "history": history, "maps": maps, "common": valid,
            "coverage": float(valid.sum() / max(1, len(targets))),
            "original_grid_n": len(targets), "valid_n": int(valid.sum()),
            "all_zero": all_zero,
            "status": "all_zero" if all_zero else (
                "ok" if valid.sum() / max(1, len(targets)) >= cfg["minimum_coverage"]
                else "coverage_below_0.8"),
        })
    return result


def rows_for(data, candidate, indices=None):
    """Extract raw-label dynamic rows without inspecting any synthetic truth."""
    selected = data["common"] if indices is None else indices
    design = {"s": data["targets_s"][selected], "y": data["y"][selected],
              "history": data["history"][selected]}
    if candidate["family"] in ("history_only", "history_trend"):
        design.update(t=np.full(len(design["s"]), np.nan),
                      lag_s=np.full(len(design["s"]), np.nan),
                      q=np.full(len(design["s"]), np.nan))
    else:
        mapping = data["maps"][mapping_id(candidate)]
        design.update(t=mapping["t"][selected], lag_s=mapping["lag_s"][selected],
                      q=mapping["q"][selected])
    return design


def _design(rows, candidate, cfg):
    s = rows["s"]
    columns = [np.ones(len(s)), rows["history"]]
    if candidate["family"] != "history_only":
        u = s / cfg["trend_scale_s"]
        columns.extend([u, u*u])
    if candidate["family"] not in ("history_only", "history_trend"):
        columns.append(rows["q"])
    return np.column_stack(columns)


def fit_dynamic(train_rows, candidate, cfg):
    """Equal-heat weighted LS with the exact one-bound constrained-a refit."""
    designs = [_design(rows, candidate, cfg) for rows in train_rows]
    counts = np.array([len(rows["y"]) for rows in train_rows], dtype=float)
    if np.any(counts == 0):
        raise ValueError("Cannot fit a dynamic model with an empty heat")
    weights = np.concatenate([np.full(int(n), 1.0 / n) for n in counts])
    x = np.vstack(designs)
    y = np.concatenate([rows["y"] for rows in train_rows])
    root_weight = np.sqrt(weights)[:, None]
    beta = np.linalg.lstsq(x * root_weight, y * root_weight[:, 0], rcond=None)[0]
    lo, hi = cfg["a_bounds"]
    constrained = False
    if beta[1] < lo or beta[1] > hi:
        constrained = True
        a = min(hi, max(lo, beta[1]))
        keep = np.arange(x.shape[1]) != 1
        adjusted = y - a * x[:, 1]
        other = np.linalg.lstsq(x[:, keep] * root_weight,
                                adjusted * root_weight[:, 0], rcond=None)[0]
        beta = np.insert(other, 1, a)
    a = float(beta[1])
    time_constant = float(-cfg["history_lag_s"] / np.log(a)) if a > 0 else 0.0
    return {"coefficients": beta, "a": a, "time_constant_s": time_constant,
            "a_constrained": constrained, "candidate": candidate}


def predict_dynamic(fit, rows, cfg):
    return _design(rows, fit["candidate"], cfg) @ fit["coefficients"]


def heat_mae(fit, rows, cfg):
    return float(np.mean(np.abs(predict_dynamic(fit, rows, cfg) - rows["y"])))


def fit_score(train_rows, test_rows, candidate, cfg):
    fit = fit_dynamic(train_rows, candidate, cfg)
    return heat_mae(fit, test_rows, cfg), fit
