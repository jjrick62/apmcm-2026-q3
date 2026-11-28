"""Finite, deterministic variable-projection search of the joint curve loss."""

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from .model import design, linear_fit


class Fitter:
    def __init__(self, window, cfg, degree=2):
        self.window, self.cfg, self.degree = window, cfg, degree
        self.cache = {}

    def matrix(self, family, d, response):
        key = (family, round(float(d), 7), round(float(response), 7))
        if key not in self.cache:
            x, labels = design(self.window, d, response, family, self.degree)
            scale = np.linalg.norm(x, axis=0)
            keep = scale > 1e-10
            normed = x[:, keep] / scale[keep]
            u, singular, vt = np.linalg.svd(normed, full_matrices=False)
            rank = int(np.sum(singular > singular[0] * 1e-10))
            inverse = ((vt[:rank].T / singular[:rank]) @ u[:, :rank].T)
            self.cache[key] = x, labels, scale, keep, inverse, rank, singular
            # Grids are reused, continuous trial matrices need bounded memory.
            if len(self.cache) > 400:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[key]

    def evaluate(self, y, family, d, response):
        x, labels, scale, keep, inverse, rank, singular = self.matrix(family, d, response)
        coef = np.zeros(x.shape[1])
        coef[keep] = (inverse @ y) / scale[keep]
        prediction = x @ coef
        error = prediction - y
        condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else 1e300
        return {"family": family, "delay_ref_s": float(d), "T_s": float(response),
                "theta_m3": float(d * self.window.q_ref) if family == "dynamic" else None,
                "coefficients": dict(zip(labels, map(float, coef))),
                "mse": float(np.mean(error**2)), "mae": float(np.mean(abs(error))),
                "rmse": float(np.sqrt(np.mean(error**2))), "rank": rank,
                "columns": int(keep.sum()), "condition": condition,
                "negative_fraction": float(np.mean(prediction < 0)),
                "prediction": prediction}

    def bounded_loss(self, y, family, parameters, bounds):
        """Powell may probe just outside bounds during an extrapolation step."""
        parameters = np.asarray(parameters, float)
        low, high = np.asarray(bounds, float).T
        if (not np.isfinite(parameters).all() or np.any(parameters < low - 1e-9)
                or np.any(parameters > high + 1e-9)):
            return 1e100
        # Only numerical roundoff at the boundary is clipped, not predictions.
        d, response = np.clip(parameters, low, high)
        return self.evaluate(y, family, d, response)["mse"]

    def fit(self, y, family, refine=True):
        cfg = self.cfg
        delays = cfg["delay_grid_s"] if family in ("dynamic", "fixed") else [0.]
        if family == "signed":
            delays = [d for d in cfg["signed_delay_grid_s"] if d < 0]
        grid = [self.evaluate(y, family, d, t) for d in delays for t in cfg["T_grid_s"]]
        ordered = sorted(grid, key=lambda r: (r["mse"], r["delay_ref_s"], r["T_s"]))
        trials = []
        if refine:
            for start in ordered[:cfg["refine_starts"]]:
                if family in ("background", "zero"):
                    objective = lambda t: self.evaluate(y, family, 0., float(t))["mse"]
                    result = minimize_scalar(objective, bounds=(0.05, cfg["maximum_T_s"]),
                                             method="bounded", options={"xatol": 1e-3,
                                             "maxiter": cfg["maximum_evaluations"]})
                    row = self.evaluate(y, family, 0., result.x)
                else:
                    bounds_d = ((-cfg["maximum_delay_ref_s"], -0.001)
                                if family == "signed" else (0., cfg["maximum_delay_ref_s"]))
                    objective = lambda p: self.bounded_loss(y, family, p,
                                [bounds_d, (.05, cfg["maximum_T_s"])])
                    result = minimize(objective, [start["delay_ref_s"], max(.05, start["T_s"])],
                                      method="Powell", bounds=[bounds_d, (.05, cfg["maximum_T_s"])],
                                      options={"maxfev": cfg["maximum_evaluations"],
                                               "ftol": cfg["relative_loss_tolerance"], "xtol": 1e-3})
                    row = self.evaluate(y, family, *result.x)
                row = {**row, "converged": bool(result.success), "evaluations": int(result.nfev)}
                trials.append(row)
            # T=0 is a separate exact branch, not a small positive-T approximation.
            if family in ("dynamic", "fixed", "signed"):
                bounds_d = (-cfg["maximum_delay_ref_s"], -0.001) if family == "signed" else (0., cfg["maximum_delay_ref_s"])
                result = minimize_scalar(lambda d: self.evaluate(y, family, d, 0.)["mse"],
                                         bounds=bounds_d, method="bounded",
                                         options={"xatol": 1e-3, "maxiter": cfg["maximum_evaluations"]})
                trials.append({**self.evaluate(y, family, result.x, 0.),
                               "converged": bool(result.success), "evaluations": int(result.nfev)})
        best = min(ordered[:1] + trials, key=lambda r: (r["mse"], r["delay_ref_s"], r["T_s"]))
        best = {**best, "converged": best.get("converged", True),
                "selected_grid_point": "converged" not in best,
                "local_trials": [{k: r[k] for k in ("delay_ref_s", "T_s", "mse", "converged", "evaluations")}
                                 for r in trials]}
        return best, grid

    def profile(self, y, best, grid):
        """Reoptimize T at each theta; retain the grid and actual near pairs."""
        points = []
        for d in self.cfg["delay_grid_s"]:
            local = [r for r in grid if r["delay_ref_s"] == d]
            trial = minimize_scalar(lambda t: self.evaluate(y, "dynamic", d, float(t))["mse"],
                                    bounds=(.05, self.cfg["maximum_T_s"]), method="bounded",
                                    options={"xatol": 1e-3, "maxiter": self.cfg["maximum_evaluations"]})
            local.append(self.evaluate(y, "dynamic", d, trial.x))
            points.append(min(local, key=lambda r: r["mse"]))
        points.append(best)
        threshold = best["mse"] * (1 + self.cfg["profile_relative_loss"]) + 1e-10
        near = [r for r in grid + points if r["mse"] <= threshold]
        delays = [r["delay_ref_s"] for r in near]
        times = self.window.time[self.window.score]
        low, _ = self.window.record.clock.pair(times, min(delays) * self.window.q_ref)
        _, high = self.window.record.clock.pair(times, max(delays) * self.window.q_ref)
        # Larger theta maps to earlier input; hence its tau is the upper bound.
        tau_width = np.abs(low - high)
        return {"delay_ref_range_s": [float(min(delays)), float(max(delays))],
                "T_range_s": [float(min(r["T_s"] for r in near)), float(max(r["T_s"] for r in near))],
                "maximum_tau_width_s": float(np.nanmax(tau_width)),
                "touches_boundary": bool(min(delays) <= 1e-3 or max(delays) >= self.cfg["maximum_delay_ref_s"] - 1e-3),
                "profile_relative_loss": self.cfg["profile_relative_loss"],
                "theta_profile": [{k: r[k] for k in ("delay_ref_s", "T_s", "mse")}
                                  for r in sorted(points, key=lambda r: r["delay_ref_s"])],
                "joint_grid": [{k: r[k] for k in ("delay_ref_s", "T_s", "mse")} for r in grid]}


def assess(dynamic, background, zero, fixed, negative, profile, cfg):
    def gain(reference):
        return 1 - dynamic["mae"] / reference["mae"] if reference["mae"] > 1e-12 else None
    reasons = []
    if gain(background) is None or gain(background) < cfg["minimum_background_gain"]:
        reasons.append("no_background_gain")
    if gain(zero) is None or gain(zero) < cfg["minimum_zero_gain"]:
        reasons.append("no_zero_delay_gain")
    if negative["mae"] <= dynamic["mae"] * (1 + cfg["direction_margin"]):
        reasons.append("negative_direction_not_worse")
    if dynamic["coefficients"].get("K", 0.) <= 0:
        reasons.append("nonpositive_gain")
    if dynamic["rank"] < dynamic["columns"] or dynamic["condition"] > cfg["maximum_condition"]:
        reasons.append("rank_or_condition")
    if profile["touches_boundary"]:
        reasons.append("delay_search_boundary")
    if profile["maximum_tau_width_s"] > cfg["maximum_tau_width_s"]:
        reasons.append("wide_delay_profile")
    if profile["T_range_s"][1] - profile["T_range_s"][0] > cfg["maximum_T_width_s"]:
        reasons.append("wide_T_profile")
    if not dynamic["converged"]:
        reasons.append("optimizer_not_converged")
    return {"accepted": not reasons, "reasons": reasons, "gain_background": gain(background),
            "gain_zero": gain(zero), "gain_fixed": gain(fixed),
            "flow_law_detected": not reasons and gain(fixed) is not None and
                                 gain(fixed) >= cfg["minimum_fixed_gain"]}


def clean_fit(row):
    return {k: v for k, v in row.items() if k != "prediction"}
