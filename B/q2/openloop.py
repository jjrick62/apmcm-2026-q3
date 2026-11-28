"""Offline output-error identification with an input-only transport clock."""

import numpy as np


class TransportClock:
    """Strictly increasing clock on the observed oxygen-flow domain."""

    def __init__(self, flow, beta, q_ref=5.0):
        self.beta = float(beta)
        self.q_ref = float(q_ref)
        if not np.isfinite(self.beta) or not np.isfinite(self.q_ref) or self.q_ref <= 0:
            raise ValueError("beta must be finite and q_ref must be finite and positive")
        self.knots = np.asarray(flow.knots, dtype=float)
        self.widths = np.diff(self.knots)
        self.rates = 1 + self.beta * (np.asarray(flow.coefficients) / self.q_ref - 1)
        minimum_rate = float(np.min(self.rates))
        if not np.isfinite(self.rates).all() or minimum_rate <= 1e-8:
            raise ValueError(f"Transport clock requires speed > 1e-8 across the record; "
                             f"minimum knot speed is {minimum_rate:g}")
        self.rate_slopes = np.diff(self.rates) / self.widths
        self.clock_knots = np.r_[0., np.cumsum(
            self.widths * (self.rates[:-1] + self.rates[1:]) / 2)]
        if not np.isfinite(self.clock_knots).all() or np.any(np.diff(self.clock_knots) <= 0):
            raise ValueError("Transport clock knot values must be finite and strictly increasing")
        self.metadata = {
            "beta": self.beta,
            "q_ref_m3_s": self.q_ref,
            "minimum_speed": minimum_rate,
            "minimum_required_speed_exclusive": 1e-8,
            "time_domain_s": [float(self.knots[0]), float(self.knots[-1])],
            "clock_domain_reference_s": [0., float(self.clock_knots[-1])],
            "extrapolation": False,
        }

    @staticmethod
    def _intervals(query, knots):
        query = np.asarray(query, dtype=float)
        valid = (query >= knots[0]) & (query <= knots[-1])
        interval = np.searchsorted(knots[1:-1], query[valid], side="right")
        return np.full(query.shape, np.nan), valid, interval, query[valid] - knots[interval]

    def evaluate(self, query_times):
        result, valid, interval, elapsed = self._intervals(query_times, self.knots)
        result[valid] = (self.clock_knots[interval] + elapsed *
                         (self.rates[interval] + self.rate_slopes[interval] * elapsed / 2))
        result[np.asarray(query_times) == self.knots[-1]] = self.clock_knots[-1]
        return result

    def inverse(self, clock_values):
        result, valid, interval, elapsed = self._intervals(clock_values, self.clock_knots)
        rate = self.rates[interval]
        slope = self.rate_slopes[interval]
        remaining = self.clock_knots[interval + 1] - np.asarray(clock_values)[valid]
        radicand = np.where(slope >= 0, rate**2 + 2 * slope * elapsed,
                            self.rates[interval + 1]**2 - 2 * slope * remaining)
        result[valid] = self.knots[interval] + 2 * elapsed / (rate + np.sqrt(radicand))
        result[np.asarray(clock_values) == self.clock_knots[-1]] = self.knots[-1]
        return result

    def speed(self, query_times):
        result, valid, interval, elapsed = self._intervals(query_times, self.knots)
        result[valid] = self.rates[interval] + self.rate_slopes[interval] * elapsed
        return result


def _first_order_response(time, forcing, response_s, initial_state):
    """Exact response between sampled forcing values connected by straight lines."""
    if response_s == 0:
        return forcing.copy()
    response = np.full(time.shape, np.nan)
    if not np.isfinite(forcing[0]):
        return response
    response[0] = initial_state
    ratio = np.diff(time) / response_s
    decay = np.exp(-ratio)
    gain = -np.expm1(-ratio)
    ramp_gain = np.empty_like(ratio)
    small = ratio < 1e-4
    x = ratio[small]
    ramp_gain[small] = x * (0.5 - x * (1 / 6 - x / 24))
    ramp_gain[~small] = 1 - gain[~small] / ratio[~small]
    for k in range(1, len(time)):
        response[k] = (decay[k - 1] * response[k - 1] + gain[k - 1] * forcing[k - 1]
                       + ramp_gain[k - 1] * (forcing[k] - forcing[k - 1]))
    return response


def make_features(time_s, flow, d_ref, beta, response_s, initial_mode="steady", q_ref=5.0):
    """Map observation times to input times and evolve a latent flow response."""
    time = np.asarray(time_s, dtype=float)
    if (time.ndim != 1 or not time.size or not np.isfinite(time).all() or
            np.any(np.diff(time) <= 0)):
        raise ValueError("time_s must be a nonempty, finite, strictly increasing vector")
    if not np.isfinite(d_ref) or not np.isfinite(response_s) or response_s < 0:
        raise ValueError("d_ref must be finite and response_s must be finite and nonnegative")
    if initial_mode not in ("steady", "zero"):
        raise ValueError("initial_mode must be steady or zero")
    clock = TransportClock(flow, beta, q_ref)
    if time[0] < clock.knots[0] or time[-1] > clock.knots[-1]:
        raise ValueError("time_s must lie within the observed flow domain")
    history = flow.time[flow.time < time[0]]
    grid = np.r_[history, time]
    clock_input = clock.evaluate(grid) - d_ref
    if beta == 0:
        fixed_time = grid - d_ref
        in_domain = (fixed_time >= clock.knots[0]) & (fixed_time <= clock.knots[-1])
        input_time = np.where(in_domain, fixed_time, np.nan)
    else:
        input_time = clock.inverse(clock_input)
    input_flow = flow(input_time, derivative=1)
    forcing = input_flow.copy()
    initial_state = float(flow(clock.knots[0], derivative=1)) if initial_mode == "steady" else 0.
    before_record = fixed_time < clock.knots[0] if beta == 0 else clock_input < 0
    forcing[before_record] = initial_state
    response = _first_order_response(grid, forcing, response_s, initial_state)
    selection = slice(len(history), None)
    return {
        "time_s": time,
        "input_t_s": input_time[selection],
        "effective_delay_s": (grid - input_time)[selection],
        "input_flow": input_flow[selection],
        "clock_support": np.isfinite(input_time[selection]),
        "forcing_flow": forcing[selection],
        "response": response[selection],
        "metadata": {
            **clock.metadata,
            "d_ref_s": float(d_ref),
            "response_s": float(response_s),
            "initial_mode": initial_mode,
            "initial_state_m3_s": initial_state,
            "prehistory_assumption": "record-start flow" if initial_mode == "steady" else "zero flow",
            "future_input_assumption": "unavailable",
            "negative_delay_direction_diagnostic": bool(d_ref < 0),
        },
    }


def design_matrix(time_s, oxygen_progress_m3, response, response_s,
                  nuisance="time", include_input=True):
    """Build shared nuisance, initial-state and optional input-response columns."""
    time = np.asarray(time_s, dtype=float)
    if not np.isfinite(response_s) or response_s < 0:
        raise ValueError("response_s must be finite and nonnegative")
    if nuisance == "time":
        progress = time / 600
    elif nuisance == "oxygen":
        progress = np.asarray(oxygen_progress_m3, dtype=float) / 1000
    else:
        raise ValueError("nuisance must be time or oxygen")
    initial = np.exp(-time / response_s) if response_s else np.zeros_like(time)
    columns = [np.ones_like(time), progress, progress**2, initial]
    if include_input:
        columns.append(np.asarray(response, dtype=float))
    return np.column_stack(columns)


def _row_design(rows, nuisance, response_s, include_input):
    return design_matrix(rows["time_s"], rows["oxygen_progress_m3"], rows["response"],
                         response_s, nuisance, include_input)


def fit_equal_heat(rows, nuisance, response_s, include_input=True):
    """Fit weighted output errors with one unit of weight per training heat."""
    rows = list(rows)
    if not rows:
        raise ValueError("At least one training heat is required")
    counts = {}
    designs, targets = [], []
    for heat in rows:
        heat_id = heat["heat_id"]
        design = _row_design(heat, nuisance, response_s, include_input)
        target = np.asarray(heat["y"], dtype=float)
        if (target.shape != (len(design),) or not target.size or
                not np.isfinite(target).all() or not np.isfinite(design).all()):
            raise ValueError(f"Expected nonempty finite design and labels for heat {heat_id}")
        counts[heat_id] = counts.get(heat_id, 0) + len(design)
        designs.append(design)
        targets.append(target)
    root_weights = np.concatenate([
        np.full(len(target), 1 / np.sqrt(counts[heat["heat_id"]]))
        for heat, target in zip(rows, targets)
    ])
    coefficients = np.linalg.lstsq(np.vstack(designs) * root_weights[:, None],
                                   np.concatenate(targets) * root_weights, rcond=None)[0]
    return {
        "coefficients": coefficients,
        "train_heat_ids": sorted(counts),
        "nuisance": nuisance,
        "response_s": float(response_s),
        "include_input": include_input,
    }


def predict_equal_heat(fit, rows):
    """Predict on rows whose design uses the fit's frozen specification."""
    design = _row_design(rows, fit["nuisance"], fit["response_s"], fit["include_input"])
    return design @ fit["coefficients"]
