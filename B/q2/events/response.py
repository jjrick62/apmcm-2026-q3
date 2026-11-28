"""Oxygen-only forcing and response around one input event."""

import numpy as np

from ..openloop import TransportClock, _first_order_response


def event_response(observation_s, flow, event_time_s, q_before, d_ref, beta,
                   response_s, q_ref=5.0, source_shift_s=0.0, *, max_step_s=0.5):
    """Evaluate an event perturbation in a locally steady flow background.

    The fitted flow and event use the original oxygen clock. A positive
    source_shift_s places both later on the observation clock. input_time_s
    stays on the original oxygen clock; lag_s uses the shifted physical time.
    Before the transported event arrives, zero describes the assumed event
    perturbation, including times when pre-event flow cannot be retrieved.
    The reconstruction is offline because the supplied flow may use both
    earlier and later cumulative observations when fitting its coefficients.
    Negative fixed delays are a direction diagnostic that uses later oxygen.
    """
    time = np.asarray(observation_s, dtype=float)
    if (time.ndim != 1 or not time.size or not np.isfinite(time).all()
            or np.any(np.diff(time) <= 0)):
        raise ValueError("observation_s must be a nonempty, finite, strictly increasing vector")
    if not np.isfinite([event_time_s, q_before, d_ref, response_s, source_shift_s, max_step_s]).all():
        raise ValueError("event and response parameters must be finite")
    if response_s < 0 or max_step_s <= 0:
        raise ValueError("response_s must be nonnegative and max_step_s must be positive")
    if d_ref < 0 and beta != 0:
        raise ValueError("negative d_ref is only supported for the fixed-delay direction diagnostic")

    clock = TransportClock(flow, beta, q_ref)
    event_clock = float(clock.evaluate(event_time_s))
    if not np.isfinite(event_clock):
        raise ValueError("event_time_s must lie within the observed flow domain")

    source_time = time - source_shift_s
    observation_clock = clock.evaluate(source_time)
    within_record = np.isfinite(observation_clock)
    if d_ref == 0:
        input_time = np.where(within_record, source_time, np.nan)
        arrival = float(event_time_s)
    elif beta == 0:
        fixed_input = source_time - d_ref
        input_time = np.where(
            within_record & (fixed_input >= clock.knots[0])
            & (fixed_input <= clock.knots[-1]),
            fixed_input, np.nan,
        )
        arrival = event_time_s + d_ref
    else:
        input_time = clock.inverse(observation_clock - d_ref)
        arrival_clock = event_clock + d_ref
        arrival = float(clock.inverse(arrival_clock))

    arrival_supported = np.isfinite(arrival) and arrival <= clock.knots[-1]
    arrived = source_time >= arrival if arrival_supported else np.zeros(time.shape, dtype=bool)
    supported = arrived & np.isfinite(input_time)
    # At the first supported arrival the inverse may differ from the event
    # coordinate by floating-point roundoff.
    input_time[supported] = np.maximum(input_time[supported], event_time_s)
    forcing = np.full(time.shape, np.nan)
    forcing[~arrived & within_record] = 0.0
    forcing[supported] = flow(input_time[supported], derivative=1) - q_before

    response = forcing.copy()
    if response_s > 0 and arrival < clock.knots[0]:
        # The negative-delay diagnostic lacks the start of its state history.
        response[supported] = np.nan
    elif response_s > 0 and supported.any():
        targets = source_time[supported]
        transported_knots = clock.inverse(clock.clock_knots + d_ref)
        interior = transported_knots[(transported_knots > arrival) & (transported_knots < targets[-1])]
        boundaries = np.unique(np.r_[arrival, targets, interior])
        if d_ref == 0 or beta == 0:
            intervals = np.ones(len(boundaries) - 1, dtype=int)
        else:
            intervals = np.ceil(np.diff(boundaries) / max_step_s).astype(int)
        left = np.repeat(boundaries[:-1], intervals)
        width = np.repeat(np.diff(boundaries) / intervals, intervals)
        offsets = np.arange(intervals.sum()) - np.repeat(np.cumsum(intervals) - intervals, intervals)
        grid = np.r_[left + offsets * width, boundaries[-1]]
        if d_ref == 0:
            grid_input = grid
        elif beta == 0:
            grid_input = grid - d_ref
        else:
            grid_input = clock.inverse(clock.evaluate(grid) - d_ref)
        grid_input[0] = event_time_s
        grid_forcing = flow(grid_input, derivative=1) - q_before
        # Start integration at the right side of the event jump. The latent
        # response is continuous, so the state at that instant is still zero.
        grid_response = _first_order_response(grid, grid_forcing, response_s, 0.0)
        positions = np.r_[0, np.cumsum(intervals)][np.searchsorted(boundaries, targets)]
        response[supported] = grid_response[positions]

    return {
        "z": response,
        "forcing": forcing,
        "input_time_s": input_time,
        "lag_s": source_time - input_time,
        "valid": np.isfinite(response),
        "arrived": arrived & within_record,
        "arrival_time_s": float(arrival + source_shift_s) if arrival_supported else np.nan,
        "metadata": {
            "prearrival_forcing": "zero event perturbation under a locally steady background",
            "arrival_after_record": not arrival_supported,
            "extrapolation": False,
            "negative_delay_direction_diagnostic": bool(d_ref < 0),
        },
    }


def centered_fir_features(observation_s, flow, event_time_s, q_before, lags_s):
    """Return event-centered oxygen forcing columns at nonnegative time lags."""
    lags = np.asarray(lags_s, dtype=float)
    if lags.ndim != 1 or not lags.size or not np.isfinite(lags).all() or (lags < 0).any():
        raise ValueError("lags_s must be a nonempty vector of finite nonnegative lags")
    return np.column_stack([
        event_response(observation_s, flow, event_time_s, q_before, lag, 0, 0)["forcing"]
        for lag in lags
    ])
