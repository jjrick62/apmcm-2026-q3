"""Independent fine-grid generator for known-truth delay experiments.

The generator deliberately avoids OxygenClock and first_order_response: it uses
fine-grid cumulative trapezoids, monotone interpolation and an implicit
trapezoidal ODE solver.  Real oxygen profiles may be supplied as experimental
input shapes without treating their measurement update times as physical truth.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import lfilter

try:
    from .delay_model import OxygenClock
    from .delay_fit import EventWindow
except ImportError:
    from delay_model import OxygenClock
    from delay_fit import EventWindow


def _integrate_implicit(time, forcing, response_s, initial=0.0):
    if response_s == 0:
        return forcing.copy()
    h = float(np.median(np.diff(time)))
    a = (2 * response_s - h) / (2 * response_s + h)
    b = h / (2 * response_s + h)
    result = np.empty_like(forcing)
    result[0] = initial
    feed = b * (forcing[1:] + forcing[:-1])
    result[1:], _ = lfilter([1.0], [1.0, -a], feed, zi=[a * initial])
    return result


def generate_event(knot_time_s, knot_flow_m3_s, event_time_s, q_before_m3_s,
                   tau_ref_s, gamma, response_s, *, event_id="synthetic",
                   heat_id="synthetic", q_ref_m3_s=5.0, gain=2.0,
                   mechanism="dynamic", noise_s=0.02, seed=1,
                   pre_s=32.0, post_s=120.0, sample_s=1.0, fine_s=0.1,
                   background=(4.0, 0.004, 0.00002)):
    """Generate one isolated event with explicit arrival-time ground truth."""
    knot_time = np.asarray(knot_time_s, float)
    knot_flow = np.asarray(knot_flow_m3_s, float)
    fine = np.arange(knot_time[0], knot_time[-1] + fine_s / 2, fine_s)
    q = np.interp(fine, knot_time, knot_flow)
    relative = np.arange(-pre_s, post_s + fine_s / 2, fine_s)
    output = event_time_s + relative
    qout = np.interp(output, fine, q)
    clock_value = np.r_[0.0, cumulative_trapezoid((q / q_ref_m3_s)**gamma, fine)]
    event_clock = np.interp(event_time_s, fine, clock_value)
    if mechanism in ("fixed", "leading"):
        arrival = event_time_s + tau_ref_s * (1 if mechanism == "fixed" else -1)
        source = output - tau_ref_s * (1 if mechanism == "fixed" else -1)
    elif mechanism == "zero":
        arrival = event_time_s
        source = output.copy()
    else:
        arrival = float(np.interp(event_clock + tau_ref_s, clock_value, fine))
        source = np.interp(clock_value[np.clip(np.searchsorted(fine, output), 0, len(fine)-1)] - tau_ref_s,
                           clock_value, fine)
        # Direct interpolation at each output's own cumulative coordinate.
        output_clock = np.interp(output, fine, clock_value)
        source = np.interp(output_clock - tau_ref_s, clock_value, fine)
    arrived = output >= arrival
    transported_q = np.interp(source, fine, q)
    perturbation = np.where(arrived, transported_q - q_before_m3_s, 0.0)
    x = relative / max(pre_s + post_s, 1.0)
    base = background[0] + background[1] * relative + background[2] * relative**2
    if mechanism in ("independent", "common"):
        # No transported oxygen component.  The independent case has a strong
        # oscillation; the common case contains only smooth background drift.
        forcing = (0.7 * np.sin(relative / 13.0 + seed % 11)) if mechanism == "independent" else np.zeros_like(relative)
        latent = base + _integrate_implicit(relative, forcing, response_s)
        true_tau = np.full_like(output, np.nan)
    else:
        latent = base + gain * _integrate_implicit(relative, perturbation, response_s)
        true_tau = output - source
    if mechanism == "second_order":
        dynamic = gain * _integrate_implicit(relative, perturbation, response_s)
        latent = base + _integrate_implicit(relative, dynamic, response_s)
    observed_time = event_time_s + np.arange(-pre_s, post_s + sample_s / 2, sample_s)
    observed = np.interp(observed_time, output, latent)
    if mechanism == "held":
        held_time = np.floor(observed_time / 4.0) * 4.0
        observed = np.round(np.interp(held_time, output, latent) / 0.05) * 0.05
    rng = np.random.default_rng(seed)
    observed += rng.normal(0.0, noise_s, len(observed))
    clock = OxygenClock(knot_time, knot_flow, q_ref_m3_s=q_ref_m3_s, gamma=gamma)
    event = EventWindow(event_id, heat_id, float(event_time_s), float(q_before_m3_s),
                        clock, observed_time, observed)
    return {
        "event": event,
        "truth_arrival_s": arrival,
        "truth_delay_s": arrival - event_time_s,
        "truth_tau_ref_s": tau_ref_s,
        "truth_gamma": gamma,
        "truth_response_s": response_s,
        "truth_tau_series_s": np.interp(observed_time, output, true_tau),
        "mechanism": mechanism,
        "generator_step_s": fine_s,
    }


def controlled_profiles():
    """Three nonnegative profiles with sustained low/high-flow contrasts."""
    profiles = []
    for j in range(3):
        knots = np.arange(0.0, 301.0, 5.0)
        levels = 2.5 + 4.0 * ((np.floor(knots / 100.0).astype(int) + j) % 2)
        q = levels + 0.25 * np.sin(knots / (13.0 + j)) + 0.1 * np.cos(knots / 7.0)
        profiles.append((knots, q))
    return profiles
