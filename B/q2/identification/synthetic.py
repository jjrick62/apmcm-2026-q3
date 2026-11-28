"""Independent fine-grid integral pairing and trapezoidal ODE generator.

No call to VolumeClock.volume/pair/inverse or the estimator's response solver.
The sampled flow coefficients are experimental input conditions, not truth
about oxygen instrument update times or reactor physics.
"""

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import lfilter
from .model import Record, VolumeClock


def controlled(shape):
    knots = np.arange(0., 801., 10.)
    # Long low/high-flow episodes provide a true >=20 s delay contrast; the
    # smaller within-episode oscillation separately excites the response time.
    levels = 3 + 6 * ((np.floor(knots / 160).astype(int) + shape) % 2)
    rates = levels + .45 * np.sin(knots / (8 + shape)) + .2 * np.cos(knots / 23)
    return VolumeClock(knots, rates)


def generate(knots, rates, theta, response_s, gas, seed, mechanism="dynamic", step=.1):
    end = float(knots[-1])
    fine = np.arange(float(knots[0]), end + step / 2, step)
    q = np.interp(fine, knots, rates)
    volume = np.r_[0., cumulative_trapezoid(q, fine)]
    # Independent monotone lookup on the fine cumulative integral.
    paired = np.interp(volume - theta, volume, fine, left=fine[0], right=fine[-1])
    true_tau = fine - paired
    if mechanism == "fixed":
        delay = theta / np.median(q)
        paired = np.maximum(fine[0], fine - delay)
        true_tau = fine - paired
    elif mechanism == "zero":
        paired, true_tau = fine.copy(), np.zeros_like(fine)
    elif mechanism == "leading":
        delay = theta / np.median(q)
        paired = np.minimum(fine[-1], fine + delay)
        true_tau = fine - paired
    x = volume / volume[-1]
    k = 1.5 if gas == "CO2" else 4.
    beta = [3., 2., -1.] if gas == "CO2" else [8., 3., 1.]
    background = beta[0] + beta[1] * x + beta[2] * x*x
    forcing = k * np.interp(paired, fine, q) + background
    if mechanism == "stage_gain":
        forcing = k * np.interp(paired, fine, q) * (1 + .4 * (x > .5)) + background
    if mechanism in ("common", "independent"):
        forcing = background if mechanism == "common" else background + 2 * np.sin(fine / 23 + seed % 17)
    def integrate(values):
        if response_s == 0:
            return values.copy()
        # Implicit trapezoidal ODE discretization, distinct from exact ramp solver.
        a = (2 * response_s - step) / (2 * response_s + step)
        b = step / (2 * response_s + step)
        result = np.empty_like(values)
        result[0] = values[0]
        feed = b * (values[1:] + values[:-1])
        result[1:], _ = lfilter([1.], [1., -a], feed, zi=[a * result[0]])
        return result
    output = integrate(forcing)
    if mechanism == "second_order":
        output = integrate(output)
    sample = np.arange(fine[0], end + .25, .5)
    sampled = np.interp(sample, fine, output)
    if mechanism == "held":
        sampled = np.interp(np.floor(sample / 4) * 4, fine, output)
        sampled = np.round(sampled / .05) * .05
    rng = np.random.default_rng(seed)
    sigma = .05 if gas == "CO2" else .15
    sampled = sampled + rng.normal(0, sigma, len(sample))
    return {"time": sample, "y": sampled, "truth_tau": np.interp(sample, fine, true_tau),
            "truth_theta": theta, "truth_T": response_s, "K": k, "sigma": sigma,
            "generator_step_s": step, "mechanism": mechanism}


def as_record(shape_id, clock, generated):
    return Record(shape_id, clock, generated["time"], generated["y"],
                  np.ones(len(generated["time"]), bool))
