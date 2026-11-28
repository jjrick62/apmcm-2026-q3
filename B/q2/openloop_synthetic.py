"""Independent fine-step simulation for controlled Q2 transport experiments."""

from types import SimpleNamespace

import numpy as np
from scipy.signal import lfilter


_TRANSPORT = {
    "fixed": (20.0, 0.0),
    "flow": (35.0, 0.75),
    "reverse_flow": (35.0, -0.20),
    "leading": (-20.0, 0.0),
    "zero_delay": (0.0, 0.0),
}
SCENARIOS = ("fixed", "flow", "reverse_flow", "leading", "independent",
             "shared_stage", "all_zero", "zero_delay")
_GASES = ("CO2", "CO")
_DT = 0.1
_SAMPLE_DT = 0.5
_BURNIN = 240.0
_PADDING = 120.0


def _integrate(time_s, values):
    increments = np.diff(time_s) * (values[:-1] + values[1:]) / 2.0
    return np.r_[0.0, np.cumsum(increments)]


def _input_times(time_s, q, measurement_s, d_ref, beta):
    """Invert the integrated clock; return NaN outside its finite support."""
    if not np.isfinite(q).all() or np.any(q < 0):
        raise ValueError("flow must be finite and nonnegative")
    speed = 1.0 + beta * (q / 5.0 - 1.0)
    if not np.isfinite(speed).all() or np.any(speed <= 0):
        raise ValueError("clock speed must be finite and positive")
    clock = _integrate(time_s, speed)
    measurement_clock = np.interp(measurement_s, time_s, clock, left=np.nan, right=np.nan)
    return np.interp(measurement_clock - d_ref, clock, time_s, left=np.nan, right=np.nan)


def _excitation(time_s, rng, pace=1.0):
    """Alternate low and high levels with random dwell, ramp and level."""
    band = int(rng.integers(2))
    level = rng.uniform(3.0, 5.0) if band == 0 else rng.uniform(7.5, 10.0)
    flow = np.full(time_s.size, level)
    start = time_s[0]
    while start < time_s[-1]:
        start += pace * rng.uniform(18.0, 45.0)
        ramp = pace * rng.uniform(10.0, 28.0)
        band = 1 - band
        next_level = rng.uniform(3.0, 5.0) if band == 0 else rng.uniform(7.5, 10.0)
        after = np.searchsorted(time_s, start)
        end = np.searchsorted(time_s, start + ramp)
        fraction = (time_s[after:end] - start) / ramp
        flow[after:end] = level + (next_level - level) * fraction**2 * (3 - 2 * fraction)
        flow[end:] = next_level
        level = next_level
        start += ramp
    return flow


def _response(forcing, response_s):
    """Fine-step exponential update with midpoint forcing on each interval."""
    initial = forcing[0]
    retention = np.exp(-_DT / response_s)
    midpoint = (forcing[:-1] + forcing[1:]) / 2.0
    state, _ = lfilter([1 - retention], [1, -retention], midpoint, zi=[retention * initial])
    return np.r_[initial, state]


def synthetic_heat(seed: int, scenario: str, duration_s=900):
    """Return one 0.5 s heat and the simulated truth on its observation grid.

    ``true_input_t_s`` and ``true_effective_delay_s`` refer to the potential
    forcing at each observation measurement time. The ``held_true_*`` maps
    instead evaluate forcing at each channel's last actual refresh time.
    Both exclude refresh age and the ODE response time from transport delay.
    ``identifiable`` marks a known simulated signed mapping, including leading
    and zero-delay cases. ``positive_transport`` marks strictly positive delay.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario: {scenario!r}")
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration_s must be finite and positive")

    last_tick = int(np.floor(duration_s / _SAMPLE_DT))
    ticks = np.arange(last_tick + 1)
    time_s = ticks * _SAMPLE_DT
    fine_index = ticks * int(round(_SAMPLE_DT / _DT))
    burnin_steps = int(round(_BURNIN / _DT))
    padding_steps = int(round(_PADDING / _DT))
    clock_zero = burnin_steps + padding_steps
    fine_time = np.arange(-clock_zero, fine_index[-1] + padding_steps + 1) * _DT
    simulated_time = fine_time[padding_steps:fine_time.size - padding_steps]
    flow_rng, independent_rng, gain_rng, noise_rng = [
        np.random.default_rng(stream) for stream in np.random.SeedSequence(seed).spawn(4)
    ]
    q = _excitation(fine_time, flow_rng)
    integrated_q = _integrate(fine_time, q)
    initial_q_m3 = 2.0
    cumulative_q = initial_q_m3 + integrated_q - integrated_q[clock_zero]
    q_true = q[clock_zero + fine_index]
    cumulative_true = cumulative_q[clock_zero + fine_index]
    oxygen_hold = 3
    oxygen_quantization_m3 = 0.01
    oxygen_refresh = ticks - ticks % oxygen_hold
    measured_q = oxygen_quantization_m3 * np.rint(cumulative_true[oxygen_refresh] / oxygen_quantization_m3)

    d_ref, beta = _TRANSPORT.get(scenario, (None, None))
    source_time = None
    forcing = None
    if d_ref is not None:
        source_time = _input_times(fine_time, q, simulated_time, d_ref, beta)
        if not np.isfinite(source_time).all():
            raise RuntimeError("simulation padding did not cover the transport mapping")
        forcing = np.interp(source_time, fine_time, q)
    elif scenario == "independent":
        forcing = _excitation(simulated_time, independent_rng, pace=2.0)

    input_t = None if source_time is None else source_time[burnin_steps + fine_index]
    delay = None if input_t is None else time_s - input_t
    gas_hold = dict(zip(_GASES, (2, 3)))
    gas_noise = dict(zip(_GASES, (0.08, 0.13)))
    response_s = {"CO2": 12.0, "CO": 38.0}
    gains = dict(zip(_GASES, np.array([0.95, 1.8]) * gain_rng.uniform(0.97, 1.03, size=2)))
    offsets = {"CO2": 3.0, "CO": 6.0}
    trend = {"CO2": 0.15, "CO": -0.25}
    stage_coefficients = {"CO2": (3.0, 6.0, 2.0), "CO": (6.0, 14.0, 6.0)}
    stage_volume_scale_m3 = 4500.0
    samples = {}
    gas_sample_time = {}
    held_input_t = {}
    held_delay = {}
    initial_z = {}
    burnin_initial_z = {}
    gas_true = {}
    for gas in _GASES:
        refresh = ticks - ticks % gas_hold[gas]
        gas_sample_time[gas] = time_s[refresh]
        held_input_t[gas] = None if input_t is None else input_t[refresh]
        held_delay[gas] = None if delay is None else delay[refresh]
        initial_z[gas] = burnin_initial_z[gas] = None
        if forcing is not None:
            state = _response(forcing, response_s[gas])
            initial_z[gas] = float(state[burnin_steps])
            burnin_initial_z[gas] = float(state[0])
            gas_true[gas] = offsets[gas] + gains[gas] * state[burnin_steps + fine_index] + trend[gas] * time_s / 900.0
        elif scenario == "shared_stage":
            stage = (cumulative_true - initial_q_m3) / stage_volume_scale_m3
            gas_true[gas] = np.polynomial.polynomial.polyval(stage, stage_coefficients[gas])
        else:
            gas_true[gas] = np.zeros_like(time_s)
            gas_noise[gas] = 0.0

        refresh_values = gas_true[gas][::gas_hold[gas]]
        # Bounded noise keeps the physical signal nonnegative by construction.
        noise = noise_rng.uniform(-gas_noise[gas], gas_noise[gas], size=refresh_values.size)
        samples[gas] = (refresh_values + noise)[refresh // gas_hold[gas]]

    process = np.column_stack((measured_q, *(samples[gas] for gas in _GASES)))
    if not np.isfinite(process).all() or np.any(process < 0):
        raise RuntimeError("synthetic observations must be finite and nonnegative")
    heat = SimpleNamespace(heat_id=f"synthetic-{scenario}-{seed}", time_s=time_s,
                           sequence=ticks + 1, process=process)
    truth = {
        "scenario": scenario, "seed": seed, "identifiable": d_ref is not None,
        "positive_transport": d_ref is not None and d_ref > 0,
        "flow_dependent": beta is not None and beta != 0,
        "d_ref": d_ref, "beta": beta,
        "response_s": response_s if forcing is not None else dict.fromkeys(_GASES),
        "time_s": time_s, "q_true": q_true, "cumulative_q_true_m3": cumulative_true,
        "true_input_t_s": input_t, "true_effective_delay_s": delay,
        "held_true_input_t_s": held_input_t, "held_true_effective_delay_s": held_delay,
        "gas_sample_time_s": gas_sample_time, "gas_true": gas_true,
        "fine_dt_s": _DT, "observation_dt_s": _SAMPLE_DT,
        "burnin_s": _BURNIN, "prehistory_padding_s": _PADDING, "future_s": _PADDING,
        "gas_noise_uniform_half_width_m3_s": gas_noise,
        "oxygen_hold_samples": oxygen_hold, "gas_hold_samples": gas_hold,
        "oxygen_quantization_m3": oxygen_quantization_m3, "initial_q_m3": initial_q_m3,
        "initial_z": initial_z, "burnin_initial_z": burnin_initial_z,
        "gain": gains if forcing is not None else None,
        "offset_m3_s": offsets if forcing is not None else None,
        "trend_m3_s_per_900s": trend if forcing is not None else None,
        "stage_coefficients": stage_coefficients if scenario == "shared_stage" else None,
        "stage_volume_scale_m3": stage_volume_scale_m3 if scenario == "shared_stage" else None,
    }
    return heat, truth
