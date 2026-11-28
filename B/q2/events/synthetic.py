"""Independent event-scale oxygen and gas controls for Q2.

Signed transport uses an integrated clock on a 0.1 s grid. A first-order
gas response runs on the fine grid before observation noise, quantization
and sample-and-hold. Observation parameters describe only this simulation.
"""

import numpy as np
from scipy.signal import lfilter


_DT = 0.1
_OBSERVATION_DT = 0.5
_Q_REF = 5.0
_TRANSPORT = {
    "fixed": (20.0, 0.0),
    "flow": (30.0, 0.75),
    "reverse_flow": (30.0, -0.20),
    "leading": (-20.0, 0.0),
    "zero_delay": (0.0, 0.0),
    "weak_excitation": (20.0, 0.0),
}
SCENARIOS = (
    "fixed", "flow", "reverse_flow", "leading", "zero_delay", "independent",
    "shared_stage", "held_jump", "weak_excitation",
)


def _flow_profile(time_s, rng, heat_index, weak):
    count = 2 + heat_index % 2
    stage_times = np.linspace(155, 625, count) + rng.uniform(-18, 18, count)
    starts = np.round(stage_times + rng.uniform(-8, 8, count), 1)
    levels = rng.uniform(3.15, 5.0, count + 1)
    high = np.arange(count + 1) % 2 == heat_index % 2
    levels[high] = rng.uniform(6.9, 8.85, high.sum())
    if weak:
        levels = 5.8 + (levels - levels.mean()) * 0.018

    # Small persistent changes between events keep the observed pre/post
    # plateaus from being exact templates for the model used to fit them.
    perturbation_times = np.arange(time_s[0] + 10, time_s[-1], 21.0)
    perturbation_times += rng.uniform(-7, 7, perturbation_times.size)
    perturbation_levels = rng.uniform(-0.06, 0.06, perturbation_times.size + 1)
    main = levels[np.searchsorted(starts, time_s, side="right")]
    perturbation = perturbation_levels[np.searchsorted(perturbation_times, time_s, side="right")]
    return main + perturbation, starts, stage_times


def _integral(values):
    """Integrate grid values held over the interval starting at each tick."""
    return np.r_[0.0, np.cumsum(values[:-1]) * _DT]


def _response(forcing, response_s):
    """Apply the exact first-order ODE update under held interval forcing."""
    retention = np.exp(-_DT / response_s)
    response, _ = lfilter([1 - retention], [1, -retention], forcing,
                          zi=[retention * forcing[0]])
    return np.r_[forcing[0], response]


def _observe(values, hold, quantization, rng, noise_sd=0.0):
    # Noise is introduced at refresh, so identical held values are genuine
    # repeated observations, including their quantization and measurement noise.
    refresh_values = values[::hold]
    if noise_sd:
        refresh_values = refresh_values + rng.normal(0.0, noise_sd, len(refresh_values))
    quantized = np.round(refresh_values / quantization) * quantization
    return np.repeat(quantized, hold)[:len(values)]


def _simulate(seed, scenario, heat_index):
    flow_rng, gas_rng, instrument_rng = map(np.random.default_rng, seed.spawn(3))
    duration_s = 800 + int(flow_rng.integers(-17, 18))
    time_s = np.arange(2 * duration_s + 1) * _OBSERVATION_DT
    fine_ticks = np.arange(-3800, 10 * duration_s + 1001)
    fine_time = fine_ticks / 10
    forcing_index = np.flatnonzero((fine_ticks >= -2600) & (fine_ticks < 10 * duration_s))
    observed_index = 3800 + np.arange(time_s.size) * 5
    flow, starts, stage_times = _flow_profile(
        fine_time, flow_rng, heat_index, scenario == "weak_excitation",
    )
    initial_q = instrument_rng.uniform(2.0, 50.0)
    integrated_flow = _integral(flow)[observed_index]
    cumulative_true = initial_q + integrated_flow - integrated_flow[0]
    recorded_q = cumulative_true.copy()

    d_ref, beta = _TRANSPORT.get(scenario, (None, None))
    gas_driving_flow = None
    if d_ref is not None:
        clock = _integral(1.0 + beta * (flow / _Q_REF - 1.0))
        midpoint_clock = (clock[forcing_index] + clock[forcing_index + 1]) / 2
        source_time = np.interp(midpoint_clock - d_ref, clock, fine_time, left=np.nan, right=np.nan)
        if not np.isfinite(source_time).all():
            raise RuntimeError("transport interpolation requires more prehistory or future padding")
        gas_driving_flow = flow[np.searchsorted(fine_time, source_time, side="right") - 1]
    elif scenario == "independent":
        unrelated_changes = np.sort(gas_rng.uniform(-150, duration_s, size=5))
        unrelated_levels = gas_rng.uniform(3.2, 8.6, size=6)
        gas_driving_flow = unrelated_levels[np.searchsorted(unrelated_changes, fine_time[forcing_index])]

    response_s = np.array([12.4, 25.7])
    gains = np.array([0.98, 1.75]) * gas_rng.uniform(0.93, 1.07, 2)
    offsets = np.array([4.1, 7.3]) + gas_rng.uniform(-0.25, 0.25, 2)
    trends = np.array([0.28, -0.44]) + gas_rng.uniform(-0.06, 0.06, 2)
    gas_true = offsets + time_s[:, None] / duration_s * trends
    gas_true += 0.12 * np.sin(time_s[:, None] / np.array([105.0, 130.0]) + 0.2 * heat_index)
    if gas_driving_flow is not None:
        states = np.column_stack([_response(gas_driving_flow, tau) for tau in response_s])
        gas_true += states[2600 + np.arange(time_s.size) * 5] * gains
    if scenario == "shared_stage":
        signs = (-1.0) ** (np.arange(len(stage_times)) + heat_index + 1)
        stage = (np.tanh((time_s[:, None] - stage_times) / 43.0) @ signs) / 2
        gas_true += 5.5 + stage[:, None] * np.array([1.3, 2.4])

    oxygen_hold, gas_holds = 3, (2, 3)
    oxygen_quantization, gas_quantization = 0.05, 0.01
    events = []
    for start in starts:
        idx = np.searchsorted(fine_time, start)
        arrival = None if d_ref is None else float(np.interp(clock[idx] + d_ref, clock, fine_time))
        events.append({
            "kind": "oxygen_change", "source_time_s": float(start), "arrival_time_s": arrival,
            "delay_s": None if arrival is None else arrival - float(start),
            "flow_before_m3_s": float(flow[idx - 1]), "flow_after_m3_s": float(flow[idx]),
        })
    if scenario == "held_jump":
        # The simultaneous jumps share a recorded timestamp. Subsequent oxygen
        # increments still carry the original flow and gas has no transported forcing.
        jump_index = 6 * int((starts[0] + 145.0) / (6 * _OBSERVATION_DT))
        jump_time = time_s[jump_index]
        oxygen_jump = instrument_rng.uniform(24.0, 38.0)
        gas_jump = instrument_rng.uniform([1.6, 2.2], [2.3, 3.1])
        recorded_q[jump_index:] += oxygen_jump
        gas_true[jump_index:] += gas_jump
        jump_flow = float(flow[observed_index[jump_index]])
        events.append({
            "kind": "meter_jump", "source_time_s": float(jump_time), "arrival_time_s": None,
            "delay_s": None, "flow_before_m3_s": jump_flow, "flow_after_m3_s": jump_flow,
            "oxygen_jump_m3": float(oxygen_jump), "gas_jump_m3_s": gas_jump,
        })
        events.sort(key=lambda event: event["source_time_s"])

    oxygen = _observe(recorded_q, oxygen_hold, oxygen_quantization, instrument_rng)
    gas = np.column_stack([
        _observe(values, hold, gas_quantization, instrument_rng, noise)
        for values, hold, noise in zip(gas_true.T, gas_holds, (0.065, 0.105))
    ])
    truth = {
        "scenario": scenario, "events": events, "d_ref_s": d_ref, "beta": beta,
        "positive_transport": d_ref is not None and d_ref > 0,
        "response_s": tuple(response_s) if gas_driving_flow is not None else (None, None),
        "gain": tuple(gains) if gas_driving_flow is not None else (None, None),
        "flow_true_m3_s": flow[observed_index], "cumulative_true_m3": cumulative_true,
        "gas_true_m3_s": gas_true, "flow_ref_m3_s": _Q_REF,
        "simulation_observation": {
            "fine_dt_s": _DT, "observation_dt_s": _OBSERVATION_DT,
            "oxygen_hold_samples": oxygen_hold, "gas_hold_samples": gas_holds,
            "oxygen_quantization_m3": oxygen_quantization, "gas_quantization_m3_s": gas_quantization,
            "burn_in_s": 260.0,
        },
    }
    return {"heat_id": f"synthetic-{scenario}-{seed.entropy}-{heat_index + 1:02d}",
            "time_s": time_s, "oxygen_m3": oxygen, "gas": gas, "truth": truth}


def make_dataset(seed, scenario, n_heats=6):
    """Return independent heats with 0.5 s records and scoring-only truth.

    ``fixed``, ``flow``, ``reverse_flow``, ``leading`` and ``zero_delay``
    exercise different signed oxygen-to-gas times. ``weak_excitation`` has
    positive transport but tiny oxygen changes. ``independent`` and
    ``shared_stage`` exercise unrelated forcing and a stage common cause.
    ``held_jump`` adds a shared recording artifact without gas transport.
    Gas column and response-parameter order is CO2 then CO.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown event scenario: {scenario!r}")
    if not isinstance(n_heats, (int, np.integer)) or n_heats < 1:
        raise ValueError("n_heats must be a positive integer")
    return [_simulate(stream, scenario, index)
            for index, stream in enumerate(np.random.SeedSequence(seed).spawn(n_heats))]
