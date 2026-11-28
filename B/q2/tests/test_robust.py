from types import SimpleNamespace

import numpy as np
import pytest

from B.q2.common import config
from B.q2.robust import IntegralFlow, detect_blocks, robust_signals


def test_three_point_spike_is_removed_but_step_plateau_and_smooth_peak_survive():
    t = np.arange(0, 60, 0.5)
    cleaning = config()["cleaning"]
    spiked = 10 + 0.002 * t
    spiked[40:43] += 8
    candidate, bad = detect_blocks(t, spiked, cleaning)
    assert bad[40:43].all()
    assert candidate[40:43].all()
    assert bad.sum() == 3

    step = np.where(t < 30, 10.0, 14.0)
    plateau = np.full(len(t), 10.0)
    plateau[30:55] = 11.0
    smooth_peak = 10 + 4 * np.exp(-0.5 * ((t - 25) / 2.5) ** 2)
    for genuine in (step, plateau, smooth_peak):
        _, genuine_bad = detect_blocks(t, genuine, cleaning)
        assert not genuine_bad.any()


def test_cumulative_corrupted_block_is_distinct_from_repeated_updates():
    t = np.arange(0, 60, 0.5)
    cleaning = config()["cleaning"]
    updates = 0.4 * np.floor(t / 2)
    _, regular_bad = detect_blocks(t, updates, cleaning, cumulative=True)
    assert not regular_bad.any()

    corrupted = updates.copy()
    corrupted[40:43] += 5
    candidate, bad = detect_blocks(t, corrupted, cleaning, cumulative=True)
    assert bad[40:43].all()
    assert candidate[40:43].all()
    assert bad.sum() == 3


def test_long_range_cumulative_positive_and_negative_blocks_ignore_total_scale():
    t = np.arange(0, 720, 0.5)
    cleaning = config()["cleaning"]
    for offset in (20.0, -20.0):
        oxygen = 2 + 5*t
        oxygen[600:603] += offset
        _, bad = detect_blocks(t, oxygen, cleaning, cumulative=True)
        assert bad[600:603].all()
        assert bad.sum() == 3


def test_clean_gaussian_smooth_and_held_signals_have_no_false_repairs():
    cleaning = config()["cleaning"]
    rng = np.random.default_rng(20261126)
    t = np.arange(0, 720, 0.5)
    noise = 10 + 0.3*rng.normal(size=len(t))
    smooth = 10 + 2*np.sin(t/30) + 0.8*np.exp(-0.5*((t-300)/8)**2)
    held = np.repeat(10 + 0.2*np.sin(np.arange(240)/9), 6)[:len(t)]
    for values in (noise, smooth, held):
        _, bad = detect_blocks(t, values, cleaning)
        assert not bad.any()


def test_integral_flow_is_nonnegative_continuous_and_volume_exact_for_held_quantization():
    t = np.arange(0, 80.01, 0.5)
    true_q = 2.0 + 0.35 * np.sin(t / 9)
    true_Q = np.r_[0, np.cumsum((true_q[:-1] + true_q[1:]) * 0.25)]
    update_index = (np.arange(len(t)) // 8) * 8
    held = true_Q[update_index]
    quantized = np.floor(held * 4) / 4

    model = IntegralFlow(t, quantized, knot_s=8, penalty=0.1)
    dense = np.linspace(t[0], t[-1], 4001)
    q = model(dense, derivative=1)
    independent_volume = np.trapezoid(q, dense)
    endpoint_volume = model(t[-1]) - model(t[0])
    assert np.all(q >= 0)
    assert independent_volume == pytest.approx(quantized[-1] - quantized[0], abs=2e-8)
    assert endpoint_volume == pytest.approx(quantized[-1] - quantized[0], abs=1e-10)
    assert np.max(q) < 0.5 * np.max(np.diff(quantized) / np.diff(t))
    knot = model.knots[len(model.knots) // 2]
    assert model(knot - 1e-9, 1) == pytest.approx(model(knot + 1e-9, 1), abs=1e-8)
    assert np.isnan(model(np.array([-0.1, 80.1]))).all()
    assert np.isnan(model(np.array([-0.1, 80.1]), derivative=1)).all()
    assert model.residuals.shape == t.shape
    assert model.metadata["mode"] == "offline_not_a_real_time_feature"
    assert "endpoint_scale" in model.metadata


def _heat(process):
    t = np.arange(len(process)) * 0.5
    return SimpleNamespace(time_s=t, process=np.asarray(process, dtype=float),
                           sequence=np.arange(len(process)) + 1, heat_id="synthetic")


def test_unresolved_oxygen_rollback_and_long_gap_are_refused():
    cleaning = config()["cleaning"]
    t = np.arange(0, 60, 0.5)
    gas = np.full((len(t), 2), 2.0)
    reset = np.c_[4 * t, gas]
    reset[60:, 0] -= 30
    with pytest.raises(ValueError, match="rollback/reset"):
        robust_signals(_heat(reset), cleaning)

    missing = np.c_[4 * t, gas]
    missing[40:50, 0] = np.nan
    with pytest.raises(ValueError, match="Unresolved oxygen gap"):
        robust_signals(_heat(missing), cleaning)


def test_robust_signals_records_every_repaired_cell_and_support_coordinate():
    cleaning = config()["cleaning"]
    t = np.arange(0, 60, 0.5)
    oxygen = 0.4 * np.floor(t / 2)
    oxygen[40:43] += 5
    raw = np.c_[oxygen, np.full(len(t), 2.0), np.full(len(t), 1.0)]
    result = robust_signals(_heat(raw), cleaning)

    assert result["bad"][40:43, 0].all()
    assert result["repaired"][40:43, 0].all()
    assert len(result["repairs"]) == 3
    for record in result["repairs"]:
        assert record["repaired"]
        assert record["reason"] == "bounded_same_sign_return_block"
        assert record["source_cell"]
        assert len(record["support_indices"]) == len(record["support_times_s"])
        assert len(record["support_cells"]) == len(record["support_indices"])
        assert record["support_indices"]
    assert len(result["signals"]) == 3
    assert np.all(result["flow"] >= 0)
    assert result["signals"][0](t[-1]) - result["signals"][0](t[0]) == pytest.approx(
        result["clean_observations"][-1, 0] - result["clean_observations"][0, 0])
