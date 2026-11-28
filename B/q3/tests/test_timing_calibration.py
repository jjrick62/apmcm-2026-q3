from types import SimpleNamespace

import numpy as np
import torch

from B.q3.model import GasNetwork
from B.q3.timing_calibration import frame_grid, oxygen_clock_delay, selected_frames
from B.q3.timing_fusion import combine_pair


def test_clock_uses_only_the_issued_prefix_and_handles_forecast_segment():
    time = np.arange(401) * 0.5
    theta = 151.12672712624894
    for rate in (3, 5, 8):
        oxygen = np.column_stack((time * rate, np.full(len(time), rate)))
        full = SimpleNamespace(time=time, oxygen={4: oxygen})
        prefix = SimpleNamespace(time=time[:301], oxygen={4: oxygen[:301]})
        for lead in (10, 20, 30):
            issue = np.array([300])
            delay = oxygen_clock_delay(full, issue, lead, theta)
            np.testing.assert_allclose(delay, theta / rate)
            np.testing.assert_allclose(delay, oxygen_clock_delay(prefix, issue, lead, theta))
        np.testing.assert_array_equal(frame_grid(full, 35, 0.5, theta)[:301], frame_grid(prefix, 35, 0.5, theta))


def test_centered_correction_preserves_fixed_anchor_and_never_uses_future_spectrum():
    issue = np.array([400, 400, 400])
    theta = 150
    delay = theta / np.array([4, 5, 6])
    fixed = selected_frames(issue, 20, 35, 0, delay, theta)
    corrected = selected_frames(issue, 20, 35, 0.5, delay, theta)
    np.testing.assert_array_equal(fixed, [370, 370, 370])
    np.testing.assert_array_equal(corrected, [362, 370, 375])
    np.testing.assert_array_equal(selected_frames(issue, 30, 15, 0, delay, theta), issue)


def test_separate_history_can_change_only_the_intended_gas_and_lead():
    rng = torch.Generator().manual_seed(17)
    model = GasNetwork("zero", ("spectra", "oxygen", "time"), torch.ones(2), horizons=4, encoder="dense",
                       dual_spectra=True)
    issue = torch.tensor([12, 15, 18])
    source = torch.arange(24)[:, None].repeat(1, 4)
    data = dict(spectra=torch.randn(24, 2048, generator=rng), aux=torch.zeros(24, 2),
                aligned_spectral_source=source, oxygen=torch.zeros(24, 4), time=torch.arange(24) / 2)
    shared = model(data, issue)
    data["aligned_spectral_source"] = source[:, :, None].repeat(1, 1, 2)
    torch.testing.assert_close(shared, model(data, issue))
    data["aligned_spectral_source"][issue, 2, 1] -= 5
    changed = model(data, issue)
    torch.testing.assert_close(shared[:, :, 0], changed[:, :, 0])
    torch.testing.assert_close(shared[:, [0, 1, 3], 1], changed[:, [0, 1, 3], 1])
    assert not torch.allclose(shared[:, 2, 1], changed[:, 2, 1])


def test_total_fraction_fusion_preserves_source_total_and_composition():
    volume = dict(CO_pred=30, CO2_pred=10, second_spectrum_s=75)
    fixed = dict(CO_pred=10, CO2_pred=10, second_spectrum_s=70)
    mean, compositional = combine_pair(volume, fixed)
    assert (mean["CO_pred"], mean["CO2_pred"]) == (20, 10)
    assert (compositional["CO_pred"], compositional["CO2_pred"]) == (20, 20)


def test_joint_decode_returns_nonnegative_gases_with_the_predicted_total_and_share():
    model = GasNetwork("zero", ("oxygen",), torch.tensor([8.0, 3.0]), composition=True)
    logits = torch.tensor([[[1.2, -2.0], [-0.5, 3.0]]])
    gases = model.decode(logits) * model.gas_scale
    torch.testing.assert_close(gases.sum(-1), torch.nn.functional.softplus(logits[..., 0]) * 11.0)
    torch.testing.assert_close(gases[..., 1] / gases.sum(-1), torch.sigmoid(logits[..., 1]))
    assert torch.all(gases >= 0)
