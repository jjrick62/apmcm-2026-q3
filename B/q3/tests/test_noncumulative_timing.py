from types import SimpleNamespace

import numpy as np
import torch

from B.q3.model import GasNetwork
from B.q3.noncumulative_timing import spectrum_spread, time_grid
from B.q3.oxygen155 import correct
from B.q3.q2_alignment import source_grid


def test_constant_flow_clock_reduces_to_fixed_seconds_and_is_prefix_stable():
    time = np.arange(501) * 0.5
    flow = np.full(len(time), 5.0)
    record = SimpleNamespace(time=time, oxygen={4: np.column_stack((time * 5, flow))})
    np.testing.assert_array_equal(time_grid(time, flow), source_grid(record, "volume", 155))
    flow[350:] = np.linspace(7, 2, len(flow) - 350)
    for center, slope in ((None, 0), (40, -4)):
        grids = time_grid(time, flow, center, slope)
        assert np.all(grids <= np.arange(len(time))[:, None])
        np.testing.assert_array_equal(grids[:350], time_grid(time[:350], flow[:350], center, slope))


def test_spread_uses_only_older_frames_and_preserves_constant_embedding():
    n, h = 110, 4
    grid = np.broadcast_to(np.arange(n)[:, None], (n, h)).copy()
    spread, weights = spectrum_spread(grid)
    assert np.all(spread <= grid[:, :, None])
    np.testing.assert_allclose(weights.sum(), 1)
    model = GasNetwork("zero", ("spectra",), torch.ones(2), horizons=h, encoder="dense", dual_spectra=True)
    data = dict(spectra=torch.ones(n, 2048), aux=torch.zeros(n, 2), aligned_spectral_source=torch.from_numpy(grid))
    issue = torch.tensor([100, 102, 108])
    point = model(data, issue)
    data.update(aligned_spectral_source=torch.from_numpy(spread), aligned_spectral_weights=torch.tensor(weights, dtype=torch.float32))
    torch.testing.assert_close(point, model(data, issue))


def test_residual_is_shrunk_capped_and_nonnegative():
    base = np.array([[10., 0.1]])
    correction = correct(base, np.array([[20.]]), np.array([0.]), np.array([1.]),
                         np.array([[10., -10.], [0., 0.]]), np.array([2., 2.]))
    np.testing.assert_allclose(correction, [[10.5, 0.]])
