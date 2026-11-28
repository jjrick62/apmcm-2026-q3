from types import SimpleNamespace

import numpy as np
import torch

from B.q3.arrival_forecast import clocks, common_target_grid, eligible, member_at_target
from B.q3.model import GasNetwork
from B.q3 import train
from B.q3.train import Variant, batch_loss, huber


def fake_record(flow):
    time = np.arange(len(flow)) * 0.5
    oxygen = np.column_stack((np.cumsum(flow) * 0.5, flow))
    return SimpleNamespace(time=time, oxygen={4: oxygen}, gas=np.ones((len(time), 2)))


def test_arrival_clocks_use_only_the_observed_prefix():
    flow = np.full(500, 5.0)
    flow[300:] = np.linspace(6, 2, 200)
    parameters = dict(volume=200, fixed=44, strength=.25, center=40, slope=-4)
    record = fake_record(flow)
    full = clocks(record, parameters)
    prefix = clocks(fake_record(flow[:300]), parameters)
    for name, values in full.items():
        np.testing.assert_array_equal(values[:300], prefix[name])
        assert np.all(np.diff(values) >= 0)
        assert np.all(values >= np.arange(len(flow)))
    assert full["old_volume"][250] == 330
    assert full["direct_155"][250] == full["instant_155"][250] == 312
    assert full["affine_time"][250] == 330
    issue = eligible(record, full["old_volume"])
    assert np.all(record.time[issue] >= 108)
    assert np.all(full["old_volume"][issue] < len(flow))


def test_member_interpolation_requires_both_sources_to_have_issued():
    clock = np.array([1, 3, 3, 4, 6, 7])
    target = np.array([1, 2, 3, 4, 5, 6])
    values = np.column_stack((np.arange(6), np.arange(6) ** 2))
    estimated, supported, latest = member_at_target(values, clock, target, 1)
    assert not supported[0] and not supported[1]
    assert np.all(supported[2:])
    assert np.all(latest <= np.arange(len(clock)))
    np.testing.assert_array_equal(estimated[2], values[2])
    np.testing.assert_allclose(estimated[4], (values[3] + values[4]) / 2)


def test_training_uses_arrival_labels_instead_of_issue_labels():
    model = SimpleNamespace(gas_scale=torch.ones(2))

    class Network:
        gas_scale = model.gas_scale

        def __call__(self, block, issue):
            return torch.zeros(len(issue), 1, 2)

    gas = torch.tensor([[0., 0.], [0., 0.], [7., 9.], [2., 3.]])
    block = {"gas": gas, "arrival_target": torch.tensor([2, 3, 4, 5])}
    expected = huber(torch.zeros(2, 2), gas[2:], model.gas_scale)
    torch.testing.assert_close(batch_loss(Network(), block, torch.tensor([0, 1]), None), expected)


def test_time_axis_scoring_disallows_forecasts_issued_after_the_target():
    def row(issue, target, value):
        return dict(issue_s=issue, target_s=target, last_input_s=issue, CO=7, CO2=8,
                    CO_pred=value, CO2_pred=value, delay_s=target-issue)

    current = {t: row(t, t, 0) for t in (1, 2, 3, 4)}
    other = {1: row(0, 1, 2), 3: row(2, 3, 6), 4: row(4, 4, 9)}
    aligned = common_target_grid(dict(current=current, other=other))
    assert aligned["other"][1]["CO_pred"] == 4
    assert aligned["other"][1]["CO"] == 7
    assert aligned["other"][1]["delay_s"] == 0
    other[3] = row(3, 3, 6)
    assert [r["target_s"] for r in common_target_grid(dict(current=current, other=other))["other"]] == [1, 3, 4]


def test_full_record_starts_with_ready_features_and_uses_instantaneous_clock_until_history_exists():
    params = dict(volume=200, fixed=44, strength=.25, center=40, slope=-4)
    record = fake_record(np.full(400, 5.0))
    full = clocks(record, params, full_record=True)
    assert eligible(record, full["old_volume"], full_record=True)[0] == 8
    assert full["old_volume"][8] == 88
    assert full["direct_155"][8] == 70
    prefix = clocks(fake_record(np.full(75, 5.0)), params, full_record=True)
    for name in full:
        np.testing.assert_array_equal(prefix[name], full[name][:75])


def test_training_block_cycle_visits_every_eligible_sample(monkeypatch):
    seen = set()

    def tracked_loss(model, block, issue, variant):
        seen.update(issue.tolist())
        return model(block, issue).sum()

    monkeypatch.setattr(train, "batch_loss", tracked_loss)
    selected = torch.tensor([8, 12, 15, 20, 29, 32, 41])
    inputs = {"A": {"time": torch.arange(50) * .5, "arrival_issue_grid": selected}}
    train.train_model(inputs, torch.ones(2), ("A",), Variant("cycle", "zero", ("time",)),
                      3, block_size=3, cover_training_grid=True)
    assert seen == set(selected.tolist())


def test_single_spectrum_can_use_the_available_weighted_past():
    model = GasNetwork("zero", ("spectra",), torch.ones(2), encoder="dense")
    data = dict(spectra=torch.ones(20, 2048), aux=torch.zeros(20, 2))
    points = torch.tensor([3, 9])
    expected = model(data, points)
    frames = torch.arange(20)
    data["aligned_spectral_source"] = torch.stack((frames, (frames-4).clamp_min(0)), dim=1)[:, None, :]
    data["aligned_spectral_weights"] = torch.tensor([[[.75, .25]]]).expand(20, 1, 2).clone()
    data["aligned_spectral_weights"][:4, 0] = torch.tensor([1., 0.])
    torch.testing.assert_close(model(data, points), expected)
