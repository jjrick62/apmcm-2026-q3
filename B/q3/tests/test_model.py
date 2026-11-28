import torch

from B.q3.model import DelayHead, GasNetwork, alignment, ordered_arrivals


def test_analyzer_interpolation_and_delay_gradient():
    source = torch.tensor([105., 105.5], dtype=torch.float64)
    delay = torch.tensor([24.8, 24.8], dtype=torch.float64, requires_grad=True)
    i, j, w, supported = alignment(source + delay, torch.tensor([130.], dtype=torch.float64), source)
    gas = torch.tensor([[30., 12.], [35., 14.]], dtype=torch.float64)
    pred = torch.lerp(gas[i], gas[j], w[:, None])
    assert supported.all()
    torch.testing.assert_close(pred, torch.tensor([[32., 12.8]], dtype=pred.dtype))
    pred[0, 0].backward()
    torch.testing.assert_close(delay.grad, torch.tensor([-6., -4.], dtype=delay.dtype))


def test_arrival_order_is_prefix_invariant():
    time = torch.arange(8.) * .5
    raw_delay = torch.tensor([30., 30., 30., 2., 1., 1., 1., 45.])
    arrival = ordered_arrivals(time, raw_delay)
    torch.testing.assert_close(arrival[:5], ordered_arrivals(time[:5], raw_delay[:5]))
    assert torch.all(arrival.diff() >= .049)
    assert torch.all(arrival >= time + raw_delay - 1e-5)


def test_zero_delay_uses_observation_at_target_time():
    clock = torch.arange(10.) / 2
    i, j, w, supported = alignment(clock, clock, clock)
    assert supported.all()
    torch.testing.assert_close(torch.lerp(clock[i], clock[j], w), clock)


def test_delay_gradient_at_initial_exact_grid_match():
    t = torch.arange(0, 100, .5)
    head = DelayHead("free", 60, 30)
    arrival = ordered_arrivals(t, head(torch.full_like(t, 5)))
    i, j, w, supported = alignment(arrival, t[80:120], t)
    assert supported.all()
    torch.lerp(t[i], t[j], w).sum().backward()
    torch.testing.assert_close(head.a.grad, torch.tensor(-600.))


def test_delay_only_depends_on_flow_and_monotone_family_declines():
    head = DelayHead("monotone")
    delay = head(torch.tensor([2., 5., 8.]))
    assert torch.all(delay.diff() < 0)


def test_only_the_spectral_branch_uses_convolution():
    torch.set_num_threads(1)
    model = GasNetwork("free", ("spectra", "oxygen", "gas"), torch.ones(2))
    records = dict(spectra=torch.rand(12, 2048), aux=torch.rand(12, 2),
                   oxygen=torch.rand(12, 4), history=torch.rand(12, 8))
    subset = torch.tensor([4, 5, 6])
    result = model(records, subset)
    assert result.shape == (3, 1, 2)
    future_changed = {key: torch.cat((x[:7], 100*x[7:])) for key, x in records.items()}
    torch.testing.assert_close(result, model(future_changed, subset))
