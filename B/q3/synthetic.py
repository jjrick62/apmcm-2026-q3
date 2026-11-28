"""Controlled alignment tests with fixed, flow-dependent, and absent delays."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from B.q1.io import ROOT, write_json
from .model import DelayHead, alignment, ordered_arrivals


def evaluate_case(case, initial, seed):
    torch.manual_seed(seed)
    time = torch.arange(0, 240, .5)
    # Flow varies across stages, and the spectral pulses have independent centers.
    flow = 5 + 1.6 * torch.sin(time / 14) + .55 * torch.cos(time / 6)
    centers = torch.tensor([23, 41, 65, 84, 114, 139, 168, 192, 216])
    strength = .6 + torch.rand(len(centers))
    signal = (torch.exp(-.5 * ((time[:, None] - centers) / 2.7)**2) * strength).sum(1)
    if case == "fixed":
        truth = torch.full_like(time, 26)
    elif case == "dynamic":
        truth = 60 * torch.sigmoid(-.3 - 1.4 * (flow - 5) / 5)
    else:
        truth = torch.zeros_like(time)

    targets = time[(time >= 65) & (time < 230)]
    true_arrival = ordered_arrivals(time, truth)
    left, right, frac, supported = alignment(true_arrival, targets, time)
    assert supported.all()
    response = torch.lerp(signal[left], signal[right], frac)
    if case == "phase-only":
        signal = torch.sin(time / 42)
        response = torch.sin((targets + 19) / 39)
    if case == "no-response":
        signal = torch.ones_like(signal)
        response = torch.ones_like(response)
    measured = torch.stack([10 + 5 * response, 4 + 3 * response], dim=1)
    measured += .05 * torch.randn_like(measured)
    head = DelayHead("free", 60, initial)
    amplitude = nn.Linear(1, 2)
    optimizer = torch.optim.Adam([dict(params=head.parameters(), lr=.025),
                                  dict(params=amplitude.parameters(), lr=.06)])
    with torch.no_grad():
        amplitude.bias.copy_(measured.median(dim=0).values)
        amplitude.weight.fill_(3)
    for _ in range(420):
        optimizer.zero_grad()
        estimate = head(flow)
        arrival = ordered_arrivals(time, estimate)
        left, right, frac, supported = alignment(arrival, targets, time)
        aligned = torch.lerp(signal[left], signal[right], frac)
        loss = F.mse_loss(amplitude(aligned[:, None])[supported], measured[supported])
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        curve = head(torch.tensor([3., 5., 7.])).tolist()
        return dict(case=case, initial_s=initial, seed=seed, delay_at_q3_q5_q7_s=curve,
                    a=head.a.item(), b=head.b.item(), delay_mae_s=(head(flow) - truth).abs().mean().item(),
                    error_rmse=loss.sqrt().item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "B/output/q3/synthetic.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = [evaluate_case(case, init, seed)
               for case in ("fixed", "dynamic", "zero", "no-response", "phase-only")
               for init in (10, 30, 50) for seed in (17, 41, 73)]
    write_json(args.output, results)
    for case in ("fixed", "dynamic", "zero", "no-response", "phase-only"):
        rows = [r for r in results if r["case"] == case]
        print(case, "delay MAE", np.round([r["delay_mae_s"] for r in rows], 2), flush=True)


if __name__ == "__main__":
    main()
