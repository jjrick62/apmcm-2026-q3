"""Source-time prediction and differentiable alignment to analyzer time."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .spectral_features import FEATURES


def ordered_arrivals(time, delay, interval=0.05):
    """Online running maximum, with a strictly positive inter-arrival time."""
    raw = time + delay
    if interval == 0:
        return raw
    offset = torch.arange(len(time), device=time.device, dtype=time.dtype) * interval
    return torch.cummax(raw - offset, dim=0).values + offset


def alignment(arrival, target, source):
    right = torch.searchsorted(arrival.detach().contiguous(), target.contiguous())
    right = right.clamp(1, len(arrival) - 1)
    left = right - 1
    width = arrival[right] - arrival[left]
    fraction = (target - arrival[left]) / torch.where(width > 0, width, 1)
    later_source = torch.where(target == arrival[left], source[left], source[right])
    supported = (target >= arrival[0]) & (target <= arrival[-1]) & (later_source <= target)
    # searchsorted legitimately places exact grid hits on an interpolation edge.
    # Avoid clamping away their one-sided timing gradient after float rounding.
    return left, right, torch.where(supported, fraction, 0), supported


class DelayHead(nn.Module):
    def __init__(self, family, upper=60, initial=30):
        super().__init__()
        if family not in ("zero", "fixed", "free", "monotone", "frozen"):
            raise ValueError(f"Unknown delay family {family}")
        self.family = family
        self.upper = upper
        self.a = nn.Parameter(torch.tensor(math.log(initial / (upper - initial))),
                              requires_grad=family in ("fixed", "free", "monotone"))
        self.slope = nn.Parameter(torch.tensor(-2.25 if family == "monotone" else 0.0),
                                  requires_grad=family in ("free", "monotone"))

    @property
    def b(self):
        return F.softplus(self.slope) if self.family == "monotone" else self.slope

    def forward(self, flow):
        if self.family == "zero":
            return torch.zeros_like(flow)
        return self.upper * torch.sigmoid(self.a - self.b * (flow - 5) / 5)


def dense(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, outputs), nn.SiLU())


class GasNetwork(nn.Module):
    def __init__(self, family, branches, gas_scale, upper=60, initial=30, horizons=1, encoder="cnn",
                 dual_spectra=False, spectral_width=32, composition=False):
        super().__init__()
        if encoder not in ("cnn", "dense", "physical"):
            raise ValueError(f"Unknown spectral encoder {encoder}")
        self.encoder = encoder
        if dual_spectra and "spectra" not in branches:
            raise ValueError("Aligned spectral input requires the main spectral branch")
        self.dual_spectra = dual_spectra
        self.composition = composition
        self.delay = DelayHead(family, upper, initial)
        self.branches = branches
        self.horizons = horizons
        self.register_buffer("gas_scale", gas_scale)
        width = 0
        if "spectra" in branches:
            if encoder == "cnn":
                self.convolutions = nn.Sequential(
                    nn.Conv1d(1, 8, 9, stride=2, padding=4), nn.SiLU(),
                    nn.Conv1d(8, 16, 5, stride=2, padding=2), nn.SiLU(),
                )
                self.frame = dense(514, 24)
            elif encoder == "dense":
                self.frame = nn.Sequential(dense(2050, spectral_width), dense(spectral_width, 24))
            else:
                self.frame = nn.Sequential(dense(len(FEATURES), 32), dense(32, 24))
            self.spectral_history = dense(72, 24)
            width += 48 if dual_spectra else 24
        if "oxygen" in branches:
            self.oxygen = dense(4, 8)
            width += 8
        if "gas" in branches:
            self.gas = dense(8, 8)
            width += 8
        if "time" in branches:
            self.time = dense(1, 8)
            width += 8
        self.fuse = dense(width, 24)
        self.gas_heads = nn.ModuleList(nn.Sequential(dense(24, 8), nn.Linear(8, horizons))
                                      for _ in range(2))

    def encode_spectrum(self, data, source):
        histories = (source[:, None] - source.new_tensor([0, 2, 4])).clamp_min(0)
        frames, reverse = torch.unique(histories.flatten(), sorted=True, return_inverse=True)
        if self.encoder == "cnn":
            spec = self.convolutions(data["spectra"][frames, None]).reshape(-1, 16, 16, 32)
            shape = torch.cat((spec.mean(-1).flatten(1), spec.amax(-1).flatten(1), data["aux"][frames]), dim=1)
        elif self.encoder == "dense":
            shape = torch.cat((data["spectra"][frames], data["aux"][frames]), dim=1)
        else:
            shape = data["physical"][frames]
        embeddings = self.frame(shape)[reverse].reshape(len(source), 72)
        return self.spectral_history(embeddings)

    def decode(self, raw):
        if not self.composition:
            return F.softplus(raw)
        total = F.softplus(raw[..., 0]) * self.gas_scale.sum()
        co2_share = torch.sigmoid(raw[..., 1])
        gas = torch.stack((total * (1 - co2_share), total * co2_share), dim=-1)
        return gas / self.gas_scale

    def forward(self, data, points):
        features = []
        if "spectra" in self.branches:
            source = data["spectral_source"][points] if "spectral_source" in data else points
            if self.dual_spectra:
                aligned = data["aligned_spectral_source"][points]
                joined, reverse = torch.unique(torch.cat((source, aligned.flatten())), sorted=True, return_inverse=True)
                encoded = self.encode_spectrum(data, joined)[reverse]
                features.append(encoded[:len(points)])
                selected = encoded[len(points):].reshape(*aligned.shape, 24)
                if "aligned_spectral_weights" in data:
                    weights = data["aligned_spectral_weights"]
                    if weights.ndim > 1:
                        weights = weights[points]
                    selected = (selected * weights[..., None]).sum(dim=-2)
            elif "aligned_spectral_weights" in data:
                taps = data["aligned_spectral_source"][points, 0]
                unique, inverse = torch.unique(taps.flatten(), sorted=True, return_inverse=True)
                selected = self.encode_spectrum(data, unique)[inverse].reshape(*taps.shape, 24)
                weights = data["aligned_spectral_weights"]
                if weights.ndim > 1:
                    weights = weights[points, 0]
                features.append((selected * weights[..., None]).sum(dim=-2))
            else:
                features.append(self.encode_spectrum(data, source))
        if "oxygen" in self.branches:
            features.append(self.oxygen(data["oxygen"][points]))
        if "gas" in self.branches:
            features.append(self.gas(data["history"][points]))
        if "time" in self.branches:
            features.append(self.time(data["time"][points, None] / 600))
        context = torch.cat(features, dim=1)
        if self.dual_spectra:
            if selected.ndim == 4:
                by_gas = context[:, None, None, :].expand(-1, self.horizons, selected.shape[2], -1)
                merged = self.fuse(torch.cat((by_gas, selected), dim=-1))
                return self.decode(torch.stack([head(merged[:, :, index]).diagonal(dim1=1, dim2=2)
                                                for index, head in enumerate(self.gas_heads)], dim=-1))
            by_horizon = context[:, None, :].expand(-1, self.horizons, -1)
            merged = self.fuse(torch.cat((by_horizon, selected), dim=-1))
            return self.decode(torch.stack([head(merged).diagonal(dim1=1, dim2=2) for head in self.gas_heads], dim=-1))
        merged = self.fuse(context)
        return self.decode(torch.stack([head(merged) for head in self.gas_heads], dim=-1))
