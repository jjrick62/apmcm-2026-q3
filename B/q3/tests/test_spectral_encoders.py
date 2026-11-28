import numpy as np
import torch

from B.q3.model import GasNetwork
from B.q3.q2_alignment import LEADS, source_grid
from B.q3.spectral_features import FEATURES, physical_features


def test_manganese_feature_uses_local_background_and_frame_only():
    wavelength = np.linspace(340.535, 1023.303, 2048)
    intensity = np.full((3, len(wavelength)), 80.0)
    intensity[1, (wavelength >= 402.65) & (wavelength <= 403.85)] += 30
    features = physical_features(wavelength, np.log1p(intensity), np.zeros((3, 2)))
    mn = FEATURES.index("mn_403_excess")
    np.testing.assert_allclose(features[:, mn], [0, np.log(111 / 81), 0], atol=1e-6)
    np.testing.assert_array_equal(features[:2], physical_features(wavelength, np.log1p(intensity[:2]), np.zeros((2, 2))))


def test_new_encoders_use_past_spectrum_and_preserve_three_forecast_heads():
    rng = torch.Generator().manual_seed(17)
    points = torch.tensor([10, 12, 15])
    block = dict(spectra=torch.randn(24, 2048, generator=rng), aux=torch.randn(24, 2, generator=rng),
                 physical=torch.randn(24, len(FEATURES), generator=rng),
                 spectral_source=(torch.arange(24) - 3).clamp_min(0),
                 oxygen=torch.randn(24, 4, generator=rng), time=torch.arange(24) / 2)
    for encoder in ("cnn", "dense", "physical"):
        model = GasNetwork("zero", ("oxygen", "time", "spectra"), torch.ones(2), horizons=3, encoder=encoder)
        prediction = model(block, points)
        prefix = {key: value[:16] for key, value in block.items()}
        for key in ("spectra", "physical", "aux"):
            prefix[key] = prefix[key].clone()
            prefix[key][13:] = 1000
        assert prediction.shape == (3, 3, 2)
        torch.testing.assert_close(prediction, model(prefix, points))


def test_aligned_spectra_only_enter_the_corresponding_forecast_head():
    rng = torch.Generator().manual_seed(17)
    points = torch.tensor([10, 12, 15])
    data = dict(spectra=torch.randn(24, 2048, generator=rng), aux=torch.zeros(24, 2),
                aligned_spectral_source=torch.arange(24)[:, None].repeat(1, len(LEADS)),
                oxygen=torch.zeros(24, 4), time=torch.arange(24) / 2)
    model = GasNetwork("zero", ("spectra", "oxygen", "time"), torch.ones(2), horizons=len(LEADS),
                       encoder="dense", dual_spectra=True)
    ordinary = model(data, points)
    data["aligned_spectral_source"][points, 2] -= 5
    aligned = model(data, points)
    torch.testing.assert_close(ordinary[:, [0, 1, 3]], aligned[:, [0, 1, 3]])
    assert not torch.allclose(ordinary[:, 2], aligned[:, 2])


def test_second_input_times_for_all_leads_obey_the_issue_cutoff():
    from types import SimpleNamespace

    time = np.arange(401) / 2
    oxygen = np.column_stack((5 * time, np.full(len(time), 5)))
    full = SimpleNamespace(time=time, oxygen={4: oxygen})
    prefix = SimpleNamespace(time=time[:311], oxygen={4: oxygen[:311]})
    fixed = source_grid(full, "fixed", 35)
    expected = np.array([120.0, 130.0, 140.0, 150.0])
    np.testing.assert_array_equal(time[fixed[310]], expected)
    volume = source_grid(full, "volume", 175)
    np.testing.assert_array_equal(time[volume[310]], expected)
    np.testing.assert_array_equal(volume[:311], source_grid(prefix, "volume", 175))
    assert np.all(volume <= np.arange(len(time))[:, None])


def test_wider_selected_model_can_replay_fixed_leads(tmp_path):
    from dataclasses import asdict
    from types import SimpleNamespace

    from B.q3.capacity_search import export_replay, make_variant
    from B.q3.predict import replay

    size = 220
    time = np.arange(size) / 2
    wavelength = np.linspace(340.535, 1023.303, 2048)
    record = SimpleNamespace(name="sample", time=time, wavelength=wavelength, spectra=np.zeros((size, 2048)),
                             spectral_aux=np.zeros((size, 2)), oxygen={4: np.zeros((size, 4))},
                             history={0.5: np.zeros((size, 8))})
    variant = make_variant(64)
    model = GasNetwork("zero", variant.branches, torch.ones(2), horizons=4, encoder="dense",
                       dual_spectra=True, spectral_width=64)
    export_replay(tmp_path, dict(state_dict=model.state_dict(), variant=asdict(variant), training_heats=["sample"],
                                epochs=40, fitted_normalizers=dict(spectra=(0, 1), aux=(0, 1), oxygen=(0, 1),
                                                                   history=(0, 1), gas_scale=[1, 1])), wavelength)
    records = list(replay(tmp_path / "deployment.pt", record))
    assert len(records) == (size - 216) * 4
    assert [row["arrival_s"] for row in records[:4]] == [108, 118, 128, 138]


def test_training_continuation_matches_one_uninterrupted_run():
    from B.q3.train import Variant, train_model

    time = torch.arange(340) / 2
    features = torch.column_stack((time / 200, time.sin(), time.cos(), torch.ones_like(time)))
    data = {"a": dict(time=time, oxygen=features, gas=1 + features[:, :2].abs())}
    scale = torch.ones(2)
    variant = Variant("test", "zero", ("oxygen",), horizons=(10, 20, 30))
    direct, _, _, reference = train_model(data, scale, ["a"], variant, 5, block_size=7)
    state = {}
    train_model(data, scale, ["a"], variant, 2, block_size=7, continuation=state)
    continued, _, _, trace = train_model(data, scale, ["a"], variant, 5, block_size=7, continuation=state)
    assert trace == reference[2:]
    torch.testing.assert_close(continued.state_dict(), direct.state_dict(), rtol=0, atol=0)
