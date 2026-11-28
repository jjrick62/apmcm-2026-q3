import copy

import numpy as np
import pytest

from B.q1.io import ROOT, PROCESS_HEADERS, parse_rows, read_config, load_heat
from B.q1.outliers import Quality, detect
from B.q1.repair import repair
from B.q1.reconstruct import ContinuousSpectrum


@pytest.fixture
def config():
    return read_config(ROOT/"B/q1/config.json")


def test_nonuniform_bilinear_function_and_outside():
    t = np.array([0., .5, 2., 4.])
    w = np.array([340., 340.3, 341.1, 343.])
    f = lambda x, y: 2 + 3*x + .4*y + .02*x*y
    x = f(t[:, None], w[None, :])
    model = ContinuousSpectrum(t, w, x)
    query_t = np.array([0., .25, 1., 4.])
    query_w = np.array([340., 340.7, 342., 343.])
    values, flags = model.evaluate(query_t, query_w)
    np.testing.assert_allclose(values, f(query_t, query_w), atol=1e-10)
    assert not flags.any()
    outside, quality = model.evaluate([-1., 5.], [341., 341.])
    assert np.isnan(outside).all()
    assert np.all(quality & int(Quality.OUTSIDE))


def test_hole_does_not_destroy_exact_neighbor_node():
    x = np.array([[2., np.nan, 4.], [3., 4., 5.], [4., 5., 6.]])
    model = ContinuousSpectrum(np.arange(3.), np.arange(3.), x)
    value, _ = model.evaluate(0., 0.)
    assert value == 2
    value, quality = model.evaluate(.1, .1)
    assert np.isnan(value) and quality & int(Quality.UNRESOLVED)


def test_pchip_hole_fallback_has_no_model_switch_jump():
    t = np.array([0., 1., 2., 3.])
    w = np.arange(5.)+400
    x = np.array([[1., 2., 3., 4., 5.], [2., 3., 4., 5., 6.],
                  [4., 5., 6., 7., 8.], [9., 10., 11., 12., 13.]])
    x[0, 0] = np.nan
    model = ContinuousSpectrum(t, w, x, method="pchip")
    left, _ = model.evaluate(1.5, 401-1e-8)
    right, _ = model.evaluate(1.5, 401+1e-8)
    assert abs(float(right-left)) < 1e-6


@pytest.mark.parametrize("method", ["linear", "pchip"])
def test_nodes_continuity_and_nonnegative(method):
    t = np.array([0., .5, 1.5, 3.])
    w = np.array([340., 340.2, 341., 343.])
    x = np.array([[1., 2., 3., 1.], [2., 4., 7., 2.],
                  [1., 3., 5., 1.], [2., 3., 8., 2.]])
    model = ContinuousSpectrum(t, w, x, method=method)
    tt, ww = np.meshgrid(t, w, indexing="ij")
    np.testing.assert_allclose(model.evaluate(tt, ww)[0], x)
    grid = model.evaluate(np.linspace(0, 3, 31)[:, None], np.linspace(340, 343, 35)[None])[0]
    assert np.isfinite(grid).all() and np.all(grid >= 0)
    differences = [abs(model.evaluate(.5-eps, 340.6)[0]
                       - model.evaluate(.5+eps, 340.6)[0]) for eps in [1e-3, 1e-5, 1e-7]]
    assert differences[-1] < differences[0]/100


def test_spike_detection_preserves_peak_and_step(config):
    t = np.arange(40)*.5
    w = np.linspace(400, 420, 81)
    x = np.full((40, 81), 1000.)
    x[:, 40] += 4000  # Persistent narrow spectral line.
    x[20:] += 500     # Broad process step.
    x[10, 20] = 15000
    quality, _ = detect(x, t, w, config)
    flagged = (quality & int(Quality.OUTLIER)) != 0
    assert flagged[10, 20]
    assert not flagged[:, 40].any()
    assert not flagged[19:22].any()
    values, quality, records = repair(x, t, w, quality, config)
    assert values[10, 20] == pytest.approx(1000)
    assert np.array_equal(values[~flagged], x[~flagged])
    assert records[0]["excel_row"] == 12


def test_short_gap_long_hole_boundary_and_ceiling(config):
    t = np.arange(20)*.5
    w = np.arange(10)*.4+400
    x = 100+t[:, None]*10 + np.zeros((20, 10))
    x[6, 1] = 65535
    x[3, 5] = np.nan
    x[8:16, 3:8] = np.nan
    x[0, :] = np.nan
    q = np.zeros_like(x, dtype=np.uint16)
    q[~np.isfinite(x)] |= int(Quality.INVALID)
    q[x == 65535] |= int(Quality.CEILING)
    values, quality, records = repair(x, t, w, q, config)
    assert values[3, 5] == pytest.approx(115)
    assert np.isnan(values[11, 5])
    assert np.isnan(values[0]).all()
    assert quality[11, 5] & int(Quality.UNRESOLVED)
    assert values[6, 1] == 65535 and quality[6, 1] & int(Quality.CEILING)
    assert all(record['original'] is None for record in records)


def test_isolated_broad_frame_is_reviewed_without_deletion(config):
    t = np.arange(40)*.5
    w = np.linspace(400, 420, 81)
    x = np.tile(1000+np.arange(81), (40, 1)).astype(float)
    x[20] *= 20
    q, _ = detect(x, t, w, config)
    assert np.all((q[20] & int(Quality.STRUCTURE)) != 0)
    values, _, _ = repair(x, t, w, q, config)
    np.testing.assert_equal(values[20], x[20])


@pytest.mark.parametrize("seq_header,oxygen", [("Sequence", "YQXH"),
                                               ("序列Sequence", PROCESS_HEADERS[0])])
def test_actual_header_aliases_and_sequence_gaps(seq_header, oxygen):
    rows = [[seq_header, 340.535, 340.912, oxygen, *PROCESS_HEADERS[1:]],
            [1, 400, 500, 1, 0, 0], [3, 410, 510, 2, 0, 0]]
    heat = parse_rows(rows, "example", expected_channels=2)
    np.testing.assert_equal(heat.time_s, [0, 1])
    assert heat.metadata["source_process_headers"][0] == oxygen
    duplicate = copy.deepcopy(rows)
    duplicate[2][0] = 1
    with pytest.raises(ValueError, match="sequence"):
        parse_rows(duplicate, "bad", expected_channels=2)
    rows[0][2] = 340.535
    with pytest.raises(ValueError, match="wavelengths"):
        parse_rows(rows, "bad", expected_channels=2)


def test_official_correction_chinese_headers():
    rows = [["序列", 340.535, 340.912, "累积耗氧量", "CO2浓度", "CO浓度"],
            [1, 400, 500, 1, 18.71, 31.96], [2, 410, 510, 2, 18.71, 31.96]]
    heat = parse_rows(rows, "corrected", expected_channels=2)
    np.testing.assert_equal(heat.process, [[1, 18.71, 31.96], [2, 18.71, 31.96]])


def test_real_workbook_matches_native_grid(config):
    path = ROOT/"B/Data/Attachment 5. Heat No. 6C02057.xlsb"
    heat = load_heat(path, config)
    assert heat.intensity.shape == (775, 2047)
    assert heat.time_s[-1] == 387
    np.testing.assert_allclose(heat.wavelength_nm[[0, -1]], [339.39, 1023.303])
    assert (heat.intensity == 65535).sum() == 4168
