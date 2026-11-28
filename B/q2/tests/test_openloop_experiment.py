import json

import numpy as np
import pytest

from B.q2.openloop import design_matrix, fit_equal_heat, predict_equal_heat
from B.q2.openloop_experiment import (CONFIG_PATH, Candidate, _synthetic_parameter_errors,
                                      candidates, evaluate_suite, fit_qr, prepare_targets,
                                      profile_rows, qr_compress, synthetic_gate)
from B.q2.robust import IntegralFlow


@pytest.mark.parametrize("response_s", [0, 15])
def test_thin_qr_matches_independent_equal_heat_fit(response_s):
    rng = np.random.default_rng(42)
    rows_by_id, blocks, designs = {}, {}, {}
    for i, count in enumerate((4, 13, 41, 73)):
        t = np.arange(count) * .75
        heat_id = f"H{i}"
        rows = {"heat_id": heat_id, "time_s": t, "oxygen_progress_m3": np.cumsum(rng.uniform(1, 9, count)),
                "response": rng.normal(size=count), "y": rng.normal(size=count)}
        x = design_matrix(t, rows["oxygen_progress_m3"], rows["response"], response_s, "oxygen")
        blocks[heat_id] = qr_compress(x, rows["y"])
        rows_by_id[heat_id] = rows
        designs[heat_id] = x
    train = ["H0", "H1", "H2"]
    test = "H3"
    beta = fit_qr(blocks, train)
    direct = fit_equal_heat([rows_by_id[h] for h in train], "oxygen", response_s)
    if response_s == 0:
        assert np.linalg.matrix_rank(np.vstack([designs[h] for h in train])) == 4
    np.testing.assert_allclose(designs[test] @ beta, predict_equal_heat(direct, rows_by_id[test]),
                               rtol=1e-8, atol=1e-9)


def _small():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg.update(response_s=[0, 5], delays_ref_s=[0, 10], betas=[-.25, 0, .5, 1],
               initial_modes=["steady"], main_grid_s=[30, 10], signed_grid_s=[20, 20],
               nuisances=["oxygen"])
    data = {}
    t = np.arange(0, 110.5, .5)
    for n in range(4):
        q = 4 + np.sin(t / (7+n)) + .3*np.sin(t / 2.5)
        oxygen = np.r_[0, np.cumsum((q[1:] + q[:-1]) * .25)]
        modeled = IntegralFlow(t, oxygen, knot_s=8)
        gas = 20 + np.interp(t - 10, t, q)
        data[f"H{n}"] = {"time_s": t, "signals": [modeled], "raw": np.column_stack([oxygen, gas, gas]),
                          "influence": np.zeros((len(t), 3), bool)}
    return cfg, data


def test_outer_fold_selection_and_profile_ignore_held_out_labels():
    cfg, processed = _small()
    first = evaluate_suite(processed, cfg, "main")
    processed["H0"]["raw"][:, 1:] += 10 + 2*np.cos(processed["H0"]["time_s"])[:, None]
    changed = evaluate_suite(processed, cfg, "main")
    outer = lambda rows: [row for row in rows if row["heat_id"] == "H0"]
    assert outer(first["profiles"]) == outer(changed["profiles"])
    for original, perturbed in zip(outer(first["folds"]), outer(changed["folds"])):
        assert original["candidate_id"] == perturbed["candidate_id"]
        assert original["coefficients"] == perturbed["coefficients"]
        assert original["train_heat_ids"] == ["H1", "H2", "H3"]
        assert original["mae"] != perturbed["mae"]
    rows = [p for p in first["predictions"] if p["heat_id"] == "H0" and p["gas"] == "CO2"]
    shared = {family: [p["s_s"] for p in rows if p["family"] == family]
              for family in ("baseline", "fixed", "clock_free")}
    assert shared["baseline"] == shared["fixed"] == shared["clock_free"]


def test_inadmissible_clock_refuses_only_affected_heat():
    cfg, processed = _small()
    t = processed["H0"]["time_s"]
    processed["H0"]["signals"] = [IntegralFlow(t, t * 30, knot_s=8)]
    grid = candidates(cfg, "main", cfg["betas"])
    target = prepare_targets(processed, cfg, "main", grid)["CO2"]
    assert target["H0"]["status"] == "inadmissible_clock_common_support"
    assert -.25 in target["H0"]["inadmissible_betas"]
    assert all(target[h]["status"] == "scored" for h in ("H1", "H2", "H3"))
    assert any(c.beta == -.25 for c in grid)
    result = evaluate_suite(processed, cfg, "main")
    h0 = [r for r in result["folds"] if r["heat_id"] == "H0"]
    assert h0 and all(r["status"] == "inadmissible_clock_common_support" for r in h0)


def test_synthetic_gate_rejects_one_failed_channel_and_fixed_false_dependence():
    cfg, _ = _small()
    rows = []
    for gas in ("CO2", "CO"):
        for scenario in ("fixed", "flow", "reverse_flow", "independent"):
            positive = scenario != "independent" and gas == "CO2"
            rows.append({"gas": gas, "scenario": scenario, "nuisance": "oxygen",
                         "family": "clock_free", "accepted_delay": positive,
                         "accepted_decreasing": False,
                         "known_delay_median_abs_s": 1 if positive else None})
    gate = synthetic_gate(rows, cfg)
    assert gate["by_gas"]["CO2"]["passed"]
    assert gate["by_gas"]["CO"]["accepted_within_tolerance_fraction"] is None
    assert not gate["passed"]
    rows[0]["accepted_decreasing"] = True
    gate = synthetic_gate(rows, cfg)
    assert gate["by_gas"]["CO2"]["fixed_false_decreasing_rate"] == 1
    assert not gate["by_gas"]["CO2"]["passed"]
    rows[0]["accepted_decreasing"] = False
    for row in rows:
        row["accepted_delay"] = row["scenario"] != "independent"
        row["known_delay_median_abs_s"] = 1
    for gas in ("CO2", "CO"):
        example = next(r for r in rows if r["gas"] == gas and r["scenario"] == "independent")
        rows.extend({**example, "accepted_delay": gas == "CO" and i == 0} for i in range(4))
    gate = synthetic_gate(rows, cfg)
    assert gate["by_gas"]["CO2"]["negative_acceptance_rate"] == 0
    assert gate["by_gas"]["CO"]["negative_acceptance_rate"] == .2
    assert not gate["passed"]


def test_parameter_errors_and_joint_profile_diagnostics():
    cfg, _ = _small()
    row = {"status": "scored", "gas": "CO", "d_ref_s": -20, "beta": 0, "response_s": 5}
    truth = {"d_ref": -10, "beta": 0, "response_s": {"CO": 12}}
    result = _synthetic_parameter_errors(row, truth, cfg)
    assert result["abs_d_ref_error_s"] == 10
    assert result["abs_response_error_s"] == 7
    assert result["steady_delay_curve_mae_s"] == 10
    assert result["beta_sign_correct"]
    truth = {"d_ref": None, "beta": None, "response_s": {"CO": None}}
    result = _synthetic_parameter_errors(row, truth, cfg)
    assert all(value is None for value in result.values())
    a = Candidate(5, 20, .5, "steady")
    b = Candidate(60, 30, 1, "steady")
    c = Candidate(30, 10, -.25, "steady")
    _, profile = profile_rows({a: 1, b: 1.005, c: 2}, [a, b, c], cfg)
    assert profile["profile_response_min_s"] == 5
    assert profile["profile_response_max_s"] == 60
    assert profile["profile_touches_max_response"]
    assert profile["profile_beta_min"] == .5 and profile["profile_beta_max"] == 1
