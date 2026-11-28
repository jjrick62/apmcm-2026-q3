import json
from pathlib import Path

import numpy as np
import pytest

from B.q2.dynamic import (candidate_grid, fit_dynamic, inverse_map,
                          prepare_common_targets)
from B.q2.optimized import nested_evaluate, signed_direction
from B.q2.experiments import synthetic
from B.q2.robust import IntegralFlow, robust_signals


CFG = json.loads(Path("B/q2/optimized_config.json").read_text(encoding="utf-8"))


def _linear_flow(q0, q1, duration):
    t = np.arange(0, duration + 0.25, 0.5)
    Q = q0*t + 0.5*(q1-q0)/duration*t*t
    return IntegralFlow(t, Q, knot_s=duration, penalty=0)


def test_positive_lag_sign_and_inverse_mapping():
    flow = _linear_flow(5, 5, 200)
    candidate = {"kind": "fixed", "center_s": 20.0, "slope": 0.0}
    mapped = inverse_map(flow, np.array([100.0]), candidate, CFG)
    assert mapped["t"][0] == pytest.approx(80)
    assert mapped["lag_s"][0] == pytest.approx(20)
    assert mapped["q"][0] == pytest.approx(5)
    assert mapped["status"][0] == "ok"


def test_folded_and_multiple_root_maps_are_rejected():
    folded = _linear_flow(5, 1, 4)
    candidate = {"kind": "affine", "center_s": 20.0, "slope": 2.0}
    mapped = inverse_map(folded, np.array([18.0]), candidate, CFG)
    assert mapped["status"][0] == "nonpositive_map_derivative"
    assert np.isnan(mapped["t"][0])

    t = np.array([0.0, 2.0, 4.0])
    triangular = IntegralFlow(t, np.array([0.0, 6.0, 12.0]), knot_s=2, penalty=0)
    candidate = {"kind": "affine", "center_s": 5.0, "slope": 1.0}
    mapped = inverse_map(triangular, np.array([6.0]), candidate, CFG)
    assert mapped["status"][0] == "multiple_roots"
    assert np.isnan(mapped["t"][0])


def test_common_targets_are_identical_and_all_zero_gas_is_rejected():
    cfg = dict(CFG, target_start_s=20, target_end_guard_s=5,
               target_stride_s=2, fixed_delays_s=[0, 10],
               affine_centers_s=[], affine_slopes_s_per_m3_s=[])
    t = np.arange(0, 61, 0.5)
    flow = IntegralFlow(t, 5*t, knot_s=16)
    gas = 2 + np.sin(t/10)
    processed = {"time_s": t, "raw": np.c_[5*t, gas, np.zeros(len(t))],
                 "influence": np.zeros((len(t), 3), bool), "signals": [flow]}
    first, second = prepare_common_targets(processed, cfg)
    assert first["status"] == "ok"
    assert first["valid_n"] > 0
    assert second["status"] == "all_zero" and second["valid_n"] == 0
    selections = []
    for candidate in candidate_grid(cfg):
        rows = first["targets_s"][first["common"]]
        if candidate["family"] not in ("history_only", "history_trend"):
            mapped = first["maps"][candidate["id"].split(":", 1)[1]]
            assert np.isfinite(mapped["t"][first["common"]]).all()
        selections.append(rows)
    assert all(np.array_equal(selections[0], rows) for rows in selections[1:])


def test_independent_dynamic_coefficients_and_exact_a_bound_refit():
    rng = np.random.default_rng(918)
    candidate = next(c for c in candidate_grid(CFG, "fixed") if c["center_s"] == 20)
    train = []
    expected = np.array([1.3, 0.4, -0.7, 0.2, 2.1])
    for _ in range(2):
        s = np.arange(0, 300, 2.0)
        history = rng.normal(size=len(s))
        q = rng.normal(size=len(s))
        u = s/600
        y = expected @ np.vstack([np.ones(len(s)), history, u, u*u, q])
        train.append({"s": s, "history": history, "q": q, "y": y})
    fit = fit_dynamic(train, candidate, CFG)
    assert np.allclose(fit["coefficients"], expected, atol=1e-10)
    assert not fit["a_constrained"]
    assert fit["time_constant_s"] == pytest.approx(-5/np.log(0.4))

    bounded = []
    for rows in train:
        adjusted = rows.copy()
        adjusted["y"] = 1.3 - 0.2*rows["history"] - 0.7*rows["s"]/600 + 0.2*(rows["s"]/600)**2 + 2.1*rows["q"]
        bounded.append(adjusted)
    fit = fit_dynamic(bounded, candidate, CFG)
    assert fit["a"] == 0 and fit["a_constrained"]
    x = np.vstack([np.column_stack([np.ones(len(r["s"])), r["history"],
                                    r["s"]/600, (r["s"]/600)**2, r["q"]]) for r in bounded])
    y = np.concatenate([r["y"] for r in bounded])
    independent = np.linalg.lstsq(x[:, [0, 2, 3, 4]], y, rcond=None)[0]
    assert np.allclose(fit["coefficients"][[0, 2, 3, 4]], independent, atol=1e-10)


def test_nested_loho_excludes_held_out_heat_and_uses_identical_targets():
    cfg = dict(CFG, fixed_delays_s=[0], affine_centers_s=[],
               affine_slopes_s_per_m3_s=[])
    prepared = []
    for heat_index in range(4):
        s = np.arange(0, 40, 2.0)
        history = np.sin(s/7 + heat_index)
        q = 4 + heat_index + np.cos(s/5)
        data = {"gas": "CO2", "status": "ok", "coverage": 1.0,
                "original_grid_n": len(s), "valid_n": len(s), "common": np.ones(len(s), bool),
                "targets_s": s, "history": history, "y": 1 + 0.3*history + 2*q,
                "maps": {"fixed:0": {"t": s, "lag_s": np.zeros(len(s)), "q": q,
                                      "status": np.full(len(s), "ok", dtype=object)}}}
        prepared.append({"heat_id": f"heat_{heat_index}", "data": data})
    result = nested_evaluate(prepared, cfg)
    assert len(result["fold_models"]) == 4*6
    for model in result["fold_models"]:
        assert model["held_out_heat_id"] not in model["train_heat_ids"]
        assert len(model["train_heat_ids"]) == 3
    for heat_index in range(4):
        heat_id = f"heat_{heat_index}"
        targets = []
        for family in ("history_only", "history_trend", "zero", "fixed", "linear", "nonincreasing"):
            rows = [p for p in result["predictions"] if
                    p["held_out_heat_id"] == heat_id and p["family"] == family]
            targets.append(np.array([p["target_s_s"] for p in rows]))
        assert all(np.array_equal(targets[0], other) for other in targets[1:])


def test_signed_direction_accepts_positive_and_vetoes_leading_response():
    cfg = dict(CFG)
    for scenario, expect_veto in (("fixed_delay", False), ("leading_response", True)):
        items = []
        for seed in (41, 42, 43):
            heat, _, _ = synthetic(seed, scenario, duration_s=900)
            processed = robust_signals(heat, cfg["cleaning"], knot_s=16)
            items.append({"heat_id": heat.heat_id, "processed": processed, "gas_index": 1})
        folds, _ = signed_direction(items, cfg)
        for heat_id in {row["heat_id"] for row in folds}:
            pair = [row for row in folds if row["heat_id"] == heat_id]
            negative = next(row for row in pair if row["direction"] == "negative")
            positive = next(row for row in pair if row["direction"] == "nonnegative")
            assert negative["status"] == positive["status"] == "scored"
            assert negative["direction_veto"] is expect_veto
            if expect_veto:
                assert negative["mae"] < 0.95*positive["mae"]
            else:
                assert positive["mae"] < negative["mae"]
