"""Post-hoc background-rank exploration for the fourth-round event models."""

import numpy as np

from B.q1.io import write_json

from .experiment import CONFIG, REPORT, assessment, check_frozen, read_json, save_suite
from .models import nested_compare
from .prepare import prepare_records, real_records


BACKGROUND_COLUMNS = {"minimal": (0, 1, 4), "linear": (0, 1, 3, 4)}
SCOPE = "post-hoc background-rank exploration; no independent synthetic confirmation; not a primary validation"


def _reduce_background(prepared, columns):
    retained = {
        heat: {
            "y": row["y"],
            "X": {
                candidate_id: None if design is None else design[:, [*columns, *range(6, design.shape[1])]]
                for candidate_id, design in row["X"].items()
            },
        }
        for heat, row in prepared["data"].items()
    }
    return {**prepared, "data": retained}


def _ranks(prepared, result):
    entries = []
    for fold in result["folds"]:
        if fold["status"] != "ok":
            continue
        selected = fold["selected_candidate_id"]
        designs = [prepared["data"][heat]["X"][selected] for heat in fold["train_heat_ids"]]
        ncols = designs[0].shape[1]
        entries.append({
            "held_out_heat_id": fold["held_out_heat_id"],
            "gas": fold["gas"],
            "family": fold["family"],
            "candidate_id": selected,
            "columns": ncols,
            "outer_training_rank": int(np.linalg.matrix_rank(np.vstack(designs))),
            "minimum_inner_training_rank": min(
                int(np.linalg.matrix_rank(np.vstack(designs[:i] + designs[i + 1:])))
                for i in range(len(designs))
            ),
        })
    return {
        "scored_folds": len(entries),
        "outer_rank_deficient_folds": sum(row["outer_training_rank"] < row["columns"] for row in entries),
        "inner_rank_deficient_folds": sum(row["minimum_inner_training_rank"] < row["columns"] for row in entries),
        "folds": entries,
    }


def main():
    cfg = read_json(CONFIG)
    check_frozen(cfg)
    primary = read_json(REPORT / "development" / "summary.json")
    primary_mae = {
        (row["gas"], model["family"]): model["mae"] for row in primary["real"] for model in row["models"]
    }
    records = real_records()
    main_prepared = prepare_records(records, cfg)
    signed_prepared = prepare_records(records, cfg, signed=True)
    cases = []
    for name, columns in BACKGROUND_COLUMNS.items():
        prepared = _reduce_background(main_prepared, columns)
        signed = _reduce_background(signed_prepared, columns)
        result = nested_compare(prepared["data"], prepared["candidates"], cfg["ridge_values"],
                                cfg["profile_relative_loss"])
        signed_result = nested_compare(signed["data"], signed["candidates"], cfg["ridge_values"],
                                       cfg["profile_relative_loss"])
        audits = {
            "main": save_suite("background_ablation", name, prepared, result, cfg, records),
            "signed": save_suite("background_ablation", f"{name}_signed", signed, signed_result, cfg, records),
        }
        assessments = assessment(prepared, result, signed_result, cfg)
        for row in assessments:
            row["raw_gate"] = {
                "effective_supported": row["effective_supported"],
                "decreasing_supported": row["decreasing_supported"],
            }
            row.update(exploratory_only=True, controlled_gate_passed=False,
                       effective_supported=False, decreasing_supported=False)
            for model in row["models"]:
                reference = primary_mae[row["gas"], model["family"]]
                observed = model["mae"]
                model["primary_full_background_mae"] = reference
                model["mae_delta_vs_full_background"] = (
                    None if reference is None or observed is None else observed - reference
                )
        cases.append({
            "case": name,
            "retained_background_columns": list(columns),
            "real": assessments,
            "audit": audits,
            "rank": {"main": _ranks(prepared, result), "signed": _ranks(signed, signed_result)},
        })
    write_json(REPORT / "background_ablation.json", {"scope": SCOPE, "cases": cases})


if __name__ == "__main__":
    main()
