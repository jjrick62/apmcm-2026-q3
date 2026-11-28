"""Profile same-event descriptive fits on the frozen raw-label windows."""

from collections import defaultdict

import numpy as np

from B.q2.common import csv_write
from .experiment import CONFIG, OUT, REPORT, check_frozen, read_json
from .models import GASES
from .prepare import prepare_records, real_records
from .response import event_response


VALIDATION = "same_event_in_sample_description_not_LOHO"


def _losses(design, labels):
    coefficients = np.linalg.lstsq(design, labels, rcond=None)[0]
    residual = design @ coefficients - labels
    return np.mean(np.abs(residual), axis=0), np.sqrt(np.mean(residual**2, axis=0))


def _candidate_fits(prepared, cfg, heat_id, indices, event, observations, background, labels):
    design_by_id = prepared["data"][heat_id]["X"]
    result = []
    for candidate in prepared["candidates"]:
        if candidate["kind"] != "response":
            continue
        design = design_by_id.get(candidate["id"])
        if design is None:
            continue
        z = design[indices, -1]
        mae, rmse = _losses(np.column_stack([background, z]), labels)
        arrival = event_response(
            observations, prepared["flows"][heat_id], event["event_time_s"],
            event["flow_before_m3_s"], candidate["d_ref"], candidate["beta"],
            candidate["response_s"], cfg["q_ref_m3_s"], prepared["source_shift_s"],
        )["arrival_time_s"]
        result.append((candidate, mae, rmse,
                       float(arrival - event["event_time_s"]) if np.isfinite(arrival) else None))
    return result


def describe(prepared, cfg):
    """Return summaries and near-optimal profiles fitted on each event itself."""
    rows, profiles = [], []
    delay_grid = cfg["delays_ref_s"]
    boundaries = (min(delay_grid), max(delay_grid))
    relative_loss = cfg["profile_relative_loss"]
    for heat_id, targets in prepared["targets"].items():
        event_indices = defaultdict(list)
        for index, target in enumerate(targets):
            event_indices[target["event_id"]].append(index)
        for event_id, indices in event_indices.items():
            event = targets[indices[0]]
            event_time = event["event_time_s"]
            observations = np.array([targets[index]["observation_s"] for index in indices])
            labels = prepared["data"][heat_id]["y"][indices]
            background = np.column_stack([np.ones(len(indices)), (observations - event_time) / 60])
            background_mae, _ = _losses(background, labels)
            fits = _candidate_fits(
                prepared, cfg, heat_id, indices, event, observations, background, labels,
            )
            # Near zero, roundoff in separate least-squares projections can
            # otherwise make equivalent profiles appear uniquely determined.
            roundoff = 32 * np.finfo(float).eps * np.maximum(1, np.max(np.abs(labels), axis=0))
            for gas_index, gas in enumerate(GASES):
                identity = {"heat_id": heat_id, "event_id": event_id, "gas": gas}
                gas_fits = [{
                    **identity,
                    "candidate_id": candidate["id"],
                    "d_ref": candidate["d_ref"],
                    "beta": candidate["beta"],
                    "response_s": candidate["response_s"],
                    "conditional_arrival_delay_s": arrival_delay,
                    "local_mae": float(mae[gas_index]),
                    "local_rmse": float(rmse[gas_index]),
                    "validation": VALIDATION,
                } for candidate, mae, rmse, arrival_delay in fits]
                best = min(gas_fits, key=lambda item: item["local_mae"], default={})
                near = [
                    fit for fit in gas_fits
                    if fit["local_mae"] <= best["local_mae"] * (1 + relative_loss) + roundoff[gas_index]
                ]
                profiles.extend(near)
                delays = [fit["conditional_arrival_delay_s"] for fit in near
                          if fit["conditional_arrival_delay_s"] is not None]
                rows.append({
                    **identity,
                    "event_time_s": event_time,
                    "q_before_m3_s": event["flow_before_m3_s"],
                    "q_after_m3_s": event["flow_after_m3_s"],
                    "target_rows": len(indices),
                    "best_candidate_id": best.get("candidate_id"),
                    "d_ref": best.get("d_ref"),
                    "beta": best.get("beta"),
                    "response_s": best.get("response_s"),
                    "conditional_arrival_delay_s": best.get("conditional_arrival_delay_s"),
                    "near_delay_low_s": min(delays, default=None),
                    "near_delay_high_s": max(delays, default=None),
                    "near_parameter_count": len(near),
                    "near_arrival_unsupported_count": len(near) - len(delays),
                    "delay_boundary_touched": any(fit["d_ref"] in boundaries for fit in near),
                    "local_mae": best.get("local_mae"),
                    "local_rmse": best.get("local_rmse"),
                    "background_mae": float(background_mae[gas_index]),
                    "physical_delay_s": None,
                    "validation": VALIDATION,
                })
    return rows, profiles


def main():
    cfg = read_json(CONFIG)
    check_frozen(cfg)
    if not (REPORT / "confirmation_manifest.json").is_file():
        raise RuntimeError("Complete the frozen confirmation run before descriptive fitting")
    prepared = prepare_records(real_records(), cfg)
    rows, profiles = describe(prepared, cfg)
    csv_write(REPORT / "descriptive.csv", rows)
    csv_write(OUT / "descriptive_profiles.csv", profiles)
    print(f"Wrote {len(rows)} descriptive event-gas rows and {len(profiles)} near-optimal profiles")


if __name__ == "__main__":
    main()
