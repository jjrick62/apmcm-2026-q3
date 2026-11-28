"""Whole-heat parameter exclusion; reproducible semi-synthetic local validation.

Raw backgrounds are automatically screened, not manually certified clean truth.
Development patches use the first half of each heat, confirmation uses the final
40%; choices for a held-out heat never use its development or confirmation loss.
"""

from dataclasses import replace
from pathlib import Path
import csv
import json
import time

import numpy as np

from .io import ROOT, discover, load_heat, write_json
from .outliers import Quality, detect
from .pipeline import progress, reconstruct_heat, runtime_manifest
from .reconstruct import ContinuousSpectrum

METHODS = ("B0", "B1", "M1T", "M1", "M2")


def candidates(config):
    configs = []
    for threshold in config["validation_thresholds"]:
        configs.append((f"threshold_{threshold:g}", {**config, "threshold": threshold}))
        configs.append((f"wavelength_first_{threshold:g}",
                        {**config, "threshold": threshold, "repair_order": "wavelength_first"}))
    for key, values in [("time_half_window_s", [1., 3.]),
                         ("wavelength_half_window_nm", [.75]),
                         ("relative_floor", [.001, .01]),
                         ("max_time_gap_s", [1., 3.]),
                         ("max_wavelength_gap_nm", [.75]), ("passes", [1])]:
        for value in values:
            configs.append((f"{key}_{value:g}", {**config, key: value}))
    return configs


def patch(heat, config, seed, development, excluded=None):
    rng = np.random.default_rng(seed)
    nr, nc = config["validation_patch_shape"]
    nr, nc = min(nr, len(heat.time_s)//4), min(nc, len(heat.wavelength_nm)//4)
    low = 4 if development else int(len(heat.time_s)*.6)
    high = int(len(heat.time_s)*.5)-nr if development else len(heat.time_s)-nr-4
    row = int(rng.integers(low, high+1))
    if seed % 2 == 0:
        brightest = int(np.argmax(np.median(heat.intensity[row:row+nr], axis=0)))
        col = int(np.clip(brightest-nc//2, 4, len(heat.wavelength_nm)-nc-4))
    else:
        col = int(rng.integers(4, len(heat.wavelength_nm)-nc-4))
    piece = replace(heat, sequence=heat.sequence[row:row+nr], time_s=heat.time_s[row:row+nr],
                    wavelength_nm=heat.wavelength_nm[col:col+nc],
                    intensity=heat.intensity[row:row+nr, col:col+nc].copy(),
                    process=heat.process[row:row+nr])
    q, _ = detect(piece.intensity, piece.time_s, piece.wavelength_nm,
                   {**config, "threshold": 6., "passes": 1})
    trusted = ((q & int(Quality.OUTLIER | Quality.STRUCTURE | Quality.CEILING
                         | Quality.INVALID)) == 0)
    if excluded:
        for source_i, source_j in excluded:
            if row <= source_i < row+nr and col <= source_j < col+nc:
                trusted[source_i-row, source_j-col] = False
    return piece, trusted, {"source_row_start": row, "source_column_start": col,
                            "seed": seed, "phase": "development" if development else "confirmation"}


def separated_points(pool, rng, count):
    locations = np.argwhere(pool)
    rng.shuffle(locations)
    selected = []
    for i, j in locations:
        if all(abs(i-a) > 5 or abs(j-b) > 7 for a, b in selected):
            selected.append((int(i), int(j)))
            if len(selected) == count:
                break
    return selected


def inject(raw, trusted, seed, kind="point", amplitude=8.):
    rng = np.random.default_rng(seed)
    safe = trusted.copy()
    safe[:8] = safe[-8:] = False
    safe[:, :8] = safe[:, -8:] = False
    starts = separated_points(safe, rng, 8 if kind == "point" else 1)
    locations = []
    for i, j in starts:
        offsets = {"point": [(0, 0)], "time3": [(a, 0) for a in range(-1, 2)],
                   "wave3": [(0, b) for b in range(-1, 2)],
                   "block3": [(a, b) for a in range(-1, 2) for b in range(-1, 2)],
                   "whole_frame": [(0, b-j) for b in range(raw.shape[1])]}[kind]
        locations.extend((i+a, j+b) for a, b in offsets if trusted[i+a, j+b])
    truth = np.zeros(raw.shape, dtype=bool)
    shown = raw.copy()
    changes = []
    for number, (i, j) in enumerate(locations):
        near = raw[max(0, i-4):i+5, max(0, j-4):j+5]
        median = np.median(near)
        scale = max(1., .005*median, 1.4826*np.median(np.abs(near-median)))
        sign = -1 if kind == "point" and number % 2 else 1
        shown[i, j] = np.clip(raw[i, j] + sign*amplitude*scale, 1, 65534)
        truth[i, j] = shown[i, j] != raw[i, j]
        changes.append([int(i), int(j), float(shown[i, j])])
    return shown, truth, changes


def metrics(prediction, reference):
    valid = np.isfinite(prediction) & np.isfinite(reference)
    error = prediction[valid]-reference[valid]
    return {"targets": int(len(reference)), "restored": int(valid.sum()),
            "coverage": float(valid.mean()) if len(valid) else 0.,
            "mae": float(np.abs(error).mean()) if len(error) else None,
            "rmse": float(np.sqrt(np.mean(error**2))) if len(error) else None}


def detection_metrics(q, truth, trusted):
    flagged = (q & int(Quality.INVALID | Quality.OUTLIER)) != 0
    suspect = flagged | ((q & int(Quality.STRUCTURE)) != 0)
    background = trusted & ~truth
    tp, fp = int((flagged & truth).sum()), int((flagged & background).sum())
    actual = int(truth.sum())
    precision = tp/(tp+fp) if tp+fp else None
    recall = tp/actual if actual else None
    return {"injected": actual, "tp": tp, "fp_screened": fp,
            "precision_screened": precision, "recall": recall,
            "f1_screened": 2*tp/(2*tp+fp+actual-tp) if actual+fp else None,
            "suspect_recall": float((suspect & truth).sum()/actual) if actual else None,
            "screened_background_fpr": float(fp/max(1, background.sum()))}


def development_loss(piece, trusted, info, config):
    shown, truth, changes = inject(piece.intensity, trusted, info["seed"]+10000)
    rng = np.random.default_rng(info["seed"]+20000)
    pool = trusted & ~truth
    pool[:8] = pool[-8:] = False
    pool[:, :8] = pool[:, -8:] = False
    hidden = separated_points(pool, rng, 8)
    pattern = ["time3", "wave3", "block3", "time5", "wave5"][info["seed"] % 5]
    extra_mask = hidden_mask(piece.intensity.shape, trusted, info["seed"], pattern) & trusted & ~truth
    hidden = sorted(set(hidden + [tuple(map(int, p)) for p in np.argwhere(extra_mask)]))
    for i, j in hidden:
        shown[i, j] = np.nan
    target = truth.copy()
    for i, j in hidden:
        target[i, j] = True
    result, quality, _, _ = reconstruct_heat(replace(piece, intensity=shown), config, "M1")
    score = metrics(result[target], piece.intensity[target])
    detection = detection_metrics(quality, truth, trusted & np.isfinite(shown))
    scale = max(1., float(np.nanmedian(shown)))
    loss = ((score["rmse"]/scale if score["rmse"] is not None else 10.)
            + .25*(1-(detection["recall"] or 0))
            + 2*detection["screened_background_fpr"] + 1-score["coverage"])
    return {**info, "loss": float(loss), **score, **detection,
            "normalization_scale": scale, "hidden_indices": hidden,
            "injections": changes}


def hidden_mask(shape, trusted, seed, kind):
    rng = np.random.default_rng(seed)
    mask = np.zeros(shape, dtype=bool)
    i, j = shape[0]//2, shape[1]//2
    if kind == "points":
        pool = trusted.copy()
        pool[:8] = pool[-8:] = False
        pool[:, :8] = pool[:, -8:] = False
        for a, b in separated_points(pool, rng, 12):
            mask[a, b] = True
    elif kind.startswith("time"):
        count = int(kind[4:])
        mask[i-count//2:i+count//2+1, j] = True
    elif kind.startswith("wave"):
        count = int(kind[4:])
        mask[i, j-count//2:j+count//2+1] = True
    elif kind.startswith("block"):
        count = int(kind[5:])
        mask[i-count//2:i+count//2+1, j-count//2:j+count//2+1] = True
    elif kind == "edge":
        mask[:3, :3] = True
    elif kind == "removed_row":
        mask[i] = True
    elif kind == "removed_column":
        mask[:, j] = True
    return mask


def peak_description(w, y):
    if not np.isfinite(y).all():
        return None
    peak = int(np.argmax(y))
    half = np.min(y)+(y[peak]-np.min(y))/2
    left = right = peak
    while left > 0 and y[left-1] >= half:
        left -= 1
    while right < len(y)-1 and y[right+1] >= half:
        right += 1
    width = float(w[right]-w[left]) if left > 0 and right < len(y)-1 else None
    return {"wavelength_nm": float(w[peak]), "height": float(y[peak]), "fwhm_nm": width,
            "area": float(np.trapezoid(y, w))}


def reconstruction_case(piece, trusted, info, config, kind):
    mask = hidden_mask(piece.intensity.shape, trusted, info["seed"]+30000, kind)
    target = mask & trusted
    ij = np.argwhere(target)
    if not len(ij):
        return [], {**info, "kind": kind, "hidden_indices": np.argwhere(mask).tolist(),
                    "note": "No automatically screened reference cells"}
    query_t, query_w = piece.time_s[ij[:, 0]], piece.wavelength_nm[ij[:, 1]]
    if kind in ("removed_row", "removed_column"):
        keep_t = ~mask.all(axis=1)
        keep_w = ~mask.all(axis=0)
        visible = replace(piece, time_s=piece.time_s[keep_t], wavelength_nm=piece.wavelength_nm[keep_w],
                          intensity=piece.intensity[np.ix_(keep_t, keep_w)])
    else:
        shown = piece.intensity.copy()
        shown[mask] = np.nan
        visible = replace(piece, intensity=shown)
    outputs, results = {}, []
    for method in METHODS:
        if method == "M2":
            values, quality = outputs["M1"]
        elif method == "M1T":
            values, quality, _, _ = reconstruct_heat(visible, {**config, "repair_order": "time_first"}, "M1")
            outputs[method] = (values, quality)
        else:
            values, quality, _, _ = reconstruct_heat(visible, config, method)
            outputs[method] = (values, quality)
        model = ContinuousSpectrum(visible.time_s, visible.wavelength_nm, values, quality,
                                   "pchip" if method == "M2" else "linear")
        prediction, _ = model.evaluate(query_t, query_w)
        score = metrics(prediction, piece.intensity[target])
        center = len(piece.time_s)//2
        row_prediction, _ = model.evaluate(piece.time_s[center], piece.wavelength_nm)
        reference = peak_description(piece.wavelength_nm, piece.intensity[center])
        predicted = peak_description(piece.wavelength_nm, row_prediction)
        extra = {"peak_shift_nm": None, "peak_height_relative_error": None,
                 "fwhm_error_nm": None, "area_relative_error": None}
        if reference and predicted and not np.any(piece.intensity[center] == config["ceiling"]):
            extra = {"peak_shift_nm": abs(predicted["wavelength_nm"]-reference["wavelength_nm"]),
                     "peak_height_relative_error": abs(predicted["height"]-reference["height"])/max(1, reference["height"]),
                     "fwhm_error_nm": abs(predicted["fwhm_nm"]-reference["fwhm_nm"])
                     if predicted["fwhm_nm"] is not None and reference["fwhm_nm"] is not None else None,
                     "area_relative_error": abs(predicted["area"]-reference["area"])/max(1, reference["area"])}
        results.append({"heat_id": piece.heat_id, **info, "kind": kind, "method": method,
                        **score, **extra})
    return results, {**info, "kind": kind, "hidden_indices": np.argwhere(mask).tolist(),
                     "scored_indices": ij.tolist()}


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list, tuple)) else v
                             for k, v in row.items()})


def aggregate(rows):
    summaries = []
    for heat_id in sorted({r["heat_id"] for r in rows}):
        for method in METHODS:
            subset = [r for r in rows if r["heat_id"] == heat_id and r["method"] == method]
            restored = sum(r["restored"] for r in subset)
            targets = sum(r["targets"] for r in subset)
            summaries.append({"heat_id": heat_id, "grid_group": "G1" if heat_id.startswith("6B") else "G2",
                              "method": method, "targets": targets, "restored": restored,
                              "coverage": restored/max(1, targets),
                              "mae": sum(r["mae"]*r["restored"] for r in subset if r["mae"] is not None)/max(1, restored),
                              "rmse": np.sqrt(sum(r["rmse"]**2*r["restored"] for r in subset if r["rmse"] is not None)/max(1, restored))})
    return summaries


def select_fold(losses, test_heat):
    scores = {name: float(np.mean([loss for heat, loss in per_heat.items()
                                  if heat != test_heat]))
              for name, per_heat in losses.items()}
    return min(scores, key=scores.get), scores


def prior_targets(config):
    path = ROOT/config["exclude_prior_confirmation"] if config.get("exclude_prior_confirmation") else None
    excluded = {}
    if path:
        if not path.exists():
            raise FileNotFoundError(f"Required prior-target exclusion ledger missing: {path}")
        entries = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(entries, dict):
            return {h: set(map(tuple, cells)) for h, cells in entries.items()}
        for case in entries:
            cells = case.get("hidden_indices", case.get("injections", []))
            offsets = case["source_row_start"], case["source_column_start"]
            bucket = excluded.setdefault(case["heat_id"], set())
            for cell in cells:
                bucket.add((cell[0]+offsets[0], cell[1]+offsets[1]))
    return excluded


def integrity_check(config, case_records, folds):
    excluded = prior_targets(config)
    heat_ids = {fold["test_heat"] for fold in folds}
    if len(heat_ids) != 10 or len(folds) != 10:
        raise ValueError("Expected ten distinct held-out heat folds")
    for fold in folds:
        if (len(fold["training_heats"]) != 9
                or set(fold["training_heats"]) != heat_ids-{fold["test_heat"]}):
            raise ValueError(f"Invalid training/test boundary for {fold['test_heat']}")
    occurrences = 0
    for case in case_records:
        for i, j, *_ in case.get("scored_indices", case.get("injections", [])):
            cell = (i+case["source_row_start"], j+case["source_column_start"])
            if cell in excluded.get(case["heat_id"], set()):
                raise ValueError(f"Previously evaluated target reused: {case['heat_id']} {cell}")
            occurrences += 1
    return {"fold_count": 10, "held_out_heat_used_for_parameter_choice": False,
            "prior_scored_targets_overlap": 0, "new_target_occurrences": occurrences,
            "excluded_prior_unique_targets": sum(map(len, excluded.values()))}


def validate(config, reuse_development=False):
    start = time.perf_counter()
    output = ROOT/config["output_dir"]
    folder = output/"validation"
    folder.mkdir(parents=True, exist_ok=True)
    choices = candidates(config)
    files = discover(ROOT/config["data_dir"])
    excluded = prior_targets(config)
    development, heat_ids = [], [identifier for _, identifier, _ in files]
    if reuse_development:
        with (folder/"development.csv").open(encoding="utf-8-sig", newline="") as stream:
            development = list(csv.DictReader(stream))
        expected = {(h, name, seed) for h in heat_ids for name, _ in choices
                    for seed in config["validation_seeds"]}
        actual = {(r["heat_id"], r["candidate"], int(r["seed"])) for r in development}
        if actual != expected or len(development) != len(expected):
            raise ValueError("Development cache does not cover the requested heat/candidate/seed grid")
        # Explicit reuse is for an unchanged development algorithm, never new hypotheses.
        # Replay one real development patch for every candidate before accepting it.
        heat = load_heat(files[0][2], config, output/"raw")
        seed = config["validation_seeds"][0]
        piece, trusted, info = patch(heat, config, seed, True)
        for name, candidate in choices:
            cached = next(r for r in development if r["heat_id"] == heat.heat_id
                          and r["candidate"] == name and int(r["seed"]) == seed)
            fresh = development_loss(piece, trusted, info, candidate)
            if abs(fresh["loss"]-float(cached["loss"])) > 1e-12:
                raise ValueError(f"Development cache compatibility replay failed: {name}")
        print("Reused development table after coverage and per-candidate replay checks", flush=True)
    else:
        for _, heat_id, path in files:
            heat = load_heat(path, config, output/"raw")
            for seed in config["validation_seeds"]:
                piece, trusted, info = patch(heat, config, seed, True)
                for name, candidate in choices:
                    row = development_loss(piece, trusted, info, candidate)
                    development.append({"heat_id": heat_id, "candidate": name, **row})
            print(f"development {heat_id} ({len(choices)} candidates)", flush=True)
    write_csv(folder/"development.csv", development)
    losses = {name: {h: np.mean([float(r["loss"]) for r in development
                                 if r["candidate"] == name and r["heat_id"] == h])
                     for h in heat_ids} for name, _ in choices}
    folds = []
    rows, detection_rows, cases = [], [], []
    kinds = ["points", "time1", "time3", "time5", "wave1", "wave3", "wave5",
             "block3", "block5", "edge", "removed_row", "removed_column"]
    for _, heat_id, path in files:
        winner, scores = select_fold(losses, heat_id)
        selected = dict(choices)[winner]
        folds.append({"test_heat": heat_id, "training_heats": [h for h in heat_ids if h != heat_id],
                      "selected_candidate": winner, "development_losses": scores,
                      "selected_config": selected})
        heat = load_heat(path, config, output/"raw")
        for seed in config.get("confirmation_seeds", config["validation_seeds"]):
            piece, trusted, info = patch(heat, config, seed, False, excluded.get(heat_id))
            for kind in kinds:
                result, case = reconstruction_case(piece, trusted, info, selected, kind)
                rows.extend(result)
                cases.append({"heat_id": heat_id, **case})
            for kind in ("point", "time3", "wave3", "block3", "whole_frame"):
                for amplitude in (4., 8.):
                    shown, truth, changes = inject(piece.intensity, trusted, seed+40000,
                                                    kind, amplitude)
                    for method in ("B1", "M1"):
                        q, _ = detect(shown, piece.time_s, piece.wavelength_nm, selected, method)
                        detection_rows.append({"heat_id": heat_id, **info, "kind": kind,
                                               "amplitude": amplitude, "method": method,
                                               **detection_metrics(q, truth, trusted)})
                    cases.append({"heat_id": heat_id, **info, "kind": "injection_"+kind,
                                  "amplitude": amplitude, "injections": changes})
        print(f"confirmation {heat_id}: {winner}", flush=True)
    selected_name = min(losses, key=lambda name: np.mean(list(losses[name].values())))
    selected_config = {**dict(choices)[selected_name], "method": "M1"}
    write_json(folder/"selected_config.json", selected_config)
    write_json(folder/"folds.json", folds)
    write_json(folder/"cases.json", cases)
    write_csv(folder/"reconstruction.csv", rows)
    write_csv(folder/"detection.csv", detection_rows)
    summary = aggregate(rows)
    write_csv(folder/"per_heat.csv", summary)
    limitations = ["Background references were automatically screened, not manually certified clean.",
                   "Validation samples local 80x120 patches, not every cell of each complete heat.",
                   "Peak/FWHM/area metrics are local-patch diagnostics; FWHM unavailable at patch edges.",
                   "M2 shares M1 nodal repairs; differences are expected mainly for removed rows/columns.",
                   "Real ceiling amplitudes have no known ground truth."]
    manifest = runtime_manifest(config, ["validate", "--split", "leave-one-heat-out"])
    manifest.update(elapsed_seconds=time.perf_counter()-start, selected_candidate=selected_name,
                    development_cache_reused=reuse_development,
                    selection_loss="RMSE/visible_median + .25*(1-recall) + 2*screened_FPR + (1-coverage)",
                    selection_uses="development patches only; nine other heats per confirmation fold",
                    development_phase="first 50%", confirmation_phase="last 40%",
                    background_reference="automatically screened finite, positive, non-ceiling cells",
                    excluded_prior_target_counts={h: len(cells) for h, cells in excluded.items()},
                    reconstruction_rows=len(rows), detection_rows=len(detection_rows),
                    summary=summary, limitations=limitations)
    write_json(folder/"manifest.json", manifest)
    progress(f"Q1-P5：完成十折留一炉验证，保存 {len(rows)} 组重建结果及 {len(detection_rows)} 组注入检测结果并选择 {selected_name}",
             "Q1-P6，使用已选配置生成全部十炉最终图表。")
    return manifest
