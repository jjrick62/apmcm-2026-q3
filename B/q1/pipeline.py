"""Reproducible CLI orchestration; actual outputs and short progress entries."""

from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from zoneinfo import ZoneInfo
import csv
import json
import platform
import subprocess
import sys
import time

import numpy as np
import psutil

from .audit import audit_heat, save_audits
from .io import ROOT, discover, hash_file, load_heat, write_json
from .outliers import Quality, detect
from .repair import repair


def progress(sentence, next_step):
    path = ROOT / "docs/process.md"
    s = path.read_text(encoding="utf-8").split("\n下一步：")[0].rstrip()
    numbers = [int(line.split("|")[1]) for line in s.splitlines()
               if line.startswith("| ") and line.split("|")[1].strip().isdigit()]
    number = max(numbers, default=0) + 1
    date = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d")
    s += f"\n| {number:02d} | {date} | {sentence.rstrip('。')}。 |\n"
    path.write_text(s + f"\n下一步：{next_step}\n", encoding="utf-8")


def runtime_manifest(config, command):
    memory = psutil.Process().memory_info()
    git = lambda *args: subprocess.check_output(["git", *args], cwd=ROOT,
                                                 text=True, encoding="utf-8").strip()
    return {"created_at": datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(),
            "command": command, "python_executable": sys.executable,
            "python_version": platform.python_version(), "bits": 64 if sys.maxsize > 2**32 else 32,
            "config": config, "git_commit": git("rev-parse", "HEAD"),
            "git_status": git("status", "--short"),
            "source_code_sha256": {str(p.relative_to(ROOT)): hash_file(p)
                                     for p in sorted((ROOT/"B/q1").glob("*.py"))},
            "dependencies": {p: version(p) for p in
                             ("numpy", "scipy", "python-calamine", "matplotlib", "psutil")},
            "rss_end_bytes": memory.rss,
            "process_peak_wset_bytes": getattr(memory, "peak_wset", None),
            "quality_flags": {flag.name: int(flag) for flag in Quality}}


def audit_all(config):
    output = ROOT/config["output_dir"]
    reports = []
    start = time.perf_counter()
    for _, heat_id, path in discover(ROOT/config["data_dir"]):
        heat = load_heat(path, config, output/"raw")
        reports.append(audit_heat(heat, config["ceiling"]))
        print(f"audit {heat_id}: {len(heat.time_s)} x {len(heat.wavelength_nm)}", flush=True)
    summary = save_audits(reports, output)
    manifest = runtime_manifest(config, sys.argv)
    manifest.update(elapsed_seconds=time.perf_counter()-start, summary=summary)
    write_json(output/"audit/manifest.json", manifest)
    progress("Q1-P0：复现十炉正式审计，输入哈希、实际坐标和字段映射已保存至 `B/output/q1/audit/`",
             "Q1-P1 至 Q1-P4，诊断与重建。")
    return summary


def reconstruct_heat(heat, config, method=None):
    method = method or config["method"]
    quality, detection = detect(heat.intensity, heat.time_s, heat.wavelength_nm, config, method)
    values, quality, records = repair(heat.intensity, heat.time_s, heat.wavelength_nm,
                                      quality, config, method)
    return values, quality, records, detection


def numerical_checks(heat, values, quality, config):
    from .reconstruct import ContinuousSpectrum
    model = ContinuousSpectrum(heat.time_s, heat.wavelength_nm, values, quality,
                               config.get("surface_method", "pchip" if config["method"] == "M2" else "linear"))
    rng = np.random.default_rng(2026)
    i = rng.integers(0, len(values), 2000)
    j = rng.integers(0, values.shape[1], 2000)
    nodes, _ = model.evaluate(heat.time_s[i], heat.wavelength_nm[j])
    np.testing.assert_allclose(nodes, values[i, j], atol=1e-8, equal_nan=True)
    t = rng.uniform(heat.time_s[0], heat.time_s[-1], 500)
    w = rng.uniform(heat.wavelength_nm[0], heat.wavelength_nm[-1], 500)
    interior, _ = model.evaluate(t, w)
    assert np.all(interior[np.isfinite(interior)] >= 0)
    outside, _ = model.evaluate([heat.time_s[0]-1, heat.time_s[-1]+1],
                                 [heat.wavelength_nm[0], heat.wavelength_nm[-1]])
    assert np.isnan(outside).all()
    boundaries = heat.time_s[i[:100]]
    boundaries = boundaries[(boundaries > heat.time_s[0]+.1)
                            & (boundaries < heat.time_s[-1]-.1)]
    gaps = []
    for eps in (1e-3, 1e-5, 1e-7):
        left, _ = model.evaluate(boundaries-eps, np.median(heat.wavelength_nm))
        right, _ = model.evaluate(boundaries+eps, np.median(heat.wavelength_nm))
        valid = np.isfinite(left) & np.isfinite(right)
        gaps.append(float(np.max(np.abs(left[valid]-right[valid]))) if valid.any() else None)
    if gaps[0] is not None:
        assert gaps[-1] <= gaps[0]*.01+1e-7
    return {"heat_id": heat.heat_id, "node_samples": 2000,
            "node_values_match": True, "random_interior_samples": 500,
            "finite_interior_samples": int(np.isfinite(interior).sum()),
            "nonnegative": True, "outside_is_nan": True,
            "continuity_epsilons": [1e-3, 1e-5, 1e-7], "max_boundary_gaps": gaps}


def verify_saved(config, heat_id=None):
    output = ROOT/config["output_dir"]
    rows = []
    for _, identifier, path in discover(ROOT/config["data_dir"]):
        if heat_id and identifier != heat_id:
            continue
        with np.load(output/"processed"/f"{identifier}.npz", allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata"]))
            expected_values, expected_flags = saved["intensity_repaired"], saved["quality"]
        heat = load_heat(path, metadata["config"], output/"raw")
        values, flags, _, _ = reconstruct_heat(heat, metadata["config"])
        same = np.array_equal(values, expected_values, equal_nan=True)
        same_flags = np.array_equal(flags, expected_flags)
        if not same or not same_flags:
            raise AssertionError(f"Reproduction failed for {identifier}")
        rows.append({"heat_id": identifier, "values_identical": same, "flags_identical": same_flags,
                     "source_sha256": hash_file(path)})
        print(f"verified {identifier}: arrays and flags identical", flush=True)
    if not rows:
        raise ValueError(f"No saved heat matched {heat_id}")
    write_json(output/"reproduction.json", {"command": sys.argv, "heats": rows,
                                           "runtime": runtime_manifest(config, sys.argv)})
    progress(f"对 {heat_id or '十炉'} 独立重跑数值流程，重建数组与质量掩膜均和已保存结果完全一致",
             "整理人审证据与结果报告。")


def run(config, heat_id=None, plots=True):
    from .plotting import diagnostics, local_evidence, surface, overview
    output = ROOT/config["output_dir"]
    for folder in ("processed", "figures"):
        (output/folder).mkdir(parents=True, exist_ok=True)
    files = discover(ROOT/config["data_dir"])
    if heat_id:
        files = [item for item in files if item[1] == heat_id]
        if not files:
            raise ValueError(f"Unknown heat {heat_id}")
    summary, grids, checks = [], [], []
    start = time.perf_counter()
    for _, identifier, path in files:
        clock = time.perf_counter()
        heat = load_heat(path, config, output/"raw")
        values, quality, records, detection = reconstruct_heat(heat, config)
        checks.append(numerical_checks(heat, values, quality, config))
        unchanged = (quality & (int(Quality.INVALID) | int(Quality.OUTLIER))) == 0
        assert np.array_equal(values[unchanged], heat.intensity[unchanged], equal_nan=True)
        metadata = {**heat.metadata, "config": config, "detection": detection,
                    "quality_flags": {flag.name: int(flag) for flag in Quality}}
        np.savez_compressed(output/"processed"/f"{identifier}.npz",
                            time_s=heat.time_s, wavelength_nm=heat.wavelength_nm,
                            sequence=heat.sequence, intensity_repaired=values, quality=quality,
                            metadata=json.dumps(metadata))
        write_json(output/"processed"/f"{identifier}_repairs.json", records)
        row = {"heat_id": identifier, "samples": len(values), "cells": int(values.size),
               "method": config["method"], "threshold": config["threshold"],
               **{flag.name.lower(): int(((quality & flag) != 0).sum()) for flag in Quality},
               "normal_nodes_unchanged": True,
               "source_sha256": heat.metadata["source_sha256"],
               "source_unchanged": hash_file(path) == heat.metadata["source_sha256"]}
        if plots:
            diagnostics(heat, output/"figures", values, quality)
            local_evidence(heat, values, quality, output/"figures")
            grids.append((identifier, surface(heat, values, quality, config, output/"figures")))
        row["elapsed_seconds"] = time.perf_counter()-clock
        summary.append(row)
        print(f"run {identifier}: outliers={row['outlier']} repaired={len(records)} "
              f"unresolved={row['unresolved']} ({row['elapsed_seconds']:.1f}s)", flush=True)
    if len(grids) == 10:
        overview(grids, output/"figures")
    tag = heat_id or "all"
    write_json(output/f"run_{tag}.json", summary)
    write_json(output/f"numerical_checks_{tag}.json", checks)
    with (output/f"run_{tag}.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    manifest = runtime_manifest(config, sys.argv)
    manifest.update(elapsed_seconds=time.perf_counter()-start, heats=summary)
    write_json(output/("manifest.json" if not heat_id else f"manifest_{heat_id}.json"), manifest)
    progress(f"{'Q1-P6' if len(files) == 10 else 'Q1-P1 至 Q1-P4'}：对 {tag} 完成分类检测、可追溯补点与连续模型"
             + ("并生成诊断及三维谱图" if plots else "并保存数值结果")
             + f"，结果见 `{config['output_dir']}/run_{tag}.json`",
             "Q1-P7，独立复现并整理人审证据。" if len(files) == 10 else "Q1-P5，独立验证与方法比较。")
    return summary
