"""Persistent, reproducible audits on the native coordinates."""

from hashlib import sha256
import csv

import numpy as np

from .io import write_json


def longest_run(mask):
    padded = np.r_[False, mask, False].astype(np.int8)
    starts = np.flatnonzero(np.diff(padded) == 1)
    ends = np.flatnonzero(np.diff(padded) == -1)
    return int(np.max(ends - starts)) if len(starts) else 0


def audit_heat(heat, ceiling):
    x, wl = heat.intensity, heat.wavelength_nm
    capped = x == ceiling
    locations = np.argwhere(capped)
    adjacent_equal = np.all(x[:, 1:] == x[:, :-1], axis=0)
    finite = x[np.isfinite(x)]
    return {
        "heat_id": heat.heat_id, **heat.metadata,
        "samples": len(x), "channels": len(wl), "total_values": int(x.size),
        "time_start_s": float(heat.time_s[0]), "time_end_s": float(heat.time_s[-1]),
        "sequence_step_one": bool(np.all(np.diff(heat.sequence) == 1)),
        "wavelength_min_nm": float(wl[0]), "wavelength_max_nm": float(wl[-1]),
        "wavelength_step_min_nm": float(np.diff(wl).min()),
        "wavelength_step_max_nm": float(np.diff(wl).max()),
        "grid_sha256": sha256(wl.astype("<f8").tobytes()).hexdigest(),
        "nonfinite": int((~np.isfinite(x)).sum()), "negative": int((x < 0).sum()),
        "zero": int((x == 0).sum()), "minimum": float(finite.min()),
        "median": float(np.median(finite)), "maximum": float(finite.max()),
        "ceiling_count": int(capped.sum()), "ceiling_frame_count": int(capped.any(axis=1).sum()),
        "ceiling_fraction": float(capped.mean()),
        "ceiling_wavelength_range_nm": [float(wl[locations[:, 1]].min()),
                                         float(wl[locations[:, 1]].max())] if len(locations) else None,
        "longest_ceiling_time_samples": max(longest_run(capped[:, j])
                                             for j in np.flatnonzero(capped.any(axis=0)))
        if capped.any() else 0,
        "longest_ceiling_wavelength_samples": max(longest_run(row) for row in capped)
        if capped.any() else 0,
        "equal_adjacent_channel_pairs_zero_based": [[int(j), int(j + 1)]
                                                     for j in np.flatnonzero(adjacent_equal)],
        "first_three_channels_equal": bool(adjacent_equal[:2].all()),
    }


def save_audits(reports, output_dir):
    folder = output_dir / "audit"
    for report in reports:
        write_json(folder / f"{report['heat_id']}.json", report)
    grids = {}
    for report in reports:
        grids.setdefault(report["grid_sha256"], []).append(report["heat_id"])
    summary = {"heats": len(reports), "samples": sum(r["samples"] for r in reports),
               "spectral_values": sum(r["total_values"] for r in reports),
               "ceiling_count": sum(r["ceiling_count"] for r in reports),
               "all_sources_unchanged": all(r["source_unchanged"] for r in reports),
               "grids": grids}
    write_json(folder / "summary.json", summary)
    columns = ["heat_id", "samples", "channels", "time_end_s", "wavelength_min_nm",
               "wavelength_max_nm", "nonfinite", "negative", "zero", "ceiling_count",
               "ceiling_frame_count", "first_three_channels_equal", "source_sha256"]
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(reports)
    return summary
