"""Reuse hash-validated official data and the frozen eight-second flow fit."""

import json
from pathlib import Path
import numpy as np
from B.q1.io import ROOT, discover, hash_file, write_json
from B.q2.common import heats
from B.q2.robust import robust_signals
from .model import Record, VolumeClock

SOURCE = Path(__file__).parent
OUT = ROOT / "B/output/q2_identification"
REPORT = ROOT / "B/reports/q2/identification"
GASES = ("CO2", "CO")


def settings():
    return json.loads((SOURCE / "config.json").read_text(encoding="utf-8"))


def input_hashes():
    return {p.relative_to(ROOT).as_posix(): hash_file(p) for _, _, p in discover(ROOT / "B/Data")}


def source_hashes():
    files = list(SOURCE.rglob("*.py")) + [SOURCE / "config.json",
            ROOT / "B/q2/robust.py", ROOT / "B/q1/io.py", ROOT / "B/q2/core.py"]
    return {p.relative_to(ROOT).as_posix(): hash_file(p) for p in files}


def records(cfg):
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = input_hashes()
    key = {"inputs": inputs, "cleaning": cfg["cleaning"], "oxygen_knot_s": cfg["oxygen_knot_s"],
           "source": {p: source_hashes()[p] for p in ("B/q2/robust.py", "B/q2/core.py", "B/q1/io.py")}}
    meta = OUT / "input_cache.json"
    if not meta.exists() or json.loads(meta.read_text(encoding="utf-8")) != key:
        for h in heats():
            processed = robust_signals(h, cfg["cleaning"], knot_s=cfg["oxygen_knot_s"])
            flow = processed["signals"][0]
            eligible = np.isfinite(processed["raw"][:, 1:]) & ~processed["influence"][:, 1:]
            np.savez_compressed(OUT / f"input_{h.heat_id}.npz", time=h.time_s,
                                raw=processed["raw"], eligible=eligible,
                                knots=flow.knots, rates=flow.coefficients,
                                clean_oxygen=processed["clean_observations"][:, 0])
        write_json(meta, key)
    result = {gas: {} for gas in GASES}
    for _, heat, _ in discover(ROOT / "B/Data"):
        with np.load(OUT / f"input_{heat}.npz", allow_pickle=False) as z:
            clock = VolumeClock(z["knots"], z["rates"])
            for j, gas in enumerate(GASES):
                result[gas][heat] = Record(heat, clock, z["time"].copy(), z["raw"][:, j+1].copy(),
                                          z["eligible"][:, j].copy())
    return result


def scales(items):
    # Each heat contributes the same number of time samples to q_ref.
    q = np.concatenate([r.clock.flow(np.linspace(r.clock.knots[0], r.clock.knots[-1], 1001))
                        for r in items])
    return float(np.median(q[q > 1e-8])), float(np.median([r.clock.volumes[-1] for r in items]))
