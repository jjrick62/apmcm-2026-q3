"""Strict workbook parsing and input-hash-validated numerical caches."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import re

import numpy as np
from python_calamine import CalamineWorkbook

ROOT = Path(__file__).resolve().parents[2]
PROCESS_HEADERS = (
    "Cumulative oxygen consumption", "CO₂ concentration", "CO concentration"
)


def hash_file(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
                    + "\n", encoding="utf-8")


def read_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def discover(data_dir):
    files = []
    for path in Path(data_dir).glob("*.xlsb"):
        match = re.fullmatch(r"Attachment (\d+)\. Heat No\. (\w+)\.xlsb", path.name)
        if not match:
            raise ValueError(f"Unexpected attachment filename: {path}")
        files.append((int(match[1]), match[2], path))
    files.sort()
    if [number for number, _, _ in files] != list(range(1, 11)):
        raise ValueError("Expected exactly Attachment 1 through Attachment 10")
    if len({heat for _, heat, _ in files}) != 10:
        raise ValueError("Duplicate heat identifiers")
    return files


@dataclass
class Heat:
    heat_id: str
    sequence: np.ndarray
    time_s: np.ndarray
    wavelength_nm: np.ndarray
    intensity: np.ndarray
    process: np.ndarray
    metadata: dict


def parse_rows(rows, heat_id, dt=0.5, expected_channels=2047):
    header = rows[0]
    sequence_ok = header[0] in ("Sequence", "序列Sequence", "序列")
    if len(header) != expected_channels + 4 or not sequence_ok:
        raise ValueError(f"{heat_id}: unexpected header width or Sequence column")
    oxygen_ok = header[-3] in (PROCESS_HEADERS[0], "YQXH", "累积耗氧量")
    gases_ok = (tuple(header[-2:]) == PROCESS_HEADERS[-2:]
                or tuple(header[-2:]) == ("CO2浓度", "CO浓度"))
    if not oxygen_ok or not gases_ok:
        raise ValueError(f"{heat_id}: unexpected oxygen/gas headers: {header[-3:]}")
    try:
        wavelength = np.asarray(header[1:-3], dtype=float)
    except (ValueError, TypeError) as error:
        raise ValueError(f"{heat_id}: nonnumeric wavelength header") from error
    if not np.all(np.isfinite(wavelength)) or not np.all(np.diff(wavelength) > 0):
        raise ValueError(f"{heat_id}: wavelengths must be finite and strictly increasing")
    if not 300 < wavelength[0] < wavelength[-1] < 1100:
        raise ValueError(f"{heat_id}: wavelength range is inconsistent with nm")
    if any(len(row) != len(header) for row in rows[1:]):
        raise ValueError(f"{heat_id}: inconsistent row lengths")
    try:
        data = np.asarray(rows[1:], dtype=float)
    except (ValueError, TypeError):
        try:
            data = np.asarray([[np.nan if x in (None, "") else float(x)
                                for x in row] for row in rows[1:]], dtype=float)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{heat_id}: unparseable measurement cell") from error
    if len(data) < 2:
        raise ValueError(f"{heat_id}: at least two observations are required")
    seq = data[:, 0]
    if (not np.all(np.isfinite(seq)) or not np.all(seq == np.floor(seq))
            or seq[0] < 1 or not np.all(np.diff(seq) > 0)):
        raise ValueError(f"{heat_id}: sequence must be positive, integral and increasing")
    return Heat(heat_id, seq.astype(np.int64), (seq - 1) * dt,
                wavelength, data[:, 1:-3].copy(), data[:, -3:].copy(),
                {"mode": "offline", "time_unit": "s", "wavelength_unit": "nm",
                 "intensity_unit": "W/cm² (problem statement; uncalibrated here)",
                 "sample_interval_s": dt, "parser_schema": 2,
                 "source_sequence_header": str(header[0]),
                 "source_process_headers": [str(x) for x in header[-3:]]})


def load_heat(path, config, cache_dir=None):
    path = Path(path)
    match = re.search(r"Heat No\. (\w+)\.xlsb$", path.name)
    if not match:
        raise ValueError(f"Unrecognized heat filename: {path}")
    heat_id = match[1]
    before = hash_file(path)
    cache = Path(cache_dir) / f"{heat_id}.npz" if cache_dir else None
    if cache and cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            metadata = json.loads(str(z["metadata"]))
            if (metadata.get("source_sha256") == before
                    and metadata.get("parser_schema") == 2
                    and metadata.get("sample_interval_s") == config["sample_interval_s"]):
                return Heat(heat_id, z["sequence"], z["time_s"], z["wavelength_nm"],
                            z["intensity"], z["process"], metadata)
    with CalamineWorkbook.from_path(str(path)) as workbook:
        if workbook.sheet_names != [heat_id]:
            raise ValueError(f"{path.name}: expected only sheet {heat_id}")
        heat = parse_rows(workbook.get_sheet_by_index(0).to_python(), heat_id,
                          config["sample_interval_s"])
    after = hash_file(path)
    if before != after:
        raise RuntimeError(f"Input changed while reading: {path}")
    heat.metadata.update(source_path=str(path.resolve()), source_sha256=before,
                         source_unchanged=True)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, sequence=heat.sequence, time_s=heat.time_s,
                            wavelength_nm=heat.wavelength_nm, intensity=heat.intensity,
                            process=heat.process, metadata=json.dumps(heat.metadata))
    return heat
