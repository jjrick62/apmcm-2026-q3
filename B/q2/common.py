"""Artifacts, manifests and an append-only human-readable process log."""

import csv
import json
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
import scipy
import matplotlib
from B.q1.io import ROOT, discover, load_heat, hash_file, write_json

OUT = ROOT / "B/output/q2"
REPORT = ROOT / "B/reports/q2/baseline"
SOURCE = Path(__file__).parent


def config():
    return json.loads((SOURCE / "config.json").read_text(encoding="utf-8"))


def heats():
    return [load_heat(path, {"sample_interval_s": 0.5}, ROOT / "B/output/q1/raw")
            for _, _, path in discover(ROOT / "B/Data")]


def code_hashes():
    paths = list(SOURCE.glob("*.py")) + [SOURCE / "config.json", ROOT / "B/q1/io.py"]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): hash_file(p) for p in sorted(paths)}


def manifest(command):
    return {"command": command, "code_sha256": code_hashes(),
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__, "config": config(),
            "inputs": {heat: hash_file(p) for _, heat, p in discover(ROOT / "B/Data")}}


def csv_write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows(rows)


def log(message):
    path = ROOT / "docs/process.md"
    content = path.read_text(encoding="utf-8")
    numbers = re.findall(r"^\| (\d+) \|", content, re.M)
    number = max(map(int, numbers)) + 1
    row = f"| {number} | 2026-11-26 | {message} |\n"
    # Insert immediately after the final table row, retaining existing notes.
    matches = list(re.finditer(r"^\| \d+ \|.*\n", content, re.M))
    pos = matches[-1].end()
    path.write_text(content[:pos] + row + content[pos:], encoding="utf-8")
