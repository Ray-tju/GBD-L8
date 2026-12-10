"""Method labels and output helpers shared by benchmark scripts."""

import csv
import hashlib
import json
import os
from pathlib import Path

METHODS = ("PatchTST-Fusion", "Time-Aware TCN", "UniSTK-Net", "TCN-PINN")
BASELINES = ("Persistence", "Physics-Kinematic", "Linear-Trend")


def slug(name):
    return name.replace(" ", "_").replace("-", "_")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
