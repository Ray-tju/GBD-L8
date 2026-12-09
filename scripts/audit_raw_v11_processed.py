#!/usr/bin/env python
"""Audit a built Raw V11 dataset and its two leakage-safe protocols."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_raw_v10_processed import audit_v10  # noqa: E402


def audit_v11(dataset: dict, dataset_path: Path) -> dict[str, object]:
    report = audit_v10(dataset, dataset_path)
    version = str(dataset.get("dataset_version", ""))
    protocol = str(dataset.get("dataset_protocol", ""))
    version_ok = version in {"V11", "V11-smoke"}
    protocol_ok = protocol in {
        "raw_v11_highspatial_8sources_forecast",
        "raw_v11_highspatial_8sources_smoke",
    }
    report["dataset_version_ok"] = version_ok
    report["dataset_protocol_name_ok"] = protocol_ok
    report["ok"] = bool(report["ok"] and version_ok and protocol_ok)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_path = args.dataset_path.resolve()
    dataset = torch.load(dataset_path, map_location="cpu", weights_only=False)
    report = audit_v11(dataset, dataset_path)
    output = args.output.resolve() if args.output else dataset_path.parent / "processed_audit.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {key: value for key, value in report.items() if key != "official_dual_pool_audit"}
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
