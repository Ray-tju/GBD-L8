#!/usr/bin/env python
"""Audit the updated eight-source raw Excel inputs before the V11 build."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_raw_v10_8sources import (  # noqa: E402
    _flat_source_row,
    _pairwise_independence,
    _project_path,
    _source_audit,
    _write_csv,
)
from scripts.raw_site_registry import resolve_raw_registry  # noqa: E402


DEFAULT_RAW_ROOT = PROJECT_ROOT / "data" / "raw_8"
DEFAULT_REGISTRY = PROJECT_ROOT / "configs" / "raw_v11_highspatial_8sources.json"
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "raw_v11_highspatial_8sources"
    / "source_audit"
)


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Raw V11 eight-source input audit",
        "",
        f"- Gate: `{payload['gate']['status']}`",
        f"- Complete sources: {payload['gate']['complete_source_count']} / {payload['gate']['expected_source_count']}",
        f"- Content-independent sources: {payload['gate']['content_independent_source_count']} / {payload['gate']['expected_source_count']}",
        "- Matrix semantics: rows are timestamps; columns are deformation-monitoring-cell identifiers.",
        "- Physical coordinates are unavailable; Excel column order is not treated as physical adjacency.",
        "- Speed workbooks contain interval displacement increments; the builder divides by the true interval duration.",
        "",
        "| Source | Time interval | Rows | Monitoring cells | Cadence (min) | Missing | Quality |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for item in payload["sources"]:
        lines.append(
            f"| {item['source_name']} | {item['time_start']} -- {item['time_end']} | "
            f"{item['time_rows']} | {item['spatial_points']} | "
            f"{item['native_cadence_minutes']:.4f} | "
            f"{item['missing_fraction_all_channels']:.6%} | {item['data_quality']} |"
        )
    lines.extend(
        [
            "",
            "## Build boundary",
            "",
            payload["gate"]["reason"],
            "",
            "This audit establishes content integrity and distinctness only; it does not replace external acquisition or event-label provenance.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def audit(raw_root: Path, registry_path: Path, output_dir: Path) -> dict[str, Any]:
    raw_root = raw_root.resolve()
    registry_path = registry_path.resolve()
    output_dir = output_dir.resolve()
    registry = resolve_raw_registry(json.loads(registry_path.read_text(encoding="utf-8")), raw_root)
    expected_sources = list(registry["sources"])
    actual_folders = sorted(path.name for path in raw_root.iterdir() if path.is_dir())
    expected_folders = sorted(str(source["folder"]) for source in expected_sources)
    exact_source_set = actual_folders == expected_folders

    audits: list[dict[str, Any]] = []
    signatures: dict[str, np.ndarray] = {}
    for source in expected_sources:
        item, signature = _source_audit(raw_root, source)
        audits.append(item)
        signatures[item["source_id"]] = signature
        print(
            json.dumps(
                {
                    "source_id": item["source_id"],
                    "shape": [item["time_rows"], item["spatial_points"], 3],
                    "quality": item["data_quality"],
                    "quality_failures": item["quality_failures"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    pair_rows, pairwise_ok = _pairwise_independence(audits, signatures)
    expected_count = int(registry["expected_source_count"])
    complete_count = sum(item["data_quality"] != "fail" for item in audits)
    independent_count = len(audits) if pairwise_ok else 0
    gate_ok = bool(
        exact_source_set
        and len(audits) == expected_count
        and complete_count == expected_count
        and independent_count == expected_count
    )
    gate = {
        "status": "PASS_BUILD_ALLOWED" if gate_ok else "STOP_SOURCE_GAP_OR_QUALITY_FAILURE",
        "expected_source_count": expected_count,
        "complete_source_count": int(complete_count),
        "content_independent_source_count": int(independent_count),
        "exact_registered_folder_set": exact_source_set,
        "actual_folders": actual_folders,
        "expected_folders": expected_folders,
        "external_acquisition_provenance_verified_count": 0,
        "reason": (
            "Eight complete, content-distinct updated raw acquisitions are present; V11 construction is allowed with the recorded provenance and event-label caveats."
            if gate_ok
            else "Do not build V11 until the source-set or data-quality failure is corrected; synthetic replacement is prohibited."
        ),
    }
    payload = {
        "audit_version": "raw_v11_source_audit_v1",
        "dataset_version": "V11",
        "raw_root": _project_path(raw_root),
        "registry": _project_path(registry_path),
        "semantics": {
            "matrix_rows": "time",
            "matrix_columns": "deformation-monitoring-cell identifiers",
            "channels": [
                "cumulative_displacement",
                "interval_displacement_increment_speed",
                "coherence",
            ],
            "coordinates_available": False,
        },
        "gate": gate,
        "sources": audits,
        "pairwise_independence": pair_rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "source_audit.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_csv(output_dir / "source_audit.csv", [_flat_source_row(item) for item in audits])
    _write_csv(output_dir / "source_independence_pairs.csv", pair_rows)
    _write_markdown(output_dir / "SOURCE_AUDIT.md", payload)
    if not gate_ok:
        raise SystemExit(2)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--source-registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = audit(args.raw_root, args.source_registry, args.output_dir)
    print(json.dumps(payload["gate"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
