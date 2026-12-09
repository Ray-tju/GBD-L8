#!/usr/bin/env python
"""Audit a built Raw V10 dataset, including smoke artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_raw_v6_dual_pool import audit as official_audit  # noqa: E402


EXPECTED_SOURCES = {
    "DaWanQi_Dataset",
    "HeiShan_Dataset",
    "HongYa_Dataset",
    "JinBao_Dataset",
    "LiuHuLiang_Dataset",
    "QiKe_Dataset",
    "YangChang_Dataset",
    "ZhuoDa_Dataset",
}


def _array_bytes(value: object) -> int:
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if isinstance(value, dict):
        return sum(_array_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_array_bytes(item) for item in value)
    return 0


def audit_v10(dataset: dict, dataset_path: Path) -> dict[str, object]:
    base = official_audit(dataset)
    source_ids = [str(case["source_id"]) for case in dataset["cases"]]
    source_set_ok = set(source_ids) == EXPECTED_SOURCES and len(source_ids) == 8
    source_rows = []
    arrays_ok = True
    time_ok = True
    for case in dataset["cases"]:
        raw = np.asarray(case["raw"])
        features = np.asarray(case["feature_tensor"])
        timestamps = np.asarray(case["timestamps_ns"], dtype=np.int64)
        raw_finite = bool(np.all(np.isfinite(raw)))
        feature_finite = bool(np.all(np.isfinite(features)))
        increasing = bool(np.all(np.diff(timestamps) > 0))
        arrays_ok = bool(arrays_ok and raw_finite and feature_finite)
        time_ok = bool(time_ok and increasing)
        source_rows.append(
            {
                "source_id": str(case["source_id"]),
                "raw_shape": list(raw.shape),
                "feature_shape": list(features.shape),
                "raw_all_finite": raw_finite,
                "feature_all_finite": feature_finite,
                "timestamps_strictly_increasing": increasing,
                "coherence_min": float(np.min(raw[..., 2])),
                "coherence_max": float(np.max(raw[..., 2])),
            }
        )

    samples = dataset["samples"]
    identity = np.rec.fromarrays(
        [
            np.asarray(samples["source_index"], dtype=np.int32),
            np.asarray(samples["point_id"], dtype=np.int32),
            np.asarray(samples["start_index"], dtype=np.int32),
            np.asarray(samples["end_index"], dtype=np.int32),
        ],
        names="source,point,start,end",
    )
    duplicate_sample_count = int(len(identity) - len(np.unique(identity)))
    protocol_audit = dataset.get("formal_protocol_audit", {})
    protocol_ok = bool(protocol_audit.get("ok", False))
    protocol_counts = {}
    for protocol, split_key in {
        "spatial_dense": "joint_all_sources",
        "joint_all_sources_walk_forward": "joint_all_sources_walk_forward",
    }.items():
        protocol_counts[protocol] = {
            split: int(len(dataset["splits"][split_key][split]))
            for split in ("train", "val", "test")
        }

    report = {
        "ok": bool(
            base.get("ok", False)
            and source_set_ok
            and arrays_ok
            and time_ok
            and duplicate_sample_count == 0
            and protocol_ok
        ),
        "dataset_path": str(dataset_path.resolve()),
        "dataset_version": str(dataset.get("dataset_version", "")),
        "dataset_protocol": str(dataset.get("dataset_protocol", "")),
        "source_set_ok": source_set_ok,
        "source_rows": source_rows,
        "sample_count": int(len(samples["sample_id"])),
        "duplicate_exact_window_point_sample_count": duplicate_sample_count,
        "protocol_counts": protocol_counts,
        "formal_protocol_audit_ok": protocol_ok,
        "leakage_audit_ok": bool(dataset.get("leakage_audit", {}).get("ok", False)),
        "in_memory_numpy_bytes": _array_bytes(dataset),
        "processed_file_bytes": int(dataset_path.stat().st_size),
        "official_dual_pool_audit": base,
    }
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
    report = audit_v10(dataset, dataset_path)
    output = args.output.resolve() if args.output else dataset_path.parent / "processed_audit.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {key: value for key, value in report.items() if key != "official_dual_pool_audit"}
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
