"""Build a test-only cohort for the two entirely unseen GBD-L8 sites.

The original eight-site data and splits remain untouched. No scaler or model
is fitted on the external sites. Raw workbooks are validated by the same reader
used by V11, and the test support is selected by timestamps and a fixed uniform
column-index skeleton only. Causal hotspot pools from the shared reader are
unused in this evaluation-only dataset.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_raw_v6_dual_pool_forecast import (  # noqa: E402
    RawV6Config, _add_causal_sample_fields, _filter_samples, _load_cases,
    _map_skeleton_point_ids, _normal_source_id, _sha256, _skeleton_cases,
    _write_csv_rows,
)
from scripts.build_robust_dataset_v2 import (  # noqa: E402
    CHANNELS, RobustDatasetConfig, _make_windows,
)
from landslide_sota.data.robust_v2_forecast import (  # noqa: E402
    _nearest_future_index, _same_temporal_segment,
)
from scripts.raw_site_registry import resolve_raw_registry  # noqa: E402

DEFAULT_REGISTRY = ROOT / "configs" / "gbd_l8_MRK_YA.json"
OUTPUT_NAME = "gbd_l8_MRK_YA"
EXPERIMENT = "external_sites"


def target_coverage(cases: list[dict], samples: dict, cfg: RawV6Config) -> list[dict]:
    """Count same-segment targets on the exact set of eligible origin rows.

    These counts match the adapter's initial exact_origin_rows test view.
    A later adapter pass may trim origins with no targets; scoring must always
    use the final view's masks and report its actual count.
    """
    result = []
    for source_index, case in enumerate(cases):
        selected = np.flatnonzero(samples["source_index"] == source_index)
        ends = np.asarray(samples["end_index"][selected], dtype=np.int64)
        points = np.asarray(samples["point_id"][selected], dtype=np.int64)
        origins, inverse = np.unique(ends, return_inverse=True)
        allowed = set(origins.tolist())
        for horizon in cfg.horizons_minutes:
            targets = np.full(len(origins), -1, dtype=np.int64)
            actual = []
            for i, origin in enumerate(origins):
                target, minutes = _nearest_future_index(
                    case["timestamps_ns"], int(origin), float(horizon),
                    case["native_cadence_min"], cfg.horizon_tolerance_factor,
                    cfg.horizon_tolerance_min_minutes,
                )
                if target in allowed and _same_temporal_segment(case, int(origin), target):
                    targets[i] = target
                    actual.append(float(minutes))
            matched = targets[inverse]
            valid = matched >= 0
            if len(selected):
                valid &= np.isfinite(case["raw"][matched.clip(min=0), points, :3]).all(axis=1)
            valid_origins = len(np.unique(ends[valid]))
            row = {
                "source_id": str(case["source_id"]),
                "horizon_minutes": float(horizon),
                "candidate_windows": int(len(selected)),
                "valid_point_origin_pairs": int(valid.sum()),
                "valid_distinct_origins": int(valid_origins),
                "actual_horizon_min": min(actual) if actual else None,
                "actual_horizon_max": max(actual) if actual else None,
            }
            result.append(row)
            if not valid.any():
                raise ValueError(f"{case['source_id']}: no valid external targets at {horizon:g} min")
    return result


def build(args: argparse.Namespace) -> dict[str, Path]:
    args._build_stage = "validate_registry_and_output"
    registry_path = args.source_registry.expanduser().resolve(strict=True)
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if registry.get("role") != "test_only" or registry.get("experiment") != EXPERIMENT:
        raise ValueError("External registry must declare role=test_only and experiment=external_sites")
    raw_root = (args.raw_root or Path(registry["raw_root"])).expanduser().resolve(strict=True)
    registry = resolve_raw_registry(registry, raw_root)
    sources = registry["sources"]
    if len(sources) != 2 or len({item["source_id"] for item in sources}) != 2:
        raise ValueError("Expected exactly two unique external sites")
    for item in sources:
        if _normal_source_id(item["folder"]) != item["source_id"]:
            raise ValueError(f"Folder/source ID mismatch: {item}")
    overlap = set(item["source_id"] for item in sources) & set(registry["training_source_ids"])
    if overlap:
        raise ValueError(f"External sites overlap the training registry: {sorted(overlap)}")
    out = (args.output_dir or ROOT / "data" / "processed" / (
        f"{OUTPUT_NAME}_smoke" if args.smoke else OUTPUT_NAME
    )).expanduser().resolve()
    if out == raw_root or any(out.is_relative_to((raw_root / item["folder"]).resolve()) for item in sources):
        raise ValueError("Output must not be inside an external raw source directory")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {out}")
    if args.smoke_point_limit < 1:
        raise ValueError("--smoke-point-limit must be positive")
    version = registry["dataset_version"] + ("-smoke" if args.smoke else "")
    source_ids = tuple(str(item["source_id"]) for item in sources)
    cap = int(args.smoke_point_limit) if args.smoke else 0
    cfg = RawV6Config(
        raw_root=raw_root, output_dir=out, dataset_version=version,
        dataset_protocol=registry["dataset_protocol"] + ("_smoke" if args.smoke else ""),
        include_source_ids=source_ids, expected_source_ids=source_ids,
        require_event_within_observation=True, raw_point_limit=cap,
        field_skeleton_points=min(cap, int(registry["field_skeleton_points"])) if args.smoke
        else int(registry["field_skeleton_points"]),
        history_minutes=float(registry["history_minutes"]),
        horizons_minutes=tuple(float(h) for h in registry["horizons_minutes"]),
        min_physical_coverage=float(registry["min_physical_coverage"]),
        horizon_tolerance_factor=float(registry["horizon_tolerance_factor"]),
        horizon_tolerance_min_minutes=float(registry["horizon_tolerance_min_minutes"]),
        segment_gap_factor=float(registry["segment_gap_factor"]),
        segment_gap_min_minutes=float(registry["segment_gap_min_minutes"]),
        speed_policy=str(registry["speed_policy"]),
        speed_consistency_mae_max=float(registry["speed_consistency_mae_max"]),
        hotspot_pool_sizes={source_id: 1 for source_id in source_ids},
        random_seed=int(args.seed),
    )
    print("external_build_stage=read_and_validate_raw", flush=True)
    args._build_stage = "read_and_validate_raw"
    cases, catalog, pool_audit = _load_cases(cfg)
    # _load_cases validates the same physical data contract as V11. Its
    # incidental within-site row partitions have no role in this test-only
    # dataset. Replace them before constructing any window metadata.
    for case in cases:
        case["metadata"]["splits"] = {
            "train": {"time_index_start": 0, "time_index_end_exclusive": 0},
            "val": {"time_index_start": 0, "time_index_end_exclusive": 0},
            "test": {"time_index_start": 0, "time_index_end_exclusive": len(case["timestamps_ns"])},
        }
        case["metadata"]["external_role"] = "test_only"
    print("external_build_stage=make_causal_windows", flush=True)
    args._build_stage = "make_causal_windows"
    samples, rows = _make_windows(_skeleton_cases(cases), RobustDatasetConfig(
        processed_root=raw_root, output_dir=out, point_stride=1,
        anchor_stride=1, row_windows=(), physical_windows_minutes=(cfg.history_minutes,),
        binary_horizons_minutes=cfg.horizons_minutes,
        min_physical_coverage=cfg.min_physical_coverage, random_seed=cfg.random_seed,
    ))
    _map_skeleton_point_ids(samples, rows, cases)
    keep = np.zeros(len(samples["sample_id"]), dtype=bool)
    for index, case in enumerate(cases):
        local = np.flatnonzero(samples["source_index"] == index)
        ends = samples["end_index"][local]
        points = samples["point_id"][local]
        # Missing anchors cannot be inverted reliably to raw displacement.
        keep[local] = ((case["timestamps_ns"][ends] < int(case["event_time_ns"]))
                       & np.isfinite(case["raw"][ends, points, :3]).all(axis=1))
    samples, rows = _filter_samples(samples, rows, keep)
    # The shared window helper also computes a full-record speed threshold
    # diagnostic. It is irrelevant to forecasting and must not be exported as
    # a possible external predictor or selection feature.
    samples.pop("first_threshold_crossing", None)
    for row in rows:
        row.pop("first_threshold_crossing", None)
    _add_causal_sample_fields(samples, version)
    count = len(samples["sample_id"])
    if not count:
        raise ValueError("No eligible external 360-minute windows")
    for name, value in (("split", "test"), ("native_split", "test"),
                        ("domain_role", "entirely_unseen_external_site_test_only"),
                        ("normalization_id", "original_eight_site_global_train_only_supplied_at_inference")):
        samples[name] = np.full(count, value, dtype=object)
        for row in rows:
            row[name] = value
    args._build_stage = "validate_target_coverage"
    coverage = target_coverage(cases, samples, cfg)
    config_json = asdict(cfg)
    config_json.update(raw_root=str(raw_root), output_dir=str(out))
    source_hashes = {str(case["source_id"]): dict(case["metadata"]["raw_sha256"]) for case in cases}
    audit = {
        "protocol": cfg.dataset_protocol, "experiment": EXPERIMENT,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "smoke_only": bool(args.smoke),
        "training_source_ids": list(registry["training_source_ids"]),
        "external_source_ids": [str(c["source_id"]) for c in cases],
        "external_train_windows": 0, "external_validation_windows": 0,
        "external_test_windows": count, "external_scaler_fit_windows": 0,
        "source_id_overlap_with_training_registry": sorted(overlap),
        "normalization_fitted": False, "normalization_fit_sources": [],
        "target_row_policy": "exact_origin_rows",
        "point_selection": "uniform_column_index_skeleton_no_target_ranking",
        "origins": "all_eligible_strictly_pre_event_360_minute_windows_with_finite_anchor",
        "future_rows_used_in_causal_pools": sorted({int(row["future_rows_used"]) for row in pool_audit}),
        "raw_sha256": source_hashes, "target_coverage": coverage,
        "claim": registry["claim"], "event_label_status": registry["event_label_status"],
        "note": "Training-source IDs are registry checks; the experiment runner must also audit the actual training dataset and scaler fit support.",
    }
    dataset = {
        "protocol": "GBD-L8 entirely unseen external sites, evaluation only",
        "dataset_version": version, "dataset_protocol": cfg.dataset_protocol,
        "dataset_capabilities": {
            "causal_dual_spatial_pool": True, "dynamic_point_sampling": False,
            "full_native_field_storage": not args.smoke,
            "train_only_normalization": True, "external_test_only": True,
            "smoke_point_limited": bool(args.smoke),
        },
        "config": config_json, "channels": CHANNELS,
        "feature_names": list(cases[0]["feature_names"]),
        "binary_horizons_minutes": np.asarray(cfg.horizons_minutes, dtype=np.float32),
        "dynamic_point_sampling": {"enabled": False, "formal_experiments": []},
        "cases": cases, "samples": samples,
        "splits": {EXPERIMENT: {
            "train": np.empty(0, dtype=np.int64), "val": np.empty(0, dtype=np.int64),
            "test": np.arange(count, dtype=np.int64),
        }},
        "normalization": {}, "leakage_audit": audit,
        "reporting_protocols": {EXPERIMENT: {"meaning": registry["claim"], "training_allowed": False}},
    }
    args._build_stage = "write_artifacts"
    out.mkdir(parents=True, exist_ok=True)
    paths = {"processed_dataset": out / "processed_dataset.pt",
             "dataset_manifest": out / "dataset_manifest.json",
             "external_audit": out / "external_audit.json"}
    torch.save(dataset, paths["processed_dataset"])
    paths["external_audit"].write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_csv_rows(out / "raw_input_catalog.csv", catalog)
    _write_csv_rows(out / "target_coverage.csv", coverage)
    _write_csv_rows(out / "window_manifest.csv", rows)
    manifest = {
        "dataset_version": version, "dataset_protocol": cfg.dataset_protocol,
        "experiment": EXPERIMENT, "role": "test_only", "smoke_only": bool(args.smoke),
        "created_at_utc": audit["created_at_utc"], "source_ids": audit["external_source_ids"],
        "source_registry": {"path": str(registry_path), "sha256": _sha256(registry_path)},
        "raw_root": str(raw_root), "raw_sha256": source_hashes,
        "processed_dataset": {"path": str(paths["processed_dataset"]),
                              "bytes": paths["processed_dataset"].stat().st_size,
                              "sha256": _sha256(paths["processed_dataset"])},
        "normalization": registry["normalization"], "claim": registry["claim"],
        "forecast": {"history_minutes": cfg.history_minutes, "horizons_minutes": cfg.horizons_minutes,
                     "target_row_policy": "exact_origin_rows", "test_window_count": count},
    }
    paths["dataset_manifest"].write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return paths


def write_failure_report(args: argparse.Namespace, error: Exception) -> Path:
    """Record a rejected build beside its output without occupying that output.

    The original validation exception is still raised by the command. Failed
    attempts cannot overwrite previous reports or make an otherwise unused
    output directory nonempty.
    """
    registry_path = args.source_registry.expanduser().resolve()
    registry = {}
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    raw_value = args.raw_root or registry.get("raw_root")
    raw_root = Path(raw_value).expanduser().resolve() if raw_value else None
    out = (args.output_dir or ROOT / "data" / "processed" / (
        f"{OUTPUT_NAME}_smoke" if args.smoke else OUTPUT_NAME
    )).expanduser().resolve()
    parent = out.parent
    # Even an invalid --output-dir must not cause diagnostic writes into raw
    # input data. Use the project's reports directory in that case.
    if raw_root is not None and (parent == raw_root or parent.is_relative_to(raw_root)):
        parent = ROOT / "reports" / "external_build_failures"
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    report_path = parent / f"{out.name}_build_failure_{stamp}.json"
    payload = {
        "status": "blocked_raw_contract" if getattr(args, "_build_stage", "") == "read_and_validate_raw"
        else "build_failed",
        "role": "test_only", "experiment": EXPERIMENT,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "failure_stage": getattr(args, "_build_stage", "initialization"),
        "error_type": type(error).__name__, "error": str(error),
        "source_registry": str(registry_path),
        "raw_root": str(raw_root) if raw_root is not None else None,
        "intended_output_dir": str(out), "smoke_only": bool(args.smoke),
        "normalization_fitted": False, "raw_contract_gate_relaxed": False,
        "paper_claims_allowed": False,
    }
    with report_path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--raw-root", type=Path, help="Override the registry's raw root, e.g. on the server")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Diagnostic only; limit real spatial columns")
    parser.add_argument("--smoke-point-limit", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        result = build(args)
    except Exception as error:
        try:
            failure_path = write_failure_report(args, error)
            print(f"External build rejected; failure audit: {failure_path}", file=sys.stderr, flush=True)
        except Exception as report_error:
            print(f"Could not save failure audit: {report_error}", file=sys.stderr, flush=True)
        raise
    print(json.dumps({name: str(path) for name, path in result.items()}, ensure_ascii=False, indent=2), flush=True)
