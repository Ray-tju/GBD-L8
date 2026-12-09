#!/usr/bin/env python
"""Build the immutable V11 forecast dataset from updated data/raw_8 Excel files."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_raw_v6_dual_pool_forecast import RawV6Config, build  # noqa: E402
from scripts.raw_site_registry import resolve_raw_registry  # noqa: E402


DEFAULT_RAW_ROOT = PROJECT_ROOT / "data" / "raw_8"
DEFAULT_REGISTRY = PROJECT_ROOT / "configs" / "raw_v11_highspatial_8sources.json"
DEFAULT_FORMAL_OUTPUT = PROJECT_ROOT / "data" / "processed" / "raw_v11_highspatial_8sources"
DEFAULT_SMOKE_OUTPUT = PROJECT_ROOT / "outputs" / "raw_v11_highspatial_8sources_smoke"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _project_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def _verify_fresh_source_audit(
    raw_root: Path,
    registry: dict,
    audit_path: Path,
) -> dict:
    if not audit_path.exists():
        raise FileNotFoundError(
            f"Missing V11 source audit {audit_path}. Run scripts/audit_raw_v11_8sources.py first."
        )
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("audit_version") != "raw_v11_source_audit_v1":
        raise ValueError(f"Expected a V11 source audit, got {audit.get('audit_version')!r}")
    if audit.get("gate", {}).get("status") != "PASS_BUILD_ALLOWED":
        raise ValueError(f"Source audit gate is not passing: {audit.get('gate')}")
    expected_folders = sorted(str(item["folder"]) for item in registry["sources"])
    actual_folders = sorted(path.name for path in raw_root.iterdir() if path.is_dir())
    if actual_folders != expected_folders:
        raise ValueError(
            f"Raw source set changed after audit: expected={expected_folders}, actual={actual_folders}"
        )
    audited_sources = {str(item["source_id"]): item for item in audit["sources"]}
    for source in registry["sources"]:
        source_id = str(source["source_id"])
        audited = audited_sources.get(source_id)
        if audited is None:
            raise ValueError(f"Source audit is missing {source_id}")
        folder = raw_root / str(source["folder"])
        for channel, filename in {
            "displacement": "displacement_curve.xlsx",
            "speed": "speed_curve.xlsx",
            "coherence": "coherence.xlsx",
        }.items():
            current = _sha256(folder / filename)
            expected = str(audited["raw_files"][channel]["sha256"])
            if current != expected:
                raise ValueError(
                    f"{source_id} {channel} changed after source audit; rerun the V11 audit"
                )
        event_hash = _sha256(folder / "Landslide_time.txt")
        if event_hash != str(audited["event_file"]["sha256"]):
            raise ValueError(f"{source_id} event file changed after source audit")
    return audit


def _write_manifest(
    output_dir: Path,
    processed_path: Path,
    registry_path: Path,
    audit_path: Path,
    registry: dict,
    source_audit: dict,
    smoke: bool,
) -> Path:
    raw_catalog_path = output_dir / "raw_input_catalog.csv"
    leakage_path = output_dir / "leakage_audit.json"
    manifest = {
        "dataset_version": "V11-smoke" if smoke else "V11",
        "dataset_protocol": (
            "raw_v11_highspatial_8sources_smoke"
            if smoke
            else "raw_v11_highspatial_8sources_forecast"
        ),
        "smoke_only": bool(smoke),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_count": int(registry["expected_source_count"]),
        "source_ids": [str(item["source_id"]) for item in registry["sources"]],
        "source_content_independence_gate": source_audit["gate"],
        "external_acquisition_provenance_verified_count": 0,
        "event_label_caveats": {
            str(item["source_id"]): str(item["event_label_status"])
            for item in registry["sources"]
        },
        "matrix_semantics": {
            "rows": "time",
            "columns": "deformation-monitoring-cell identifiers",
            "channels": [
                "cumulative_displacement",
                "velocity_per_minute",
                "coherence",
            ],
            "physical_coordinates_available": False,
            "excel_column_index_is_physical_adjacency": False,
        },
        "forecast": {
            "history_minutes": float(registry["history_minutes"]),
            "horizons_minutes": [float(value) for value in registry["horizons_minutes"]],
            "displacement_target": "future increment from the causal input anchor",
            "speed_target": "future current velocity",
            "coherence_target": "future current coherence",
        },
        "protocols": registry["protocols"],
        "normalization": "separate protocol-specific train-only statistics",
        "sampling": "real causal windows and real deformation-monitoring cells; no augmentation is counted as measured data",
        "artifacts": {
            "processed_dataset": {
                "path": _project_path(processed_path),
                "bytes": int(processed_path.stat().st_size),
                "sha256": _sha256(processed_path),
            },
            "source_registry": {
                "path": _project_path(registry_path),
                "sha256": _sha256(registry_path),
            },
            "source_audit": {
                "path": _project_path(audit_path),
                "sha256": _sha256(audit_path),
            },
            "raw_input_catalog": {
                "path": _project_path(raw_catalog_path),
                "sha256": _sha256(raw_catalog_path),
            },
            "leakage_audit": {
                "path": _project_path(leakage_path),
                "sha256": _sha256(leakage_path),
            },
        },
    }
    manifest_path = output_dir / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest_path


def build_v11(args: argparse.Namespace) -> dict[str, Path]:
    raw_root = args.raw_root.resolve()
    registry_path = args.source_registry.resolve()
    registry = resolve_raw_registry(json.loads(registry_path.read_text(encoding="utf-8")), raw_root)
    if registry.get("dataset_version") != "V11":
        raise ValueError(f"Expected a V11 registry, got {registry.get('dataset_version')!r}")
    formal_output = DEFAULT_FORMAL_OUTPUT.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else (DEFAULT_SMOKE_OUTPUT.resolve() if args.smoke else formal_output)
    )
    audit_path = (
        args.source_audit.resolve()
        if args.source_audit
        else formal_output / "source_audit" / "source_audit.json"
    )
    source_audit = _verify_fresh_source_audit(raw_root, registry, audit_path)
    processed_path = output_dir / "processed_dataset.pt"
    if processed_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing V11 artifact {processed_path}; choose a new --output-dir"
        )

    source_ids = tuple(str(item["source_id"]) for item in registry["sources"])
    hotspot_sizes = {
        str(item["source_id"]): int(item["hotspot_pool_size"])
        for item in registry["sources"]
    }
    smoke_limit = max(8, int(args.smoke_point_limit)) if args.smoke else 0
    cfg = RawV6Config(
        raw_root=raw_root,
        output_dir=output_dir,
        dataset_version="V11-smoke" if args.smoke else "V11",
        dataset_protocol=(
            "raw_v11_highspatial_8sources_smoke"
            if args.smoke
            else "raw_v11_highspatial_8sources_forecast"
        ),
        expected_source_ids=source_ids,
        require_event_within_observation=True,
        raw_point_limit=smoke_limit,
        field_skeleton_points=(
            min(smoke_limit, int(registry["field_skeleton_points"]))
            if args.smoke
            else int(registry["field_skeleton_points"])
        ),
        hotspot_pool_sizes=hotspot_sizes,
        hard_pool_fraction=float(registry["hard_pool_fraction"]),
        uniform_sampling_weight=0.0,
        hotspot_sampling_weight=0.8,
        hard_sampling_weight=0.2,
        history_minutes=float(registry["history_minutes"]),
        min_physical_coverage=0.95,
        anchor_stride=1,
        horizons_minutes=tuple(float(value) for value in registry["horizons_minutes"]),
        horizon_tolerance_factor=0.50,
        horizon_tolerance_min_minutes=2.0,
        min_eval_origins_per_horizon=5,
        train_fraction=0.70,
        val_fraction=0.15,
        test_fraction=0.15,
        time_bins=8,
        speed_policy="excel_interval_to_rate",
        speed_consistency_mae_max=1.0e-5,
        segment_gap_factor=4.0,
        segment_gap_min_minutes=60.0,
        include_post_event_origins=False,
        random_seed=int(args.seed),
    )
    paths = build(cfg)
    manifest_path = _write_manifest(
        output_dir,
        paths["processed_dataset"],
        registry_path,
        audit_path,
        registry,
        source_audit,
        bool(args.smoke),
    )
    return {
        "processed_dataset": paths["processed_dataset"],
        "dataset_manifest": manifest_path,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--source-registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--source-audit", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-point-limit", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = build_v11(args)
    print(
        json.dumps(
            {
                key: str(value.resolve()) for key, value in paths.items()
            }
            | {"smoke_only": bool(args.smoke)},
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
