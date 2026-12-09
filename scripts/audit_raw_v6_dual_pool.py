"""Fail-fast integrity audit for a raw causal dual-spatial-pool dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def _load(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch < 2.6
        return torch.load(path, map_location="cpu")


def _uniform_skeleton(point_count: int, requested: int) -> np.ndarray:
    count = min(max(1, int(requested)), int(point_count))
    selected = np.unique(np.rint(np.linspace(0, point_count - 1, count)).astype(np.int64))
    if len(selected) < count:
        chosen = set(int(value) for value in selected.tolist())
        for point in range(point_count):
            if len(chosen) >= count:
                break
            chosen.add(int(point))
        selected = np.asarray(sorted(chosen), dtype=np.int64)
    return selected[:count]


def audit(dataset: dict) -> dict[str, object]:
    errors: list[str] = []
    warnings: list[str] = []
    protocol = str(dataset.get("dataset_protocol", ""))
    capabilities = dataset.get("dataset_capabilities", {})
    supported_protocols = {
        "raw_v6_dual_pool_forecast",
        "raw_v7_highspatial_3sources_forecast",
        "raw_v8_highspatial_4sources_forecast",
    }
    if protocol not in supported_protocols and not bool(
        capabilities.get("causal_dual_spatial_pool", False)
    ):
        errors.append(f"unexpected dataset_protocol={protocol!r}")

    config = dataset.get("config", {})
    samples = dataset.get("samples", {})
    cases = dataset.get("cases", [])
    expected_sources = {
        str(value).strip().replace(" ", "_")
        for value in config.get("expected_source_ids", ())
    }
    actual_sources = {str(case.get("source_id", "")) for case in cases}
    if expected_sources and actual_sources != expected_sources:
        errors.append(
            "immutable source set mismatch: "
            f"missing={sorted(expected_sources - actual_sources)}, "
            f"unexpected={sorted(actual_sources - expected_sources)}"
        )
    sample_count = len(samples.get("sample_id", []))
    required_sample_keys = {
        "sample_id",
        "source_index",
        "point_id",
        "start_index",
        "end_index",
        "window_duration_min",
        "is_post_event",
    }
    missing_keys = sorted(required_sample_keys.difference(samples))
    if missing_keys:
        errors.append(f"missing sample keys: {missing_keys}")

    forbidden = {
        "point_displacement_range_quantile",
        "point_speed_p95_quantile",
        "point_mean_coherence_quantile",
        "deformation_intensity",
    }
    present_forbidden = sorted(forbidden.intersection(samples))
    if present_forbidden:
        errors.append(f"non-causal full-series point features present: {present_forbidden}")

    expected_skeleton = int(config.get("field_skeleton_points", 256))
    source_rows: list[dict[str, object]] = []
    for source_index, case in enumerate(cases):
        source_id = str(case.get("source_id", source_index))
        raw = np.asarray(case["raw"])
        features = np.asarray(case["feature_tensor"])
        timestamps = np.asarray(case["timestamps_ns"], dtype=np.int64)
        segments = np.asarray(case["segment_ids"], dtype=np.int64)
        skeleton = np.asarray(case["field_skeleton_point_ids"], dtype=np.int64)
        hotspot = np.asarray(case["causal_hotspot_pool"], dtype=np.int64)
        hard = np.asarray(case["causal_hard_pool"], dtype=np.int64)
        starts = np.asarray(case["causal_pool_history_start_index"], dtype=np.int64)
        time_count, point_count = raw.shape[:2]
        local_errors: list[str] = []

        if raw.ndim != 3 or raw.shape[-1] != 3:
            local_errors.append(f"raw shape must be [T,P,3], got {raw.shape}")
        if features.shape[:2] != raw.shape[:2]:
            local_errors.append(f"feature/raw time-space mismatch: {features.shape} vs {raw.shape}")
        if timestamps.shape != (time_count,) or np.any(np.diff(timestamps) <= 0):
            local_errors.append("timestamps are missing, duplicated, or non-monotonic")
        event_ns = int(case.get("event_time_ns", 0))
        event_within_observation = bool(
            timestamps.shape == (time_count,)
            and time_count > 0
            and int(timestamps[0]) <= event_ns <= int(timestamps[-1])
        )
        if bool(config.get("require_event_within_observation", False)) and not event_within_observation:
            local_errors.append("event time is outside the source observation interval")
        if segments.shape != (time_count,):
            local_errors.append(f"segment_ids shape mismatch: {segments.shape}")
        expected = _uniform_skeleton(point_count, expected_skeleton)
        if not np.array_equal(skeleton, expected):
            local_errors.append("field_skeleton is not the deterministic uniform selection")
        if hotspot.ndim != 2 or hotspot.shape[0] != time_count:
            local_errors.append(f"hotspot shape mismatch: {hotspot.shape}")
        if hard.ndim != 2 or hard.shape[0] != time_count:
            local_errors.append(f"hard stratum shape mismatch: {hard.shape}")
        if hotspot.ndim == 2:
            if np.any((hotspot < 0) | (hotspot >= point_count)):
                local_errors.append("hotspot point id out of range")
            if any(len(np.unique(row)) != len(row) for row in hotspot):
                local_errors.append("duplicate point inside a hotspot row")
        if hard.ndim == 2:
            if np.any((hard < 0) | (hard >= point_count)):
                local_errors.append("hard-stratum point id out of range")
            if any(len(np.unique(row)) != len(row) for row in hard):
                local_errors.append("duplicate point inside a hard-stratum row")
        if hotspot.ndim == 2 and hard.ndim == 2 and hotspot.shape[0] == hard.shape[0]:
            outside = sum(
                int(np.count_nonzero(~np.isin(hard[row], hotspot[row])))
                for row in range(time_count)
            )
            if outside:
                local_errors.append(f"{outside} hard-stratum entries are outside their hotspot pool")
        if starts.shape != (time_count,) or np.any(starts < 0) or np.any(starts > np.arange(time_count)):
            local_errors.append("causal history start is invalid or uses a future row")
        elif segments.shape == (time_count,) and np.any(segments[starts] != segments):
            local_errors.append("causal hotspot history crosses a temporal gap segment")
        if np.nanmin(raw[..., 2]) < -1e-6 or np.nanmax(raw[..., 2]) > 1.0 + 1e-6:
            local_errors.append("coherence is outside [0,1]")

        errors.extend(f"{source_id}: {message}" for message in local_errors)
        source_rows.append(
            {
                "source_id": source_id,
                "time_count": int(time_count),
                "raw_point_count": int(point_count),
                "skeleton_count": int(len(skeleton)),
                "hotspot_count": int(hotspot.shape[1]) if hotspot.ndim == 2 else -1,
                "hard_count": int(hard.shape[1]) if hard.ndim == 2 else -1,
                "event_within_observation_interval": event_within_observation,
                "ok": not local_errors,
            }
        )

    if sample_count:
        duration = np.asarray(samples["window_duration_min"], dtype=np.float64)
        required_duration = float(config.get("history_minutes", 360.0)) * float(
            config.get("min_physical_coverage", 0.95)
        )
        if np.any(duration + 1e-6 < required_duration):
            errors.append(
                f"{int(np.count_nonzero(duration + 1e-6 < required_duration))} windows "
                f"are below required physical coverage {required_duration:g} min"
            )
        if np.any(np.asarray(samples["is_post_event"], dtype=bool)) and not bool(
            config.get("include_post_event_origins", False)
        ):
            errors.append("post-event origins are present although the configuration forbids them")
        source_index = np.asarray(samples["source_index"], dtype=np.int64)
        point_id = np.asarray(samples["point_id"], dtype=np.int64)
        for index, case in enumerate(cases):
            local = point_id[source_index == index]
            skeleton = np.asarray(case["field_skeleton_point_ids"], dtype=np.int64)
            if len(local) and not np.all(np.isin(local, skeleton)):
                errors.append(f"{case['source_id']}: stored evaluation manifest contains non-skeleton points")

    splits = dataset.get("splits", {})
    for experiment, partition in splits.items():
        sets = {
            name: set(np.asarray(partition.get(name, []), dtype=np.int64).tolist())
            for name in ("train", "val", "test")
        }
        if sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"]:
            errors.append(f"{experiment}: sample-index overlap between train/val/test")

    if "joint_all_sources" in splits and sample_count:
        spatial = splits["joint_all_sources"]
        sources = np.asarray(samples["source_index"], dtype=np.int64)
        points = np.asarray(samples["point_id"], dtype=np.int64)
        for source in np.unique(sources):
            point_sets = {}
            for name in ("train", "val", "test"):
                indices = np.asarray(spatial[name], dtype=np.int64)
                point_sets[name] = set(points[indices][sources[indices] == source].tolist())
            if (
                point_sets["train"] & point_sets["val"]
                or point_sets["train"] & point_sets["test"]
                or point_sets["val"] & point_sets["test"]
            ):
                errors.append(f"spatial split source={source}: point-id leakage")

    if "joint_all_sources_walk_forward" in splits and sample_count:
        walk = splits["joint_all_sources_walk_forward"]
        sources = np.asarray(samples["source_index"], dtype=np.int64)
        origins = np.asarray(samples["end_index"], dtype=np.int64)
        for source in np.unique(sources):
            row_sets = {}
            for name in ("train", "val", "test"):
                indices = np.asarray(walk[name], dtype=np.int64)
                row_sets[name] = np.unique(origins[indices][sources[indices] == source])
            if not all(len(values) for values in row_sets.values()):
                errors.append(f"walk-forward source={source}: empty partition")
                continue
            if not (row_sets["train"].max() < row_sets["val"].min() < row_sets["test"].min()):
                errors.append(f"walk-forward source={source}: partitions are not chronologically ordered")

    duration_audit = dataset.get("walk_forward_duration_audit", [])
    min_eval_origins = int(config.get("min_eval_origins_per_horizon", 1))
    for row in duration_audit:
        if row.get("split") not in {"val", "test"}:
            continue
        for horizon in config.get("horizons_minutes", (20.0, 60.0, 120.0)):
            key = f"valid_origins_{float(horizon):g}min"
            available = int(row.get(key, 0))
            if available < min_eval_origins:
                errors.append(
                    f"{row.get('source_id')} {row.get('split')}: only {available} valid "
                    f"{horizon:g}-min origins; require {min_eval_origins}"
                )

    dynamic = dataset.get("dynamic_point_sampling") or dataset.get(
        "v6_dynamic_point_sampling", {}
    )
    weights = np.asarray(
        [
            dynamic.get("uniform_weight", np.nan),
            dynamic.get("hotspot_weight", np.nan),
            dynamic.get("hard_weight", np.nan),
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(weights)) or np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
        errors.append(f"invalid dynamic point weights: {weights.tolist()}")
    if len(weights) == 3 and weights[0] > 0:
        warnings.append(
            "uniform skeleton has non-zero training weight; this is an ablation, "
            "not the strict dual-pool protocol"
        )

    return {
        "ok": not errors,
        "dataset_protocol": protocol,
        "sample_count": int(sample_count),
        "sources": source_rows,
        "dynamic_point_weights": weights.tolist(),
        "errors": errors,
        "warnings": warnings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=Path("data/processed/raw_v6_dual_pool_3sources/processed_dataset.pt"),
    )
    args = parser.parse_args()
    report = audit(_load(args.dataset_path))
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not bool(report["ok"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
