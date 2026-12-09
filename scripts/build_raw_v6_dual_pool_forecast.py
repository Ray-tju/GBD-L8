"""Build a leakage-safe raw dual-spatial-pool forecast dataset.

Each dataset stores every complete native radar field once.  A deterministic uniform
``field_skeleton`` supplies representative point-window manifests, while a
per-origin ``hotspot_pool`` is recomputed from that origin's causal history
only.  The training sampler can therefore draw hotspot points dynamically
without expanding every hotspot into repeated stored windows.

The historical CLI still defaults to the V6 protocol.  New dataset revisions
must provide an explicit protocol/version and, preferably, an exact expected
source list so adding a raw directory cannot silently change an old dataset.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_robust_dataset_v2 import (  # noqa: E402
    CHANNELS,
    DEFAULT_BINARY_HORIZONS,
    STAGES,
    RobustDatasetConfig,
    _catalog_rows,
    _class_balance_rows,
    _coherence_rows,
    _fit_normalization,
    _make_windows,
    _split_manifest_rows,
    _write_csv,
)
from scripts.build_raw_v4trainable_forecast import (  # noqa: E402
    _auxiliary_channel_diagnostics,
    _drop_trailing_empty_spatial_columns,
    _indices_from_assignments,
    _leakage_audit,
    _make_trainable_splits,
    _native_cadence_minutes,
    _prepare_speed_channel,
    _read_channel_xlsx,
    _read_event_time,
    _segment_aware_feature_tensor,
    _segment_ids_from_timestamps,
    _source_splits_by_row,
    _split_summary_rows,
    _temporal_segment_audit,
    _validate_channel_alignment,
)
from scripts.raw_site_registry import legacy_source_id as _normal_source_id  # noqa: E402


@dataclass
class RawV6Config:
    raw_root: Path
    output_dir: Path
    dataset_version: str = "V6"
    dataset_protocol: str = "raw_v6_dual_pool_forecast"
    include_source_ids: tuple[str, ...] = ()
    expected_source_ids: tuple[str, ...] = ()
    require_event_within_observation: bool = False
    # A positive limit is permitted only for explicitly named smoke datasets.
    # It deterministically subsamples real columns and records their original
    # ids; it must never be used for a formal dataset build.
    raw_point_limit: int = 0
    field_skeleton_points: int = 256
    hotspot_pool_sizes: dict[str, int] = field(
        default_factory=lambda: {
            _normal_source_id("DWQ"): 1024,
            _normal_source_id("JB"): 512,
            _normal_source_id("QK"): 928,
        }
    )
    hard_pool_fraction: float = 0.20
    # The skeleton is a field-summary/evaluation support, not a third
    # point-training pool.  Training draws from the causal hotspot pool, with
    # an explicit hard stratum that is a subset of that same pool.
    uniform_sampling_weight: float = 0.00
    hotspot_sampling_weight: float = 0.80
    hard_sampling_weight: float = 0.20
    history_minutes: float = 360.0
    min_physical_coverage: float = 0.95
    anchor_stride: int = 1
    horizons_minutes: tuple[float, ...] = (20.0, 60.0, 120.0)
    horizon_tolerance_factor: float = 0.50
    horizon_tolerance_min_minutes: float = 2.0
    min_eval_origins_per_horizon: int = 5
    train_fraction: float = 0.70
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    time_bins: int = 8
    speed_policy: str = "excel_interval_to_rate"
    speed_consistency_mae_max: float = 1.0e-5
    segment_gap_factor: float = 4.0
    segment_gap_min_minutes: float = 60.0
    include_post_event_origins: bool = False
    random_seed: int = 42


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


def _rank01(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    out = np.full(values.shape, 0.5, dtype=np.float32)
    finite = np.isfinite(values)
    if finite.sum() <= 1:
        return out
    order = np.argsort(values[finite], kind="mergesort")
    ranked = np.empty(int(finite.sum()), dtype=np.float64)
    ranked[order] = np.linspace(0.0, 1.0, int(finite.sum()))
    out[finite] = ranked.astype(np.float32)
    return out


def _history_start(
    timestamps_ns: np.ndarray,
    segment_ids: np.ndarray,
    end: int,
    history_minutes: float,
) -> int:
    desired = int(timestamps_ns[end]) - int(round(float(history_minutes) * 60e9))
    start = int(np.searchsorted(timestamps_ns, desired, side="left"))
    segment = int(segment_ids[end])
    segment_rows = np.flatnonzero(np.asarray(segment_ids) == segment)
    segment_start = int(segment_rows[0]) if len(segment_rows) else 0
    return max(start, segment_start)


def _causal_pool_arrays(
    raw: np.ndarray,
    timestamps_ns: np.ndarray,
    segment_ids: np.ndarray,
    history_minutes: float,
    hotspot_count: int,
    hard_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, object]]]:
    time_count, point_count, _ = raw.shape
    hotspot_count = min(max(1, int(hotspot_count)), point_count)
    hard_count = min(hotspot_count, max(1, int(round(hotspot_count * float(hard_fraction)))))
    hotspot = np.full((time_count, hotspot_count), -1, dtype=np.int32)
    hard = np.full((time_count, hard_count), -1, dtype=np.int32)
    starts = np.zeros(time_count, dtype=np.int32)
    audit_rows: list[dict[str, object]] = []
    for end in range(time_count):
        start = _history_start(timestamps_ns, segment_ids, end, history_minutes)
        starts[end] = int(start)
        history = np.asarray(raw[start : end + 1], dtype=np.float32)
        displacement = history[..., 0]
        speed = history[..., 1]
        coherence = np.clip(history[..., 2], 0.0, 1.0)
        displacement_activity = np.abs(displacement[-1] - displacement[0])
        if len(history) > 1:
            duration = max((int(timestamps_ns[end]) - int(timestamps_ns[start])) / 60e9, 1e-6)
            displacement_slope = displacement_activity / float(duration)
        else:
            displacement_slope = np.zeros(point_count, dtype=np.float32)
        speed_p95 = np.nanpercentile(np.abs(speed), 95, axis=0)
        median_coherence = np.nanmedian(coherence, axis=0)
        low_coherence = 1.0 - median_coherence
        valid = (
            np.isfinite(displacement_activity)
            & np.isfinite(displacement_slope)
            & np.isfinite(speed_p95)
            & np.isfinite(median_coherence)
        )
        score = (
            0.55 * _rank01(displacement_activity)
            + 0.25 * _rank01(speed_p95)
            + 0.15 * _rank01(displacement_slope)
            + 0.05 * _rank01(low_coherence)
        )
        score[~valid] = -np.inf
        ordered = np.argsort(score, kind="mergesort")[::-1]
        selected = ordered[np.isfinite(score[ordered])][:hotspot_count].astype(np.int32)
        if len(selected) < hotspot_count:
            fallback = np.setdiff1d(np.arange(point_count, dtype=np.int32), selected, assume_unique=False)
            selected = np.concatenate([selected, fallback[: hotspot_count - len(selected)]])
        hotspot[end] = selected[:hotspot_count]

        # Keep a genuine dual-pool design: the hard stratum must be contained
        # in the causal hotspot pool instead of silently creating a third
        # all-field point pool.
        hotspot_coherence = median_coherence[selected]
        hard_order = np.argsort(hotspot_coherence, kind="mergesort")
        hard_selected = selected[
            hard_order[np.isfinite(hotspot_coherence[hard_order])][:hard_count]
        ].astype(np.int32)
        if len(hard_selected) < hard_count:
            hard_selected = selected[:hard_count]
        hard[end] = hard_selected[:hard_count]
        audit_rows.append(
            {
                "end_index": int(end),
                "history_start_index": int(start),
                "history_rows": int(end - start + 1),
                "history_duration_minutes": float(
                    (int(timestamps_ns[end]) - int(timestamps_ns[start])) / 60e9
                ),
                "hotspot_pool_size": int(hotspot_count),
                "hard_pool_size": int(hard_count),
                "future_rows_used": 0,
            }
        )
    return hotspot, hard, starts, audit_rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_boundary_timestamp_intersection(
    displacement: np.ndarray,
    displacement_timestamps: np.ndarray,
    speed: np.ndarray,
    speed_timestamps: np.ndarray | None,
    coherence: np.ndarray,
    coherence_timestamps: np.ndarray | None,
    speed_has_time: bool,
    coherence_has_time: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    dict[str, object],
]:
    """Align only a strictly safe boundary-only timestamp discrepancy.

    A three-channel forecast target is valid only when displacement, speed and
    coherence refer to precisely the same acquisition.  We therefore allow a
    reconciliation only if every timestamped channel shares one contiguous
    common timestamp block.  Any internal missing row, reordering, duplicate,
    or timestamp-free mismatch remains a hard error in the existing alignment
    validator below.
    """
    base = np.asarray(displacement_timestamps, dtype=np.int64)
    report: dict[str, object] = {
        "mode": "strict_exact",
        "common_time_count": int(len(base)),
        "dropped_rows": {"displacement": 0, "speed": 0, "coherence": 0},
        "boundary_only": True,
    }
    if not (speed_has_time and coherence_has_time):
        report["mode"] = "strict_non_timestamped_channel"
        return displacement, base, speed, coherence, speed_timestamps, coherence_timestamps, report

    time_arrays = {
        "displacement": base,
        "speed": np.asarray(speed_timestamps, dtype=np.int64),
        "coherence": np.asarray(coherence_timestamps, dtype=np.int64),
    }
    value_arrays = {
        "displacement": displacement,
        "speed": speed,
        "coherence": coherence,
    }
    for name, timestamps in time_arrays.items():
        if len(timestamps) != int(value_arrays[name].shape[0]):
            raise ValueError(
                f"{name} values/timestamps have incompatible rows: "
                f"{value_arrays[name].shape[0]} vs {len(timestamps)}"
            )
        if len(timestamps) < 2 or np.any(np.diff(timestamps) <= 0):
            raise ValueError(f"{name} timestamps are duplicated or non-monotonic; refuse alignment")
    common = np.intersect1d(
        np.intersect1d(time_arrays["displacement"], time_arrays["speed"]),
        time_arrays["coherence"],
    ).astype(np.int64)
    if len(common) < 2:
        raise ValueError("No sufficient common timestamps across displacement/speed/coherence")

    selected_rows: dict[str, np.ndarray] = {}
    for name, timestamps in time_arrays.items():
        positions = np.searchsorted(timestamps, common).astype(np.int64)
        if np.any(positions >= len(timestamps)) or not np.array_equal(timestamps[positions], common):
            raise ValueError(f"{name} cannot be exactly indexed by common timestamps")
        # A safe reconciliation may remove a prefix and/or suffix, but never
        # fill an internal gap or join two disjoint observation intervals.
        if np.any(np.diff(positions) != 1):
            raise ValueError(
                f"{name} has an internal timestamp gap relative to other channels; refuse alignment"
            )
        selected_rows[name] = positions
        report["dropped_rows"][name] = int(len(timestamps) - len(positions))
    if all(int(count) == 0 for count in report["dropped_rows"].values()):
        return displacement, base, speed, coherence, base, base, report

    report["mode"] = "safe_common_boundary_intersection"
    report["common_time_count"] = int(len(common))
    return (
        displacement[selected_rows["displacement"]],
        common,
        speed[selected_rows["speed"]],
        coherence[selected_rows["coherence"]],
        common,
        common,
        report,
    )


def _load_cases(cfg: RawV6Config) -> tuple[list[dict], list[dict], list[dict]]:
    cases: list[dict] = []
    raw_catalog: list[dict] = []
    pool_audit: list[dict] = []
    source_dirs = sorted(
        (path for path in cfg.raw_root.iterdir() if path.is_dir()),
        key=lambda path: _normal_source_id(path.name),
    )
    if not source_dirs:
        raise FileNotFoundError(f"No complete raw source directory below {cfg.raw_root}")
    if cfg.include_source_ids:
        included = {_normal_source_id(value) for value in cfg.include_source_ids}
        available = {_normal_source_id(path.name) for path in source_dirs}
        missing_included = sorted(included.difference(available))
        if missing_included:
            raise ValueError(f"Requested raw sources are missing: {missing_included}")
        source_dirs = [
            path for path in source_dirs if _normal_source_id(path.name) in included
        ]
    actual = {_normal_source_id(path.name) for path in source_dirs}
    if len(actual) != len(source_dirs):
        raise ValueError("Multiple raw folders resolve to the same source identifier")
    if cfg.expected_source_ids:
        expected = {_normal_source_id(value) for value in cfg.expected_source_ids}
        if actual != expected:
            missing = sorted(expected.difference(actual))
            unexpected = sorted(actual.difference(expected))
            raise ValueError(
                "Raw source set does not match the immutable dataset specification: "
                f"missing={missing}, unexpected={unexpected}"
            )
    for case_index, directory in enumerate(source_dirs):
        required = [
            directory / "displacement_curve.xlsx",
            directory / "speed_curve.xlsx",
            directory / "coherence.xlsx",
            directory / "Landslide_time.txt",
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Incomplete raw source {directory}: {missing}")
        displacement, timestamps, displacement_has_time = _read_channel_xlsx(required[0])
        if timestamps is None:
            raise ValueError(f"Displacement must contain timestamps: {directory}")
        speed, speed_timestamps, speed_has_time = _read_channel_xlsx(required[1], timestamps)
        coherence, coherence_timestamps, coherence_has_time = _read_channel_xlsx(required[2], timestamps)
        timestamps = np.asarray(timestamps, dtype=np.int64)
        (
            displacement,
            timestamps,
            speed,
            coherence,
            speed_timestamps,
            coherence_timestamps,
            timestamp_reconciliation,
        ) = _safe_boundary_timestamp_intersection(
            displacement,
            timestamps,
            speed,
            speed_timestamps,
            coherence,
            coherence_timestamps,
            bool(speed_has_time),
            bool(coherence_has_time),
        )
        speed, speed_alignment = _validate_channel_alignment(
            speed,
            speed_timestamps if speed_has_time else None,
            timestamps,
            "speed",
        )
        coherence, coherence_alignment = _validate_channel_alignment(
            coherence,
            coherence_timestamps if coherence_has_time else None,
            timestamps,
            "coherence",
        )
        speed_alignment["timestamp_reconciliation"] = timestamp_reconciliation
        coherence_alignment["timestamp_reconciliation"] = timestamp_reconciliation
        displacement, displacement_tail = _drop_trailing_empty_spatial_columns(displacement, "displacement")
        speed, speed_tail = _drop_trailing_empty_spatial_columns(speed, "speed")
        coherence, coherence_tail = _drop_trailing_empty_spatial_columns(coherence, "coherence")
        if not (displacement.shape == speed.shape == coherence.shape):
            raise ValueError(
                f"Strict channel shape mismatch for {directory.name}: "
                f"{displacement.shape}, {speed.shape}, {coherence.shape}"
            )
        original_point_count = int(displacement.shape[1])
        stored_original_point_ids = np.arange(original_point_count, dtype=np.int64)
        if int(cfg.raw_point_limit) > 0 and original_point_count > int(cfg.raw_point_limit):
            stored_original_point_ids = _uniform_skeleton(
                original_point_count, int(cfg.raw_point_limit)
            )
            displacement = displacement[:, stored_original_point_ids]
            speed = speed[:, stored_original_point_ids]
            coherence = coherence[:, stored_original_point_ids]
        speed_rate, speed_diagnostics = _prepare_speed_channel(
            displacement,
            speed,
            timestamps,
            cfg.speed_policy,
        )
        consistency = float(speed_diagnostics["speed_excel_rate_vs_displacement_rate_median_abs_diff"])
        if not np.isfinite(consistency) or consistency > float(cfg.speed_consistency_mae_max):
            raise ValueError(
                f"Speed/displacement consistency failed for {directory.name}: {consistency}"
            )
        raw_full = np.stack(
            [displacement, speed_rate, np.clip(coherence, 0.0, 1.0)], axis=-1
        ).astype(np.float32)
        source_id = _normal_source_id(directory.name)
        cadence = _native_cadence_minutes(timestamps)
        segment_ids, segment_diagnostics = _segment_ids_from_timestamps(
            timestamps,
            cadence,
            cfg.segment_gap_factor,
            cfg.segment_gap_min_minutes,
        )
        event_ns = int(_read_event_time(required[3]))
        event_within_observation = bool(
            int(timestamps[0]) <= event_ns <= int(timestamps[-1])
        )
        if cfg.require_event_within_observation and not event_within_observation:
            raise ValueError(
                f"Event time for {directory.name} is outside its observation interval: "
                f"event={np.asarray(event_ns, dtype='datetime64[ns]')}, "
                f"observed=[{np.asarray(timestamps[0], dtype='datetime64[ns]')}, "
                f"{np.asarray(timestamps[-1], dtype='datetime64[ns]')}]. "
                "Correct the source event file or explicitly build a different dataset revision; "
                "do not clip the event label silently."
            )
        event_index = int(np.clip(np.searchsorted(timestamps, event_ns), 0, len(timestamps) - 1))
        skeleton = _uniform_skeleton(raw_full.shape[1], cfg.field_skeleton_points)
        requested_hotspot = int(cfg.hotspot_pool_sizes.get(source_id, min(512, raw_full.shape[1])))
        hotspot, hard, history_starts, local_pool_audit = _causal_pool_arrays(
            raw_full,
            timestamps,
            segment_ids,
            cfg.history_minutes,
            requested_hotspot,
            cfg.hard_pool_fraction,
        )
        for row in local_pool_audit:
            row["source_id"] = source_id
            pool_audit.append(row)
        feature_tensor, feature_names = _segment_aware_feature_tensor(
            raw_full,
            timestamps,
            cadence,
            segment_ids,
        )
        raw_files = {
            "displacement": required[0],
            "speed": required[1],
            "coherence": required[2],
            "event_time": required[3],
        }
        metadata = {
            "source_directory": str(directory.resolve()),
            "resampled": False,
            "resampling_method": "native_timestamp_no_resampling",
            "splits": _source_splits_by_row(
                len(timestamps), cfg.train_fraction, cfg.val_fraction
            ),
            "raw_excel_shapes": {
                "displacement": list(displacement.shape),
                "speed": list(speed.shape),
                "coherence": list(coherence.shape),
                "common_time_count": int(raw_full.shape[0]),
                "common_point_count_before_selection": original_point_count,
                "selected_point_count": int(raw_full.shape[1]),
            },
            "smoke_point_limit": int(cfg.raw_point_limit),
            "stored_original_point_ids": stored_original_point_ids.astype(int).tolist(),
            "time_column_detected": {
                "displacement": bool(displacement_has_time),
                "speed": bool(speed_has_time),
                "coherence": bool(coherence_has_time),
            },
            "trailing_all_nan_spatial_columns_dropped": {
                "displacement": int(displacement_tail),
                "speed": int(speed_tail),
                "coherence": int(coherence_tail),
            },
            "channel_alignment": {
                "speed": speed_alignment,
                "coherence": coherence_alignment,
            },
            "timestamp_reconciliation": timestamp_reconciliation,
            "temporal_segmentation": segment_diagnostics,
            "speed_policy": cfg.speed_policy,
            "speed_diagnostics": speed_diagnostics,
            "dual_spatial_pool": {
                "enabled": True,
                "full_field_stored_once": True,
                "field_skeleton_strategy": "uniform_original_column_index",
                "field_skeleton_count": int(len(skeleton)),
                "hotspot_pool_size": int(hotspot.shape[1]),
                "hard_pool_size": int(hard.shape[1]),
                "hotspot_statistics_scope": "causal_history_window_only",
                "hard_pool_role": "low_coherence_stratum_within_causal_hotspot_pool",
                "global_field_statistics_scope": (
                    f"uniform_{len(skeleton)}_point_skeleton_current_rows_only"
                ),
                "local_spatial_graph_default_enabled": False,
            },
            # Backwards-compatible alias consumed by older V6/V7 utilities.
            "v6_dual_pool": {
                "enabled": True,
                "full_field_stored_once": True,
                "field_skeleton_strategy": "uniform_original_column_index",
                "field_skeleton_count": int(len(skeleton)),
                "hotspot_pool_size": int(hotspot.shape[1]),
                "hard_pool_size": int(hard.shape[1]),
                "hotspot_statistics_scope": "causal_history_window_only",
                "hard_pool_role": "low_coherence_stratum_within_causal_hotspot_pool",
                "global_field_statistics_scope": (
                    f"uniform_{len(skeleton)}_point_skeleton_current_rows_only"
                ),
                "local_spatial_graph_default_enabled": False,
            },
            "event_label": {
                "raw_event_time": str(np.asarray(event_ns, dtype="datetime64[ns]")),
                "observation_start": str(
                    np.asarray(timestamps[0], dtype="datetime64[ns]")
                ),
                "observation_end": str(
                    np.asarray(timestamps[-1], dtype="datetime64[ns]")
                ),
                "within_observation_interval": event_within_observation,
                "range_validation_required": bool(cfg.require_event_within_observation),
            },
            "raw_sha256": {name: _sha256(path) for name, path in raw_files.items()},
        }
        cases.append(
            {
                "case_index": int(case_index),
                "source_id": source_id,
                "site_id": source_id,
                "event_id": f"{source_id}_event_001",
                "directory": str(directory.resolve()),
                "base": {"event_index": event_index, "cadence_minutes": cadence},
                "metadata": metadata,
                "raw": raw_full,
                "timestamps_ns": timestamps,
                "event_time_ns": event_ns,
                "event_time": str(np.asarray(event_ns, dtype="datetime64[ns]")),
                "segment_ids": segment_ids.astype(np.int16),
                "native_cadence_min": float(cadence),
                "feature_tensor": feature_tensor.astype(np.float32),
                "feature_names": feature_names,
                "stored_original_point_ids": stored_original_point_ids.astype(np.int64),
                "field_skeleton_point_ids": skeleton.astype(np.int64),
                "causal_hotspot_pool": hotspot.astype(np.int32),
                "causal_hard_pool": hard.astype(np.int32),
                "causal_pool_history_start_index": history_starts.astype(np.int32),
            }
        )
        raw_catalog.append(
            {
                "source_id": source_id,
                "time_count": int(raw_full.shape[0]),
                "raw_point_count": int(raw_full.shape[1]),
                "original_raw_point_count": original_point_count,
                "field_skeleton_count": int(len(skeleton)),
                "hotspot_pool_size": int(hotspot.shape[1]),
                "hard_pool_size": int(hard.shape[1]),
                "native_cadence_min": float(cadence),
                "event_time": str(np.asarray(event_ns, dtype="datetime64[ns]")),
                "event_index": int(event_index),
                "event_within_observation_interval": event_within_observation,
                "segment_count": int(segment_diagnostics["segment_count"]),
                "speed_consistency_median_abs_diff": consistency,
                "timestamp_reconciliation_mode": str(timestamp_reconciliation["mode"]),
                "timestamp_dropped_rows_displacement": int(
                    timestamp_reconciliation["dropped_rows"]["displacement"]
                ),
                "timestamp_dropped_rows_speed": int(
                    timestamp_reconciliation["dropped_rows"]["speed"]
                ),
                "timestamp_dropped_rows_coherence": int(
                    timestamp_reconciliation["dropped_rows"]["coherence"]
                ),
                "missing_fraction": float(np.mean(~np.isfinite(raw_full))),
            }
        )
    reference = list(cases[0]["feature_names"])
    if any(list(case["feature_names"]) != reference for case in cases):
        raise ValueError("V6 full-field feature names differ between sources")
    return cases, raw_catalog, pool_audit


def _skeleton_cases(cases: list[dict]) -> list[dict]:
    result: list[dict] = []
    for case in cases:
        point_ids = np.asarray(case["field_skeleton_point_ids"], dtype=np.int64)
        local = dict(case)
        local["raw"] = np.asarray(case["raw"])[:, point_ids]
        local["feature_tensor"] = np.asarray(case["feature_tensor"])[:, point_ids]
        local["selected_original_point_id"] = point_ids
        result.append(local)
    return result


def _map_skeleton_point_ids(
    samples: dict[str, np.ndarray],
    manifest_rows: list[dict],
    cases: list[dict],
) -> None:
    source_index = np.asarray(samples["source_index"], dtype=np.int64)
    local_point = np.asarray(samples["point_id"], dtype=np.int64).copy()
    mapped = np.empty_like(local_point)
    for index, case in enumerate(cases):
        mask = source_index == int(index)
        skeleton = np.asarray(case["field_skeleton_point_ids"], dtype=np.int64)
        mapped[mask] = skeleton[local_point[mask]]
    samples["point_id"] = mapped.astype(np.int64)
    for row_index, row in enumerate(manifest_rows):
        row["point_id"] = int(mapped[row_index])


def _filter_samples(
    samples: dict[str, np.ndarray],
    manifest_rows: list[dict],
    keep: np.ndarray,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    keep = np.asarray(keep, dtype=bool)
    size = int(len(samples["sample_id"]))
    filtered: dict[str, np.ndarray] = {}
    for key, value in samples.items():
        array = np.asarray(value)
        filtered[key] = array[keep] if array.ndim >= 1 and len(array) == size else array
    filtered["sample_id"] = np.arange(int(keep.sum()), dtype=np.int64)
    rows = [dict(row) for row, selected in zip(manifest_rows, keep.tolist(), strict=True) if selected]
    for index, row in enumerate(rows):
        row["sample_id"] = int(index)
    return filtered, rows


def _add_causal_sample_fields(
    samples: dict[str, np.ndarray], dataset_version: str = "V6"
) -> None:
    count = len(samples["sample_id"])
    missing = np.asarray(samples.get("missing_ratio", np.zeros(count)), dtype=np.float32)
    low_coherence = np.asarray(samples.get("low_coherence_ratio", np.zeros(count)), dtype=np.float32)
    mean_coherence = np.asarray(samples.get("mean_coherence", np.ones(count)), dtype=np.float32)
    max_gap = np.asarray(samples.get("max_gap_minutes", np.zeros(count)), dtype=np.float32)
    cadence = np.maximum(
        np.asarray(samples.get("native_cadence_min", np.ones(count)), dtype=np.float32), 1e-6
    )
    quality = np.clip(
        mean_coherence * (1.0 - missing) * (1.0 - 0.5 * low_coherence), 0.0, 1.0
    ).astype(np.float32)
    samples["quality_score"] = quality
    samples["quality_flag"] = np.where(
        (missing > 0.50) | (mean_coherence < 0.05),
        "reject",
        np.where((missing > 0.20) | (mean_coherence < 0.30), "suspect", "good"),
    ).astype(object)
    samples["quality_reject"] = samples["quality_flag"] == "reject"
    samples["quality_suspect"] = samples["quality_flag"] == "suspect"
    samples["max_gap_ratio_clipped"] = np.clip(max_gap / cadence, 0.0, 8.0).astype(np.float32)
    version_slug = str(dataset_version).strip().lower().replace(" ", "_") or "v6"
    samples["domain_role"] = np.asarray(
        [f"raw_{version_slug}_dual_pool_causal_forecast_window"] * count, dtype=object
    )
    samples["normalization_id"] = np.asarray(
        [f"raw_{version_slug}_train_only_no_full_series_point_statistics"] * count,
        dtype=object,
    )


def _write_csv_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _dual_pool_integrity_audit(cases: list[dict]) -> tuple[list[dict[str, object]], bool]:
    """Validate the stored geometry and the hard-within-hotspot invariant."""
    rows: list[dict[str, object]] = []
    all_ok = True
    for case in cases:
        raw = np.asarray(case["raw"])
        features = np.asarray(case["feature_tensor"])
        skeleton = np.asarray(case["field_skeleton_point_ids"], dtype=np.int64)
        hotspot = np.asarray(case["causal_hotspot_pool"], dtype=np.int64)
        hard = np.asarray(case["causal_hard_pool"], dtype=np.int64)
        starts = np.asarray(case["causal_pool_history_start_index"], dtype=np.int64)
        segments = np.asarray(case["segment_ids"], dtype=np.int64)
        time_count, point_count = raw.shape[:2]

        skeleton_valid = bool(
            skeleton.ndim == 1
            and len(skeleton) == len(np.unique(skeleton))
            and np.all((0 <= skeleton) & (skeleton < point_count))
        )
        hotspot_shape_valid = bool(hotspot.ndim == 2 and hotspot.shape[0] == time_count)
        hard_shape_valid = bool(hard.ndim == 2 and hard.shape[0] == time_count)
        hotspot_range_valid = bool(
            hotspot_shape_valid and np.all((0 <= hotspot) & (hotspot < point_count))
        )
        hard_range_valid = bool(
            hard_shape_valid and np.all((0 <= hard) & (hard < point_count))
        )
        hotspot_unique_rows = bool(
            hotspot_shape_valid
            and all(len(np.unique(values)) == len(values) for values in hotspot)
        )
        hard_unique_rows = bool(
            hard_shape_valid and all(len(np.unique(values)) == len(values) for values in hard)
        )
        hard_outside_hotspot = (
            int(
                sum(
                    np.count_nonzero(~np.isin(hard[row_index], hotspot[row_index]))
                    for row_index in range(time_count)
                )
            )
            if hotspot_shape_valid and hard_shape_valid
            else -1
        )
        start_valid = bool(
            starts.shape == (time_count,)
            and np.all(starts >= 0)
            and np.all(starts <= np.arange(time_count))
        )
        segment_crossings = (
            int(np.count_nonzero(segments[starts] != segments[np.arange(time_count)]))
            if start_valid and segments.shape == (time_count,)
            else -1
        )
        feature_alignment = bool(features.shape[:2] == raw.shape[:2])
        case_ok = bool(
            skeleton_valid
            and hotspot_range_valid
            and hard_range_valid
            and hotspot_unique_rows
            and hard_unique_rows
            and hard_outside_hotspot == 0
            and start_valid
            and segment_crossings == 0
            and feature_alignment
        )
        all_ok = bool(all_ok and case_ok)
        rows.append(
            {
                "source_id": str(case["source_id"]),
                "time_count": int(time_count),
                "raw_point_count": int(point_count),
                "feature_count": int(features.shape[-1]),
                "field_skeleton_count": int(len(skeleton)),
                "hotspot_pool_size": int(hotspot.shape[1]) if hotspot_shape_valid else -1,
                "hard_stratum_size": int(hard.shape[1]) if hard_shape_valid else -1,
                "skeleton_unique_and_in_range": skeleton_valid,
                "hotspot_unique_and_in_range": bool(hotspot_range_valid and hotspot_unique_rows),
                "hard_unique_and_in_range": bool(hard_range_valid and hard_unique_rows),
                "hard_points_outside_hotspot": hard_outside_hotspot,
                "history_start_valid": start_valid,
                "history_segment_crossings": segment_crossings,
                "feature_raw_alignment": feature_alignment,
                "ok": case_ok,
            }
        )
    return rows, bool(all_ok)


def _valid_future_origin_count(
    timestamps_ns: np.ndarray,
    partition_rows: np.ndarray,
    horizon_minutes: float,
    tolerance_minutes: float,
) -> int:
    """Count origins whose causal target also lies in the same time partition."""
    rows = np.sort(np.asarray(partition_rows, dtype=np.int64))
    if len(rows) < 2:
        return 0
    row_times = np.asarray(timestamps_ns, dtype=np.int64)[rows]
    count = 0
    for position, origin_ns in enumerate(row_times[:-1]):
        desired_ns = int(origin_ns) + int(round(float(horizon_minutes) * 60.0 * 1e9))
        insertion = int(np.searchsorted(row_times, desired_ns))
        candidates = [
            index
            for index in (insertion - 1, insertion, insertion + 1)
            if position < index < len(row_times)
        ]
        if not candidates:
            continue
        nearest = min(candidates, key=lambda index: abs(int(row_times[index]) - desired_ns))
        error_minutes = abs(int(row_times[nearest]) - desired_ns) / 60e9
        if error_minutes <= float(tolerance_minutes) + 1e-9:
            count += 1
    return int(count)


def _nearest_future_target_row(
    case: dict,
    origin_row: int,
    horizon_minutes: float,
    cfg: RawV6Config,
) -> int:
    timestamps = np.asarray(case["timestamps_ns"], dtype=np.int64)
    if origin_row < 0 or origin_row >= len(timestamps) - 1:
        return -1
    desired = int(timestamps[origin_row]) + int(
        round(float(horizon_minutes) * 60.0 * 1.0e9)
    )
    insertion = int(np.searchsorted(timestamps, desired))
    candidates = [
        row
        for row in (insertion - 1, insertion, insertion + 1)
        if origin_row < row < len(timestamps)
    ]
    if not candidates:
        return -1
    target = min(candidates, key=lambda row: abs(int(timestamps[row]) - desired))
    tolerance = max(
        float(cfg.horizon_tolerance_min_minutes),
        float(cfg.horizon_tolerance_factor) * float(case["native_cadence_min"]),
    )
    error = abs(int(timestamps[target]) - desired) / 60.0e9
    if error > tolerance + 1.0e-9:
        return -1
    segments = np.asarray(case["segment_ids"], dtype=np.int64)
    if int(segments[target]) != int(segments[origin_row]):
        return -1
    return int(target)


def _formal_protocol_split_audit(
    cases: list[dict],
    samples: dict[str, np.ndarray],
    splits: dict[str, dict[str, np.ndarray]],
    cfg: RawV6Config,
) -> tuple[
    dict[str, object],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    """Audit the two formal protocols at sample, time, point and target levels."""

    protocol_specs = {
        "spatial_dense": {
            "split_key": "joint_all_sources",
            "disjoint_axis": "point",
            "calendar_overlap_expected": True,
        },
        "joint_all_sources_walk_forward": {
            "split_key": "joint_all_sources_walk_forward",
            "disjoint_axis": "time",
            "calendar_overlap_expected": False,
        },
    }
    source_index = np.asarray(samples["source_index"], dtype=np.int64)
    point_id = np.asarray(samples["point_id"], dtype=np.int64)
    start_index = np.asarray(samples["start_index"], dtype=np.int64)
    end_index = np.asarray(samples["end_index"], dtype=np.int64)
    sample_id = np.asarray(samples["sample_id"], dtype=np.int64)
    split_names = ("train", "val", "test")
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))

    report: dict[str, object] = {"ok": True, "protocols": {}}
    source_rows: list[dict[str, object]] = []
    time_rows: list[dict[str, object]] = []
    point_rows: list[dict[str, object]] = []
    target_rows: list[dict[str, object]] = []

    for protocol, spec in protocol_specs.items():
        split_key = str(spec["split_key"])
        if split_key not in splits:
            report["protocols"][protocol] = {
                "ok": False,
                "error": f"missing dataset split key {split_key}",
            }
            report["ok"] = False
            continue
        split_dict = splits[split_key]
        sample_sets = {
            split: set(sample_id[np.asarray(split_dict[split], dtype=np.int64)].tolist())
            for split in split_names
        }
        sample_overlap = {
            f"{left}_{right}": len(sample_sets[left] & sample_sets[right])
            for left, right in pairs
        }
        protocol_ok = not any(sample_overlap.values())
        source_reports: list[dict[str, object]] = []

        for source, case in enumerate(cases):
            points_by_split: dict[str, set[int]] = {}
            origins_by_split: dict[str, set[int]] = {}
            target_sets_by_split: dict[str, set[int]] = {}
            source_split_rows: list[dict[str, object]] = []
            for split in split_names:
                indices = np.asarray(split_dict[split], dtype=np.int64)
                local = indices[source_index[indices] == int(source)]
                local_points, local_point_counts = np.unique(
                    point_id[local], return_counts=True
                )
                local_origins, local_origin_counts = np.unique(
                    end_index[local], return_counts=True
                )
                points_by_split[split] = set(local_points.astype(int).tolist())
                origins_by_split[split] = set(local_origins.astype(int).tolist())
                target_sets_by_split[split] = set()
                timestamps = np.asarray(case["timestamps_ns"], dtype=np.int64)

                for point, count in zip(
                    local_points.astype(int).tolist(),
                    local_point_counts.astype(int).tolist(),
                    strict=True,
                ):
                    point_rows.append(
                        {
                            "protocol": protocol,
                            "source_id": str(case["source_id"]),
                            "split": split,
                            "point_id": point,
                            "sample_count": count,
                        }
                    )
                for origin, count in zip(
                    local_origins.astype(int).tolist(),
                    local_origin_counts.astype(int).tolist(),
                    strict=True,
                ):
                    time_rows.append(
                        {
                            "protocol": protocol,
                            "source_id": str(case["source_id"]),
                            "split": split,
                            "origin_row": origin,
                            "origin_time": str(
                                np.asarray(timestamps[origin], dtype="datetime64[ns]")
                            ),
                            "sample_count": count,
                        }
                    )

                source_row: dict[str, object] = {
                    "protocol": protocol,
                    "dataset_split_key": split_key,
                    "source_id": str(case["source_id"]),
                    "split": split,
                    "sample_count": int(len(local)),
                    "unique_point_count": int(len(local_points)),
                    "unique_origin_count": int(len(local_origins)),
                    "origin_row_min": int(local_origins.min()) if len(local_origins) else -1,
                    "origin_row_max": int(local_origins.max()) if len(local_origins) else -1,
                    "origin_time_min": (
                        str(np.asarray(timestamps[int(local_origins.min())], dtype="datetime64[ns]"))
                        if len(local_origins)
                        else ""
                    ),
                    "origin_time_max": (
                        str(np.asarray(timestamps[int(local_origins.max())], dtype="datetime64[ns]"))
                        if len(local_origins)
                        else ""
                    ),
                }

                allowed_origins = origins_by_split[split]
                for horizon in cfg.horizons_minutes:
                    valid_origins: set[int] = set()
                    masked_boundary_candidates = 0
                    causal_violations = 0
                    for origin in sorted(allowed_origins):
                        target = _nearest_future_target_row(
                            case, origin, float(horizon), cfg
                        )
                        if target < 0:
                            continue
                        if target <= origin:
                            causal_violations += 1
                            continue
                        if target not in allowed_origins:
                            masked_boundary_candidates += 1
                            continue
                        valid_origins.add(int(origin))
                        target_sets_by_split[split].add(int(target))
                    horizon_key = f"{float(horizon):g}min"
                    source_row[f"valid_target_origins_{horizon_key}"] = int(
                        len(valid_origins)
                    )
                    source_row[f"masked_cross_boundary_origins_{horizon_key}"] = int(
                        masked_boundary_candidates
                    )
                    source_row[f"causal_violations_{horizon_key}"] = int(
                        causal_violations
                    )
                    target_rows.append(
                        {
                            "protocol": protocol,
                            "source_id": str(case["source_id"]),
                            "split": split,
                            "horizon_minutes": float(horizon),
                            "valid_origin_count": int(len(valid_origins)),
                            "masked_cross_boundary_origin_count": int(
                                masked_boundary_candidates
                            ),
                            "causal_violation_count": int(causal_violations),
                        }
                    )
                    if causal_violations:
                        protocol_ok = False
                    if (
                        protocol == "joint_all_sources_walk_forward"
                        and split in {"val", "test"}
                        and len(valid_origins) < int(cfg.min_eval_origins_per_horizon)
                    ):
                        protocol_ok = False
                source_rows.append(source_row)
                source_split_rows.append(source_row)

            point_overlap = {
                f"{left}_{right}": len(points_by_split[left] & points_by_split[right])
                for left, right in pairs
            }
            origin_overlap = {
                f"{left}_{right}": len(origins_by_split[left] & origins_by_split[right])
                for left, right in pairs
            }
            target_overlap = {
                f"{left}_{right}": len(
                    target_sets_by_split[left] & target_sets_by_split[right]
                )
                for left, right in pairs
            }
            chronological = bool(
                origins_by_split["train"]
                and origins_by_split["val"]
                and origins_by_split["test"]
                and max(origins_by_split["train"]) < min(origins_by_split["val"])
                and max(origins_by_split["val"]) < min(origins_by_split["test"])
            )
            if spec["disjoint_axis"] == "point" and any(point_overlap.values()):
                protocol_ok = False
            if spec["disjoint_axis"] == "time" and (
                any(origin_overlap.values())
                or any(target_overlap.values())
                or not chronological
            ):
                protocol_ok = False
            source_reports.append(
                {
                    "source_id": str(case["source_id"]),
                    "point_overlap": point_overlap,
                    "origin_overlap": origin_overlap,
                    "used_target_row_overlap": target_overlap,
                    "strict_chronological_order": chronological,
                    "splits": source_split_rows,
                }
            )

        report["protocols"][protocol] = {
            "ok": bool(protocol_ok),
            "dataset_split_key": split_key,
            "disjoint_axis": spec["disjoint_axis"],
            "calendar_overlap_expected": bool(spec["calendar_overlap_expected"]),
            "sample_id_overlap": sample_overlap,
            "target_row_policy": "exact_origin_rows",
            "normalization_fit": "protocol-specific train split only",
            "global_context_point_support": "protocol-specific train points only",
            "dynamic_sampling_usage": (
                "disabled; fixed point split"
                if protocol == "spatial_dense"
                else "train origins only; each origin pool uses causal history only"
            ),
            "sources": source_reports,
        }
        report["ok"] = bool(report["ok"] and protocol_ok)
    return report, source_rows, time_rows, point_rows, target_rows


def _replace_walk_forward_with_duration_safe_split(
    cases: list[dict],
    samples: dict[str, np.ndarray],
    splits: dict[str, dict[str, np.ndarray]],
    cfg: RawV6Config,
) -> list[dict[str, object]]:
    """Make val/test long enough to evaluate every requested physical horizon.

    A percentage-only split is structurally unsafe for short radar campaigns:
    15% of the eligible origins can cover less than 120 minutes.  We retain the
    requested fractions as lower bounds, then expand validation/test backwards
    until their *actual timestamp span* covers the longest horizon plus the
    source-specific matching tolerance.
    """
    source_index = np.asarray(samples["source_index"], dtype=np.int64)
    end_index = np.asarray(samples["end_index"], dtype=np.int64)
    assignments: dict[int, dict[str, np.ndarray]] = {}
    audit_rows: list[dict[str, object]] = []
    longest_horizon = float(max(cfg.horizons_minutes))

    for source in sorted(np.unique(source_index).astype(np.int64).tolist()):
        case = cases[int(source)]
        timestamps_ns = np.asarray(case["timestamps_ns"], dtype=np.int64)
        cadence = float(case["native_cadence_min"])
        tolerance = max(
            float(cfg.horizon_tolerance_min_minutes),
            float(cfg.horizon_tolerance_factor) * cadence,
        )
        required_span = longest_horizon + tolerance
        rows = np.sort(np.unique(end_index[source_index == int(source)]).astype(np.int64))
        if len(rows) < 6:
            raise ValueError(
                f"{case['source_id']}: only {len(rows)} eligible origins; cannot form "
                "duration-safe train/validation/test partitions."
            )

        def span_minutes(selected: np.ndarray) -> float:
            if len(selected) < 2:
                return 0.0
            return float(
                (int(timestamps_ns[int(selected[-1])]) - int(timestamps_ns[int(selected[0])]))
                / 60e9
            )

        requested_test = max(2, int(round(float(cfg.test_fraction) * len(rows))))
        test_count = min(requested_test, len(rows) - 4)
        while test_count < len(rows) - 4 and (
            span_minutes(rows[-test_count:]) < required_span
            or _valid_future_origin_count(
                timestamps_ns, rows[-test_count:], longest_horizon, tolerance
            )
            < int(cfg.min_eval_origins_per_horizon)
        ):
            test_count += 1

        before_test = rows[:-test_count]
        requested_val = max(2, int(round(float(cfg.val_fraction) * len(rows))))
        val_count = min(requested_val, len(before_test) - 2)
        while val_count < len(before_test) - 2 and (
            span_minutes(before_test[-val_count:]) < required_span
            or _valid_future_origin_count(
                timestamps_ns,
                before_test[-val_count:],
                longest_horizon,
                tolerance,
            )
            < int(cfg.min_eval_origins_per_horizon)
        ):
            val_count += 1

        selected = {
            "train": before_test[:-val_count],
            "val": before_test[-val_count:],
            "test": rows[-test_count:],
        }
        if len(selected["train"]) < 2:
            raise ValueError(
                f"{case['source_id']}: duration-safe validation/test leave fewer than two "
                "training origins. Reduce the longest horizon or provide a longer record."
            )

        for split_name in ("val", "test"):
            current_span = span_minutes(selected[split_name])
            if current_span + 1e-9 < required_span:
                raise ValueError(
                    f"{case['source_id']} {split_name}: available span {current_span:.3f} min "
                    f"is below the required {required_span:.3f} min."
                )
        assignments[int(source)] = selected

        for split_name, partition_rows in selected.items():
            row = {
                "source_id": str(case["source_id"]),
                "split": split_name,
                "origin_rows": int(len(partition_rows)),
                "start_row": int(partition_rows[0]),
                "end_row": int(partition_rows[-1]),
                "actual_span_minutes": span_minutes(partition_rows),
                "required_eval_span_minutes": required_span if split_name != "train" else 0.0,
                "native_cadence_minutes": cadence,
                "target_tolerance_minutes": tolerance,
            }
            for horizon in cfg.horizons_minutes:
                row[f"valid_origins_{float(horizon):g}min"] = _valid_future_origin_count(
                    timestamps_ns,
                    partition_rows,
                    float(horizon),
                    tolerance,
                )
            audit_rows.append(row)

    walk_split = _indices_from_assignments(samples, assignments, "end_index")
    splits["joint_all_sources_walk_forward"] = walk_split
    labels = np.full(len(samples["sample_id"]), "ignore", dtype=object)
    for split_name, indices in walk_split.items():
        labels[np.asarray(indices, dtype=np.int64)] = split_name
    samples["walk_forward_split"] = labels

    for row in audit_rows:
        if row["split"] not in {"val", "test"}:
            continue
        for horizon in cfg.horizons_minutes:
            key = f"valid_origins_{float(horizon):g}min"
            if int(row[key]) < int(cfg.min_eval_origins_per_horizon):
                raise ValueError(
                    f"{row['source_id']} {row['split']} has only {row[key]} leakage-safe "
                    f"{horizon:g}-minute origins; require {cfg.min_eval_origins_per_horizon}."
                )
    return audit_rows


def build(cfg: RawV6Config) -> dict[str, Path]:
    if int(cfg.raw_point_limit) > 0 and "smoke" not in str(cfg.dataset_version).lower():
        raise ValueError(
            "raw_point_limit is allowed only when dataset_version explicitly contains 'smoke'"
        )
    cases, raw_catalog, pool_audit = _load_cases(cfg)
    dual_pool_integrity_rows, dual_pool_integrity_ok = _dual_pool_integrity_audit(cases)
    skeleton_cases = _skeleton_cases(cases)
    window_cfg = RobustDatasetConfig(
        processed_root=cfg.raw_root,
        output_dir=cfg.output_dir,
        point_stride=1,
        anchor_stride=cfg.anchor_stride,
        row_windows=(),
        physical_windows_minutes=(cfg.history_minutes,),
        binary_horizons_minutes=cfg.horizons_minutes,
        min_physical_coverage=cfg.min_physical_coverage,
        random_seed=cfg.random_seed,
    )
    samples, manifest_rows = _make_windows(skeleton_cases, window_cfg)
    _map_skeleton_point_ids(samples, manifest_rows, cases)
    if not cfg.include_post_event_origins:
        samples, manifest_rows = _filter_samples(
            samples,
            manifest_rows,
            ~np.asarray(samples["is_post_event"], dtype=bool),
        )
    _add_causal_sample_fields(samples, cfg.dataset_version)
    splits = _make_trainable_splits(cases, samples, cfg)
    walk_forward_duration_audit = _replace_walk_forward_with_duration_safe_split(
        cases, samples, splits, cfg
    )
    (
        formal_protocol_audit,
        protocol_source_rows,
        protocol_time_rows,
        protocol_point_rows,
        protocol_target_rows,
    ) = _formal_protocol_split_audit(cases, samples, splits, cfg)

    normalization = {}
    for experiment, split_dict in splits.items():
        stats = _fit_normalization(cases, samples, split_dict["train"])
        stats.update(
            {
                "fit_train_only": True,
                "scaler_fit_sources": sorted(
                    set(samples["source_id"][split_dict["train"]].tolist())
                ),
                "feature_names": cases[0]["feature_names"],
                "v6_note": "Builder stats use uniform skeleton train samples; runtime source normalization is refit train-only.",
            }
        )
        normalization[experiment] = stats
    leakage = _leakage_audit(samples, splits, normalization)
    leakage["temporal_segment_audit"] = _temporal_segment_audit(cases, samples)
    forbidden = {
        "point_displacement_range_quantile",
        "point_speed_p95_quantile",
        "point_mean_coherence_quantile",
        "deformation_intensity",
    }
    leakage["v6_full_series_feature_audit"] = {
        "forbidden_keys": sorted(forbidden),
        "present_forbidden_keys": sorted(forbidden.intersection(samples.keys())),
        "ok": not bool(forbidden.intersection(samples.keys())),
    }
    leakage["v6_causal_pool_audit"] = {
        "all_future_rows_used_zero": bool(
            all(int(row["future_rows_used"]) == 0 for row in pool_audit)
        ),
        "pool_rows": int(len(pool_audit)),
    }
    leakage["v6_dual_pool_integrity_audit"] = {
        "ok": bool(dual_pool_integrity_ok),
        "rows": dual_pool_integrity_rows,
    }
    leakage["v6_walk_forward_duration_audit"] = {
        "all_validation_and_test_horizons_available": bool(
            all(
                int(row[f"valid_origins_{float(horizon):g}min"])
                >= int(cfg.min_eval_origins_per_horizon)
                for row in walk_forward_duration_audit
                if row["split"] in {"val", "test"}
                for horizon in cfg.horizons_minutes
            )
        ),
        "rows": walk_forward_duration_audit,
    }
    event_label_rows = [
        {
            "source_id": case["source_id"],
            **dict(case["metadata"]["event_label"]),
        }
        for case in cases
    ]
    event_labels_in_range = bool(
        all(bool(row["within_observation_interval"]) for row in event_label_rows)
    )
    leakage["event_label_range_audit"] = {
        "required": bool(cfg.require_event_within_observation),
        "all_within_observation_interval": event_labels_in_range,
        "ok": bool(event_labels_in_range or not cfg.require_event_within_observation),
        "rows": event_label_rows,
    }
    leakage["formal_protocol_audit"] = formal_protocol_audit
    leakage["ok"] = bool(
        leakage.get("ok", False)
        and leakage["temporal_segment_audit"]["ok"]
        and leakage["v6_full_series_feature_audit"]["ok"]
        and leakage["v6_causal_pool_audit"]["all_future_rows_used_zero"]
        and leakage["v6_dual_pool_integrity_audit"]["ok"]
        and leakage["v6_walk_forward_duration_audit"][
            "all_validation_and_test_horizons_available"
        ]
        and leakage["event_label_range_audit"]["ok"]
        and formal_protocol_audit["ok"]
    )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    version_label = str(cfg.dataset_version).strip() or "V6"
    version_slug = version_label.lower().replace(" ", "_")
    paths = {
        "processed_dataset": cfg.output_dir / "processed_dataset.pt",
        "resolved_config": cfg.output_dir / f"resolved_{version_slug}_config.json",
        "raw_input_catalog": cfg.output_dir / "raw_input_catalog.csv",
        "event_catalog": cfg.output_dir / "event_catalog.csv",
        "window_manifest": cfg.output_dir / "window_manifest.csv",
        "split_summary": cfg.output_dir / "split_summary.csv",
        "split_manifest": cfg.output_dir / "split_manifest.csv",
        "coherence_quality_report": cfg.output_dir / "coherence_quality_report.csv",
        "class_balance_report": cfg.output_dir / "class_balance_report.csv",
        "auxiliary_channel_diagnostics": cfg.output_dir / "auxiliary_channel_diagnostics.csv",
        "causal_pool_audit": cfg.output_dir / "causal_pool_audit.csv",
        "dual_pool_integrity_audit": cfg.output_dir / "dual_pool_integrity_audit.csv",
        "walk_forward_duration_audit": cfg.output_dir / "walk_forward_duration_audit.csv",
        "normalization_stats": cfg.output_dir / "normalization_stats.json",
        "leakage_audit": cfg.output_dir / "leakage_audit.json",
        "protocol_root": cfg.output_dir / "protocols",
        "protocol_counts": cfg.output_dir / "protocol_counts.csv",
        "readme": cfg.output_dir / f"README_{version_label.upper()}.md",
    }
    _write_csv_rows(paths["raw_input_catalog"], raw_catalog)
    _write_csv(paths["event_catalog"], _catalog_rows(cases))
    _write_csv(paths["window_manifest"], manifest_rows)
    _write_csv(paths["split_summary"], _split_summary_rows(samples, splits))
    _write_csv(paths["split_manifest"], _split_manifest_rows(splits, samples))
    _write_csv(paths["coherence_quality_report"], _coherence_rows(cases))
    _write_csv(paths["class_balance_report"], _class_balance_rows(splits, samples, window_cfg))
    _write_csv(
        paths["auxiliary_channel_diagnostics"],
        _auxiliary_channel_diagnostics(cases, cfg.horizons_minutes),
    )
    _write_csv_rows(paths["causal_pool_audit"], pool_audit)
    _write_csv_rows(paths["dual_pool_integrity_audit"], dual_pool_integrity_rows)
    _write_csv_rows(paths["walk_forward_duration_audit"], walk_forward_duration_audit)
    _write_csv_rows(paths["protocol_counts"], protocol_source_rows)
    config_json = asdict(cfg)
    config_json["raw_root"] = str(cfg.raw_root.resolve())
    config_json["output_dir"] = str(cfg.output_dir.resolve())
    paths["resolved_config"].write_text(
        json.dumps(config_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    paths["normalization_stats"].write_text(
        json.dumps(normalization, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    paths["leakage_audit"].write_text(
        json.dumps(leakage, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    protocol_split_keys = {
        "spatial_dense": "joint_all_sources",
        "joint_all_sources_walk_forward": "joint_all_sources_walk_forward",
    }
    for protocol, split_key in protocol_split_keys.items():
        protocol_dir = paths["protocol_root"] / protocol
        protocol_dir.mkdir(parents=True, exist_ok=True)
        _write_csv_rows(
            protocol_dir / "split_audit_by_source.csv",
            [row for row in protocol_source_rows if row["protocol"] == protocol],
        )
        _write_csv_rows(
            protocol_dir / "split_audit_by_time.csv",
            [row for row in protocol_time_rows if row["protocol"] == protocol],
        )
        _write_csv_rows(
            protocol_dir / "split_audit_by_point.csv",
            [row for row in protocol_point_rows if row["protocol"] == protocol],
        )
        _write_csv_rows(
            protocol_dir / "target_horizon_audit.csv",
            [row for row in protocol_target_rows if row["protocol"] == protocol],
        )
        (protocol_dir / "normalization_stats.json").write_text(
            json.dumps(normalization[split_key], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (protocol_dir / "leakage_audit.json").write_text(
            json.dumps(
                formal_protocol_audit["protocols"][protocol],
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    dynamic_point_sampling = {
        "enabled": True,
        "uniform_weight": float(cfg.uniform_sampling_weight),
        "hotspot_weight": float(cfg.hotspot_sampling_weight),
        "hard_weight": float(cfg.hard_sampling_weight),
        "formal_experiments": [
            "joint_all_sources_walk_forward",
            "joint_all_sources_time_stratified",
        ],
        "spatial_holdout_dynamic_sampling": False,
    }
    dataset = {
        "protocol": (
            f"Raw {version_label} causal dual-spatial-pool landslide forecasting dataset"
        ),
        "dataset_version": version_label,
        "dataset_protocol": str(cfg.dataset_protocol),
        "dataset_capabilities": {
            "causal_dual_spatial_pool": True,
            "dynamic_point_sampling": True,
            "full_native_field_storage": True,
            "train_only_normalization": True,
            "spatial_point_holdout": True,
            "strict_future_walk_forward": True,
            "smoke_point_limited": bool(int(cfg.raw_point_limit) > 0),
        },
        "config": config_json,
        "feature_names": cases[0]["feature_names"],
        "channels": CHANNELS,
        "stage_mapping": STAGES,
        "binary_horizons_minutes": np.asarray(cfg.horizons_minutes, dtype=np.float32),
        "dynamic_point_sampling": dynamic_point_sampling,
        # Backwards-compatible alias for existing V6/V7 training code.
        "v6_dynamic_point_sampling": dynamic_point_sampling,
        "cases": [
            {
                "source_id": case["source_id"],
                "event_id": case["event_id"],
                "timestamps_ns": case["timestamps_ns"],
                "event_time_ns": case["event_time_ns"],
                "native_cadence_min": case["native_cadence_min"],
                "segment_ids": case["segment_ids"],
                "feature_tensor": case["feature_tensor"],
                "raw": case["raw"],
                "stored_original_point_ids": case["stored_original_point_ids"],
                "field_skeleton_point_ids": case["field_skeleton_point_ids"],
                "causal_hotspot_pool": case["causal_hotspot_pool"],
                "causal_hard_pool": case["causal_hard_pool"],
                "causal_pool_history_start_index": case["causal_pool_history_start_index"],
                "metadata": case["metadata"],
            }
            for case in cases
        ],
        "samples": samples,
        "splits": splits,
        "normalization": normalization,
        "leakage_audit": leakage,
        "walk_forward_duration_audit": walk_forward_duration_audit,
        "formal_protocol_audit": formal_protocol_audit,
        "recommended_training": {
            "primary_experiment": (
                "joint_all_sources"
                if version_label.upper() in {"V8", "V10"}
                else "joint_all_sources_walk_forward"
            ),
            "independent_future_experiment": "joint_all_sources_walk_forward",
            "spatial_generalization_experiment": "joint_all_sources",
            "forecast_val_policy": "v2",
            "spatial_context_radius": 0,
            "feature_set": "physics",
        },
        "reporting_protocols": {
            "spatial_generalization": {
                "experiment": "joint_all_sources",
                "meaning": "fixed representative-skeleton monitoring-point holdout within known sources",
                "dynamic_hotspot_training": False,
            },
            "future_generalization": {
                "experiment": "joint_all_sources_walk_forward",
                "meaning": "rolling-origin future holdout with observed-history updates",
                "dynamic_hotspot_training": True,
            },
            "time_stratified_diagnostic": {
                "experiment": "joint_all_sources_time_stratified",
                "formal_claim": False,
                "reason": "interleaved origins can share overlapping causal history and are not strict future generalization",
            },
        },
    }
    torch.save(dataset, paths["processed_dataset"])
    source_pool_summary = ", ".join(
        f"{case['source_id']}={np.asarray(case['causal_hotspot_pool']).shape[1]}"
        for case in cases
    )
    paths["readme"].write_text(
        "\n".join(
            [
                f"# Raw {version_label} causal dual-pool forecast dataset",
                "",
                f"- sources: {len(cases)}",
                f"- source IDs: {', '.join(case['source_id'] for case in cases)}",
                f"- skeleton point-windows: {len(samples['sample_id'])}",
                f"- smoke-only original-point cap: {int(cfg.raw_point_limit)} (0 means disabled).",
                "- complete native spatial fields are stored once per source.",
                f"- field skeleton: up to {cfg.field_skeleton_points} uniform points/source, used for global median/IQR and fixed representative evaluation.",
                f"- causal hotspot pools: {source_pool_summary} (bounded by source width).",
                "- learned training points are drawn dynamically from the causal hotspot pool; the hard stratum is a hotspot subset.",
                "- hotspot statistics use only each origin's history window.",
                "- physical 360-minute windows require at least 95% coverage.",
                "- global field median/IQR features are computed from all original points.",
                "- full-series point intensity metadata is forbidden.",
                "- post-event origins are excluded; formal exact-origin targets therefore remain pre-event.",
                f"- event time must be inside each source observation interval: {bool(cfg.require_event_within_observation)}.",
                "- walk-forward validation/test spans are expanded when needed so every source has 20/60/120-minute targets.",
                f"- each source/split/horizon requires at least {cfg.min_eval_origins_per_horizon} independent forecast-origin times.",
                "- local ordered-column graph is disabled in the recommended command until geometry is verified.",
                "- spatial_dense and walk-forward split/normalization/leakage artifacts are written to separate protocol subdirectories.",
                "- same-frame global median/IQR features must use the protocol training-point support only at runtime.",
                "",
                "Dense spatial-generalization training (unseen monitoring points; shared calendar coverage):",
                "",
                "```bash",
                "python scripts/train_robust_v2_forecast.py \\",
                f"  --dataset-path {paths['processed_dataset'].as_posix()} \\",
                f"  --output-dir outputs/raw_{version_slug}_spatial_dense \\",
                "  --experiment spatial_dense \\",
                "  --learned-models all \\",
                "  --training-preset v2_like \\",
                "  --normalization-scope source \\",
                "  --spatial-context-radius 0 \\",
                "  --epochs 80 --samples-per-epoch 30000 --batch-size 128 \\",
                "  --device cuda --require-cuda --max-eval-samples 0",
                "```",
                "",
                "Independent strict future-time training:",
                "",
                "```bash",
                "python scripts/train_robust_v2_forecast.py \\",
                f"  --dataset-path {paths['processed_dataset'].as_posix()} \\",
                f"  --output-dir outputs/raw_{version_slug}_walk_forward_360 \\",
                "  --experiment joint_all_sources_walk_forward \\",
                "  --learned-models all \\",
                "  --forecast-val-policy v2 \\",
                "  --training-preset v2_like \\",
                "  --normalization-scope source \\",
                "  --spatial-context-radius 0 \\",
                "  --epochs 80 --samples-per-epoch 30000 --batch-size 128 \\",
                "  --device cuda --require-cuda --max-eval-samples 0",
                "```",
                "",
                "Report `spatial_dense`/`joint_all_sources` (fixed monitoring-point holdout) and `joint_all_sources_walk_forward` (future rolling origin) separately; do not present time-stratified sampling as strict future generalization.",
                "",
                "Independent fail-fast audit:",
                "",
                "```bash",
                "python scripts/audit_raw_v6_dual_pool.py \\",
                f"  --dataset-path {paths['processed_dataset'].as_posix()}",
                "```",
            ]
        ),
        encoding="utf-8",
    )
    return paths


def _parse_pool_sizes(value: str) -> dict[str, int]:
    result: dict[str, int] = {}
    for item in str(value).split(","):
        if not item.strip():
            continue
        name, count = item.split("=", 1)
        result[_normal_source_id(name)] = int(count)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "raw_v6_dual_pool_3sources",
    )
    parser.add_argument("--dataset-version", default="V6")
    parser.add_argument("--dataset-protocol", default="raw_v6_dual_pool_forecast")
    parser.add_argument(
        "--include-sources",
        default="",
        help="Comma-separated source IDs to include; other raw directories are ignored explicitly.",
    )
    parser.add_argument(
        "--expected-sources",
        default="",
        help="Comma-separated immutable source IDs; fail if raw-root differs.",
    )
    parser.add_argument("--require-event-within-observation", action="store_true")
    parser.add_argument("--raw-point-limit", type=int, default=0)
    parser.add_argument("--field-skeleton-points", type=int, default=256)
    parser.add_argument(
        "--hotspot-pool-sizes",
        default="DWQ=1024,JB=512,QK=928",
    )
    parser.add_argument("--hard-pool-fraction", type=float, default=0.20)
    parser.add_argument("--uniform-sampling-weight", type=float, default=0.00)
    parser.add_argument("--hotspot-sampling-weight", type=float, default=0.80)
    parser.add_argument("--hard-sampling-weight", type=float, default=0.20)
    parser.add_argument("--history-minutes", type=float, default=360.0)
    parser.add_argument("--min-physical-coverage", type=float, default=0.95)
    parser.add_argument("--anchor-stride", type=int, default=1)
    parser.add_argument("--horizons-minutes", default="20,60,120")
    parser.add_argument("--horizon-tolerance-factor", type=float, default=0.50)
    parser.add_argument("--horizon-tolerance-min-minutes", type=float, default=2.0)
    parser.add_argument("--min-eval-origins-per-horizon", type=int, default=5)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--time-bins", type=int, default=8)
    parser.add_argument("--speed-policy", default="excel_interval_to_rate")
    parser.add_argument("--speed-consistency-mae-max", type=float, default=1.0e-5)
    parser.add_argument("--segment-gap-factor", type=float, default=4.0)
    parser.add_argument("--segment-gap-min-minutes", type=float, default=60.0)
    parser.add_argument("--include-post-event-origins", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = np.asarray(
        [args.uniform_sampling_weight, args.hotspot_sampling_weight, args.hard_sampling_weight],
        dtype=np.float64,
    )
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0, atol=1e-6):
        raise ValueError("Dynamic point sampling weights must be non-negative and sum to 1")
    cfg = RawV6Config(
        raw_root=args.raw_root,
        output_dir=args.output_dir,
        dataset_version=str(args.dataset_version),
        dataset_protocol=str(args.dataset_protocol),
        include_source_ids=tuple(
            _normal_source_id(value)
            for value in str(args.include_sources).split(",")
            if value.strip()
        ),
        expected_source_ids=tuple(
            _normal_source_id(value)
            for value in str(args.expected_sources).split(",")
            if value.strip()
        ),
        require_event_within_observation=bool(args.require_event_within_observation),
        raw_point_limit=max(0, int(args.raw_point_limit)),
        field_skeleton_points=max(1, int(args.field_skeleton_points)),
        hotspot_pool_sizes=_parse_pool_sizes(args.hotspot_pool_sizes),
        hard_pool_fraction=float(np.clip(args.hard_pool_fraction, 0.01, 1.0)),
        uniform_sampling_weight=float(args.uniform_sampling_weight),
        hotspot_sampling_weight=float(args.hotspot_sampling_weight),
        hard_sampling_weight=float(args.hard_sampling_weight),
        history_minutes=max(1.0, float(args.history_minutes)),
        min_physical_coverage=float(np.clip(args.min_physical_coverage, 0.5, 1.0)),
        anchor_stride=max(1, int(args.anchor_stride)),
        horizons_minutes=tuple(
            float(value) for value in str(args.horizons_minutes).split(",") if value.strip()
        ),
        horizon_tolerance_factor=max(0.0, float(args.horizon_tolerance_factor)),
        horizon_tolerance_min_minutes=max(0.0, float(args.horizon_tolerance_min_minutes)),
        min_eval_origins_per_horizon=max(1, int(args.min_eval_origins_per_horizon)),
        train_fraction=float(args.train_fraction),
        val_fraction=float(args.val_fraction),
        test_fraction=float(args.test_fraction),
        time_bins=max(1, int(args.time_bins)),
        speed_policy=str(args.speed_policy),
        speed_consistency_mae_max=max(0.0, float(args.speed_consistency_mae_max)),
        segment_gap_factor=max(1.0, float(args.segment_gap_factor),),
        segment_gap_min_minutes=max(1.0, float(args.segment_gap_min_minutes)),
        include_post_event_origins=bool(args.include_post_event_origins),
        random_seed=int(args.seed),
    )
    paths = build(cfg)
    print(
        json.dumps(
            {key: str(path.resolve()) for key, path in paths.items()},
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
