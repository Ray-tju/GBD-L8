"""Construct native forecast windows at the external event boundary."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


STAGES = {
    "stable": 0,
    "early_watch": 1,
    "watch": 2,
    "warning": 3,
    "imminent": 4,
    "post_failure": 5,
}


DEFAULT_BINARY_HORIZONS = (30.0, 60.0, 120.0, 360.0, 720.0, 1440.0)


DEFAULT_ROW_WINDOWS = (16, 32, 64)


DEFAULT_PHYSICAL_WINDOWS = (120.0, 360.0, 720.0, 1440.0, 2880.0)


@dataclass(frozen=True)
class RobustDatasetConfig:
    processed_root: Path
    output_dir: Path
    point_stride: int = 16
    anchor_stride: int = 1
    row_windows: tuple[int, ...] = DEFAULT_ROW_WINDOWS
    physical_windows_minutes: tuple[float, ...] = DEFAULT_PHYSICAL_WINDOWS
    binary_horizons_minutes: tuple[float, ...] = DEFAULT_BINARY_HORIZONS
    min_physical_coverage: float = 0.75
    support_event_val_fraction: float = 0.10
    random_seed: int = 42


def _stage_from_tte(tte: float) -> int:
    if tte < 0:
        return STAGES["post_failure"]
    if tte <= 120:
        return STAGES["imminent"]
    if tte <= 360:
        return STAGES["warning"]
    if tte <= 720:
        return STAGES["watch"]
    if tte <= 1440:
        return STAGES["early_watch"]
    return STAGES["stable"]


def _split_bounds(case: dict) -> dict[str, tuple[int, int]]:
    return {
        name: (
            int(case["metadata"]["splits"][name]["time_index_start"]),
            int(case["metadata"]["splits"][name]["time_index_end_exclusive"]),
        )
        for name in ("train", "val", "test")
    }


def _native_split_for_window(case: dict, start: int, end: int) -> str:
    for name, (lo, hi) in _split_bounds(case).items():
        if lo <= start <= end < hi:
            return name
    return "cross_block"


def _window_max_gap_minutes(timestamps_ns: np.ndarray, start: int, end: int) -> float:
    if end <= start:
        return 0.0
    gaps = np.diff(timestamps_ns[start : end + 1].astype(np.int64)) / 60e9
    return float(np.max(gaps)) if len(gaps) else 0.0


def _first_threshold_crossing_by_point(raw: np.ndarray, event_index: int) -> np.ndarray:
    speed = np.abs(raw[..., 1])
    pre = speed[: max(1, event_index)]
    threshold = np.nanquantile(pre, 0.95, axis=0)
    crossed = speed >= threshold[None]
    result = np.full(raw.shape[1], -1, dtype=np.int64)
    for point in range(raw.shape[1]):
        hits = np.flatnonzero(crossed[:, point])
        if len(hits):
            result[point] = int(hits[0])
    return result


def _make_windows(cases: list[dict], config: RobustDatasetConfig) -> dict[str, np.ndarray]:
    columns: dict[str, list] = {
        "sample_id": [],
        "source_index": [],
        "source_id": [],
        "event_id": [],
        "point_id": [],
        "window_id": [],
        "window_type": [],
        "window_size": [],
        "window_duration_min": [],
        "window_length_rows": [],
        "native_cadence_min": [],
        "start_index": [],
        "end_index": [],
        "start_time": [],
        "end_time": [],
        "landslide_time": [],
        "tte_minutes": [],
        "y_tte": [],
        "y_log_tte": [],
        "y_stage": [],
        "is_post_event": [],
        "is_crossing_event": [],
        "is_censored": [],
        "first_threshold_crossing": [],
        "native_split": [],
        "split": [],
        "domain_role": [],
        "mean_coherence": [],
        "min_coherence": [],
        "low_coherence_ratio": [],
        "missing_ratio": [],
        "max_gap_minutes": [],
        "imputation_ratio": [],
        "resampled": [],
        "resample_rule": [],
        "normalization_id": [],
        "warning_loss_mask": [],
    }
    y_binary_rows: list[list[int]] = []
    sample_id = 0
    for case in cases:
        raw = case["raw"]
        timestamps = case["timestamps_ns"]
        event_ns = case["event_time_ns"]
        event_index = int(case["base"]["event_index"])
        segment_ids = case["segment_ids"]
        point_ids = np.arange(0, raw.shape[1], max(1, int(config.point_stride)), dtype=np.int64)
        first_crossing = _first_threshold_crossing_by_point(raw, event_index)
        window_specs: list[tuple[str, float]] = []
        window_specs.extend(("row", float(length)) for length in config.row_windows)
        window_specs.extend(("physical", float(duration)) for duration in config.physical_windows_minutes)
        for window_type, window_size in window_specs:
            for end in range(0, raw.shape[0], max(1, int(config.anchor_stride))):
                if window_type == "row":
                    length = int(window_size)
                    start = end - length + 1
                    if start < 0:
                        continue
                else:
                    desired = int(timestamps[end]) - int(float(window_size) * 60e9)
                    start = int(np.searchsorted(timestamps.astype(np.int64), desired, side="left"))
                    if start >= end:
                        continue
                    span = (int(timestamps[end]) - int(timestamps[start])) / 60e9
                    if span < float(window_size) * float(config.min_physical_coverage):
                        continue
                if segment_ids[start] != segment_ids[end]:
                    continue
                duration = (int(timestamps[end]) - int(timestamps[start])) / 60e9
                length_rows = end - start + 1
                tte = float((event_ns - int(timestamps[end])) / 60e9)
                stage = _stage_from_tte(tte)
                crossing = bool(int(timestamps[start]) < event_ns <= int(timestamps[end]))
                post = bool(tte < 0)
                censored = bool(tte > max(config.binary_horizons_minutes))
                native_split = _native_split_for_window(case, start, end)
                window_raw = raw[start : end + 1]
                max_gap = _window_max_gap_minutes(timestamps, start, end)
                window_missing = ~np.isfinite(window_raw)
                for point in point_ids:
                    point_coherence = window_raw[:, point, 2]
                    y_binary = [
                        int((tte >= 0.0) and (tte <= float(horizon)))
                        for horizon in config.binary_horizons_minutes
                    ]
                    sample_window_id = f"{case['event_id']}:{window_type}:{window_size:g}:{end}:{point}"
                    columns["sample_id"].append(sample_id)
                    columns["source_index"].append(int(case["case_index"]))
                    columns["source_id"].append(case["source_id"])
                    columns["event_id"].append(case["event_id"])
                    columns["point_id"].append(int(point))
                    columns["window_id"].append(sample_window_id)
                    columns["window_type"].append(window_type)
                    columns["window_size"].append(float(window_size))
                    columns["window_duration_min"].append(float(duration))
                    columns["window_length_rows"].append(int(length_rows))
                    columns["native_cadence_min"].append(float(case["native_cadence_min"]))
                    columns["start_index"].append(int(start))
                    columns["end_index"].append(int(end))
                    columns["start_time"].append(str(np.asarray(timestamps[start], dtype="datetime64[ns]")))
                    columns["end_time"].append(str(np.asarray(timestamps[end], dtype="datetime64[ns]")))
                    columns["landslide_time"].append(case["event_time"])
                    columns["tte_minutes"].append(tte)
                    columns["y_tte"].append(tte)
                    columns["y_log_tte"].append(float(np.log1p(max(tte, 0.0))))
                    columns["y_stage"].append(int(stage))
                    columns["is_post_event"].append(post)
                    columns["is_crossing_event"].append(crossing)
                    columns["is_censored"].append(censored)
                    columns["first_threshold_crossing"].append(bool(first_crossing[point] == end))
                    columns["native_split"].append(native_split)
                    columns["split"].append(native_split)
                    columns["domain_role"].append("canonical_source_event_window")
                    columns["mean_coherence"].append(float(np.nanmean(point_coherence)))
                    columns["min_coherence"].append(float(np.nanmin(point_coherence)))
                    columns["low_coherence_ratio"].append(float(np.nanmean(point_coherence < 0.5)))
                    columns["missing_ratio"].append(float(np.nanmean(window_missing[:, point, :])))
                    columns["max_gap_minutes"].append(max_gap)
                    columns["imputation_ratio"].append(0.0)
                    columns["resampled"].append(bool(case["metadata"].get("resampled", False)))
                    columns["resample_rule"].append(case["metadata"].get("resampling_method", "native/no resampling"))
                    columns["normalization_id"].append("per_experiment_train_only")
                    columns["warning_loss_mask"].append(bool((not post) and (not crossing)))
                    y_binary_rows.append(y_binary)
                    sample_id += 1

    arrays: dict[str, np.ndarray] = {}
    for key, values in columns.items():
        if key in {
            "source_id",
            "event_id",
            "window_id",
            "window_type",
            "start_time",
            "end_time",
            "landslide_time",
            "native_split",
            "split",
            "domain_role",
            "resample_rule",
            "normalization_id",
        }:
            arrays[key] = np.asarray(values, dtype=object)
        elif key in {
            "window_size",
            "window_duration_min",
            "native_cadence_min",
            "tte_minutes",
            "y_tte",
            "y_log_tte",
            "mean_coherence",
            "min_coherence",
            "low_coherence_ratio",
            "missing_ratio",
            "max_gap_minutes",
            "imputation_ratio",
        }:
            arrays[key] = np.asarray(values, dtype=np.float32)
        elif key in {
            "is_post_event",
            "is_crossing_event",
            "is_censored",
            "first_threshold_crossing",
            "resampled",
            "warning_loss_mask",
        }:
            arrays[key] = np.asarray(values, dtype=np.bool_)
        else:
            arrays[key] = np.asarray(values, dtype=np.int64)
    arrays["y_binary"] = np.asarray(y_binary_rows, dtype=np.uint8)
    return arrays
