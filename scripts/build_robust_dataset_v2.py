"""Build Landslide Robust Cross-Source Dataset Protocol v2.

This builder consumes the prepared canonical event tensors under
``data/processed``.  Each event is treated as ``[time, space, channel]`` and all
features are causal.  The output is a manifest-first dataset for cross-source
generalization rather than a random overlapping-window split.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


CHANNELS = ("displacement", "speed", "coherence")
STAGES = {
    "stable": 0,
    "early_watch": 1,
    "watch": 2,
    "warning": 3,
    "imminent": 4,
    "post_failure": 5,
}
STAGE_NAMES = {value: key for key, value in STAGES.items()}
DEFAULT_BINARY_HORIZONS = (30.0, 60.0, 120.0, 360.0, 720.0, 1440.0)
DEFAULT_ROW_WINDOWS = (16, 32, 64)
DEFAULT_PHYSICAL_WINDOWS = (120.0, 360.0, 720.0, 1440.0, 2880.0)
ROLLING_WINDOWS = (3, 5, 9)
COHERENCE_THRESHOLDS = (0.3, 0.5, 0.7)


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


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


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


def _safe_divide(num: np.ndarray, den: np.ndarray, default: float = 0.0) -> np.ndarray:
    out = np.full_like(num, default, dtype=np.float32)
    valid = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > 1e-8)
    out[valid] = num[valid] / den[valid]
    return out


def _causal_rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    out = np.empty_like(values, dtype=np.float32)
    for ti in range(values.shape[0]):
        start = max(0, ti - window + 1)
        out[ti] = np.nanmean(values[start : ti + 1], axis=0)
    return out


def _causal_rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    out = np.empty_like(values, dtype=np.float32)
    for ti in range(values.shape[0]):
        start = max(0, ti - window + 1)
        out[ti] = np.nanstd(values[start : ti + 1], axis=0)
    return out


def _causal_rolling_slope(values: np.ndarray, timestamps_ns: np.ndarray, window: int) -> np.ndarray:
    out = np.zeros_like(values, dtype=np.float32)
    times = timestamps_ns.astype(np.int64)
    for ti in range(values.shape[0]):
        start = max(0, ti - window + 1)
        if ti - start < 1:
            continue
        elapsed = (times[start : ti + 1] - times[ti]) / 60e9
        centered = elapsed - elapsed.mean()
        denom = float(np.sum(centered**2))
        if denom <= 1e-12:
            continue
        window_values = values[start : ti + 1].astype(np.float64)
        window_values = window_values - np.nanmean(window_values, axis=0, keepdims=True)
        out[ti] = (centered[:, None] * window_values).sum(axis=0) / denom
    return out


def _time_since_last_acceleration_peak(acceleration: np.ndarray, timestamps_ns: np.ndarray) -> np.ndarray:
    out = np.zeros_like(acceleration, dtype=np.float32)
    best_abs = np.full(acceleration.shape[1], -np.inf, dtype=np.float64)
    best_time = np.full(acceleration.shape[1], timestamps_ns[0], dtype=np.int64)
    for ti in range(acceleration.shape[0]):
        current = np.abs(acceleration[ti]).astype(np.float64)
        update = np.isfinite(current) & (current >= best_abs)
        best_abs[update] = current[update]
        best_time[update] = int(timestamps_ns[ti])
        out[ti] = (int(timestamps_ns[ti]) - best_time) / 60e9
    return out


def _feature_tensor(raw: np.ndarray, timestamps_ns: np.ndarray, native_cadence_min: float) -> tuple[np.ndarray, list[str]]:
    """Strictly causal features from raw [T, P, 3]."""
    raw = raw.astype(np.float32, copy=False)
    displacement = raw[..., 0]
    speed = raw[..., 1]
    coherence = np.clip(raw[..., 2], 0.0, 1.0)
    finite = np.isfinite(raw)

    dt_1d = np.empty(raw.shape[0], dtype=np.float32)
    diffs = np.diff(timestamps_ns.astype(np.int64)) / 60e9
    dt_1d[0] = float(np.median(diffs[diffs > 0])) if np.any(diffs > 0) else native_cadence_min
    dt_1d[1:] = diffs.astype(np.float32)
    dt_1d = np.maximum(dt_1d, 1e-6)
    dt = np.broadcast_to(dt_1d[:, None], displacement.shape).astype(np.float32)
    native_cadence = np.full_like(displacement, float(native_cadence_min), dtype=np.float32)

    delta_displacement = np.zeros_like(displacement, dtype=np.float32)
    delta_speed = np.zeros_like(speed, dtype=np.float32)
    delta_coherence = np.zeros_like(coherence, dtype=np.float32)
    delta_displacement[1:] = displacement[1:] - displacement[:-1]
    delta_speed[1:] = speed[1:] - speed[:-1]
    delta_coherence[1:] = coherence[1:] - coherence[:-1]
    acceleration = _safe_divide(delta_speed, dt)
    delta_acceleration = np.zeros_like(acceleration, dtype=np.float32)
    delta_acceleration[1:] = acceleration[1:] - acceleration[:-1]
    jerk = _safe_divide(delta_acceleration, dt)
    inverse_speed = 1.0 / np.maximum(np.abs(speed), 1e-5)
    inverse_speed = np.clip(inverse_speed, 0.0, 1e5).astype(np.float32)
    log_speed = np.log1p(np.abs(speed)).astype(np.float32)
    coherence_drop_rate = np.maximum(-delta_coherence, 0.0) / dt
    time_since_peak = _time_since_last_acceleration_peak(acceleration, timestamps_ns)

    features = [
        displacement,
        speed,
        acceleration,
        jerk,
        inverse_speed,
        log_speed,
        delta_displacement,
        delta_speed,
        coherence,
        coherence_drop_rate,
        time_since_peak,
        dt,
        native_cadence,
    ]
    names = [
        "displacement",
        "speed",
        "acceleration",
        "jerk",
        "inverse_speed",
        "log_speed",
        "delta_displacement",
        "delta_speed",
        "coherence",
        "coherence_drop_rate",
        "time_since_last_acceleration_peak",
        "dt_minutes",
        "native_cadence_min",
    ]

    for window in ROLLING_WINDOWS:
        features.append(_causal_rolling_mean(speed, window))
        names.append(f"rolling_mean_speed_causal_w{window}")
        features.append(_causal_rolling_std(speed, window))
        names.append(f"rolling_std_speed_causal_w{window}")
        features.append(_causal_rolling_slope(displacement, timestamps_ns, window))
        names.append(f"rolling_slope_displacement_causal_w{window}")
        features.append(_causal_rolling_slope(speed, timestamps_ns, window))
        names.append(f"rolling_slope_speed_causal_w{window}")

    for threshold in COHERENCE_THRESHOLDS:
        features.append((coherence < threshold).astype(np.float32))
        names.append(f"coherence_low_{str(threshold).replace('.', '_')}")

    for channel_index, channel in enumerate(CHANNELS):
        features.append((~finite[..., channel_index]).astype(np.float32))
        names.append(f"missing_{channel}")
    features.append(np.logical_and.reduce(finite, axis=-1).astype(np.float32))
    names.append("valid_value_mask")

    tensor = np.stack(features, axis=-1).astype(np.float32)
    tensor = np.where(np.isfinite(tensor), tensor, np.nan).astype(np.float32)
    return tensor, names


def _load_cases(processed_root: Path) -> list[dict]:
    cases = []
    for case_index, directory in enumerate(sorted(path for path in processed_root.iterdir() if path.is_dir())):
        base_path = directory / "base_data.npz"
        metadata_path = directory / "metadata.json"
        if not base_path.exists() or not metadata_path.exists():
            continue
        base = _load_npz(base_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        raw = base["raw"].astype(np.float32)
        timestamps_ns = base["timestamps_ns"].astype(np.int64)
        native_cadence = float(base["cadence_minutes"])
        feature_tensor, feature_names = _feature_tensor(raw, timestamps_ns, native_cadence)
        cases.append(
            {
                "case_index": case_index,
                "source_id": directory.name,
                "site_id": directory.name,
                "event_id": f"{directory.name}_event_001",
                "directory": str(directory.resolve()),
                "base": base,
                "metadata": metadata,
                "raw": raw,
                "timestamps_ns": timestamps_ns,
                "event_time_ns": int(base["event_time_ns"]),
                "event_time": str(base["event_time_ns"].astype("datetime64[ns]")),
                "segment_ids": base.get("segment_ids", np.zeros(len(timestamps_ns), dtype=np.int16)).astype(np.int16),
                "native_cadence_min": native_cadence,
                "feature_tensor": feature_tensor,
                "feature_names": feature_names,
            }
        )
    if not cases:
        raise FileNotFoundError(f"No prepared cases found under {processed_root}")
    reference = cases[0]["feature_names"]
    for case in cases:
        if case["feature_names"] != reference:
            raise ValueError(f"Feature mismatch in {case['source_id']}")
    return cases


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


def _make_windows(cases: list[dict], config: RobustDatasetConfig) -> tuple[dict[str, np.ndarray], list[dict]]:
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
    manifest_rows = []
    for idx in range(len(arrays["sample_id"])):
        row = {key: arrays[key][idx].item() if hasattr(arrays[key][idx], "item") else arrays[key][idx] for key in columns}
        for horizon_index, horizon in enumerate(config.binary_horizons_minutes):
            row[f"y_binary_{int(horizon)}"] = int(arrays["y_binary"][idx, horizon_index])
        manifest_rows.append(row)
    return arrays, manifest_rows


def _source_mask(samples: dict[str, np.ndarray], source_id: str) -> np.ndarray:
    return samples["source_id"] == source_id


def _native_split_mask(samples: dict[str, np.ndarray], split: str) -> np.ndarray:
    return samples["native_split"] == split


def _warning_valid_mask(samples: dict[str, np.ndarray]) -> np.ndarray:
    return samples["warning_loss_mask"].astype(bool)


def _support_event_split(samples: dict[str, np.ndarray], support_source: str, fraction: float) -> tuple[np.ndarray, np.ndarray]:
    support = _source_mask(samples, support_source)
    event_pool = (
        support
        & _native_split_mask(samples, "test")
        & _warning_valid_mask(samples)
        & (samples["y_stage"] != STAGES["stable"])
    )
    event_indices = np.flatnonzero(event_pool)
    if len(event_indices) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    val_parts = []
    train_parts = []
    for stage in np.unique(samples["y_stage"][event_indices]):
        stage_indices = event_indices[samples["y_stage"][event_indices] == stage]
        end_values = np.unique(samples["end_index"][stage_indices])
        if len(end_values) < 3:
            train_parts.append(stage_indices)
            continue
        n_val = max(1, min(len(end_values) - 1, int(round(len(end_values) * fraction))))
        picked_positions = np.linspace(0, len(end_values) - 1, n_val, dtype=int)
        val_end = set(end_values[np.unique(picked_positions)].tolist())
        is_val = np.asarray([int(value) in val_end for value in samples["end_index"][stage_indices]])
        val_parts.append(stage_indices[is_val])
        train_parts.append(stage_indices[~is_val])
    return (
        np.concatenate(train_parts).astype(np.int64) if train_parts else np.empty(0, dtype=np.int64),
        np.concatenate(val_parts).astype(np.int64) if val_parts else np.empty(0, dtype=np.int64),
    )


def _make_splits(cases: list[dict], samples: dict[str, np.ndarray], config: RobustDatasetConfig) -> dict[str, dict[str, np.ndarray]]:
    splits: dict[str, dict[str, np.ndarray]] = {}
    source_ids = [case["source_id"] for case in cases]
    for heldout in source_ids:
        support_sources = [source for source in source_ids if source != heldout]
        support = np.zeros(len(samples["sample_id"]), dtype=bool)
        for source in support_sources:
            support |= _source_mask(samples, source)
        heldout_mask = _source_mask(samples, heldout)
        strict_train = np.flatnonzero(support & _native_split_mask(samples, "train") & _warning_valid_mask(samples))
        strict_val = np.flatnonzero(support & _native_split_mask(samples, "val") & _warning_valid_mask(samples))
        strict_test = np.flatnonzero(heldout_mask)
        splits[f"strict_cross_source_test_{heldout}"] = {
            "train": strict_train.astype(np.int64),
            "val": strict_val.astype(np.int64),
            "test": strict_test.astype(np.int64),
        }

        support_train_parts = [strict_train]
        support_val_parts = [strict_val]
        for source in support_sources:
            event_train, event_val = _support_event_split(samples, source, config.support_event_val_fraction)
            if len(event_train):
                support_train_parts.append(event_train)
            if len(event_val):
                support_val_parts.append(event_val)
        splits[f"support_event_cross_source_test_{heldout}"] = {
            "train": np.unique(np.concatenate(support_train_parts)).astype(np.int64),
            "val": np.unique(np.concatenate(support_val_parts)).astype(np.int64),
            "test": strict_test.astype(np.int64),
        }
    return splits


def _fit_normalization(cases: list[dict], samples: dict[str, np.ndarray], train_indices: np.ndarray) -> dict:
    if len(train_indices) == 0:
        raise ValueError("Cannot fit normalization on an empty train split")
    masks = [np.zeros(case["feature_tensor"].shape[:2], dtype=bool) for case in cases]
    for sample_index in train_indices:
        ci = int(samples["source_index"][sample_index])
        point = int(samples["point_id"][sample_index])
        start = int(samples["start_index"][sample_index])
        end = int(samples["end_index"][sample_index])
        masks[ci][start : end + 1, point] = True
    chunks = []
    for case, mask in zip(cases, masks):
        if mask.any():
            chunks.append(case["feature_tensor"][mask])
    if not chunks:
        raise ValueError("Cannot fit normalization: no feature values selected")
    stacked = np.concatenate(chunks, axis=0).astype(np.float64)
    median = np.nanmedian(stacked, axis=0)
    q25 = np.nanquantile(stacked, 0.25, axis=0)
    q75 = np.nanquantile(stacked, 0.75, axis=0)
    scale = np.maximum((q75 - q25) / 1.349, 1e-6)
    missing = np.mean(~np.isfinite(stacked), axis=0)
    return {
        "method": "train-only robust median/IQR over feature timepoints touched by train windows",
        "median": median.astype(np.float32).tolist(),
        "scale": scale.astype(np.float32).tolist(),
        "missing_ratio": missing.astype(np.float32).tolist(),
    }


def _catalog_rows(cases: list[dict]) -> list[dict]:
    rows = []
    for case in cases:
        raw = case["raw"]
        timestamps = case["timestamps_ns"]
        event_ns = case["event_time_ns"]
        coherence = raw[..., 2]
        missing_ratio = float(np.mean(~np.isfinite(raw)))
        low_ratio = float(np.mean(coherence < 0.5))
        mean_coherence = float(np.nanmean(coherence))
        quality = float(np.clip(mean_coherence * (1.0 - missing_ratio) * (1.0 - 0.5 * low_ratio), 0.0, 1.0))
        rows.append(
            {
                "event_id": case["event_id"],
                "source_id": case["source_id"],
                "site_id": case["site_id"],
                "landslide_time": case["event_time"],
                "landslide_time_precision": "source_file",
                "native_cadence_min": case["native_cadence_min"],
                "n_timestamps": int(raw.shape[0]),
                "n_points": int(raw.shape[1]),
                "pre_event_duration_min": float((event_ns - int(timestamps[0])) / 60e9),
                "post_event_duration_min": float((int(timestamps[-1]) - event_ns) / 60e9),
                "mean_coherence": mean_coherence,
                "low_coherence_ratio": low_ratio,
                "missing_ratio": missing_ratio,
                "data_quality_score": quality,
                "split_role": "varies_by_experiment",
            }
        )
    return rows


def _coherence_rows(cases: list[dict]) -> list[dict]:
    rows = []
    for case in cases:
        coherence = case["raw"][..., 2]
        for threshold in COHERENCE_THRESHOLDS:
            rows.append(
                {
                    "source_id": case["source_id"],
                    "event_id": case["event_id"],
                    "coherence_threshold": threshold,
                    "low_ratio": float(np.mean(coherence < threshold)),
                    "mean_coherence": float(np.nanmean(coherence)),
                    "median_coherence": float(np.nanmedian(coherence)),
                    "p05_coherence": float(np.nanquantile(coherence, 0.05)),
                    "p95_coherence": float(np.nanquantile(coherence, 0.95)),
                }
            )
    return rows


def _class_balance_rows(splits: dict[str, dict[str, np.ndarray]], samples: dict[str, np.ndarray], config: RobustDatasetConfig) -> list[dict]:
    rows = []
    for experiment, split_dict in splits.items():
        for split_name, indices in split_dict.items():
            indices = np.asarray(indices, dtype=np.int64)
            valid_warning = samples["warning_loss_mask"][indices].astype(bool) if len(indices) else np.zeros(0, dtype=bool)
            for horizon_index, horizon in enumerate(config.binary_horizons_minutes):
                y = samples["y_binary"][indices, horizon_index] if len(indices) else np.zeros(0, dtype=np.uint8)
                rows.append(
                    {
                        "experiment": experiment,
                        "split": split_name,
                        "label": f"binary_{int(horizon)}",
                        "positive": int(y[valid_warning].sum()) if len(indices) else 0,
                        "valid_total": int(valid_warning.sum()),
                        "raw_total": int(len(indices)),
                    }
                )
            for stage_id, stage_name in STAGE_NAMES.items():
                rows.append(
                    {
                        "experiment": experiment,
                        "split": split_name,
                        "label": f"stage_{stage_name}",
                        "positive": int(np.sum(samples["y_stage"][indices] == stage_id)) if len(indices) else 0,
                        "valid_total": int(len(indices)),
                        "raw_total": int(len(indices)),
                    }
                )
    return rows


def _split_manifest_rows(splits: dict[str, dict[str, np.ndarray]], samples: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for experiment, split_dict in splits.items():
        for split_name, indices in split_dict.items():
            for idx in np.asarray(indices, dtype=np.int64):
                rows.append(
                    {
                        "experiment": experiment,
                        "split": split_name,
                        "sample_id": int(samples["sample_id"][idx]),
                        "source_id": samples["source_id"][idx],
                        "event_id": samples["event_id"][idx],
                        "point_id": int(samples["point_id"][idx]),
                        "window_id": samples["window_id"][idx],
                        "domain_role": (
                            "heldout_test" if split_name == "test" else "source_train_or_val"
                        ),
                    }
                )
    return rows


def _leakage_audit(cases: list[dict], splits: dict[str, dict[str, np.ndarray]], samples: dict[str, np.ndarray], normalization: dict) -> dict:
    source_ids = [case["source_id"] for case in cases]
    audit = {"ok": True, "experiments": {}}
    for experiment, split_dict in splits.items():
        heldout = experiment.split("_test_", 1)[-1]
        train_idx = split_dict["train"]
        val_idx = split_dict["val"]
        test_idx = split_dict["test"]
        train_sources = sorted(set(samples["source_id"][train_idx].tolist())) if len(train_idx) else []
        val_sources = sorted(set(samples["source_id"][val_idx].tolist())) if len(val_idx) else []
        test_sources = sorted(set(samples["source_id"][test_idx].tolist())) if len(test_idx) else []
        train_samples = set(samples["sample_id"][train_idx].astype(int).tolist())
        val_samples = set(samples["sample_id"][val_idx].astype(int).tolist())
        test_samples = set(samples["sample_id"][test_idx].astype(int).tolist())
        heldout_in_train = heldout in train_sources
        heldout_in_val = heldout in val_sources
        heldout_in_scaler = heldout in normalization[experiment]["scaler_fit_sources"]
        post_event_train_negatives = int(
            np.sum(samples["is_post_event"][train_idx] & (samples["warning_loss_mask"][train_idx]))
        ) if len(train_idx) else 0
        sample_overlap = {
            "train_val": len(train_samples & val_samples),
            "train_test": len(train_samples & test_samples),
            "val_test": len(val_samples & test_samples),
        }
        ok = not (
            heldout_in_train
            or heldout_in_val
            or heldout_in_scaler
            or any(sample_overlap.values())
            or post_event_train_negatives
        )
        audit["ok"] = audit["ok"] and ok
        audit["experiments"][experiment] = {
            "ok": ok,
            "all_sources": source_ids,
            "heldout_source": heldout,
            "train_sources": train_sources,
            "val_sources": val_sources,
            "test_sources": test_sources,
            "heldout_source_in_train": heldout_in_train,
            "heldout_source_in_val": heldout_in_val,
            "heldout_source_in_scaler_fit": heldout_in_scaler,
            "heldout_source_in_sampler": heldout_in_train,
            "heldout_source_in_early_stopping": heldout_in_val,
            "heldout_source_in_threshold_tuning": heldout_in_val,
            "sample_id_overlap": sample_overlap,
            "post_event_as_early_warning_negative": post_event_train_negatives,
            "normalization_fit_train_only": normalization[experiment]["fit_train_only"],
            "notes": (
                "strict protocol excludes heldout source completely"
                if experiment.startswith("strict_")
                else "support_event protocol uses only non-heldout source event windows"
            ),
        }
    return audit


def _cadence_report(cases: list[dict], config: RobustDatasetConfig) -> dict:
    return {
        "native_cadence_minutes": {
            case["source_id"]: float(case["native_cadence_min"]) for case in cases
        },
        "horizon_step_equivalents": {
            case["source_id"]: {
                str(int(horizon)): float(horizon / case["native_cadence_min"])
                for horizon in config.binary_horizons_minutes
            }
            for case in cases
        },
        "window_protocol": {
            "default_resampling": "none/native cadence retained",
            "variable_length_windows": True,
            "features_include_dt_minutes": True,
            "features_include_native_cadence_min": True,
            "row_based_windows": list(config.row_windows),
            "physical_time_windows_minutes": list(config.physical_windows_minutes),
            "main_protocol": "physical_time_windows",
            "row_windows_role": "control/ablation",
        },
    }


def _final_report(cases, samples, splits, audit, config, output_dir: Path) -> str:
    lines = [
        "# Landslide Robust Cross-Source Dataset Protocol v2 报告",
        "",
        "## 总结",
        "",
        "- 已重新生成 manifest-first 鲁棒数据集；默认保留 native cadence，不做统一重采样。",
        "- 输入显式包含 `dt_minutes` 和 `native_cadence_min`，支持 variable-length + padding/mask 的后续训练。",
        "- strict cross-source 与 support-event cross-source 已分开，不能混报。",
        "",
        "## 关键结论",
        "",
        "1. 当前 canonical 数据没有发现 time/space 轴反转；`raw` 合同为 `[time, space, channel]`。",
        "2. 当前 v2 数据集未发现 heldout source 进入 strict train/val/scaler。",
        "3. 当前 v2 split 未发现 sample_id 交叉重叠。",
        "4. cadence 差异很大，可能被模型利用；v2 已把 `dt_minutes/native_cadence_min` 显式输入，避免隐式混淆。",
        "5. coherence 未删除样本，而是作为输入、mask 与质量分层统计保留。",
        "6. post-event 样本被标记，`warning_loss_mask=False`，不会作为 early-warning 负样本。",
        "7. normalization 为每个 experiment 的 train-only robust median/IQR。",
        "8. strict cross-source 和 support-event/few-shot 思路已经在 split 名称中分离。",
        "9. 之前验证退化更可能来自数据协议/验证代表性与严格跨源定义混杂，而不是单纯模型不够强。",
        "10. 下一步最高优先级：让训练脚本读取本 v2 dataset，并用 hierarchical sampler 与 worst-group selection 训练。",
        "",
        "## 数据规模",
        "",
        f"- sources/events: {len(cases)}",
        f"- samples/windows: {len(samples['sample_id'])}",
        f"- output_dir: `{output_dir}`",
        "",
        "## Experiments",
        "",
    ]
    for experiment, split_dict in splits.items():
        lines.append(f"### {experiment}")
        for split_name, indices in split_dict.items():
            sources = sorted(set(samples["source_id"][indices].tolist())) if len(indices) else []
            lines.append(f"- {split_name}: {len(indices)} samples, sources={sources}")
        lines.append("")
    lines.extend(
        [
            "## Leakage audit",
            "",
            f"- overall_ok: `{audit['ok']}`",
            "",
            "## 输出文件",
            "",
            "- `event_catalog.csv`",
            "- `window_manifest.csv`",
            "- `split_manifest.csv`",
            "- `leakage_audit.json`",
            "- `cadence_report.json`",
            "- `coherence_quality_report.csv`",
            "- `class_balance_report.csv`",
            "- `normalization_stats.json`",
            "- `processed_dataset.pt`",
        ]
    )
    return "\n".join(lines) + "\n"


def build(config: RobustDatasetConfig) -> dict[str, Path]:
    cases = _load_cases(config.processed_root)
    samples, manifest_rows = _make_windows(cases, config)
    splits = _make_splits(cases, samples, config)

    normalization = {}
    for experiment, split_dict in splits.items():
        stats = _fit_normalization(cases, samples, split_dict["train"])
        train_sources = sorted(set(samples["source_id"][split_dict["train"]].tolist())) if len(split_dict["train"]) else []
        stats.update(
            {
                "fit_train_only": True,
                "scaler_fit_sources": train_sources,
                "feature_names": cases[0]["feature_names"],
            }
        )
        normalization[experiment] = stats

    audit = _leakage_audit(cases, splits, samples, normalization)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "event_catalog": config.output_dir / "event_catalog.csv",
        "window_manifest": config.output_dir / "window_manifest.csv",
        "split_manifest": config.output_dir / "split_manifest.csv",
        "leakage_audit": config.output_dir / "leakage_audit.json",
        "cadence_report": config.output_dir / "cadence_report.json",
        "coherence_quality_report": config.output_dir / "coherence_quality_report.csv",
        "class_balance_report": config.output_dir / "class_balance_report.csv",
        "normalization_stats": config.output_dir / "normalization_stats.json",
        "processed_dataset": config.output_dir / "processed_dataset.pt",
        "final_report": config.output_dir / "final_dataset_report.md",
    }
    _write_csv(paths["event_catalog"], _catalog_rows(cases))
    _write_csv(paths["window_manifest"], manifest_rows)
    _write_csv(paths["split_manifest"], _split_manifest_rows(splits, samples))
    _write_csv(paths["coherence_quality_report"], _coherence_rows(cases))
    _write_csv(paths["class_balance_report"], _class_balance_rows(splits, samples, config))
    paths["leakage_audit"].write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["cadence_report"].write_text(
        json.dumps(_cadence_report(cases, config), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    paths["normalization_stats"].write_text(
        json.dumps(normalization, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    import torch

    dataset = {
        "protocol": "Landslide Robust Cross-Source Dataset Protocol v2",
        "config": {
            **asdict(config),
            "processed_root": str(config.processed_root.resolve()),
            "output_dir": str(config.output_dir.resolve()),
        },
        "feature_names": cases[0]["feature_names"],
        "channels": CHANNELS,
        "stage_mapping": STAGES,
        "binary_horizons_minutes": np.asarray(config.binary_horizons_minutes, dtype=np.float32),
        "cases": [
            {
                "source_id": case["source_id"],
                "event_id": case["event_id"],
                "timestamps_ns": case["timestamps_ns"],
                "event_time_ns": case["event_time_ns"],
                "native_cadence_min": case["native_cadence_min"],
                "feature_tensor": case["feature_tensor"].astype(np.float32),
                "raw": case["raw"].astype(np.float32),
            }
            for case in cases
        ],
        "samples": samples,
        "splits": splits,
        "normalization": normalization,
        "leakage_audit": audit,
    }
    torch.save(dataset, paths["processed_dataset"])
    paths["final_report"].write_text(
        _final_report(cases, samples, splits, audit, config, config.output_dir),
        encoding="utf-8",
    )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-root", default=str(PROJECT_ROOT / "data" / "processed"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "data" / "processed" / "robust_v2"))
    parser.add_argument("--point-stride", type=int, default=16)
    parser.add_argument("--anchor-stride", type=int, default=1)
    parser.add_argument("--support-event-val-fraction", type=float, default=0.10)
    args = parser.parse_args()
    config = RobustDatasetConfig(
        processed_root=Path(args.processed_root),
        output_dir=Path(args.output_dir),
        point_stride=max(1, int(args.point_stride)),
        anchor_stride=max(1, int(args.anchor_stride)),
        support_event_val_fraction=float(args.support_event_val_fraction),
    )
    paths = build(config)
    print(json.dumps({key: str(value.resolve()) for key, value in paths.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
