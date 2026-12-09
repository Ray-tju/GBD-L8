"""Build a trainable V4-style forecast dataset directly from raw Excel files.

This builder is intentionally different from ``build_robust_dataset_v4.py``:
it does not consume an existing ``processed_dataset.pt``.  It reads the raw
Excel/TXT sources under ``data/raw`` and emits a dataset compatible with
``scripts/train_robust_v2_forecast.py``.

Design goal:
  - keep V4-style quality / spatial metadata and diagnostics;
  - keep V2-like trainability by using spatial-point splits with full temporal
    coverage in train/val/test;
  - keep train-only normalization in the training script;
  - make speed/coherence diagnostics explicit because they are noisy auxiliary
    targets rather than the primary displacement objective.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_robust_dataset_v2 import (  # noqa: E402
    CHANNELS,
    COHERENCE_THRESHOLDS,
    DEFAULT_BINARY_HORIZONS,
    STAGES,
    RobustDatasetConfig,
    _catalog_rows,
    _class_balance_rows,
    _coherence_rows,
    _feature_tensor,
    _fit_normalization,
    _make_windows,
    _split_manifest_rows,
    _write_csv,
)


@dataclass(frozen=True)
class RawV4TrainableConfig:
    raw_root: Path
    output_dir: Path
    # 128 points discarded too much spatial diversity from the 2543-column
    # JB grid.  256 is still lightweight for windowed training and gives
    # the graph-conditioned model a materially denser native spatial view.
    max_points_per_source: int = 256
    anchor_stride: int = 1
    # The formal setting uses one 360-min physical history.  Keeping many
    # overlapping row/physical window variants inflated the manifest roughly
    # eightfold but the canonical trainer discarded most of them.  Extra
    # windows remain an explicit ablation, not the default training corpus.
    row_windows: tuple[int, ...] = ()
    physical_windows_minutes: tuple[float, ...] = (360.0,)
    binary_horizons_minutes: tuple[float, ...] = DEFAULT_BINARY_HORIZONS
    min_physical_coverage: float = 0.70
    train_fraction: float = 0.70
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    time_bins: int = 8
    min_mean_coherence_for_point: float = 0.02
    speed_policy: str = "excel_interval_to_rate"
    # A long acquisition outage is not a very long physical observation.  It
    # becomes a separate segment, so neither feature history nor a forecast
    # target can bridge it.  The 90-minute floor keeps ordinary QK jitter
    # (~15 min at most) inside one segment while splitting the 569-min JB
    # outage found in the raw files.
    segment_gap_factor: float = 4.0
    segment_gap_min_minutes: float = 90.0
    random_seed: int = 42


def _parse_timestamp_scalar(value) -> np.datetime64 | None:
    text = str(value).strip()
    if not text or text.lower() in {"nan", "nat", "none"}:
        return None
    for fmt in ("%Y_%m_%d_%H_%M_%S", "%Y_%m_%d_%H_%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return np.datetime64(datetime.strptime(text, fmt), "ns")
        except ValueError:
            pass
    parsed = pd.to_datetime(text, errors="coerce")
    if pd.isna(parsed):
        return None
    return np.datetime64(parsed.to_datetime64(), "ns")


def _parse_timestamp_column(values: pd.Series) -> np.ndarray | None:
    parsed: list[np.datetime64] = []
    for value in values.tolist():
        item = _parse_timestamp_scalar(value)
        if item is None:
            return None
        parsed.append(item)
    timestamps = np.asarray(parsed, dtype="datetime64[ns]").astype(np.int64)
    if len(timestamps) < 2 or not np.all(np.diff(timestamps) > 0):
        return None
    return timestamps


def _read_channel_xlsx(path: Path, fallback_timestamps_ns: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None, bool]:
    frame = pd.read_excel(path, header=None, engine="openpyxl")
    timestamps = _parse_timestamp_column(frame.iloc[:, 0])
    has_time_column = timestamps is not None
    values_frame = frame.iloc[:, 1:] if has_time_column else frame
    values = values_frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    if timestamps is None:
        timestamps = fallback_timestamps_ns
    return values, timestamps, has_time_column


def _read_event_time(path: Path) -> np.int64:
    text = path.read_text(encoding="utf-8").strip()
    parsed = _parse_timestamp_scalar(text)
    if parsed is None:
        raise ValueError(f"Cannot parse landslide time from {path}: {text!r}")
    return np.asarray(parsed, dtype="datetime64[ns]").astype(np.int64)


def _native_cadence_minutes(timestamps_ns: np.ndarray) -> float:
    diffs = np.diff(timestamps_ns.astype(np.int64)) / 60e9
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if len(diffs) == 0:
        return 1.0
    return float(np.median(diffs))


def _validate_channel_alignment(
    values: np.ndarray,
    channel_timestamps_ns: np.ndarray | None,
    reference_timestamps_ns: np.ndarray,
    channel_name: str,
) -> tuple[np.ndarray, dict[str, object]]:
    """Validate a channel against displacement time instead of truncating it.

    Silent ``min(row_count)`` truncation can turn one shifted Excel sheet into
    a superficially trainable but physically invalid target.  A channel that
    has timestamps must match the displacement clock exactly.  A channel with
    no timestamp column (the current QK coherence sheet) is allowed only
    when its row count is identical, and that row-order assumption is recorded
    in dataset metadata.
    """

    values = np.asarray(values, dtype=np.float32)
    reference = np.asarray(reference_timestamps_ns, dtype=np.int64)
    if values.ndim != 2:
        raise ValueError(f"{channel_name} values must be 2-D [time, space], got {values.shape}")
    if channel_timestamps_ns is None:
        if values.shape[0] != len(reference):
            raise ValueError(
                f"{channel_name} has no timestamp column and row count {values.shape[0]} "
                f"does not equal displacement row count {len(reference)}"
            )
        return values, {
            "alignment": "row_order_assumed_no_timestamp_column",
            "rows": int(values.shape[0]),
            "matches_displacement_clock": True,
        }
    channel_timestamps = np.asarray(channel_timestamps_ns, dtype=np.int64)
    if values.shape[0] != len(channel_timestamps):
        raise ValueError(
            f"{channel_name} values/time rows disagree: {values.shape[0]} vs {len(channel_timestamps)}"
        )
    if len(channel_timestamps) != len(reference) or not np.array_equal(channel_timestamps, reference):
        raise ValueError(
            f"{channel_name} timestamps are not exactly aligned with displacement. "
            "Refuse to silently truncate or row-shift the physical channels."
        )
    return values, {
        "alignment": "exact_timestamp_match",
        "rows": int(values.shape[0]),
        "matches_displacement_clock": True,
    }


def _drop_trailing_empty_spatial_columns(
    values: np.ndarray,
    channel_name: str,
) -> tuple[np.ndarray, int]:
    """Drop only workbook-formatting columns that are entirely empty.

    JB ``speed_curve.xlsx`` contains four all-NaN columns after the last
    valid spatial series.  These are sheet tail formatting, not monitoring
    points.  Removing them explicitly is safe; any non-empty width mismatch is
    still rejected by the strict grid check below.
    """

    values = np.asarray(values, dtype=np.float32)
    finite_columns = np.flatnonzero(np.isfinite(values).any(axis=0))
    if not len(finite_columns):
        raise ValueError(f"{channel_name} contains no finite spatial column")
    keep = int(finite_columns[-1]) + 1
    removed = int(values.shape[1] - keep)
    return values[:, :keep], removed


def _segment_ids_from_timestamps(
    timestamps_ns: np.ndarray,
    native_cadence_min: float,
    gap_factor: float,
    minimum_gap_minutes: float,
) -> tuple[np.ndarray, dict[str, object]]:
    """Split a source at acquisition outages that cannot be temporal context."""

    timestamps = np.asarray(timestamps_ns, dtype=np.int64)
    gaps = np.diff(timestamps) / 60e9
    threshold = max(float(minimum_gap_minutes), float(gap_factor) * float(native_cadence_min))
    breaks = np.flatnonzero(gaps > threshold).astype(np.int64)
    segment_ids = np.zeros(len(timestamps), dtype=np.int16)
    for segment, boundary in enumerate(breaks, start=1):
        segment_ids[int(boundary) + 1 :] = int(segment)
    return segment_ids, {
        "segment_count": int(len(breaks) + 1),
        "gap_threshold_minutes": float(threshold),
        "break_after_row_indices": [int(index) for index in breaks.tolist()],
        "break_gap_minutes": [float(gaps[index]) for index in breaks.tolist()],
    }


def _segment_aware_feature_tensor(
    raw: np.ndarray,
    timestamps_ns: np.ndarray,
    native_cadence_min: float,
    segment_ids: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Create causal engineered features independently inside each segment."""

    segments = np.asarray(segment_ids, dtype=np.int16)
    tensor: np.ndarray | None = None
    names: list[str] | None = None
    for segment in np.unique(segments).tolist():
        rows = np.flatnonzero(segments == int(segment))
        if not len(rows):
            continue
        start, end = int(rows[0]), int(rows[-1]) + 1
        local_tensor, local_names = _feature_tensor(
            raw[start:end],
            timestamps_ns[start:end],
            native_cadence_min,
        )
        if tensor is None:
            tensor = np.full(
                (raw.shape[0], raw.shape[1], local_tensor.shape[-1]),
                np.nan,
                dtype=np.float32,
            )
            names = list(local_names)
        tensor[start:end] = local_tensor
    if tensor is None or names is None:
        raise ValueError("No non-empty temporal segment available for feature construction")
    return tensor, names


def _rank01(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    out = np.full(len(values), 0.5, dtype=np.float32)
    if finite.sum() <= 1:
        return out
    order = np.argsort(values[finite], kind="mergesort")
    local = np.empty(int(finite.sum()), dtype=np.float64)
    local[order] = np.linspace(0.0, 1.0, int(finite.sum()))
    out[finite] = local.astype(np.float32)
    return out


def _select_diverse_points(raw: np.ndarray, max_points: int, min_mean_coherence: float) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    point_count = int(raw.shape[1])
    all_points = np.arange(point_count, dtype=np.int64)
    displacement = raw[..., 0]
    speed = raw[..., 1]
    coherence = np.clip(raw[..., 2], 0.0, 1.0)
    disp_range = np.nanpercentile(displacement, 95, axis=0) - np.nanpercentile(displacement, 5, axis=0)
    speed_p95 = np.nanpercentile(np.abs(speed), 95, axis=0)
    mean_coh = np.nanmean(coherence, axis=0)
    valid = np.isfinite(disp_range) & np.isfinite(speed_p95) & np.isfinite(mean_coh) & (mean_coh >= min_mean_coherence)
    candidates = all_points[valid]
    if len(candidates) == 0:
        candidates = all_points
    if max_points <= 0 or len(candidates) <= max_points:
        selected = np.sort(candidates)
    else:
        score = 0.58 * _rank01(disp_range) + 0.32 * _rank01(speed_p95) + 0.10 * _rank01(mean_coh)
        # Preserve a predominantly uniform spatial skeleton.  The previous
        # 45%-uniform/55%-top-score rule could duplicate selected columns and
        # make the remaining neighbourhood highly non-uniform.  A 75% spatial
        # skeleton plus 25% informative points preserves both coverage and
        # high-deformation regimes.
        spatial_count = max(8, int(round(max_points * 0.75)))
        positions = np.linspace(0, len(candidates) - 1, min(spatial_count, len(candidates)))
        spatial = candidates[np.unique(np.rint(positions).astype(np.int64))]
        ranked = candidates[np.argsort(score[candidates], kind="mergesort")[::-1]]
        chosen = set(int(value) for value in spatial.tolist())
        for value in ranked.tolist():
            if len(chosen) >= max_points:
                break
            chosen.add(int(value))
        # Defensive fill: ties or duplicate rounded locations must never leave
        # the selected set smaller than the requested capacity.
        if len(chosen) < max_points:
            for value in candidates.tolist():
                if len(chosen) >= max_points:
                    break
                chosen.add(int(value))
        selected = np.sort(np.asarray(sorted(chosen), dtype=np.int64)[:max_points])
    stats = {
        "original_point_id": selected.astype(np.int64),
        "disp_range": disp_range[selected].astype(np.float32),
        "speed_p95": speed_p95[selected].astype(np.float32),
        "mean_coherence": mean_coh[selected].astype(np.float32),
        "selection_strategy": np.asarray(
            ["uniform_spatial_75pct_plus_deformation_score_25pct"] * len(selected),
            dtype=object,
        ),
    }
    return selected, stats


def _source_splits_by_row(time_count: int, train_fraction: float, val_fraction: float) -> dict[str, dict[str, int]]:
    train_end = max(2, int(round(time_count * train_fraction)))
    val_end = max(train_end + 1, int(round(time_count * (train_fraction + val_fraction))))
    val_end = min(val_end, time_count - 1)
    return {
        "train": {"time_index_start": 0, "time_index_end_exclusive": train_end},
        "val": {"time_index_start": train_end, "time_index_end_exclusive": val_end},
        "test": {"time_index_start": val_end, "time_index_end_exclusive": time_count},
    }


def _load_raw_cases(cfg: RawV4TrainableConfig) -> tuple[list[dict], list[dict]]:
    cases: list[dict] = []
    catalog_rows: list[dict] = []
    source_dirs = sorted(path for path in cfg.raw_root.iterdir() if path.is_dir())
    if not source_dirs:
        raise FileNotFoundError(f"No raw source directories found under {cfg.raw_root}")
    for case_index, directory in enumerate(source_dirs):
        disp, timestamps, disp_has_time = _read_channel_xlsx(directory / "displacement_curve.xlsx")
        if timestamps is None:
            raise ValueError(f"displacement_curve.xlsx must contain a time column: {directory}")
        speed, speed_ts, speed_has_time = _read_channel_xlsx(directory / "speed_curve.xlsx", timestamps)
        coh, coh_ts, coh_has_time = _read_channel_xlsx(directory / "coherence.xlsx", timestamps)
        timestamps = timestamps.astype(np.int64)
        speed, speed_alignment = _validate_channel_alignment(
            speed,
            speed_ts if speed_has_time else None,
            timestamps,
            "speed",
        )
        coh, coherence_alignment = _validate_channel_alignment(
            coh,
            coh_ts if coh_has_time else None,
            timestamps,
            "coherence",
        )
        disp, disp_trailing_empty = _drop_trailing_empty_spatial_columns(disp, "displacement")
        speed, speed_trailing_empty = _drop_trailing_empty_spatial_columns(speed, "speed")
        coh, coherence_trailing_empty = _drop_trailing_empty_spatial_columns(coh, "coherence")
        speed_alignment["trailing_all_nan_columns_dropped"] = int(speed_trailing_empty)
        coherence_alignment["trailing_all_nan_columns_dropped"] = int(coherence_trailing_empty)
        if disp.shape[0] != len(timestamps):
            raise ValueError(
                f"displacement values/time rows disagree for {directory}: {disp.shape[0]} vs {len(timestamps)}"
            )
        widths = {"displacement": int(disp.shape[1]), "speed": int(speed.shape[1]), "coherence": int(coh.shape[1])}
        if len(set(widths.values())) != 1:
            raise ValueError(
                f"Spatial-column mismatch in {directory}; channels must share grid columns, got {widths}. "
                "Refuse to silently truncate a spatial field."
            )
        time_count = int(len(timestamps))
        point_count = int(disp.shape[1])
        speed_channel, speed_diagnostics = _prepare_speed_channel(
            displacement=disp,
            excel_speed=speed,
            timestamps_ns=timestamps,
            policy=str(cfg.speed_policy),
        )
        raw_full = np.stack(
            [
                disp,
                speed_channel,
                np.clip(coh, 0.0, 1.0),
            ],
            axis=-1,
        ).astype(np.float32)
        selected_points, point_stats = _select_diverse_points(
            raw_full,
            max_points=max(1, int(cfg.max_points_per_source)),
            min_mean_coherence=float(cfg.min_mean_coherence_for_point),
        )
        raw = raw_full[:, selected_points, :].astype(np.float32)
        event_ns = int(_read_event_time(directory / "Landslide_time.txt"))
        event_index = int(np.searchsorted(timestamps, event_ns))
        event_index = int(np.clip(event_index, 0, len(timestamps) - 1))
        native_cadence = _native_cadence_minutes(timestamps)
        segment_ids, segment_diagnostics = _segment_ids_from_timestamps(
            timestamps,
            native_cadence,
            float(cfg.segment_gap_factor),
            float(cfg.segment_gap_min_minutes),
        )
        feature_tensor, feature_names = _segment_aware_feature_tensor(
            raw,
            timestamps,
            native_cadence,
            segment_ids,
        )
        metadata = {
            "source_directory": str(directory.resolve()),
            "resampled": False,
            "resampling_method": "raw_excel_native_cadence",
            "splits": _source_splits_by_row(
                len(timestamps),
                float(cfg.train_fraction),
                float(cfg.val_fraction),
            ),
            "raw_excel_shapes": {
                "displacement": list(disp.shape),
                "speed": list(speed.shape),
                "coherence": list(coh.shape),
                "common_time_count": int(time_count),
                "common_point_count_before_selection": int(point_count),
                "selected_point_count": int(raw.shape[1]),
            },
            "time_column_detected": {
                "displacement": bool(disp_has_time),
                "speed": bool(speed_has_time),
                "coherence": bool(coh_has_time),
            },
            "trailing_all_nan_spatial_columns_dropped": {
                "displacement": int(disp_trailing_empty),
                "speed": int(speed_trailing_empty),
                "coherence": int(coherence_trailing_empty),
            },
            "channel_alignment": {
                "speed": speed_alignment,
                "coherence": coherence_alignment,
            },
            "temporal_segmentation": segment_diagnostics,
            "speed_policy": str(cfg.speed_policy),
            "speed_diagnostics": speed_diagnostics,
            "selected_original_point_id": point_stats["original_point_id"].astype(int).tolist(),
        }
        source_id = directory.name.replace(" ", "_")
        case = {
            "case_index": case_index,
            "source_id": source_id,
            "site_id": source_id,
            "event_id": f"{source_id}_event_001",
            "directory": str(directory.resolve()),
            "base": {
                "event_index": event_index,
                "cadence_minutes": native_cadence,
            },
            "metadata": metadata,
            "raw": raw,
            "timestamps_ns": timestamps,
            "event_time_ns": event_ns,
            "event_time": str(np.asarray(event_ns, dtype="datetime64[ns]")),
            "segment_ids": segment_ids,
            "native_cadence_min": native_cadence,
            "feature_tensor": feature_tensor,
            "feature_names": feature_names,
            "selected_original_point_id": point_stats["original_point_id"],
        }
        cases.append(case)
        catalog_rows.append(
            {
                "source_id": source_id,
                "raw_directory": str(directory),
                "time_count": int(time_count),
                "common_point_count_before_selection": int(point_count),
                "selected_point_count": int(raw.shape[1]),
                "native_cadence_min": float(native_cadence),
                "event_time": case["event_time"],
                "event_index": int(event_index),
                "displacement_has_time_column": bool(disp_has_time),
                "speed_has_time_column": bool(speed_has_time),
                "coherence_has_time_column": bool(coh_has_time),
                "speed_alignment": str(speed_alignment["alignment"]),
                "coherence_alignment": str(coherence_alignment["alignment"]),
                "displacement_trailing_all_nan_columns_dropped": int(disp_trailing_empty),
                "speed_trailing_all_nan_columns_dropped": int(speed_trailing_empty),
                "coherence_trailing_all_nan_columns_dropped": int(coherence_trailing_empty),
                "segment_count": int(segment_diagnostics["segment_count"]),
                "segment_gap_threshold_minutes": float(segment_diagnostics["gap_threshold_minutes"]),
                "segment_break_count": int(len(segment_diagnostics["break_after_row_indices"])),
                "speed_policy": str(cfg.speed_policy),
                **speed_diagnostics,
            }
        )
    reference = cases[0]["feature_names"]
    for case in cases:
        if case["feature_names"] != reference:
            raise ValueError(f"Feature mismatch in {case['source_id']}")
    return cases, catalog_rows


def _prepare_speed_channel(
    displacement: np.ndarray,
    excel_speed: np.ndarray,
    timestamps_ns: np.ndarray,
    policy: str,
) -> tuple[np.ndarray, dict[str, float | str]]:
    """Return the model speed channel with an explicit, auditable unit policy.

    The raw Excel ``speed_curve.xlsx`` values in the current JB/QK data
    are per-acquisition displacement increments: current acquisition relative
    to the previous acquisition.  The older V2 preprocessing converted this
    interval increment to a per-minute deformation rate before saving
    ``base_data.npz``.  Joint training across sources with different cadences
    requires the same rate contract, otherwise QK (~6.63 min) and JB
    (~19 min) encode different physical quantities in one channel.
    External workbooks can contain per-minute rates directly. Their
    registry explicitly selects ``raw_excel_rate`` to avoid dividing twice.
    """

    policy = str(policy).strip().lower()
    allowed = {"excel_interval_to_rate", "displacement_rate", "raw_excel_interval", "raw_excel_rate"}
    if policy not in allowed:
        raise ValueError(f"speed_policy must be one of {sorted(allowed)}, got {policy!r}")

    displacement = displacement.astype(np.float32, copy=False)
    excel_speed = excel_speed.astype(np.float32, copy=False)
    dt = np.diff(timestamps_ns.astype(np.int64)) / 60e9
    valid_dt = np.isfinite(dt) & (dt > 0)

    excel_rate = (excel_speed.copy() if policy == "raw_excel_rate"
                  else np.zeros_like(excel_speed, dtype=np.float32))
    disp_rate = np.zeros_like(displacement, dtype=np.float32)
    if len(dt):
        safe_dt = np.where(valid_dt, dt, np.nan).astype(np.float32)
        if policy != "raw_excel_rate":
            excel_rate[1:] = excel_speed[1:] / safe_dt[:, None]
        disp_rate[1:] = (displacement[1:] - displacement[:-1]) / safe_dt[:, None]

    if policy == "raw_excel_rate":
        speed_channel = excel_rate.copy()
        output_unit = "supplied_excel_displacement_rate_per_minute"
    elif policy == "raw_excel_interval":
        speed_channel = excel_speed.copy()
        output_unit = "interval_displacement_increment"
    elif policy == "displacement_rate":
        speed_channel = disp_rate
        output_unit = "displacement_rate_from_cumulative_displacement_per_minute"
    else:
        # Default: respect the supplied speed file while converting its
        # interval increment to the same per-minute rate used by V2.
        speed_channel = excel_rate
        missing = ~np.isfinite(speed_channel)
        if missing.any():
            speed_channel = speed_channel.copy()
            speed_channel[missing] = disp_rate[missing]
        output_unit = "excel_interval_displacement_increment_divided_by_dt_minutes"

    if len(dt):
        finite = np.isfinite(excel_rate[1:]) & np.isfinite(disp_rate[1:]) & valid_dt[:, None]
        a = excel_rate[1:][finite]
        b = disp_rate[1:][finite]
    else:
        a = np.asarray([], dtype=np.float32)
        b = np.asarray([], dtype=np.float32)
    if a.size > 2 and float(np.nanstd(a)) > 1e-12 and float(np.nanstd(b)) > 1e-12:
        corr = float(np.corrcoef(a.astype(np.float64), b.astype(np.float64))[0, 1])
        median_abs_diff = float(np.nanmedian(np.abs(a - b)))
        p99_abs_diff = float(np.nanpercentile(np.abs(a - b), 99))
    else:
        corr = float("nan")
        median_abs_diff = float("nan")
        p99_abs_diff = float("nan")

    speed_channel = np.where(np.isfinite(speed_channel), speed_channel, np.nan).astype(np.float32)
    diagnostics = {
        "speed_input_policy": policy,
        "speed_output_unit": output_unit,
        "speed_excel_rate_vs_displacement_rate_corr": corr,
        "speed_excel_rate_vs_displacement_rate_median_abs_diff": median_abs_diff,
        "speed_excel_rate_vs_displacement_rate_p99_abs_diff": p99_abs_diff,
        "speed_channel_std_after_policy": float(np.nanstd(speed_channel)),
        "speed_channel_p99_abs_after_policy": float(np.nanpercentile(np.abs(speed_channel), 99)),
    }
    return speed_channel, diagnostics


def _assign_points(points: np.ndarray, train_fraction: float, val_fraction: float, test_fraction: float, seed: int):
    points = np.sort(np.unique(points.astype(np.int64)))
    if len(points) == 0:
        return {name: points for name in ("train", "val", "test")}
    rng = np.random.default_rng(seed)
    shuffled = np.array(points, copy=True)
    rng.shuffle(shuffled)
    total = max(float(train_fraction + val_fraction + test_fraction), 1e-12)
    train_fraction /= total
    val_fraction /= total
    test_fraction /= total
    n = len(shuffled)
    n_val = max(1, int(round(val_fraction * n))) if n >= 2 else 0
    n_test = max(1, int(round(test_fraction * n))) if n >= 3 else 0
    while n_val + n_test > n - 1:
        if n_test > 1:
            n_test -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            break
    return {
        "val": np.sort(shuffled[:n_val]),
        "test": np.sort(shuffled[n_val : n_val + n_test]),
        "train": np.sort(shuffled[n_val + n_test :]),
    }


def _assign_rows_time_stratified(rows: np.ndarray, cfg: RawV4TrainableConfig, seed: int):
    rows = np.sort(np.unique(rows.astype(np.int64)))
    result = {"train": [], "val": [], "test": []}
    if len(rows) == 0:
        return {key: np.empty(0, dtype=np.int64) for key in result}
    total = max(float(cfg.train_fraction + cfg.val_fraction + cfg.test_fraction), 1e-12)
    val_fraction = float(cfg.val_fraction) / total
    test_fraction = float(cfg.test_fraction) / total
    for bin_id, row_bin in enumerate(np.array_split(rows, max(1, min(int(cfg.time_bins), len(rows))))):
        row_bin = np.asarray(row_bin, dtype=np.int64)
        if len(row_bin) == 0:
            continue
        rng = np.random.default_rng(seed + bin_id * 9173)
        shuffled = np.array(row_bin, copy=True)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_val = max(1, int(round(val_fraction * n))) if n >= 2 else 0
        n_test = max(1, int(round(test_fraction * n))) if n >= 3 else 0
        while n_val + n_test > n - 1:
            if n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                break
        result["val"].extend(shuffled[:n_val].astype(int).tolist())
        result["test"].extend(shuffled[n_val : n_val + n_test].astype(int).tolist())
        result["train"].extend(shuffled[n_val + n_test :].astype(int).tolist())
    return {key: np.sort(np.unique(np.asarray(values, dtype=np.int64))) for key, values in result.items()}


def _assign_rows_walk_forward(rows: np.ndarray, cfg: RawV4TrainableConfig):
    rows = np.sort(np.unique(rows.astype(np.int64)))
    if len(rows) == 0:
        return {key: rows for key in ("train", "val", "test")}
    total = max(float(cfg.train_fraction + cfg.val_fraction + cfg.test_fraction), 1e-12)
    train_fraction = float(cfg.train_fraction) / total
    val_fraction = float(cfg.val_fraction) / total
    n_train = max(1, int(round(train_fraction * len(rows))))
    n_val = max(1, int(round(val_fraction * len(rows)))) if len(rows) >= 3 else 0
    while n_train + n_val > len(rows) - 1 and n_val > 0:
        n_val -= 1
    return {
        "train": rows[:n_train],
        "val": rows[n_train : n_train + n_val],
        "test": rows[n_train + n_val :],
    }


def _indices_from_assignments(samples: dict[str, np.ndarray], assignments: dict[int, dict[str, np.ndarray]], key: str):
    source_index = np.asarray(samples["source_index"], dtype=np.int64)
    values = np.asarray(samples[key], dtype=np.int64)
    result = {"train": [], "val": [], "test": []}
    for source, split_values in assignments.items():
        for split_name, selected in split_values.items():
            mask = (source_index == int(source)) & np.isin(values, np.asarray(selected, dtype=np.int64))
            result[split_name].extend(np.flatnonzero(mask).astype(np.int64).tolist())
    return {name: np.sort(np.asarray(indices, dtype=np.int64)) for name, indices in result.items()}


def _make_trainable_splits(cases: list[dict], samples: dict[str, np.ndarray], cfg: RawV4TrainableConfig):
    source_index = np.asarray(samples["source_index"], dtype=np.int64)
    point_id = np.asarray(samples["point_id"], dtype=np.int64)
    end_index = np.asarray(samples["end_index"], dtype=np.int64)
    point_assignments = {}
    time_assignments = {}
    walk_assignments = {}
    for source in sorted(np.unique(source_index).astype(np.int64).tolist()):
        point_assignments[int(source)] = _assign_points(
            np.unique(point_id[source_index == source]),
            float(cfg.train_fraction),
            float(cfg.val_fraction),
            float(cfg.test_fraction),
            int(cfg.random_seed) + source * 1009,
        )
        rows = np.unique(end_index[source_index == source])
        time_assignments[int(source)] = _assign_rows_time_stratified(rows, cfg, int(cfg.random_seed) + source * 1777)
        walk_assignments[int(source)] = _assign_rows_walk_forward(rows, cfg)
    splits = {
        "joint_all_sources": _indices_from_assignments(samples, point_assignments, "point_id"),
        "joint_all_sources_time_stratified": _indices_from_assignments(samples, time_assignments, "end_index"),
        "joint_all_sources_walk_forward": _indices_from_assignments(samples, walk_assignments, "end_index"),
    }
    native_split = np.full(len(samples["sample_id"]), "ignore", dtype=object)
    time_split = np.full(len(samples["sample_id"]), "ignore", dtype=object)
    walk_split = np.full(len(samples["sample_id"]), "ignore", dtype=object)
    for split_name, indices in splits["joint_all_sources"].items():
        native_split[np.asarray(indices, dtype=np.int64)] = split_name
    for split_name, indices in splits["joint_all_sources_time_stratified"].items():
        time_split[np.asarray(indices, dtype=np.int64)] = split_name
    for split_name, indices in splits["joint_all_sources_walk_forward"].items():
        walk_split[np.asarray(indices, dtype=np.int64)] = split_name
    samples["native_split"] = native_split
    samples["split"] = native_split.copy()
    samples["time_stratified_split"] = time_split
    samples["walk_forward_split"] = walk_split
    return splits


def _add_v4_sample_fields(cases: list[dict], samples: dict[str, np.ndarray]) -> None:
    n = len(samples["sample_id"])
    source_index = np.asarray(samples["source_index"], dtype=np.int64)
    point_id = np.asarray(samples["point_id"], dtype=np.int64)
    disp_q = np.zeros(n, dtype=np.float32)
    speed_q = np.zeros(n, dtype=np.float32)
    coh_q = np.zeros(n, dtype=np.float32)
    for source in sorted(np.unique(source_index).astype(np.int64).tolist()):
        case = cases[int(source)]
        raw = case["raw"]
        local_points = np.unique(point_id[source_index == source]).astype(np.int64)
        disp_range = np.nanpercentile(raw[..., 0], 95, axis=0) - np.nanpercentile(raw[..., 0], 5, axis=0)
        speed_p95 = np.nanpercentile(np.abs(raw[..., 1]), 95, axis=0)
        mean_coh = np.nanmean(raw[..., 2], axis=0)
        d_rank = _rank01(disp_range)
        s_rank = _rank01(speed_p95)
        c_rank = _rank01(mean_coh)
        local = np.where(source_index == source)[0]
        disp_q[local] = d_rank[point_id[local]]
        speed_q[local] = s_rank[point_id[local]]
        coh_q[local] = c_rank[point_id[local]]
    missing = np.asarray(samples.get("missing_ratio", np.zeros(n)), dtype=np.float32)
    low_coh = np.asarray(samples.get("low_coherence_ratio", np.zeros(n)), dtype=np.float32)
    mean_coh = np.asarray(samples.get("mean_coherence", np.ones(n)), dtype=np.float32)
    max_gap = np.asarray(samples.get("max_gap_minutes", np.zeros(n)), dtype=np.float32)
    native_cadence = np.maximum(np.asarray(samples.get("native_cadence_min", np.ones(n)), dtype=np.float32), 1e-6)
    max_gap_ratio = np.clip(max_gap / native_cadence, 0.0, 8.0).astype(np.float32)
    quality_score = np.clip(mean_coh * (1.0 - missing) * (1.0 - 0.5 * low_coh), 0.0, 1.0).astype(np.float32)
    quality_flag = np.where(
        (missing > 0.50) | (mean_coh < 0.05),
        "reject",
        np.where((missing > 0.20) | (mean_coh < 0.30) | (low_coh > 0.75), "suspect", "good"),
    ).astype(object)
    samples["quality_score"] = quality_score
    samples["quality_flag"] = quality_flag
    samples["quality_reject"] = (quality_flag == "reject")
    samples["quality_suspect"] = (quality_flag == "suspect")
    samples["max_gap_ratio_clipped"] = max_gap_ratio
    samples["point_displacement_range_quantile"] = disp_q
    samples["point_speed_p95_quantile"] = speed_q
    samples["point_mean_coherence_quantile"] = coh_q
    samples["deformation_intensity"] = (0.65 * disp_q + 0.35 * speed_q).astype(np.float32)
    samples["deformation_regime"] = np.where(
        samples["deformation_intensity"] >= 0.66,
        "high",
        np.where(samples["deformation_intensity"] >= 0.33, "mid", "low"),
    ).astype(object)
    samples["domain_role"] = np.asarray(["raw_v5_precision_joint_forecast_window"] * n, dtype=object)
    samples["normalization_id"] = np.asarray(["raw_v5_precision_train_only"] * n, dtype=object)


def _nearest_future_index(timestamps_ns: np.ndarray, end_index: int, horizon_min: float, native_cadence_min: float):
    if end_index < 0 or end_index >= len(timestamps_ns) - 1:
        return -1, math.nan
    desired = int(timestamps_ns[end_index]) + int(round(float(horizon_min) * 60.0 * 1e9))
    pos = int(np.searchsorted(timestamps_ns, desired))
    candidates = [idx for idx in (pos - 1, pos, pos + 1) if end_index < idx < len(timestamps_ns)]
    if not candidates:
        return -1, math.nan
    best = min(candidates, key=lambda idx: abs(int(timestamps_ns[idx]) - desired))
    actual = (int(timestamps_ns[best]) - int(timestamps_ns[end_index])) / 60e9
    if actual <= 0 or abs(actual - float(horizon_min)) > max(2.0, 0.85 * float(native_cadence_min)):
        return -1, math.nan
    return int(best), float(actual)


def _auxiliary_channel_diagnostics(cases: list[dict], horizons: tuple[float, ...]) -> list[dict]:
    rows: list[dict] = []
    for case in cases:
        raw = case["raw"]
        timestamps = case["timestamps_ns"]
        cadence = float(case["native_cadence_min"])
        for channel_index, channel in enumerate(CHANNELS):
            for horizon in horizons:
                targets = []
                persistence = []
                for end in range(raw.shape[0] - 1):
                    target_index, _ = _nearest_future_index(timestamps, end, float(horizon), cadence)
                    if target_index < 0:
                        continue
                    if int(case["segment_ids"][end]) != int(case["segment_ids"][target_index]):
                        continue
                    y = raw[target_index, :, channel_index]
                    p = raw[end, :, channel_index]
                    finite = np.isfinite(y) & np.isfinite(p)
                    if finite.any():
                        targets.append(y[finite])
                        persistence.append(p[finite])
                if targets:
                    y_all = np.concatenate(targets).astype(np.float64)
                    p_all = np.concatenate(persistence).astype(np.float64)
                    std = float(np.nanstd(y_all))
                    rmse = float(np.sqrt(np.nanmean((p_all - y_all) ** 2)))
                    corr = float(np.corrcoef(y_all, p_all)[0, 1]) if len(y_all) > 2 and std > 1e-12 else math.nan
                    rows.append(
                        {
                            "source_id": case["source_id"],
                            "channel": channel,
                            "horizon_minutes": float(horizon),
                            "target_std": std,
                            "persistence_rmse": rmse,
                            "persistence_rmse_over_target_std": rmse / max(std, 1e-8),
                            "target_last_corr": corr,
                            "n_values": int(len(y_all)),
                            "interpretation": (
                                "hard_auxiliary_target"
                                if channel != "displacement" and (not np.isfinite(corr) or corr < 0.35)
                                else "learnable_or_primary"
                            ),
                        }
                    )
    return rows


def _split_summary_rows(samples: dict[str, np.ndarray], splits: dict[str, dict[str, np.ndarray]]) -> list[dict]:
    rows = []
    for experiment, split_dict in splits.items():
        for split_name, indices in split_dict.items():
            indices = np.asarray(indices, dtype=np.int64)
            if len(indices) == 0:
                rows.append({"experiment": experiment, "split": split_name, "count": 0})
                continue
            for source_id in sorted(set(samples["source_id"][indices].tolist())):
                local = indices[samples["source_id"][indices] == source_id]
                rows.append(
                    {
                        "experiment": experiment,
                        "split": split_name,
                        "source_id": str(source_id),
                        "count": int(len(local)),
                        "unique_points": int(len(np.unique(samples["point_id"][local]))),
                        "unique_origins": int(len(np.unique(samples["end_index"][local]))),
                        "end_index_min": int(np.min(samples["end_index"][local])),
                        "end_index_max": int(np.max(samples["end_index"][local])),
                        "quality_score_mean": float(np.mean(samples["quality_score"][local])),
                    }
                )
    return rows


def _leakage_audit(samples: dict[str, np.ndarray], splits: dict[str, dict[str, np.ndarray]], normalization: dict) -> dict:
    audit = {"ok": True, "experiments": {}}
    for experiment, split_dict in splits.items():
        sample_sets = {
            split: set(samples["sample_id"][np.asarray(indices, dtype=np.int64)].astype(int).tolist())
            for split, indices in split_dict.items()
        }
        overlap = {
            "train_val": len(sample_sets["train"] & sample_sets["val"]),
            "train_test": len(sample_sets["train"] & sample_sets["test"]),
            "val_test": len(sample_sets["val"] & sample_sets["test"]),
        }
        train_sources = sorted(set(samples["source_id"][split_dict["train"]].tolist())) if len(split_dict["train"]) else []
        ok = not any(overlap.values())
        audit["ok"] = audit["ok"] and ok
        note = (
            "walk-forward uses a chronological time split: monitoring points "
            "may repeat, but forecast origins and used target rows are disjoint"
            if str(experiment) == "joint_all_sources_walk_forward"
            else "joint_all_sources uses spatial-point split: temporal coverage "
            "intentionally appears in all splits without sample overlap"
        )
        audit["experiments"][experiment] = {
            "ok": bool(ok),
            "sample_overlap": overlap,
            "scaler_fit_sources": normalization[experiment].get("scaler_fit_sources", []),
            "train_sources": train_sources,
            "note": note,
        }
    return audit


def _temporal_segment_audit(cases: list[dict], samples: dict[str, np.ndarray]) -> dict[str, object]:
    """Verify that generated histories never bridge a marked long outage."""

    rows: list[dict[str, object]] = []
    source_index = np.asarray(samples["source_index"], dtype=np.int64)
    start = np.asarray(samples["start_index"], dtype=np.int64)
    end = np.asarray(samples["end_index"], dtype=np.int64)
    for index, case in enumerate(cases):
        local = np.flatnonzero(source_index == int(index))
        segment_ids = np.asarray(case["segment_ids"], dtype=np.int16)
        crossings = int(np.sum(segment_ids[start[local]] != segment_ids[end[local]])) if len(local) else 0
        rows.append(
            {
                "source_id": str(case["source_id"]),
                "segment_count": int(np.max(segment_ids) + 1) if len(segment_ids) else 0,
                "window_count": int(len(local)),
                "cross_segment_window_count": crossings,
                "ok": bool(crossings == 0),
            }
        )
    return {"ok": bool(all(row["ok"] for row in rows)), "sources": rows}


def build(cfg: RawV4TrainableConfig) -> dict[str, Path]:
    cases, raw_catalog_rows = _load_raw_cases(cfg)
    window_cfg = RobustDatasetConfig(
        processed_root=cfg.raw_root,
        output_dir=cfg.output_dir,
        point_stride=1,
        anchor_stride=int(cfg.anchor_stride),
        row_windows=tuple(int(v) for v in cfg.row_windows),
        physical_windows_minutes=tuple(float(v) for v in cfg.physical_windows_minutes),
        binary_horizons_minutes=tuple(float(v) for v in cfg.binary_horizons_minutes),
        min_physical_coverage=float(cfg.min_physical_coverage),
        random_seed=int(cfg.random_seed),
    )
    samples, manifest_rows = _make_windows(cases, window_cfg)
    _add_v4_sample_fields(cases, samples)
    splits = _make_trainable_splits(cases, samples, cfg)

    normalization = {}
    for experiment, split_dict in splits.items():
        stats = _fit_normalization(cases, samples, split_dict["train"])
        stats.update(
            {
                "fit_train_only": True,
                "scaler_fit_sources": sorted(set(samples["source_id"][split_dict["train"]].tolist())),
                "feature_names": cases[0]["feature_names"],
            }
        )
        normalization[experiment] = stats
    audit = _leakage_audit(samples, splits, normalization)
    audit["temporal_segment_audit"] = _temporal_segment_audit(cases, samples)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "processed_dataset": cfg.output_dir / "processed_dataset.pt",
        "raw_input_catalog": cfg.output_dir / "raw_input_catalog.csv",
        "event_catalog": cfg.output_dir / "event_catalog.csv",
        "window_manifest": cfg.output_dir / "window_manifest.csv",
        "split_summary": cfg.output_dir / "split_summary.csv",
        "split_manifest": cfg.output_dir / "split_manifest.csv",
        "coherence_quality_report": cfg.output_dir / "coherence_quality_report.csv",
        "class_balance_report": cfg.output_dir / "class_balance_report.csv",
        "auxiliary_channel_diagnostics": cfg.output_dir / "auxiliary_channel_diagnostics.csv",
        "normalization_stats": cfg.output_dir / "normalization_stats.json",
        "leakage_audit": cfg.output_dir / "leakage_audit.json",
        "final_report": cfg.output_dir / "README_RAW_V5_PRECISION.md",
    }
    _write_csv(paths["raw_input_catalog"], raw_catalog_rows)
    _write_csv(paths["event_catalog"], _catalog_rows(cases))
    _write_csv(paths["window_manifest"], manifest_rows)
    _write_csv(paths["split_summary"], _split_summary_rows(samples, splits))
    _write_csv(paths["split_manifest"], _split_manifest_rows(splits, samples))
    _write_csv(paths["coherence_quality_report"], _coherence_rows(cases))
    _write_csv(paths["class_balance_report"], _class_balance_rows(splits, samples, window_cfg))
    _write_csv(paths["auxiliary_channel_diagnostics"], _auxiliary_channel_diagnostics(cases, (20.0, 60.0, 120.0)))
    paths["normalization_stats"].write_text(json.dumps(normalization, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["leakage_audit"].write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    import torch

    dataset = {
        "protocol": "Raw V5 precision landslide forecasting dataset",
        "dataset_protocol": "raw_v5_precision_forecast",
        "config": {
            **asdict(cfg),
            "raw_root": str(cfg.raw_root.resolve()),
            "output_dir": str(cfg.output_dir.resolve()),
        },
        "feature_names": cases[0]["feature_names"],
        "channels": CHANNELS,
        "stage_mapping": STAGES,
        "binary_horizons_minutes": np.asarray(cfg.binary_horizons_minutes, dtype=np.float32),
        "cases": [
            {
                "source_id": case["source_id"],
                "event_id": case["event_id"],
                "timestamps_ns": case["timestamps_ns"],
                "event_time_ns": case["event_time_ns"],
                "native_cadence_min": case["native_cadence_min"],
                "segment_ids": case["segment_ids"].astype(np.int16),
                "feature_tensor": case["feature_tensor"].astype(np.float32),
                "raw": case["raw"].astype(np.float32),
                "selected_original_point_id": case["selected_original_point_id"].astype(np.int64),
                "metadata": case["metadata"],
            }
            for case in cases
        ],
        "samples": samples,
        "splits": splits,
        "normalization": normalization,
        "leakage_audit": audit,
        "recommended_training": {
            "script": "scripts/train_multiscale_forecast.py",
            "mode": "network",
            "scales_minutes": "360",
            "training_preset": "v2_like",
            "note": "Use spatial-point split for trainability; use joint_all_sources_walk_forward for strict temporal diagnostic.",
        },
    }
    torch.save(dataset, paths["processed_dataset"])
    paths["final_report"].write_text(
        "\n".join(
            [
                "# Raw V5 precision forecasting dataset",
                "",
                f"- sources: {len(cases)}",
                f"- samples/windows: {len(samples['sample_id'])}",
                f"- output: `{paths['processed_dataset']}`",
                "- split: `joint_all_sources` is a V2-like spatial-point split with full temporal coverage.",
                "- integrity: time-stamped channels must align exactly; timestamp-free coherence is accepted only with identical row count and an explicit row-order assumption.",
                "- gaps: long acquisition outages are split into independent segments; no history window or forecast target may cross a segment boundary.",
                "- space: source-native original point ids are retained after stratified point selection, so local graph distances remain meaningful.",
                "- V5 traits: point diversity, quality_score, deformation_intensity, original-grid spatial metadata, time_stratified and walk_forward diagnostic splits.",
                "- speed policy: raw Excel speed is an interval displacement increment; default `excel_interval_to_rate` converts it to per-minute rate by dividing by true `dt_minutes`, matching V2.",
                "- speed/coherence: see `auxiliary_channel_diagnostics.csv`; low autocorrelation or persistence_rmse/std near 1 means the auxiliary target is intrinsically noisy.",
                "",
                "Recommended training:",
                "",
                "```bash",
                "python scripts/train_multiscale_forecast.py \\",
                f"  --dataset-path {paths['processed_dataset'].as_posix()} \\",
                "  --output-dir outputs/raw_v5_precision_360 \\",
                "  --experiment joint \\",
                "  --mode network \\",
                "  --scales-minutes 360 \\",
                "  --learned-models all \\",
                "  --training-preset v2_like \\",
                "  --spatial-context-radius 1 \\",
                "  --displacement-backtrack-tolerance 0.35 \\",
                "  --epochs 80 \\",
                "  --samples-per-epoch 30000 \\",
                "  --batch-size 512 \\",
                "  --device cuda \\",
                "  --max-eval-samples 0",
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build raw Excel -> V5 precision forecast dataset.")
    parser.add_argument("--raw-root", default=str(PROJECT_ROOT / "data" / "raw"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "data" / "processed" / "raw_v5_precision"))
    parser.add_argument("--max-points-per-source", type=int, default=256)
    parser.add_argument("--anchor-stride", type=int, default=1)
    parser.add_argument(
        "--row-windows",
        default="",
        help="Optional comma-separated row-count windows for ablation; default stores none.",
    )
    parser.add_argument(
        "--physical-windows-minutes",
        default="360",
        help="Comma-separated physical lookbacks; default is the formal single 360-min window.",
    )
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--time-bins", type=int, default=8)
    parser.add_argument("--min-mean-coherence-for-point", type=float, default=0.02)
    parser.add_argument("--segment-gap-factor", type=float, default=4.0)
    parser.add_argument("--segment-gap-minutes", type=float, default=90.0)
    parser.add_argument(
        "--speed-policy",
        default="excel_interval_to_rate",
        choices=("excel_interval_to_rate", "displacement_rate", "raw_excel_interval", "raw_excel_rate"),
        help=(
            "How to construct the model speed channel. Default converts the "
            "Excel interval increment to a per-minute rate, matching V2."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = RawV4TrainableConfig(
        raw_root=Path(args.raw_root),
        output_dir=Path(args.output_dir),
        max_points_per_source=max(0, int(args.max_points_per_source)),
        anchor_stride=max(1, int(args.anchor_stride)),
        row_windows=tuple(int(item) for item in str(args.row_windows).split(",") if item.strip()),
        physical_windows_minutes=tuple(float(item) for item in str(args.physical_windows_minutes).split(",") if item.strip()),
        train_fraction=float(args.train_fraction),
        val_fraction=float(args.val_fraction),
        test_fraction=float(args.test_fraction),
        time_bins=max(1, int(args.time_bins)),
        min_mean_coherence_for_point=float(args.min_mean_coherence_for_point),
        speed_policy=str(args.speed_policy),
        segment_gap_factor=max(1.0, float(args.segment_gap_factor)),
        segment_gap_min_minutes=max(1.0, float(args.segment_gap_minutes)),
        random_seed=int(args.seed),
    )
    paths = build(cfg)
    print(json.dumps({key: str(value.resolve()) for key, value in paths.items()}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
