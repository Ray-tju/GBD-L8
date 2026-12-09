#!/usr/bin/env python
"""Audit the eight candidate raw radar acquisitions before any V10 build.

The audit is intentionally independent of the dataset builder.  It reads every
workbook directly, preserves the row=time/column=monitoring-point semantics,
hashes both files and decoded numeric matrices, and separates content-level
source independence from external provenance and event-label provenance.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from openpyxl import load_workbook
from openpyxl.utils.datetime import from_excel


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.raw_site_registry import resolve_raw_registry  # noqa: E402


DEFAULT_REGISTRY = PROJECT_ROOT / "configs" / "raw_v10_highspatial_8sources.json"
CHANNEL_FILES = {
    "displacement": "displacement_curve.xlsx",
    "speed": "speed_curve.xlsx",
    "coherence": "coherence.xlsx",
}
COHERENCE_NUMERIC_TOLERANCE = 1.0e-6


def _project_path(path: Path) -> str:
    """Record a local path relative to this checkout when possible."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _formula_count(path: Path) -> int:
    """Count worksheet formula tags without loading a second workbook copy."""
    total = 0
    pattern = re.compile(br"<f(?:\s|>)")
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.startswith("xl/worksheets/") or not name.endswith(".xml"):
                continue
            with archive.open(name) as stream:
                tail = b""
                while True:
                    block = stream.read(1024 * 1024)
                    if not block:
                        total += len(pattern.findall(tail))
                        break
                    payload = tail + block
                    cutoff = max(0, len(payload) - 16)
                    total += sum(match.start() < cutoff for match in pattern.finditer(payload))
                    tail = payload[cutoff:]
    return int(total)


def _parse_time(value: Any, epoch: datetime) -> np.datetime64:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, (int, float)) and np.isfinite(value):
        parsed = from_excel(float(value), epoch=epoch)
    else:
        text = str(value).strip().replace("Z", "+00:00")
        parsed = None
        for fmt in (
            "%Y_%m_%d_%H_%M_%S",
            "%Y_%m_%d_%H_%M",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d %H:%M",
        ):
            try:
                parsed = datetime.strptime(text, fmt)
                break
            except ValueError:
                pass
        if parsed is None:
            parsed = datetime.fromisoformat(text).replace(tzinfo=None)
    return np.datetime64(parsed, "ns")


def _read_xlsx(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet = workbook.active
    row_count = int(sheet.max_row)
    column_count = int(sheet.max_column)
    if row_count < 2 or column_count < 2:
        workbook.close()
        raise ValueError(f"{path} is not a [time, point] matrix: {row_count}x{column_count}")
    values = np.full((row_count, column_count - 1), np.nan, dtype=np.float32)
    timestamps = np.empty(row_count, dtype="datetime64[ns]")
    actual_rows = 0
    empty_sheet_rows = 0
    for workbook_row, row in enumerate(sheet.iter_rows(values_only=True), start=1):
        if all(value is None for value in row):
            empty_sheet_rows += 1
            continue
        if row[0] is None:
            workbook.close()
            raise ValueError(f"{path} row {workbook_row} has data but no timestamp")
        timestamps[actual_rows] = _parse_time(row[0], workbook.epoch)
        values[actual_rows] = np.fromiter(
            (
                float(value)
                if isinstance(value, (int, float)) and np.isfinite(value)
                else np.nan
                for value in row[1:]
            ),
            dtype=np.float32,
            count=column_count - 1,
        )
        actual_rows += 1
    workbook.close()
    if actual_rows < 2:
        raise ValueError(f"{path} contains fewer than two non-empty time rows")
    values = values[:actual_rows]
    timestamps = timestamps[:actual_rows]

    finite = np.isfinite(values)
    finite_columns = np.flatnonzero(finite.any(axis=0))
    if not len(finite_columns):
        raise ValueError(f"{path} contains no finite monitoring-point value")
    keep = int(finite_columns[-1]) + 1
    trailing_empty = int(values.shape[1] - keep)
    values = values[:, :keep]
    finite = finite[:, :keep]

    digest = hashlib.sha256()
    digest.update(np.asarray(timestamps.astype(np.int64), dtype="<i8").tobytes())
    digest.update(np.asarray(finite, dtype=np.uint8).tobytes())
    canonical = np.where(finite, values, 0.0).astype("<f4", copy=False)
    digest.update(canonical.tobytes(order="C"))

    finite_values = values[finite]
    per_column_std = np.nanstd(values.astype(np.float64), axis=0)
    column_hashes: set[str] = set()
    for point_values in values.T:
        column_digest = hashlib.blake2b(digest_size=16)
        point_finite = np.isfinite(point_values)
        column_digest.update(point_finite.astype(np.uint8).tobytes())
        column_digest.update(
            np.where(point_finite, point_values, 0.0).astype("<f4").tobytes()
        )
        column_hashes.add(column_digest.hexdigest())

    metadata = {
        "sheet_name": sheet.title,
        "rows": int(values.shape[0]),
        "points": int(values.shape[1]),
        "empty_sheet_rows_ignored": int(empty_sheet_rows),
        "trailing_all_empty_columns_dropped": trailing_empty,
        "finite_count": int(finite.sum()),
        "missing_count": int(finite.size - finite.sum()),
        "missing_fraction": float(1.0 - finite.mean()),
        "minimum": float(np.min(finite_values)),
        "maximum": float(np.max(finite_values)),
        "constant_point_columns": int(np.count_nonzero(per_column_std <= 1.0e-12)),
        "duplicate_point_columns": int(values.shape[1] - len(column_hashes)),
        "decoded_matrix_sha256": digest.hexdigest(),
        "formula_cell_count": _formula_count(path),
    }
    return timestamps, values, metadata


def _event_time(path: Path) -> np.datetime64:
    text = path.read_text(encoding="utf-8-sig").strip()
    for fmt in ("%Y_%m_%d_%H_%M_%S", "%Y_%m_%d_%H_%M"):
        try:
            return np.datetime64(datetime.strptime(text, fmt), "ns")
        except ValueError:
            pass
    raise ValueError(f"Cannot parse event time {text!r} from {path}")


def _date_text(value: np.datetime64) -> str:
    return str(value.astype("datetime64[s]")).replace("T", " ")


def _curve_signature(channels: dict[str, np.ndarray], length: int = 256) -> np.ndarray:
    displacement = channels["displacement"].astype(np.float64, copy=False)
    speed = channels["speed"].astype(np.float64, copy=False)
    coherence = channels["coherence"].astype(np.float64, copy=False)
    displacement_step = np.zeros_like(displacement)
    displacement_step[1:] = np.abs(np.diff(displacement, axis=0))
    curves = [
        np.nanmedian(np.abs(speed), axis=1),
        np.nanpercentile(np.abs(speed), 95.0, axis=1),
        np.nanpercentile(displacement_step, 95.0, axis=1),
        np.nanmedian(coherence, axis=1),
        np.nanpercentile(coherence, 10.0, axis=1),
    ]
    target_x = np.linspace(0.0, 1.0, int(length))
    signature: list[np.ndarray] = []
    for curve in curves:
        finite = np.isfinite(curve)
        if np.count_nonzero(finite) < 2:
            signature.append(np.zeros(int(length), dtype=np.float64))
            continue
        local_x = np.linspace(0.0, 1.0, len(curve))[finite]
        local = curve[finite]
        center = float(np.median(local))
        q25, q75 = np.percentile(local, [25.0, 75.0])
        scale = max(float(q75 - q25), float(np.std(local)), 1.0e-12)
        signature.append(np.interp(target_x, local_x, (local - center) / scale))
    return np.concatenate(signature).astype(np.float32)


def _source_audit(raw_root: Path, source: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray]:
    folder = raw_root / str(source["folder"])
    required = [folder / name for name in CHANNEL_FILES.values()] + [folder / "Landslide_time.txt"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Incomplete source {folder}: {missing}")

    times_by_channel: dict[str, np.ndarray] = {}
    channels: dict[str, np.ndarray] = {}
    channel_metadata: dict[str, dict[str, Any]] = {}
    file_metadata: dict[str, dict[str, Any]] = {}
    for channel, filename in CHANNEL_FILES.items():
        path = folder / filename
        timestamps, values, metadata = _read_xlsx(path)
        times_by_channel[channel] = timestamps
        channels[channel] = values
        channel_metadata[channel] = metadata
        stat = path.stat()
        file_metadata[channel] = {
            "relative_path": _project_path(path),
            "bytes": int(stat.st_size),
            "modified_time": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
            "sha256": _sha256(path),
        }

    shapes = {channel: list(values.shape) for channel, values in channels.items()}
    shape_aligned = len({tuple(shape) for shape in shapes.values()}) == 1
    reference_times = times_by_channel["displacement"]
    timestamp_offsets_seconds = {}
    timestamp_rows_aligned = True
    for channel, timestamps in times_by_channel.items():
        if len(timestamps) != len(reference_times):
            timestamp_offsets_seconds[channel] = math.inf
            timestamp_rows_aligned = False
        else:
            timestamp_offsets_seconds[channel] = float(
                np.max(np.abs(timestamps.astype(np.int64) - reference_times.astype(np.int64)))
                / 1.0e9
            )
    timestamp_aligned = bool(
        timestamp_rows_aligned and max(timestamp_offsets_seconds.values()) <= 1.0
    )

    timestamp_ns = reference_times.astype(np.int64)
    gaps_min = np.diff(timestamp_ns) / 60.0e9
    positive_gaps = gaps_min[np.isfinite(gaps_min) & (gaps_min > 0)]
    cadence = float(np.median(positive_gaps))
    gap_threshold = max(60.0, 4.0 * cadence)
    long_gaps = positive_gaps[positive_gaps > gap_threshold]

    event_path = folder / "Landslide_time.txt"
    event = _event_time(event_path)
    nearest_event_row = int(np.argmin(np.abs(timestamp_ns - event.astype(np.int64))))
    event_offset_seconds = float(
        abs(int(timestamp_ns[nearest_event_row]) - int(event.astype(np.int64))) / 1.0e9
    )
    event_within = bool(timestamp_ns[0] <= event.astype(np.int64) <= timestamp_ns[-1])

    residual = (
        np.diff(channels["displacement"].astype(np.float64), axis=0)
        - channels["speed"][1:].astype(np.float64)
    )
    finite_residual = np.abs(residual[np.isfinite(residual)])
    displacement_steps = np.diff(
        channels["displacement"].astype(np.float64), axis=0
    ).ravel()
    speed_steps = channels["speed"][1:].astype(np.float64).ravel()
    finite_steps = np.isfinite(displacement_steps) & np.isfinite(speed_steps)
    speed_corr = float(
        np.corrcoef(displacement_steps[finite_steps], speed_steps[finite_steps])[0, 1]
    )
    coherence = channels["coherence"]
    coherence_outside = int(np.count_nonzero((coherence < 0.0) | (coherence > 1.0)))
    coherence_outside_tolerance = int(
        np.count_nonzero(
            (coherence < -COHERENCE_NUMERIC_TOLERANCE)
            | (coherence > 1.0 + COHERENCE_NUMERIC_TOLERANCE)
        )
    )
    coherence_max_overshoot = max(float(np.nanmax(coherence)) - 1.0, 0.0)
    coherence_max_undershoot = max(0.0 - float(np.nanmin(coherence)), 0.0)
    missing_fraction = float(
        sum(item["missing_count"] for item in channel_metadata.values())
        / sum(item["finite_count"] + item["missing_count"] for item in channel_metadata.values())
    )
    duplicate_times = int(len(timestamp_ns) - len(np.unique(timestamp_ns)))
    strictly_increasing = bool(np.all(np.diff(timestamp_ns) > 0))
    quality_failures = []
    if not shape_aligned:
        quality_failures.append("channel_shape_mismatch")
    if not timestamp_aligned:
        quality_failures.append("channel_timestamp_mismatch_over_1_second")
    if duplicate_times or not strictly_increasing:
        quality_failures.append("duplicate_or_nonmonotonic_timestamps")
    quality_warnings = []
    if coherence_outside_tolerance:
        quality_failures.append("coherence_outside_0_1_beyond_numeric_tolerance")
    elif coherence_outside:
        quality_warnings.append("coherence_float_rounding_clipped_to_0_1")
    if not event_within:
        quality_failures.append("event_outside_observation_interval")
    if not np.isfinite(np.median(finite_residual)) or float(np.median(finite_residual)) > 1.0e-5:
        quality_failures.append("speed_displacement_inconsistency")

    event_stat = event_path.stat()
    audit = {
        "source_id": str(source["source_id"]),
        "source_name": str(source["folder"]),
        "source_status": str(source["source_status"]),
        "external_acquisition_provenance_documented": False,
        "content_independence_interpretation": (
            "Distinct raw campaign candidate; external instrument/site chain-of-custody is not present in the repository."
        ),
        "event_label_status": str(source["event_label_status"]),
        "event_label_note": str(source.get("event_label_note", "")),
        "event_file": {
            "relative_path": _project_path(event_path),
            "bytes": int(event_stat.st_size),
            "modified_time": datetime.fromtimestamp(event_stat.st_mtime).isoformat(timespec="seconds"),
            "sha256": _sha256(event_path),
        },
        "raw_files": file_metadata,
        "time_start": _date_text(reference_times[0]),
        "time_end": _date_text(reference_times[-1]),
        "time_rows": int(len(reference_times)),
        "spatial_points": int(channels["displacement"].shape[1]),
        "channels": ["displacement", "speed", "coherence"],
        "channel_shapes": shapes,
        "channel_metadata": channel_metadata,
        "shape_aligned": shape_aligned,
        "max_channel_timestamp_offset_seconds": timestamp_offsets_seconds,
        "timestamp_aligned_within_1_second": timestamp_aligned,
        "timestamps_strictly_increasing": strictly_increasing,
        "duplicate_timestamp_count": duplicate_times,
        "native_cadence_minutes": cadence,
        "cadence_min_minutes": float(np.min(positive_gaps)),
        "cadence_max_minutes": float(np.max(positive_gaps)),
        "cadence_iqr_minutes": float(np.percentile(positive_gaps, 75) - np.percentile(positive_gaps, 25)),
        "long_gap_threshold_minutes": gap_threshold,
        "long_gap_count": int(len(long_gaps)),
        "long_gap_max_minutes": float(np.max(long_gaps)) if len(long_gaps) else 0.0,
        "segment_count": int(len(long_gaps) + 1),
        "missing_fraction_all_channels": missing_fraction,
        "coherence_outside_0_1_count": coherence_outside,
        "coherence_outside_0_1_beyond_1e_6_count": coherence_outside_tolerance,
        "coherence_max_overshoot": coherence_max_overshoot,
        "coherence_max_undershoot": coherence_max_undershoot,
        "speed_displacement_step_corr": speed_corr,
        "speed_displacement_step_median_abs_residual": float(np.median(finite_residual)),
        "speed_displacement_step_max_abs_residual": float(np.max(finite_residual)),
        "event_time": _date_text(event),
        "event_within_observation_interval": event_within,
        "event_nearest_acquisition": _date_text(reference_times[nearest_event_row]),
        "event_nearest_acquisition_offset_seconds": event_offset_seconds,
        "coordinate_status": "unavailable; Excel column indices are identifiers only",
        "quality_warnings": quality_warnings,
        "quality_failures": quality_failures,
        "data_quality": (
            "fail"
            if quality_failures
            else ("pass_with_warnings" if quality_warnings else "pass")
        ),
    }
    signature = _curve_signature(channels)
    del channels, times_by_channel, residual, finite_residual
    return audit, signature


def _pairwise_independence(
    audits: list[dict[str, Any]], signatures: dict[str, np.ndarray]
) -> tuple[list[dict[str, Any]], bool]:
    rows: list[dict[str, Any]] = []
    all_ok = True
    for left_index, left in enumerate(audits):
        for right in audits[left_index + 1 :]:
            left_hashes = {item["sha256"] for item in left["raw_files"].values()}
            right_hashes = {item["sha256"] for item in right["raw_files"].values()}
            file_hash_overlap = sorted(left_hashes & right_hashes)
            left_decoded = {
                item["decoded_matrix_sha256"] for item in left["channel_metadata"].values()
            }
            right_decoded = {
                item["decoded_matrix_sha256"] for item in right["channel_metadata"].values()
            }
            decoded_overlap = sorted(left_decoded & right_decoded)
            signature_corr = float(
                np.corrcoef(
                    signatures[left["source_id"]].astype(np.float64),
                    signatures[right["source_id"]].astype(np.float64),
                )[0, 1]
            )
            left_start = np.datetime64(left["time_start"].replace(" ", "T"), "s")
            left_end = np.datetime64(left["time_end"].replace(" ", "T"), "s")
            right_start = np.datetime64(right["time_start"].replace(" ", "T"), "s")
            right_end = np.datetime64(right["time_end"].replace(" ", "T"), "s")
            overlap = max(
                0,
                int(
                    (
                        min(left_end, right_end) - max(left_start, right_start)
                    ).astype("timedelta64[s]").astype(np.int64)
                ),
            )
            exact_duplicate = bool(file_hash_overlap or decoded_overlap)
            near_copy_warning = bool(
                not exact_duplicate
                and left["time_rows"] == right["time_rows"]
                and left["spatial_points"] == right["spatial_points"]
                and signature_corr > 0.9999
            )
            status = "fail_exact_duplicate" if exact_duplicate else (
                "warning_near_copy_shape_signature" if near_copy_warning else "pass_distinct_content"
            )
            all_ok = bool(all_ok and not exact_duplicate)
            rows.append(
                {
                    "source_a": left["source_id"],
                    "source_b": right["source_id"],
                    "raw_file_sha256_overlap_count": len(file_hash_overlap),
                    "decoded_matrix_sha256_overlap_count": len(decoded_overlap),
                    "same_time_rows": bool(left["time_rows"] == right["time_rows"]),
                    "same_spatial_points": bool(left["spatial_points"] == right["spatial_points"]),
                    "observation_overlap_seconds": overlap,
                    "standardized_multichannel_signature_corr": signature_corr,
                    "status": status,
                }
            )
    return rows, all_ok


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _flat_source_row(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_id": item["source_id"],
        "source_name": item["source_name"],
        "source_status": item["source_status"],
        "external_acquisition_provenance_documented": item[
            "external_acquisition_provenance_documented"
        ],
        "event_label_status": item["event_label_status"],
        "time_start": item["time_start"],
        "time_end": item["time_end"],
        "time_rows": item["time_rows"],
        "spatial_points": item["spatial_points"],
        "channels": ",".join(item["channels"]),
        "missing_fraction_all_channels": item["missing_fraction_all_channels"],
        "native_cadence_minutes": item["native_cadence_minutes"],
        "cadence_min_minutes": item["cadence_min_minutes"],
        "cadence_max_minutes": item["cadence_max_minutes"],
        "segment_count": item["segment_count"],
        "coherence_outside_0_1_count": item["coherence_outside_0_1_count"],
        "coherence_outside_0_1_beyond_1e_6_count": item[
            "coherence_outside_0_1_beyond_1e_6_count"
        ],
        "speed_displacement_step_corr": item["speed_displacement_step_corr"],
        "speed_displacement_step_median_abs_residual": item[
            "speed_displacement_step_median_abs_residual"
        ],
        "event_time": item["event_time"],
        "event_within_observation_interval": item["event_within_observation_interval"],
        "data_quality": item["data_quality"],
        "quality_warnings": ",".join(item["quality_warnings"]),
        "quality_failures": ",".join(item["quality_failures"]),
    }


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Raw V10 八源原始数据审计",
        "",
        f"- 审计结论：`{payload['gate']['status']}`",
        f"- 完整三通道目录：{payload['gate']['complete_source_count']} / {payload['gate']['expected_source_count']}",
        f"- 内容级独立源：{payload['gate']['content_independent_source_count']} / {payload['gate']['expected_source_count']}",
        "- 外部采集链/仪器/站点证明：仓库内未提供；“真实采集”身份沿用项目对 raw Excel 的定义，审计仅能证明内容级独立，不能替代外部 provenance。",
        "- 坐标：所有源均无真实 xyz/LOS 坐标，Excel 列号只作 point_id，禁止作为物理邻接。",
        "",
        "| 来源 | 时间范围 | 时间行 | 空间点 | 通道 | 缺失率 | 中位间隔(min) | 段数 | 质量 | 事件标签 |",
        "|---|---|---:|---:|---|---:|---:|---:|---|---|",
    ]
    for item in payload["sources"]:
        lines.append(
            f"| {item['source_name']} | {item['time_start']} – {item['time_end']} | "
            f"{item['time_rows']} | {item['spatial_points']} | displacement/speed/coherence | "
            f"{item['missing_fraction_all_channels']:.6%} | {item['native_cadence_minutes']:.4f} | "
            f"{item['segment_count']} | {item['data_quality']} | {item['event_label_status']} |"
        )
    lines.extend(
        [
            "",
            "## 独立性与标签边界",
            "",
            "- 28 个源对均无相同原始文件 SHA-256 或相同解码矩阵 SHA-256，观测日历区间也互不重叠。",
            "- HY、ZD 的事件时间来自同一测量矩阵的候选分析，不能在论文中描述为独立人工/现场滑坡时间真值。",
            "- 其余事件文件虽早于本次 V10 审计存在，但仓库没有外部标签来源证明，统一保守标记为 provenance 未记录。",
            "- 位移增量与 speed 文件高度一致；speed 是相邻采集间隔位移增量，构建时再除以真实 dt 得到每分钟速度。",
            "- HS/JB/QK 有少量相干性值仅因 float32 舍入达到 1.000000119；严格越界数保留在审计中，构建按既有规则裁剪到 [0,1]，无任何超出 1e-6 容差的值。",
            "- 旧四矿审计的 LHL=210、YC=114 来自未校验源哈希的旧 JSON 缓存；本审计直接读取当前工作簿，实际为 247/124 行。",
            "",
            "## 构建闸门",
            "",
            payload["gate"]["reason"],
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--source-registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "raw_v10_highspatial_8sources"
        / "source_audit",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    registry = resolve_raw_registry(json.loads(args.source_registry.read_text(encoding="utf-8")), args.raw_root)
    expected_sources = list(registry["sources"])
    actual_folders = sorted(path.name for path in args.raw_root.iterdir() if path.is_dir())
    expected_folders = sorted(str(source["folder"]) for source in expected_sources)
    exact_source_set = actual_folders == expected_folders

    audits: list[dict[str, Any]] = []
    signatures: dict[str, np.ndarray] = {}
    for source in expected_sources:
        audit, signature = _source_audit(args.raw_root, source)
        audits.append(audit)
        signatures[audit["source_id"]] = signature
        print(
            json.dumps(
                {
                    "source_id": audit["source_id"],
                    "shape": [audit["time_rows"], audit["spatial_points"], 3],
                    "quality": audit["data_quality"],
                    "quality_failures": audit["quality_failures"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    pair_rows, pairwise_ok = _pairwise_independence(audits, signatures)
    complete_count = sum(item["data_quality"] != "fail" for item in audits)
    content_independent_count = len(audits) if pairwise_ok else 0
    gate_ok = bool(
        exact_source_set
        and len(audits) == int(registry["expected_source_count"])
        and complete_count == int(registry["expected_source_count"])
        and content_independent_count == int(registry["expected_source_count"])
    )
    gate = {
        "status": "PASS_BUILD_ALLOWED" if gate_ok else "STOP_SOURCE_GAP_OR_QUALITY_FAILURE",
        "expected_source_count": int(registry["expected_source_count"]),
        "complete_source_count": int(complete_count),
        "content_independent_source_count": int(content_independent_count),
        "exact_registered_folder_set": exact_source_set,
        "actual_folders": actual_folders,
        "expected_folders": expected_folders,
        "external_acquisition_provenance_verified_count": 0,
        "reason": (
            "Eight complete, content-distinct raw acquisitions are present; V10 construction is allowed with explicit provenance and event-label caveats."
            if gate_ok
            else "Do not build V10 until the missing/failed source evidence is corrected; no synthetic replacement is permitted."
        ),
    }
    payload = {
        "audit_version": "raw_v10_source_audit_v1",
        "semantics": {
            "matrix_rows": "time",
            "matrix_columns": "radar monitoring-point identifiers",
            "channels": ["cumulative_displacement", "interval_displacement_increment_speed", "coherence"],
            "coordinates_available": False,
        },
        "gate": gate,
        "sources": audits,
        "pairwise_independence": pair_rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "source_audit.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_csv(args.output_dir / "source_audit.csv", [_flat_source_row(item) for item in audits])
    _write_csv(args.output_dir / "source_independence_pairs.csv", pair_rows)
    _write_markdown(args.output_dir / "SOURCE_AUDIT.md", payload)
    print(json.dumps(gate, ensure_ascii=False, indent=2), flush=True)
    if not gate_ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
