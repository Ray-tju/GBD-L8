"""Forecasting adapter for Robust Cross-Source Dataset Protocol v2.

The warning-oriented Robust v2 dataset stores variable-length point windows and
rich causal features.  The time-aware forecasting models, however, have one
important contract: the first ``output_channels`` input features must be the
normalized physical channels ``[displacement, speed, coherence]``.  The robust
feature tensor is ordered differently, so this module builds a safe forecasting
view instead of feeding the raw robust tensor directly into the old forecasters.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


FORECAST_CHANNELS = ("displacement", "speed", "coherence")
SPATIAL_METADATA_FEATURES = (
    "source_extent_log_proxy",
    "source_sampled_point_log_proxy",
    "source_sampled_fraction",
    "point_relative_position",
    "point_centered_position",
    "point_edge_distance",
)
CHANNEL_SEMANTIC_FEATURES = (
    "disp_cumulative_from_window_start_scaled",
    "disp_cumulative_to_current_scaled",
    "disp_interval_increment_scaled",
    "speed_interval_current_scaled",
    "speed_interval_abs_scaled",
    "coherence_interval_current",
    "coherence_interval_reliability",
    "coherence_interval_low_quality",
)
# The original radar workbooks are ordered as ``time x spatial grid``.  The
# column order therefore supplies a conservative one-dimensional neighbourhood
# graph, even though surveyed metric coordinates are not available.  These
# features are constructed *only from the history window* and never resample
# or interpolate points across sources with different spatial resolutions.
SPATIAL_CONTEXT_FEATURES = (
    "spatial_neighbor_mean_disp_norm",
    "spatial_neighbor_mean_speed_norm",
    "spatial_neighbor_mean_coherence_norm",
    "spatial_neighbor_delta_disp_norm",
    "spatial_neighbor_delta_speed_norm",
    "spatial_neighbor_delta_coherence_norm",
    "spatial_neighbor_std_disp_norm",
    "spatial_neighbor_std_speed_norm",
    "spatial_neighbor_std_coherence_norm",
    "spatial_neighbor_distance_relative",
    "spatial_neighbor_coherence_mean",
    "spatial_neighbor_valid_fraction",
)
# A forecast is issued after a complete radar acquisition.  The current field
# over the whole observed slope is therefore available causally at the origin,
# even when the evaluation protocol holds out a spatial point.  Per-point
# windows alone discard this shared deformation-stage information and leave a
# model to infer an accelerating landslide from a noisy local speed trace.
# These summaries are computed independently at every history row; they never
# access a later timestamp or a forecast target.
GLOBAL_SPATIAL_CONTEXT_FEATURES = (
    "spatial_global_median_disp_norm",
    "spatial_global_median_speed_norm",
    "spatial_global_median_coherence_norm",
    "spatial_global_iqr_disp_norm",
    "spatial_global_iqr_speed_norm",
    "spatial_global_iqr_coherence_norm",
    "spatial_local_minus_global_disp_norm",
    "spatial_local_minus_global_speed_norm",
    "spatial_local_minus_global_coherence_norm",
)
SAMPLE_METADATA_FEATURES = (
    ("sample_quality_score", "quality_score"),
    ("sample_missing_ratio", "missing_ratio"),
    ("sample_imputation_ratio", "imputation_ratio"),
    ("sample_low_coherence_ratio", "low_coherence_ratio"),
    ("sample_mean_coherence", "mean_coherence"),
    ("sample_min_coherence", "min_coherence"),
    ("sample_max_gap_ratio_clipped", "max_gap_ratio_clipped"),
    ("sample_deformation_intensity", "deformation_intensity"),
    ("point_displacement_range_quantile", "point_displacement_range_quantile"),
    ("point_speed_p95_quantile", "point_speed_p95_quantile"),
    ("point_mean_coherence_quantile", "point_mean_coherence_quantile"),
)
PHYSICS_EXTRA_FEATURE_NAMES = (
    "dt_minutes",
    "native_cadence_min",
    "rolling_mean_speed_causal_w3",
    "rolling_std_speed_causal_w3",
    "rolling_slope_displacement_causal_w3",
    "rolling_slope_speed_causal_w3",
    "rolling_mean_speed_causal_w5",
    "rolling_std_speed_causal_w5",
    "rolling_slope_displacement_causal_w5",
    "rolling_slope_speed_causal_w5",
    "coherence_low_0_3",
    "coherence_low_0_5",
    "coherence_low_0_7",
    "missing_displacement",
    "missing_speed",
    "missing_coherence",
    "valid_value_mask",
)
FEATURE_SETS = ("lite", "physics", "full")
RAW_DUAL_POOL_PROTOCOLS = {
    "raw_v6_dual_pool_forecast",
    "raw_v7_highspatial_3sources_forecast",
    "raw_v8_highspatial_4sources_forecast",
}


def _is_raw_dual_pool_dataset(dataset: dict) -> bool:
    """Recognize all versioned raw dual-pool datasets by capability first."""

    capabilities = dataset.get("dataset_capabilities", {})
    return bool(
        capabilities.get("causal_dual_spatial_pool", False)
        or str(dataset.get("dataset_protocol", "")) in RAW_DUAL_POOL_PROTOCOLS
    )


@dataclass(frozen=True)
class ForecastNormalization:
    """Train-only normalization statistics for forecast channels."""

    # Input-channel statistics.  These normalize the historical physical
    # channels in the model input.
    mean: np.ndarray
    std: np.ndarray
    sample_count: int
    fitted_experiment: str
    extra_median: np.ndarray | None = None
    extra_scale: np.ndarray | None = None
    # Target statistics.  For robust V3 hybrid forecasting, displacement uses
    # a train-only future-increment scale, while speed/coherence keep the
    # ordinary future-value channel statistics.
    target_mean: np.ndarray | None = None
    target_std: np.ndarray | None = None
    # Joint multi-source experiments can use one train-only normalization
    # domain per known source.  Strict held-out-source experiments leave this
    # mapping empty and retain a single global domain.
    source_to_domain: dict[int, int] | None = None
    normalization_scope: str = "global"


def _as_int_ns(value) -> int:
    return int(np.asarray(value, dtype=np.int64).item())


def _nearest_future_index(
    timestamps_ns: np.ndarray,
    end_index: int,
    horizon_min: float,
    native_cadence_min: float,
    tolerance_factor: float = 0.85,
    tolerance_min_minutes: float = 2.0,
) -> tuple[int, float]:
    """Return nearest future timestamp index and actual horizon in minutes.

    The original sources have different native cadences and occasional small
    irregularities.  We therefore match by real timestamp rather than by a fixed
    row offset.  A target is valid only when the nearest future observation is
    close enough to the requested horizon.
    """

    if end_index < 0 or end_index >= len(timestamps_ns) - 1:
        return -1, float("nan")
    desired = _as_int_ns(timestamps_ns[end_index]) + int(round(float(horizon_min) * 60.0 * 1e9))
    pos = int(np.searchsorted(timestamps_ns, desired))
    candidates: list[int] = []
    for candidate in (pos - 1, pos, pos + 1):
        if end_index < candidate < len(timestamps_ns):
            candidates.append(candidate)
    if not candidates:
        return -1, float("nan")
    best = min(candidates, key=lambda idx: abs(_as_int_ns(timestamps_ns[idx]) - desired))
    actual = (_as_int_ns(timestamps_ns[best]) - _as_int_ns(timestamps_ns[end_index])) / (60.0 * 1e9)
    error = abs(actual - float(horizon_min))
    tolerance = max(
        float(tolerance_min_minutes),
        float(native_cadence_min) * float(tolerance_factor),
    )
    if actual <= 0.0 or error > tolerance:
        return -1, float("nan")
    return int(best), float(actual)


def _same_temporal_segment(case: dict, origin_index: int, target_index: int) -> bool:
    """Return whether a forecast stays inside one acquisition segment.

    V5 marks long outages explicitly.  A post-outage row is an observation in a
    new segment, not a delayed target from the preceding physical process.
    Older processed datasets have no segment ids and keep their original
    behaviour.
    """

    segment_ids = case.get("segment_ids")
    if segment_ids is None:
        return True
    values = np.asarray(segment_ids, dtype=np.int64)
    if not (0 <= int(origin_index) < len(values) and 0 <= int(target_index) < len(values)):
        return False
    return bool(values[int(origin_index)] == values[int(target_index)])


def _feature_indices(dataset: dict) -> tuple[list[int], list[int]]:
    """Return robust feature columns to append after the required raw channels.

    The appended features intentionally drop duplicated displacement/speed/
    coherence columns, because the first three columns are rebuilt from the raw
    physical tensor using train-only forecast normalization.
    """

    names = [str(item) for item in dataset["feature_names"]]
    raw_duplicate_names = set(FORECAST_CHANNELS)
    extra = [idx for idx, name in enumerate(names) if name not in raw_duplicate_names]
    dropped = [idx for idx, name in enumerate(names) if name in raw_duplicate_names]
    return extra, dropped


def _indices_for_names(all_names: Iterable[str], selected_names: Iterable[str]) -> list[int]:
    selected = set(str(name) for name in selected_names)
    return [idx for idx, name in enumerate(all_names) if str(name) in selected]


def fit_forecast_normalization(
    dataset: dict,
    experiment: str,
    horizons_minutes: Iterable[float] = (20.0, 60.0, 120.0),
    train_indices: Iterable[int] | None = None,
) -> ForecastNormalization:
    """Fit displacement/speed/coherence z-score stats from the train split only."""

    samples = dataset["samples"]
    if train_indices is None:
        train_indices = np.asarray(dataset["splits"][experiment]["train"], dtype=np.int64)
    else:
        train_indices = np.asarray(list(train_indices), dtype=np.int64)
    masks = [
        np.zeros(case["raw"].shape[:2], dtype=bool)
        for case in dataset["cases"]
    ]
    for sample_index in train_indices:
        source_index = int(samples["source_index"][sample_index])
        case = dataset["cases"][source_index]
        point_id = int(samples["point_id"][sample_index])
        start = int(samples["start_index"][sample_index])
        end = int(samples["end_index"][sample_index])
        masks[source_index][start : end + 1, point_id] = True

    values: list[np.ndarray] = []
    for case, mask in zip(dataset["cases"], masks, strict=True):
        if mask.any():
            local = case["raw"][mask, : len(FORECAST_CHANNELS)].astype(np.float32, copy=False)
            finite = np.all(np.isfinite(local), axis=1)
            if finite.any():
                values.append(local[finite])
    if not values:
        raise ValueError(f"No finite train values available to fit forecast normalization for {experiment}")
    stacked = np.concatenate(values, axis=0)
    mean = np.nanmean(stacked, axis=0).astype(np.float32)
    std = np.nanstd(stacked, axis=0).astype(np.float32)
    std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0).astype(np.float32)
    return ForecastNormalization(
        mean=mean,
        std=std,
        sample_count=int(stacked.shape[0]),
        fitted_experiment=experiment,
    )


def fit_hybrid_target_normalization(
    dataset: dict,
    train_indices: Iterable[int],
    input_mean: np.ndarray,
    input_std: np.ndarray,
    horizons_minutes: Iterable[float] = (20.0, 60.0, 120.0),
) -> tuple[np.ndarray, np.ndarray, int]:
    """Fit train-only target scales for hybrid forecasting.

    Historical inputs still use cumulative-displacement z-score statistics, but
    the displacement target is a future increment from the current anchor.  A
    separate increment scale prevents that small target from being washed out
    by the much larger cumulative-displacement standard deviation.
    """

    samples = dataset["samples"]
    train_indices = np.asarray(list(train_indices), dtype=np.int64)
    horizons = np.asarray(tuple(float(h) for h in horizons_minutes), dtype=np.float32)
    dataset_config = dataset.get("config", {})
    tolerance_factor = float(dataset_config.get("horizon_tolerance_factor", 0.85))
    tolerance_min_minutes = float(
        dataset_config.get("horizon_tolerance_min_minutes", 2.0)
    )
    rows_by_source: dict[int, set[int]] = {}
    for source_index in np.unique(samples["source_index"][train_indices].astype(np.int64)):
        local = train_indices[samples["source_index"][train_indices] == source_index]
        rows_by_source[int(source_index)] = set(samples["end_index"][local].astype(np.int64).tolist())

    target_values: list[np.ndarray] = []
    for sample_index in train_indices:
        source_index = int(samples["source_index"][sample_index])
        case = dataset["cases"][source_index]
        point_id = int(samples["point_id"][sample_index])
        end = int(samples["end_index"][sample_index])
        anchor = case["raw"][end, point_id, : len(FORECAST_CHANNELS)].astype(np.float32, copy=False)
        if not np.all(np.isfinite(anchor)):
            continue
        allowed_rows = rows_by_source.get(source_index, set())
        for horizon in horizons:
            target_index, _ = _nearest_future_index(
                case["timestamps_ns"],
                end,
                float(horizon),
                float(case["native_cadence_min"]),
                tolerance_factor=tolerance_factor,
                tolerance_min_minutes=tolerance_min_minutes,
            )
            if target_index not in allowed_rows or not _same_temporal_segment(case, end, target_index):
                continue
            target_raw = case["raw"][target_index, point_id, : len(FORECAST_CHANNELS)].astype(np.float32, copy=False)
            if not np.all(np.isfinite(target_raw)):
                continue
            row = target_raw.copy()
            row[0] = target_raw[0] - anchor[0]
            target_values.append(row)

    target_mean = np.asarray(input_mean, dtype=np.float32).copy()
    target_std = np.asarray(input_std, dtype=np.float32).copy()
    target_mean[0] = 0.0
    if target_values:
        stacked = np.stack(target_values, axis=0).astype(np.float32)
        delta = stacked[:, 0]
        delta = delta[np.isfinite(delta)]
        if delta.size:
            q25, q75 = np.nanpercentile(delta, [25, 75])
            robust_scale = float((q75 - q25) / 1.349)
            std_scale = float(np.nanstd(delta))
            fallback = max(float(input_std[0]) * 0.015, 1e-3)
            target_std[0] = max(robust_scale, std_scale, fallback)
        return target_mean, target_std.astype(np.float32), int(stacked.shape[0])
    target_std[0] = max(float(input_std[0]) * 0.05, 1e-3)
    return target_mean, target_std.astype(np.float32), 0


def fit_extra_feature_normalization(
    dataset: dict,
    train_indices: Iterable[int],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Fit robust median/IQR statistics for all V2 features from train only."""

    samples = dataset["samples"]
    train_indices = np.asarray(list(train_indices), dtype=np.int64)
    masks = [np.zeros(case["feature_tensor"].shape[:2], dtype=bool) for case in dataset["cases"]]
    for sample_index in train_indices:
        source_index = int(samples["source_index"][sample_index])
        point_id = int(samples["point_id"][sample_index])
        start = int(samples["start_index"][sample_index])
        end = int(samples["end_index"][sample_index])
        masks[source_index][start : end + 1, point_id] = True

    values: list[np.ndarray] = []
    for case, mask in zip(dataset["cases"], masks, strict=True):
        if mask.any():
            local = case["feature_tensor"][mask].astype(np.float32, copy=False)
            if local.size:
                values.append(local)
    if not values:
        raise ValueError("No train feature values available to fit robust V2 feature normalization")
    stacked = np.concatenate(values, axis=0)
    median = np.nanmedian(stacked, axis=0).astype(np.float32)
    q75 = np.nanpercentile(stacked, 75, axis=0).astype(np.float32)
    q25 = np.nanpercentile(stacked, 25, axis=0).astype(np.float32)
    scale = ((q75 - q25) / 1.349).astype(np.float32)
    fallback = np.nanstd(stacked, axis=0).astype(np.float32)
    scale = np.where(np.isfinite(scale) & (scale > 1e-6), scale, fallback)
    scale = np.where(np.isfinite(scale) & (scale > 1e-6), scale, 1.0).astype(np.float32)
    median = np.where(np.isfinite(median), median, 0.0).astype(np.float32)
    return median, scale, int(stacked.shape[0])


class RobustForecastWindowDataset(Dataset):
    """Forecasting view over ``processed_dataset.pt``.

    Each item returns a tuple compatible with ``time_aware_collate``-style
    training loops:

    ``features, elapsed_minutes, target, target_mask, actual_horizons, domain``.
    """

    def __init__(
        self,
        dataset: dict,
        experiment: str,
        split: str,
        normalization: ForecastNormalization,
        horizons_minutes: Iterable[float] = (20.0, 60.0, 120.0),
        indices: Iterable[int] | None = None,
        normalize_extra_features: bool = True,
        require_all_channels: bool = True,
        target_row_policy: str = "span",
        feature_set: str = "physics",
        spatial_context_radius: int = 1,
        global_context_point_ids_by_source: dict[int, np.ndarray] | None = None,
        precomputed_source_spatial_metadata: dict[int, dict[str, float]] | None = None,
        precomputed_global_spatial_context_by_source: (
            dict[int, tuple[np.ndarray, np.ndarray]] | None
        ) = None,
    ):
        self.dataset = dataset
        self.experiment = str(experiment)
        self.split = str(split)
        self.samples = dataset["samples"]
        self.dataset_protocol = str(dataset.get("dataset_protocol", ""))
        self.is_raw_dual_pool = _is_raw_dual_pool_dataset(dataset)
        # Backwards-compatible public name used by the historical sampler.
        self.is_v6_dual_pool = self.is_raw_dual_pool
        self.clip_normalized_inputs = True
        dataset_config = dataset.get("config", {})
        self.horizon_tolerance_factor = float(
            dataset_config.get("horizon_tolerance_factor", 0.85)
        )
        self.horizon_tolerance_min_minutes = float(
            dataset_config.get("horizon_tolerance_min_minutes", 2.0)
        )
        self.horizons = np.asarray(tuple(float(h) for h in horizons_minutes), dtype=np.float32)
        self.channel_mean = np.atleast_2d(np.asarray(normalization.mean, dtype=np.float32))
        self.channel_std = np.atleast_2d(np.asarray(normalization.std, dtype=np.float32))
        self.channel_std = np.where(
            np.isfinite(self.channel_std) & (self.channel_std > 1e-6),
            self.channel_std,
            1.0,
        ).astype(np.float32)
        self.target_mean = (
            np.atleast_2d(np.asarray(normalization.target_mean, dtype=np.float32))
            if normalization.target_mean is not None
            else self.channel_mean.copy()
        )
        self.target_std = (
            np.atleast_2d(np.asarray(normalization.target_std, dtype=np.float32))
            if normalization.target_std is not None
            else self.channel_std.copy()
        )
        self.target_std = np.where(
            np.isfinite(self.target_std) & (self.target_std > 1e-6),
            self.target_std,
            1.0,
        ).astype(np.float32)
        raw_source_map = normalization.source_to_domain or {}
        self.source_to_domain = {int(source): int(domain) for source, domain in raw_source_map.items()}
        self.normalization_scope = str(normalization.normalization_scope)
        self.normalize_extra_features = bool(normalize_extra_features)
        self.require_all_channels = bool(require_all_channels)
        self.feature_set = str(feature_set).lower().strip()
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(f"feature_set must be one of {FEATURE_SETS}, got {feature_set!r}")
        self.spatial_context_radius = max(int(spatial_context_radius), 0)
        self.global_context_point_ids_by_source = {
            int(source_index): np.unique(np.asarray(point_ids, dtype=np.int64))
            for source_index, point_ids in (global_context_point_ids_by_source or {}).items()
        }
        self.target_row_policy = str(target_row_policy)
        if self.target_row_policy not in {"span", "exact_origin_rows"}:
            raise ValueError(
                "target_row_policy must be 'span' or 'exact_origin_rows', "
                f"got {self.target_row_policy!r}"
            )

        all_extra_feature_indices, self.dropped_feature_indices = _feature_indices(dataset)
        feature_names = [str(item) for item in dataset["feature_names"]]
        if self.feature_set == "full":
            self.extra_feature_indices = all_extra_feature_indices
        elif self.feature_set == "physics":
            wanted = set(PHYSICS_EXTRA_FEATURE_NAMES)
            self.extra_feature_indices = [
                idx for idx in all_extra_feature_indices if feature_names[idx] in wanted
            ]
        else:
            self.extra_feature_indices = []
        if normalization.extra_median is not None and normalization.extra_scale is not None:
            robust_median = np.asarray(normalization.extra_median, dtype=np.float32)
            robust_scale = np.asarray(normalization.extra_scale, dtype=np.float32)
        else:
            robust_stats = dataset["normalization"][experiment]
            robust_median = np.asarray(robust_stats["median"], dtype=np.float32)
            robust_scale = np.asarray(robust_stats["scale"], dtype=np.float32)
        self.extra_median = robust_median[self.extra_feature_indices]
        self.extra_scale = robust_scale[self.extra_feature_indices]
        self.extra_scale = np.where(np.isfinite(self.extra_scale) & (self.extra_scale > 1e-6), self.extra_scale, 1.0)
        if self.feature_set == "lite":
            self.spatial_metadata_feature_names = []
        elif self.is_v6_dual_pool and self.spatial_context_radius == 0:
            # Raw V6/V7 workbooks contain no surveyed coordinates.  When the
            # caller explicitly disables column-neighbour context, retain only
            # source-scale descriptors and do not turn arbitrary Excel column
            # indices into point position / edge-distance features.
            self.spatial_metadata_feature_names = list(SPATIAL_METADATA_FEATURES[:3])
        else:
            self.spatial_metadata_feature_names = list(SPATIAL_METADATA_FEATURES)
        self.spatial_metadata_feature_indices = _indices_for_names(
            SPATIAL_METADATA_FEATURES,
            self.spatial_metadata_feature_names,
        )
        if self.feature_set == "lite" or self.is_v6_dual_pool:
            self.sample_metadata_feature_pairs = []
        else:
            self.sample_metadata_feature_pairs = [
                (feature_name, sample_key)
                for feature_name, sample_key in SAMPLE_METADATA_FEATURES
                if sample_key in self.samples
            ]
        self.sample_metadata_feature_names = [
            feature_name for feature_name, _ in self.sample_metadata_feature_pairs
        ]
        if self.feature_set == "lite":
            self.channel_semantic_feature_names = [
                "disp_interval_increment_scaled",
                "speed_interval_current_scaled",
                "coherence_interval_current",
                "coherence_interval_low_quality",
            ]
        else:
            self.channel_semantic_feature_names = list(CHANNEL_SEMANTIC_FEATURES)
        self.channel_semantic_feature_indices = _indices_for_names(
            CHANNEL_SEMANTIC_FEATURES,
            self.channel_semantic_feature_names,
        )
        # Keep the compact lite feature set deliberately point-temporal.  The
        # physics/full sets receive a local graph message by default; the
        # caller may set radius=0 for the no-spatial ablation.
        self.spatial_context_feature_names = (
            list(SPATIAL_CONTEXT_FEATURES)
            if self.feature_set != "lite" and self.spatial_context_radius > 0
            else []
        )
        self.global_spatial_context_feature_names = (
            list(GLOBAL_SPATIAL_CONTEXT_FEATURES) if self.feature_set != "lite" else []
        )
        self.source_spatial_metadata = (
            precomputed_source_spatial_metadata
            if precomputed_source_spatial_metadata is not None
            else self._build_source_spatial_metadata()
        )
        self.global_spatial_context_by_source = (
            precomputed_global_spatial_context_by_source
            if precomputed_global_spatial_context_by_source is not None
            else self._build_global_spatial_context()
        )

        if indices is None:
            original_indices = np.asarray(dataset["splits"][experiment][split], dtype=np.int64)
        else:
            original_indices = np.asarray(list(indices), dtype=np.int64)
        self.target_bounds_by_source = self._target_bounds(original_indices)
        self.target_rows_by_source = self._target_rows(original_indices)
        self.indices = self._filter_indices(original_indices)
        self.input_feature_names = (
            list(FORECAST_CHANNELS)
            + [str(dataset["feature_names"][idx]) for idx in self.extra_feature_indices]
            + self.spatial_metadata_feature_names
            + self.sample_metadata_feature_names
            + self.channel_semantic_feature_names
            + self.spatial_context_feature_names
            + self.global_spatial_context_feature_names
        )

    def _build_source_spatial_metadata(self) -> dict[int, dict[str, float]]:
        """Return source-level spatial extent proxies.

        The original Excel columns are spatial grid / monitoring positions, but
        no physical coordinates are available.  Different column counts
        therefore encode a mixture of spatial coverage and resolution.  We add
        bounded metadata proxies instead of resampling or interpolating space:

        - source extent proxy: log column count relative to the largest source;
        - sampled point proxy: log sampled point count relative to the largest source;
        - sampled fraction: how much of the raw spatial grid is represented.

        These are repeated over time for each local point and let the forecaster
        condition on landslide-scale differences without treating point count
        itself as additional independent temporal evidence.
        """

        source_indices = np.asarray(self.samples["source_index"], dtype=np.int64)
        point_ids = np.asarray(self.samples["point_id"], dtype=np.int64)
        raw_point_counts: dict[int, int] = {}
        for source_index, case in enumerate(self.dataset["cases"]):
            # V5 retains the original Excel grid count even when a bounded,
            # stratified subset is used for computationally practical model
            # training.  Older datasets fall back safely to their stored grid.
            metadata = case.get("metadata", {})
            original = metadata.get("raw_excel_shapes", {}).get("common_point_count_before_selection")
            try:
                original_count = int(original)
            except (TypeError, ValueError):
                original_count = int(case["raw"].shape[1])
            raw_point_counts[int(source_index)] = max(original_count, int(case["raw"].shape[1]), 1)
        sampled_point_counts = {}
        for source_index in raw_point_counts:
            mask = source_indices == int(source_index)
            sampled_point_counts[int(source_index)] = int(len(np.unique(point_ids[mask]))) if mask.any() else 0
        max_raw_points = max(max(raw_point_counts.values()), 1)
        max_sampled_points = max(max(sampled_point_counts.values()), 1)
        metadata: dict[int, dict[str, float]] = {}
        for source_index, raw_count in raw_point_counts.items():
            sampled_count = max(sampled_point_counts.get(source_index, 0), 1)
            metadata[source_index] = {
                "raw_point_count": float(raw_count),
                "sampled_point_count": float(sampled_count),
                "source_extent_log_proxy": float(np.log1p(raw_count) / np.log1p(max_raw_points)),
                "source_sampled_point_log_proxy": float(np.log1p(sampled_count) / np.log1p(max_sampled_points)),
                "source_sampled_fraction": float(sampled_count / max(raw_count, 1)),
            }
        return metadata

    def _build_global_spatial_context(self) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Precompute causal field summaries for every acquisition row.

        Each source has one radar frame per timestamp.  For an input row the
        median and interquartile range over its spatial grid are observable at
        that exact timestamp.  Caching the summaries avoids repeated full-grid
        reductions for every point/window and, importantly, keeps this feature
        construction independent of future labels.  When the caller supplies
        ``global_context_point_ids_by_source``, the same train-only monitoring-
        point support is used for train/validation/test so held-out spatial
        points cannot influence a training feature through a field aggregate.
        """

        cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for source_index, case in enumerate(self.dataset["cases"]):
            raw = np.asarray(case["raw"], dtype=np.float32)[..., : len(FORECAST_CHANNELS)]
            # Versioned raw dual-pool datasets explicitly separate the representative field skeleton
            # from its dynamically sampled causal hotspot pool.  Global field
            # state must therefore be estimated on the uniform skeleton only;
            # otherwise the implementation contradicts the dual-pool protocol
            # and performs an unnecessary reduction over thousands of points.
            train_support = self.global_context_point_ids_by_source.get(int(source_index))
            if train_support is not None and len(train_support):
                skeleton = np.asarray(train_support, dtype=np.int64)
                support_name = "train-only global-context point support"
            elif self.is_v6_dual_pool:
                skeleton = np.asarray(case["field_skeleton_point_ids"], dtype=np.int64)
                support_name = "dataset field skeleton"
            else:
                skeleton = None
                support_name = "full stored field"
            if skeleton is not None:
                if (
                    skeleton.ndim != 1
                    or len(skeleton) == 0
                    or np.any(skeleton < 0)
                    or np.any(skeleton >= raw.shape[1])
                ):
                    raise ValueError(
                        f"Invalid {support_name} for source index {source_index}: "
                        f"shape={skeleton.shape}, raw_points={raw.shape[1]}"
                    )
                raw = raw[:, skeleton, :]
            with np.errstate(invalid="ignore"):
                median = np.nanmedian(raw, axis=1)
                q25 = np.nanpercentile(raw, 25.0, axis=1)
                q75 = np.nanpercentile(raw, 75.0, axis=1)
            iqr = q75 - q25
            median = np.where(np.isfinite(median), median, 0.0).astype(np.float32)
            iqr = np.where(np.isfinite(iqr) & (iqr >= 0.0), iqr, 0.0).astype(np.float32)
            if median.shape[-1] >= 3:
                median[:, 2] = np.clip(median[:, 2], 0.0, 1.0)
                iqr[:, 2] = np.clip(iqr[:, 2], 0.0, 1.0)
            cache[int(source_index)] = (median, iqr)
        return cache

    def _original_point_id(self, source_index: int, point_id: int) -> int:
        """Map a selected point back to its original Excel column index."""

        case = self.dataset["cases"][int(source_index)]
        selected = case.get("selected_original_point_id")
        if selected is None:
            return int(point_id)
        values = np.asarray(selected, dtype=np.int64)
        if 0 <= int(point_id) < len(values):
            return int(values[int(point_id)])
        return int(point_id)

    def _spatial_metadata_features(self, source_index: int, point_id: int) -> np.ndarray:
        meta = self.source_spatial_metadata[int(source_index)]
        raw_point_count = max(float(meta["raw_point_count"]), 1.0)
        original_point_id = self._original_point_id(source_index, point_id)
        if raw_point_count <= 1.0:
            relative = 0.5
        else:
            relative = float(original_point_id) / max(raw_point_count - 1.0, 1.0)
        relative = float(np.clip(relative, 0.0, 1.0))
        centered = 2.0 * relative - 1.0
        edge_distance = 2.0 * min(relative, 1.0 - relative)
        return np.asarray(
            [
                meta["source_extent_log_proxy"],
                meta["source_sampled_point_log_proxy"],
                meta["source_sampled_fraction"],
                relative,
                centered,
                edge_distance,
            ],
            dtype=np.float32,
        )

    def _sample_metadata_features(self, sample_index: int) -> np.ndarray:
        if not self.sample_metadata_feature_pairs:
            return np.zeros(0, dtype=np.float32)
        values: list[float] = []
        for _, sample_key in self.sample_metadata_feature_pairs:
            value = np.asarray(self.samples[sample_key][int(sample_index)]).item()
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                numeric = 0.0
            if not np.isfinite(numeric):
                numeric = 0.0
            values.append(float(np.clip(numeric, -5.0, 5.0)))
        return np.asarray(values, dtype=np.float32)

    def _domain_id_for_source(self, source_index: int) -> int:
        domain = int(self.source_to_domain.get(int(source_index), 0))
        return int(np.clip(domain, 0, self.channel_mean.shape[0] - 1))

    def _physical_stats_for_source(
        self,
        source_index: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        domain = self._domain_id_for_source(source_index)
        return (
            self.channel_mean[domain],
            self.channel_std[domain],
            self.target_mean[domain],
            self.target_std[domain],
            domain,
        )

    def _channel_semantic_features(self, raw_window: np.ndarray, channel_std: np.ndarray) -> np.ndarray:
        """Return causal state features reflecting heterogeneous channel meaning.

        The first physical channel is cumulative displacement from the first
        acquisition.  Its useful learning signal is therefore the cumulative
        departure inside the lookback window and the displacement increment
        between adjacent acquisitions.  Speed and coherence are not cumulative
        states: each value is the current result for the interval from the
        previous acquisition to the current acquisition.  These features make
        that distinction explicit without changing the raw-scale targets.
        """

        disp = raw_window[:, 0].astype(np.float32, copy=False)
        speed = raw_window[:, 1].astype(np.float32, copy=False)
        coherence = np.clip(raw_window[:, 2].astype(np.float32, copy=False), 0.0, 1.0)
        disp_interval_increment = np.zeros_like(disp, dtype=np.float32)
        if len(disp) > 1:
            disp_interval_increment[1:] = disp[1:] - disp[:-1]
        disp_scale = max(float(channel_std[0]), 1e-6)
        speed_scale = max(float(channel_std[1]), 1e-6) if len(channel_std) > 1 else 1.0
        features = np.stack(
            [
                (disp - disp[0]) / disp_scale,
                (disp - disp[-1]) / disp_scale,
                disp_interval_increment / disp_scale,
                speed / speed_scale,
                np.abs(speed) / speed_scale,
                coherence,
                coherence,
                1.0 - coherence,
            ],
            axis=1,
        )
        return np.where(np.isfinite(features), features, 0.0).astype(np.float32)

    def _spatial_context_features(
        self,
        case: dict,
        start: int,
        end: int,
        point_id: int,
        center_raw_window: np.ndarray,
        channel_mean: np.ndarray,
        channel_std: np.ndarray,
    ) -> np.ndarray:
        """Return a causal local message from the ordered spatial grid.

        The operation is the message-passing equivalent of a one-hop chain
        graph: adjacent columns are the only neighbours.  It is deliberately
        resolution-aware by *not* interpolating a source onto another source's
        grid.  A model additionally receives source/relative-position metadata
        and can learn how much to trust this message.  Future rows are never
        indexed here, so a spatial point held out for evaluation contributes
        only observations that would be available at the forecast origin.
        """

        length = int(center_raw_window.shape[0])
        empty = np.zeros((length, len(SPATIAL_CONTEXT_FEATURES)), dtype=np.float32)
        point_count = int(case["raw"].shape[1])
        left = max(0, int(point_id) - self.spatial_context_radius)
        right = min(point_count, int(point_id) + self.spatial_context_radius + 1)
        neighbours = [index for index in range(left, right) if index != int(point_id)]
        if not neighbours:
            return empty

        neighbour_raw = case["raw"][start : end + 1, neighbours, : len(FORECAST_CHANNELS)].astype(
            np.float32,
            copy=True,
        )
        selected_original = case.get("selected_original_point_id")
        if selected_original is None:
            original_ids = np.arange(point_count, dtype=np.float32)
            original_count = point_count
        else:
            original_ids = np.asarray(selected_original, dtype=np.float32)
            original_count = int(
                case.get("metadata", {})
                .get("raw_excel_shapes", {})
                .get("common_point_count_before_selection", max(point_count, int(np.nanmax(original_ids)) + 1))
            )
        center_original = float(original_ids[int(point_id)])
        neighbour_distance = np.abs(np.asarray([original_ids[index] for index in neighbours]) - center_original)
        neighbour_distance = neighbour_distance / max(float(original_count - 1), 1.0)
        # The selected points can be non-uniform because a minority are picked
        # for high deformation.  Inverse-relative-distance weighting prevents
        # a distant informative point from being treated as the same physical
        # neighbour as an adjacent native-grid column.
        weights = 1.0 / np.maximum(neighbour_distance, 1.0 / max(float(original_count), 1.0))
        weights = weights.astype(np.float32)[None, :, None]
        finite = np.isfinite(neighbour_raw)
        weighted_valid = finite.astype(np.float32) * weights
        safe_counts = np.maximum(weighted_valid.sum(axis=1), 1e-6)
        values = np.where(finite, neighbour_raw, 0.0)
        neighbour_mean = (values * weights).sum(axis=1) / safe_counts
        centered = np.where(finite, neighbour_raw - neighbour_mean[:, None, :], 0.0)
        neighbour_std = np.sqrt((np.square(centered) * weights).sum(axis=1) / safe_counts).clip(min=0.0)
        valid_fraction = (
            weighted_valid.sum(axis=(1, 2)) / max(float(weights.sum() * len(FORECAST_CHANNELS)), 1e-6)
        ).astype(np.float32)
        effective_distance = np.full(
            length,
            float(np.sum(weights[0, :, 0] * neighbour_distance) / max(float(weights.sum()), 1e-6)),
            dtype=np.float32,
        )

        scale = np.maximum(channel_std[: len(FORECAST_CHANNELS)], 1e-6)
        mean_norm = (neighbour_mean - channel_mean[: len(FORECAST_CHANNELS)]) / scale
        delta_norm = (neighbour_mean - center_raw_window[:, : len(FORECAST_CHANNELS)]) / scale
        std_norm = neighbour_std / scale
        coherence_mean = np.clip(neighbour_mean[:, 2], 0.0, 1.0) if len(FORECAST_CHANNELS) >= 3 else np.zeros(length)
        features = np.concatenate(
            [
                mean_norm,
                delta_norm,
                std_norm,
                effective_distance[:, None],
                coherence_mean[:, None],
                valid_fraction[:, None],
            ],
            axis=1,
        )
        return np.where(np.isfinite(features), features, 0.0).astype(np.float32)

    def _global_spatial_context_features(
        self,
        source_index: int,
        start: int,
        end: int,
        center_raw_window: np.ndarray,
        channel_mean: np.ndarray,
        channel_std: np.ndarray,
    ) -> np.ndarray:
        """Return same-frame whole-slope summaries in source-normalized units."""

        length = int(center_raw_window.shape[0])
        if not self.global_spatial_context_feature_names:
            return np.zeros((length, 0), dtype=np.float32)
        median, iqr = self.global_spatial_context_by_source[int(source_index)]
        global_median = median[int(start) : int(end) + 1]
        global_iqr = iqr[int(start) : int(end) + 1]
        scale = np.maximum(channel_std[: len(FORECAST_CHANNELS)], 1e-6)
        global_median_norm = (global_median - channel_mean[: len(FORECAST_CHANNELS)]) / scale
        global_iqr_norm = global_iqr / scale
        local_minus_global = (
            center_raw_window[:, : len(FORECAST_CHANNELS)] - global_median
        ) / scale
        features = np.concatenate(
            [global_median_norm, global_iqr_norm, local_minus_global], axis=1
        )
        return np.where(np.isfinite(features), features, 0.0).astype(np.float32)

    def _target_bounds(self, indices: np.ndarray) -> dict[int, tuple[int, int]]:
        bounds: dict[int, tuple[int, int]] = {}
        if len(indices) == 0:
            return bounds
        for source_index in np.unique(self.samples["source_index"][indices].astype(np.int64)):
            local = indices[self.samples["source_index"][indices] == source_index]
            min_row = int(np.min(self.samples["start_index"][local]))
            max_row = int(np.max(self.samples["end_index"][local]))
            bounds[int(source_index)] = (min_row, max_row)
        return bounds

    def _target_rows(self, indices: np.ndarray) -> dict[int, set[int]]:
        rows: dict[int, set[int]] = {}
        if len(indices) == 0:
            return rows
        for source_index in np.unique(self.samples["source_index"][indices].astype(np.int64)):
            local = indices[self.samples["source_index"][indices] == source_index]
            rows[int(source_index)] = set(
                self.samples["end_index"][local].astype(np.int64).tolist()
            )
        return rows

    def _target_in_bounds(self, source_index: int, target_index: int) -> bool:
        if target_index < 0:
            return False
        if self.target_row_policy == "exact_origin_rows":
            rows = self.target_rows_by_source.get(int(source_index))
            return bool(rows is not None and int(target_index) in rows)
        bounds = self.target_bounds_by_source.get(int(source_index))
        if bounds is None:
            return False
        return int(bounds[0]) <= int(target_index) <= int(bounds[1])

    def _target_mask_for_sample(self, sample_index: int) -> np.ndarray:
        source_index = int(self.samples["source_index"][sample_index])
        case = self.dataset["cases"][source_index]
        point_id = int(self.samples["point_id"][sample_index])
        end = int(self.samples["end_index"][sample_index])
        mask = np.zeros(len(self.horizons), dtype=bool)
        for hi, horizon in enumerate(self.horizons):
            target_index, _ = _nearest_future_index(
                case["timestamps_ns"],
                end,
                float(horizon),
                float(case["native_cadence_min"]),
                tolerance_factor=self.horizon_tolerance_factor,
                tolerance_min_minutes=self.horizon_tolerance_min_minutes,
            )
            if not self._target_in_bounds(source_index, target_index) or not _same_temporal_segment(case, end, target_index):
                continue
            target = case["raw"][target_index, point_id, : len(FORECAST_CHANNELS)]
            if self.require_all_channels:
                mask[hi] = bool(np.all(np.isfinite(target)))
            else:
                mask[hi] = bool(np.any(np.isfinite(target)))
        return mask

    def _target_masks_for_indices(self, sample_indices: np.ndarray) -> np.ndarray:
        """Vectorized equivalent of ``_target_mask_for_sample``.

        Split construction evaluates hundreds of thousands of point/windows,
        although target timestamp matching depends mainly on source and origin
        row.  Batched searchsorted and advanced indexing preserve the exact
        causal/tolerance/segment/finite-channel rules without a Python call per
        sample and horizon.
        """

        sample_indices = np.asarray(sample_indices, dtype=np.int64)
        masks = np.zeros(
            (len(sample_indices), len(self.horizons)), dtype=np.bool_
        )
        if len(sample_indices) == 0:
            return masks
        sample_sources = np.asarray(
            self.samples["source_index"][sample_indices], dtype=np.int64
        )
        for source_index in np.unique(sample_sources):
            local_positions = np.flatnonzero(sample_sources == int(source_index))
            local_samples = sample_indices[local_positions]
            case = self.dataset["cases"][int(source_index)]
            timestamps = np.asarray(case["timestamps_ns"]).astype(
                np.int64, copy=False
            )
            row_count = int(len(timestamps))
            end_indices = np.asarray(
                self.samples["end_index"][local_samples], dtype=np.int64
            )
            point_ids = np.asarray(
                self.samples["point_id"][local_samples], dtype=np.int64
            )
            if self.target_row_policy == "exact_origin_rows":
                target_row_lookup = np.zeros(row_count, dtype=np.bool_)
                allowed_rows = self.target_rows_by_source.get(
                    int(source_index), set()
                )
                if allowed_rows:
                    allowed = np.fromiter(allowed_rows, dtype=np.int64)
                    allowed = allowed[(allowed >= 0) & (allowed < row_count)]
                    target_row_lookup[allowed] = True
                target_bounds = None
            else:
                target_row_lookup = None
                target_bounds = self.target_bounds_by_source.get(
                    int(source_index)
                )
            segment_ids = case.get("segment_ids")
            if segment_ids is not None:
                segment_ids = np.asarray(segment_ids, dtype=np.int64)
            tolerance = max(
                float(self.horizon_tolerance_min_minutes),
                float(case["native_cadence_min"])
                * float(self.horizon_tolerance_factor),
            )
            for horizon_index, horizon in enumerate(self.horizons):
                desired = timestamps[end_indices] + int(
                    round(float(horizon) * 60.0 * 1e9)
                )
                insertion = np.searchsorted(timestamps, desired)
                candidates = np.stack(
                    [insertion - 1, insertion, insertion + 1], axis=1
                ).astype(np.int64, copy=False)
                candidate_valid = (
                    (candidates > end_indices[:, None])
                    & (candidates >= 0)
                    & (candidates < row_count)
                )
                safe_candidates = np.clip(candidates, 0, row_count - 1)
                distance = np.abs(
                    timestamps[safe_candidates].astype(np.float64)
                    - desired[:, None].astype(np.float64)
                )
                distance[~candidate_valid] = np.inf
                best_column = np.argmin(distance, axis=1)
                row = np.arange(len(local_positions), dtype=np.int64)
                target_indices = safe_candidates[row, best_column]
                valid = np.isfinite(distance[row, best_column])
                actual_minutes = (
                    timestamps[target_indices].astype(np.float64)
                    - timestamps[end_indices].astype(np.float64)
                ) / (60.0 * 1e9)
                valid &= actual_minutes > 0.0
                valid &= (
                    np.abs(actual_minutes - float(horizon)) <= tolerance
                )
                if target_row_lookup is not None:
                    valid &= target_row_lookup[target_indices]
                elif target_bounds is None:
                    valid[:] = False
                else:
                    valid &= target_indices >= int(target_bounds[0])
                    valid &= target_indices <= int(target_bounds[1])
                if segment_ids is not None:
                    valid &= (
                        segment_ids[target_indices] == segment_ids[end_indices]
                    )
                target = np.asarray(case["raw"])[
                    target_indices,
                    point_ids,
                    : len(FORECAST_CHANNELS),
                ]
                finite = np.all(np.isfinite(target), axis=1)
                if not self.require_all_channels:
                    finite = np.any(np.isfinite(target), axis=1)
                masks[local_positions, horizon_index] = valid & finite
        return masks

    def _filter_indices(self, original_indices: np.ndarray) -> np.ndarray:
        masks = self._target_masks_for_indices(original_indices)
        keep = masks.any(axis=1)
        # Reuse the exact masks computed during leakage-safe split filtering.
        # Startup audits and balanced-sampler construction previously repeated
        # the same nearest-future search millions of times.
        self.target_validity_mask = masks[keep]
        return np.asarray(original_indices[keep], dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.indices))

    @property
    def input_features(self) -> int:
        return int(
            len(FORECAST_CHANNELS)
            + len(self.extra_feature_indices)
            + len(self.spatial_metadata_feature_names)
            + len(self.sample_metadata_feature_names)
            + len(self.channel_semantic_feature_names)
            + len(self.spatial_context_feature_names)
            + len(self.global_spatial_context_feature_names)
        )

    def __getitem__(self, item: int | tuple[int, int]):
        override_point_id: int | None = None
        if isinstance(item, tuple):
            local_item, override_point_id = int(item[0]), int(item[1])
        else:
            local_item = int(item)
        sample_index = int(self.indices[local_item])
        source_index = int(self.samples["source_index"][sample_index])
        case = self.dataset["cases"][source_index]
        point_id = (
            int(self.samples["point_id"][sample_index])
            if override_point_id is None
            else int(override_point_id)
        )
        if point_id < 0 or point_id >= int(case["raw"].shape[1]):
            raise IndexError(
                f"Point override {point_id} is outside source {source_index} width "
                f"{case['raw'].shape[1]}"
            )
        start = int(self.samples["start_index"][sample_index])
        end = int(self.samples["end_index"][sample_index])
        channel_mean, channel_std, target_mean, target_std, domain_id = self._physical_stats_for_source(source_index)

        raw_physical_window = case["raw"][start : end + 1, point_id, : len(FORECAST_CHANNELS)].astype(
            np.float32, copy=True
        )
        semantic = self._channel_semantic_features(raw_physical_window, channel_std)[
            :, self.channel_semantic_feature_indices
        ]
        raw_window = raw_physical_window.copy()
        raw_window = (raw_window - channel_mean[None, :]) / channel_std[None, :]
        raw_window = np.where(np.isfinite(raw_window), raw_window, 0.0).astype(np.float32)

        if self.extra_feature_indices:
            extra = case["feature_tensor"][start : end + 1, point_id, self.extra_feature_indices].astype(
                np.float32, copy=True
            )
        else:
            extra = np.zeros((raw_window.shape[0], 0), dtype=np.float32)
        if self.normalize_extra_features:
            extra = (extra - self.extra_median[None, :]) / self.extra_scale[None, :]
        extra = np.where(np.isfinite(extra), extra, 0.0).astype(np.float32)
        spatial_meta = self._spatial_metadata_features(source_index, point_id)[self.spatial_metadata_feature_indices]
        spatial_meta_window = np.repeat(spatial_meta[None, :], raw_window.shape[0], axis=0)
        sample_meta = self._sample_metadata_features(sample_index)
        sample_meta_window = np.repeat(sample_meta[None, :], raw_window.shape[0], axis=0)
        if self.spatial_context_feature_names:
            spatial_context = self._spatial_context_features(
                case,
                start,
                end,
                point_id,
                raw_physical_window,
                channel_mean,
                channel_std,
            )
        else:
            spatial_context = np.zeros((raw_window.shape[0], 0), dtype=np.float32)
        global_spatial_context = self._global_spatial_context_features(
            source_index,
            start,
            end,
            raw_physical_window,
            channel_mean,
            channel_std,
        )
        features = np.concatenate(
            [
                raw_window,
                extra,
                spatial_meta_window,
                sample_meta_window,
                semantic,
                spatial_context,
                global_spatial_context,
            ],
            axis=1,
        ).astype(np.float32)
        if self.is_v6_dual_pool and self.clip_normalized_inputs:
            # Dynamic hotspot points can be more extreme than the uniform
            # skeleton used by legacy normalization.  Bounded normalized
            # features prevent a single radar cell from destabilizing a batch
            # while leaving raw targets untouched.
            features = np.clip(features, -8.0, 8.0).astype(np.float32)

        timestamps = case["timestamps_ns"]
        elapsed = (
            (timestamps[start : end + 1].astype(np.int64) - timestamps[end].astype(np.int64))
            / (60.0 * 1e9)
        ).astype(np.float32)

        anchor_raw = raw_physical_window[-1, : len(FORECAST_CHANNELS)].astype(np.float32, copy=False)
        target = np.zeros((len(self.horizons), len(FORECAST_CHANNELS)), dtype=np.float32)
        target_mask = np.zeros(len(self.horizons), dtype=np.bool_)
        actual_horizon = self.horizons.astype(np.float32, copy=True)
        for hi, horizon in enumerate(self.horizons):
            target_index, actual = _nearest_future_index(
                timestamps,
                end,
                float(horizon),
                float(case["native_cadence_min"]),
                tolerance_factor=self.horizon_tolerance_factor,
                tolerance_min_minutes=self.horizon_tolerance_min_minutes,
            )
            if not self._target_in_bounds(source_index, target_index) or not _same_temporal_segment(case, end, target_index):
                continue
            target_raw = case["raw"][target_index, point_id, : len(FORECAST_CHANNELS)].astype(np.float32, copy=True)
            if self.require_all_channels and not np.all(np.isfinite(target_raw)):
                continue
            target[hi] = (target_raw - target_mean) / target_std
            # Hybrid target semantics:
            #   displacement: future cumulative displacement increment from
            #                 the current/anchor input time;
            #   speed/coherence: future raw value at the target acquisition.
            #
            # This matches the data-generating process: displacement is a
            # cumulative state, while speed and coherence are interval-level
            # previous-to-current observations.
            target[hi, 0] = (
                target_raw[0] - anchor_raw[0] - target_mean[0]
            ) / max(float(target_std[0]), 1e-6)
            target[hi] = np.where(np.isfinite(target[hi]), target[hi], 0.0)
            target_mask[hi] = True
            actual_horizon[hi] = float(actual)

        return (
            features,
            elapsed,
            target.astype(np.float32),
            target_mask,
            actual_horizon.astype(np.float32),
            np.int64(domain_id),
        )


def robust_forecast_collate(batch):
    """Left-pad V2 forecasting windows so the current/anchor time is last."""

    max_len = max(item[0].shape[0] for item in batch)
    feature_count = batch[0][0].shape[1]
    batch_size = len(batch)
    x = np.zeros((batch_size, max_len, feature_count), dtype=np.float32)
    elapsed = np.zeros((batch_size, max_len), dtype=np.float32)
    padding_mask = np.ones((batch_size, max_len), dtype=np.bool_)
    targets, masks, horizons, domains = [], [], [], []
    for row, (features, time, target, target_mask, actual_horizon, domain_id) in enumerate(batch):
        length = features.shape[0]
        x[row, -length:] = features
        elapsed[row, -length:] = time
        padding_mask[row, -length:] = False
        targets.append(target)
        masks.append(target_mask)
        horizons.append(actual_horizon)
        domains.append(domain_id)
    return (
        torch.from_numpy(x),
        torch.from_numpy(elapsed),
        torch.from_numpy(padding_mask),
        torch.from_numpy(np.stack(targets).astype(np.float32)),
        torch.from_numpy(np.stack(masks).astype(np.bool_)),
        torch.from_numpy(np.stack(horizons).astype(np.float32)),
        torch.from_numpy(np.asarray(domains, dtype=np.int64)),
    )


class V6DualPoolSampler(Sampler[tuple[int, int]]):
    """Sample causal raw dual-pool hotspot points without materializing point-windows.

    The stored manifest contains only the uniform field skeleton.  This sampler
    first balances source/time/stage/horizon/window at the forecast-origin
    level, then attaches a point id drawn from the origin-specific causal
    hotspot pool or its low-coherence hard stratum.  The skeleton remains
    available only when a non-zero ablation weight is explicitly configured.
    Pool arrays were built using rows no later than that origin.
    """

    def __init__(
        self,
        dataset: RobustForecastWindowDataset,
        num_samples: int | None = None,
        seed: int = 42,
        time_bins: int = 10,
    ):
        if not dataset.is_v6_dual_pool:
            raise ValueError("V6DualPoolSampler requires a causal raw dual-pool dataset")
        self.dataset = dataset
        self.samples = dataset.samples
        self.num_samples = int(num_samples or len(dataset))
        self.seed = int(seed)
        self.time_bins = max(1, int(time_bins))
        self.epoch = 0
        config = dataset.dataset.get("dynamic_point_sampling") or dataset.dataset.get(
            "v6_dynamic_point_sampling", {}
        )
        weights = np.asarray(
            [
                float(config.get("uniform_weight", 0.00)),
                float(config.get("hotspot_weight", 0.80)),
                float(config.get("hard_weight", 0.20)),
            ],
            dtype=np.float64,
        )
        if np.any(weights < 0.0) or float(weights.sum()) <= 0.0:
            raise ValueError("V6 dynamic point weights must be non-negative with positive sum")
        self.pool_weights = weights / weights.sum()
        self.tree = self._build_tree()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    @staticmethod
    def _choice(rng: np.random.Generator, values):
        values = list(values)
        return values[int(rng.integers(0, len(values)))]

    def _source_time_bins(self) -> dict[int, dict[int, int]]:
        result: dict[int, dict[int, int]] = {}
        sample_indices = np.asarray(self.dataset.indices, dtype=np.int64)
        sources = np.asarray(self.samples["source_index"][sample_indices], dtype=np.int64)
        origins = np.asarray(self.samples["end_index"][sample_indices], dtype=np.int64)
        for source_index in np.unique(sources):
            rows = np.sort(np.unique(origins[sources == int(source_index)]))
            bins: dict[int, int] = {}
            for bin_id, values in enumerate(np.array_split(rows, min(self.time_bins, len(rows)))):
                for row in values.tolist():
                    bins[int(row)] = int(bin_id)
            result[int(source_index)] = bins
        return result

    def _horizon_bucket(self, sample_index: int, local_index: int | None = None) -> int:
        cached = getattr(self.dataset, "target_validity_mask", None)
        if local_index is not None and cached is not None:
            mask = np.asarray(cached[int(local_index)], dtype=np.bool_)
        else:
            mask = self.dataset._target_mask_for_sample(int(sample_index))
        valid = np.flatnonzero(mask)
        return int(valid[-1] + 1) if len(valid) else 0

    def _build_tree(self):
        tree = defaultdict(
            lambda: defaultdict(
                lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
            )
        )
        source_bins = self._source_time_bins()
        seen: set[tuple[int, int, str, float]] = set()
        for local_index, sample_index in enumerate(self.dataset.indices):
            sample_index = int(sample_index)
            source_index = int(self.samples["source_index"][sample_index])
            source_id = str(self.samples["source_id"][sample_index])
            end_index = int(self.samples["end_index"][sample_index])
            window_type = str(self.samples["window_type"][sample_index])
            window_size = float(self.samples["window_size"][sample_index])
            origin_key = (source_index, end_index, window_type, window_size)
            if origin_key in seen:
                continue
            seen.add(origin_key)
            time_bin = source_bins.get(source_index, {}).get(end_index, 0)
            stage = int(self.samples["y_stage"][sample_index])
            horizon_bucket = self._horizon_bucket(sample_index, local_index)
            tree[source_id][time_bin][stage][horizon_bucket][window_type].append(
                int(local_index)
            )
        if not tree:
            raise ValueError("V6 dynamic sampler has no valid forecast origins")
        return tree

    @staticmethod
    def _valid_pool(values: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.int64)
        values = values[values >= 0]
        return np.unique(values) if len(values) else np.asarray(fallback, dtype=np.int64)

    def _point_for_origin(
        self,
        rng: np.random.Generator,
        source_index: int,
        end_index: int,
    ) -> int:
        case = self.dataset.dataset["cases"][int(source_index)]
        skeleton = np.asarray(case["field_skeleton_point_ids"], dtype=np.int64)
        hotspot = self._valid_pool(case["causal_hotspot_pool"][int(end_index)], skeleton)
        hard = self._valid_pool(case["causal_hard_pool"][int(end_index)], hotspot)
        pool_index = int(rng.choice(3, p=self.pool_weights))
        pool = (skeleton, hotspot, hard)[pool_index]
        return int(pool[int(rng.integers(0, len(pool)))])

    def __iter__(self) -> Iterator[tuple[int, int]]:
        rng = np.random.default_rng(self.seed + 1009 * self.epoch)
        for _ in range(self.num_samples):
            source_id = self._choice(rng, self.tree.keys())
            time_bin = self._choice(rng, self.tree[source_id].keys())
            stage = self._choice(rng, self.tree[source_id][time_bin].keys())
            horizon_bucket = self._choice(
                rng, self.tree[source_id][time_bin][stage].keys()
            )
            window_type = self._choice(
                rng, self.tree[source_id][time_bin][stage][horizon_bucket].keys()
            )
            origins = self.tree[source_id][time_bin][stage][horizon_bucket][window_type]
            local_index = int(origins[int(rng.integers(0, len(origins)))])
            sample_index = int(self.dataset.indices[local_index])
            source_index = int(self.samples["source_index"][sample_index])
            end_index = int(self.samples["end_index"][sample_index])
            point_id = self._point_for_origin(rng, source_index, end_index)
            yield local_index, point_id

    def __len__(self) -> int:
        return self.num_samples


class ForecastBalancedSampler(Sampler[int]):
    """Balanced sampler for joint multi-source landslide forecasting.

    Each epoch samples dataset-local rows through a hierarchy:

    source -> time stratum -> warning stage -> valid-horizon bucket ->
    spatial point -> window type -> concrete window.

    This is intentionally stricter than ordinary shuffling.  The raw data are
    ``time x space`` grids, so a high-resolution source, a dense spatial area,
    or a frequent short-window family can otherwise dominate the optimization
    even after the train/val/test split itself is fixed.
    """

    def __init__(
        self,
        dataset: RobustForecastWindowDataset,
        num_samples: int | None = None,
        seed: int = 42,
        time_bins: int = 10,
        max_windows_per_leaf: int | None = None,
    ):
        self.dataset = dataset
        self.samples = dataset.samples
        self.num_samples = int(num_samples or len(dataset))
        self.seed = int(seed)
        self.time_bins = max(1, int(time_bins))
        self.max_windows_per_leaf = max_windows_per_leaf
        self.epoch = 0
        self.tree = self._build_tree()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    @staticmethod
    def _choice(rng: np.random.Generator, values):
        values = list(values)
        return values[int(rng.integers(0, len(values)))]

    def _source_time_bins(self) -> dict[int, dict[int, int]]:
        source_bins: dict[int, dict[int, int]] = {}
        sample_indices = np.asarray(self.dataset.indices, dtype=np.int64)
        source_indices = self.samples["source_index"][sample_indices].astype(np.int64)
        end_indices = self.samples["end_index"][sample_indices].astype(np.int64)
        for source_index in np.unique(source_indices):
            rows = np.unique(end_indices[source_indices == int(source_index)])
            rows = np.sort(rows.astype(np.int64))
            bins: dict[int, int] = {}
            for bin_id, row_group in enumerate(np.array_split(rows, min(self.time_bins, len(rows)))):
                for row in row_group:
                    bins[int(row)] = int(bin_id)
            source_bins[int(source_index)] = bins
        return source_bins

    def _horizon_bucket(self, sample_index: int, local_index: int | None = None) -> int:
        cached = getattr(self.dataset, "target_validity_mask", None)
        if local_index is not None and cached is not None:
            mask = np.asarray(cached[int(local_index)], dtype=np.bool_)
        else:
            mask = self.dataset._target_mask_for_sample(int(sample_index))
        if not mask.any():
            return 0
        valid = np.flatnonzero(mask)
        return int(valid[-1] + 1)

    def _build_tree(self):
        tree = defaultdict(
            lambda: defaultdict(
                lambda: defaultdict(
                    lambda: defaultdict(
                        lambda: defaultdict(
                            lambda: defaultdict(list)
                        )
                    )
                )
            )
        )
        source_bins = self._source_time_bins()
        for local_index, sample_index in enumerate(self.dataset.indices):
            sample_index = int(sample_index)
            source_index = int(self.samples["source_index"][sample_index])
            source = str(self.samples["source_id"][sample_index])
            end_index = int(self.samples["end_index"][sample_index])
            time_bin = source_bins.get(source_index, {}).get(end_index, 0)
            stage = int(self.samples["y_stage"][sample_index])
            horizon_bucket = self._horizon_bucket(sample_index, local_index)
            point = int(self.samples["point_id"][sample_index])
            window_type = str(self.samples["window_type"][sample_index])
            tree[source][time_bin][stage][horizon_bucket][point][window_type].append(local_index)
        return tree

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + 1009 * self.epoch)
        sources = list(self.tree.keys())
        for _ in range(self.num_samples):
            source = self._choice(rng, sources)
            time_bin = self._choice(rng, self.tree[source].keys())
            stage = self._choice(rng, self.tree[source][time_bin].keys())
            horizon_bucket = self._choice(rng, self.tree[source][time_bin][stage].keys())
            point = self._choice(rng, self.tree[source][time_bin][stage][horizon_bucket].keys())
            window_type = self._choice(rng, self.tree[source][time_bin][stage][horizon_bucket][point].keys())
            windows = self.tree[source][time_bin][stage][horizon_bucket][point][window_type]
            if self.max_windows_per_leaf and len(windows) > self.max_windows_per_leaf:
                chosen_pool = rng.choice(windows, size=self.max_windows_per_leaf, replace=False)
                yield int(chosen_pool[int(rng.integers(0, len(chosen_pool)))])
            else:
                yield int(windows[int(rng.integers(0, len(windows)))])

    def __len__(self) -> int:
        return self.num_samples
