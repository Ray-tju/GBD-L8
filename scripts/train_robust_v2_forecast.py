"""Train the six GBD-L8 forecasting baselines using the V11 protocol."""
from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import os
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib"))

from landslide_sota.config import Config  # noqa: E402
from landslide_sota.constants import CHANNELS  # noqa: E402
from landslide_sota.data.robust_v2_dataset import HierarchicalWindowSampler  # noqa: E402
from landslide_sota.data.robust_v2_forecast import (  # noqa: E402
    FORECAST_CHANNELS,
    SAMPLE_METADATA_FEATURES,
    SPATIAL_METADATA_FEATURES,
    SPATIAL_CONTEXT_FEATURES,
    ForecastBalancedSampler,
    ForecastNormalization,
    RobustForecastWindowDataset,
    V6DualPoolSampler,
    _nearest_future_index,
    fit_extra_feature_normalization,
    fit_forecast_normalization,
    fit_hybrid_target_normalization,
    robust_forecast_collate,
)
import landslide_sota.data.robust_v2_forecast as forecast_adapter  # noqa: E402
from landslide_sota.models.sfv_lstm import SFVLSTMForecaster  # noqa: E402
from landslide_sota.models.time_patch_transformer import TimeAwarePatchTransformerForecaster  # noqa: E402
from landslide_sota.models.time_tcn import TimeAwareTCNForecaster  # noqa: E402
from landslide_sota.models.linear_residual import LinearTrendResidualForecaster  # noqa: E402
from landslide_sota.training.gpu_batch_tuning import add_batch_probe_options, tune_training_batch  # noqa: E402
from landslide_sota.training.time_training import train_time_aware  # noqa: E402

UNISTK_METHOD_NAME = "UniSTK-Net"
METHOD_ORDER = [
    "Persistence", "Physics-Kinematic", "Physics-Linear-Trend",
    "Patch-Transformer", "Time-Aware TCN", UNISTK_METHOD_NAME,
]


def assert_runtime_compatibility() -> None:
    """Fail early when scripts and package files were not synced together."""

    dataset_signature = inspect.signature(RobustForecastWindowDataset.__init__)
    missing: list[str] = []
    if "feature_set" not in dataset_signature.parameters:
        missing.append("RobustForecastWindowDataset.__init__(..., feature_set=...)")
    if "spatial_context_radius" not in dataset_signature.parameters:
        missing.append("RobustForecastWindowDataset.__init__(..., spatial_context_radius=...)")
    tcn_signature = inspect.signature(TimeAwareTCNForecaster.__init__)
    if "horizon_minutes" not in tcn_signature.parameters:
        missing.append("TimeAwareTCNForecaster(..., horizon_minutes=...)")
    unistk_signature = inspect.signature(SFVLSTMForecaster.__init__)
    if "sfv_feature_indices" not in unistk_signature.parameters:
        missing.append("SFVLSTMForecaster(..., sfv_feature_indices=...)")
    norm_signature = inspect.signature(ForecastNormalization)
    if "target_mean" not in norm_signature.parameters or "target_std" not in norm_signature.parameters:
        missing.append("ForecastNormalization(target_mean=..., target_std=...)")
    if "source_to_domain" not in norm_signature.parameters:
        missing.append("ForecastNormalization(source_to_domain=...)")
    if "normalization_scope" not in norm_signature.parameters:
        missing.append("ForecastNormalization(normalization_scope=...)")
    global_context = getattr(forecast_adapter, "GLOBAL_SPATIAL_CONTEXT_FEATURES", ())
    if len(global_context) < 9:
        missing.append("GLOBAL_SPATIAL_CONTEXT_FEATURES (nine causal field features)")
    if missing:
        raise RuntimeError(
            "Runtime version mismatch: scripts/train_robust_v2_forecast.py is newer than "
            "landslide_sota/data/robust_v2_forecast.py. Missing API(s): "
            + "; ".join(missing)
            + ". Please sync the whole project, especially "
            "landslide_sota/data/robust_v2_forecast.py, landslide_sota/models/, "
            "landslide_sota/training/, and scripts/ before training V3."
        )


def _available_methods(result: dict | None = None) -> list[str]:
    """Return canonical method order, filtered to predictions currently present."""

    if result is None:
        return list(METHOD_ORDER)
    predictions = result.get("predictions", {})
    return [method for method in METHOD_ORDER if method in predictions]


def _parse_learned_models(value: str) -> set[str]:
    """Parse CLI model selection for learned methods."""

    aliases = {
        "all": {"tcn", "patch", "unistk"},
        "tcn": {"tcn"},
        "time_aware_tcn": {"tcn"},
        "time-aware-tcn": {"tcn"},
        "patch": {"patch"},
        "patch_transformer": {"patch"},
        "patch-transformer": {"patch"},
        "unistk": {"unistk"},
        "unistk_net": {"unistk"},
        "unistk-net": {"unistk"},
        "sfv_lstm": {"unistk"},
        "sfv-lstm": {"unistk"},
    }
    selected: set[str] = set()
    for token in str(value).replace(";", ",").split(","):
        key = token.strip().lower()
        if not key:
            continue
        if key not in aliases:
            raise ValueError(
                f"Unknown --learned-models token '{token}'. Use all, tcn, patch, "
                "unistk, or comma-separated values."
            )
        selected.update(aliases[key])
    return selected or aliases["all"]


def seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _resolved_cuda_device_index(device: torch.device) -> int:
    """Return an explicit CUDA index for PyTorch APIs that reject bare cuda."""
    if device.type != "cuda":
        raise ValueError(f"Expected a CUDA device, got {device}")
    return int(device.index if device.index is not None else torch.cuda.current_device())


def write_csv(path: Path, rows: list[dict]) -> None:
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


def _resolve_baseline_capacity(args) -> dict[str, int | str]:
    return {
        "profile": "full",
        "target_effective_parameters": int(args.capacity_target_effective_parameters),
        "tcn_d_model": int(args.tcn_d_model or args.d_model),
        "unistk_d_model": int(args.unistk_d_model or args.d_model),
        "unistk_layers": int(args.unistk_layers or args.layers),
    }


def selected_experiments(dataset: dict, request: str) -> list[str]:
    names = sorted(dataset["splits"].keys())
    if request in {"spatial", "spatial_dense", "spatial_generalization"}:
        if "joint_all_sources" not in names:
            raise ValueError("spatial_dense requires the joint_all_sources spatial-point split")
        return ["joint_all_sources"]
    if request in {"joint", "combined", "pooled", "joint_native", "joint_all_sources"}:
        return ["joint_all_sources"]
    if request == "all":
        return ["joint_all_sources"] + [name for name in names if name != "joint_all_sources"]
    if request == "strict":
        return [name for name in names if name.startswith("strict_")]
    if request == "support_event":
        return [name for name in names if name.startswith("support_event_")]
    if request not in dataset["splits"]:
        raise ValueError(f"Unknown experiment {request!r}. Available: {names}")
    return [request]


def _infer_source_time_split_bounds(dataset: dict) -> dict[int, dict[str, tuple[int, int]]]:
    """Infer chronological train/val/test row blocks for each source.

    Robust v2 marks a sample as ``native_split=val/test`` only when the whole
    historical window is inside that block.  That is appropriate for warning
    classification, but too strict for forecasting: validation/test history may
    safely start before the split boundary as long as the forecast origin and
    future target stay inside the split.  This helper recovers the original
    source-level row blocks from native samples and uses them for origin-based
    forecasting splits.
    """

    samples = dataset["samples"]
    split_values = np.asarray(samples["native_split"])
    source_indices = np.asarray(samples["source_index"], dtype=np.int64)
    end_indices = np.asarray(samples["end_index"], dtype=np.int64)
    bounds: dict[int, dict[str, tuple[int, int]]] = {}
    for source_index, case in enumerate(dataset["cases"]):
        source_mask = source_indices == int(source_index)
        train_mask = source_mask & (split_values == "train")
        val_mask = source_mask & (split_values == "val")
        if not train_mask.any() or not val_mask.any():
            continue
        train_hi = int(np.max(end_indices[train_mask])) + 1
        val_hi = int(np.max(end_indices[val_mask])) + 1
        time_count = int(case["raw"].shape[0])
        bounds[int(source_index)] = {
            "train": (0, train_hi),
            "val": (train_hi, val_hi),
            "test": (val_hi, time_count),
        }
    return bounds


def _forecast_origin_split_indices(dataset: dict) -> dict[str, np.ndarray]:
    """Use forecast-origin row blocks while allowing causal cross-block history."""

    samples = dataset["samples"]
    source_indices = np.asarray(samples["source_index"], dtype=np.int64)
    end_indices = np.asarray(samples["end_index"], dtype=np.int64)
    bounds = _infer_source_time_split_bounds(dataset)
    split_parts: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    for source_index, source_bounds in bounds.items():
        source_mask = source_indices == int(source_index)
        for split_name, (lo, hi) in source_bounds.items():
            mask = source_mask & (end_indices >= int(lo)) & (end_indices < int(hi))
            split_parts[split_name].append(np.flatnonzero(mask).astype(np.int64))
    result: dict[str, np.ndarray] = {}
    for split_name, parts in split_parts.items():
        if parts:
            result[split_name] = np.sort(np.unique(np.concatenate(parts)).astype(np.int64))
        else:
            result[split_name] = np.empty(0, dtype=np.int64)
    return result


def _time_stratified_origin_split_indices(
    dataset: dict,
    *,
    train_fraction: float,
    val_fraction: float,
    test_fraction: float,
    time_bins: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Split by forecast origin, but sample every split from every time period.

    The raw landslide sources have only a few hundred temporal rows, but each
    row contains many spatial points.  A single contiguous train/val/test cut
    can therefore make the model see only early-stage motion during training
    and reserve most acceleration/plateau stages for validation/test.  This
    helper first groups samples by ``(source, end_index)`` forecast origin, then
    divides each source's origins into chronological strata and assigns whole
    origins to train/val/test inside every stratum.

    Whole-origin assignment is important: all spatial points and all window
    lengths for the same source/time origin stay in one split.
    """

    if train_fraction <= 0.0 or val_fraction <= 0.0 or test_fraction <= 0.0:
        raise ValueError("time-stratified split fractions must be positive")
    total = train_fraction + val_fraction + test_fraction
    train_fraction = train_fraction / total
    val_fraction = val_fraction / total
    test_fraction = test_fraction / total

    samples = dataset["samples"]
    source_indices = np.asarray(samples["source_index"], dtype=np.int64)
    end_indices = np.asarray(samples["end_index"], dtype=np.int64)
    split_origin_rows: dict[str, list[tuple[int, np.ndarray]]] = {"train": [], "val": [], "test": []}

    for source_index in sorted(np.unique(source_indices).astype(np.int64).tolist()):
        local_origin_rows = np.unique(end_indices[source_indices == int(source_index)])
        local_origin_rows = np.sort(local_origin_rows.astype(np.int64))
        if len(local_origin_rows) < 3:
            split_origin_rows["train"].append((int(source_index), local_origin_rows))
            split_origin_rows["val"].append((int(source_index), np.empty(0, dtype=np.int64)))
            split_origin_rows["test"].append((int(source_index), np.empty(0, dtype=np.int64)))
            continue

        bin_count = max(1, min(int(time_bins), len(local_origin_rows)))
        for bin_id, origin_bin in enumerate(np.array_split(local_origin_rows, bin_count)):
            if len(origin_bin) == 0:
                continue
            rng = np.random.default_rng(int(seed) + int(source_index) * 1009 + int(bin_id) * 9176)
            shuffled = np.array(origin_bin, dtype=np.int64, copy=True)
            rng.shuffle(shuffled)
            n = len(shuffled)
            if n == 1:
                n_val = 0
                n_test = 0
            elif n == 2:
                n_val = 1
                n_test = 0
            else:
                n_val = max(1, int(round(val_fraction * n)))
                n_test = max(1, int(round(test_fraction * n)))
                while n_val + n_test > n - 1:
                    if n_val >= n_test and n_val > 1:
                        n_val -= 1
                    elif n_test > 1:
                        n_test -= 1
                    else:
                        break
            val_rows = shuffled[:n_val]
            test_rows = shuffled[n_val : n_val + n_test]
            train_rows = shuffled[n_val + n_test :]
            split_origin_rows["train"].append((int(source_index), train_rows))
            split_origin_rows["val"].append((int(source_index), val_rows))
            split_origin_rows["test"].append((int(source_index), test_rows))

    result: dict[str, np.ndarray] = {}
    for split_name, assignments in split_origin_rows.items():
        mask = np.zeros(len(end_indices), dtype=bool)
        for source_index, rows in assignments:
            if len(rows) == 0:
                continue
            mask |= (source_indices == int(source_index)) & np.isin(end_indices, np.asarray(rows, dtype=np.int64))
        result[split_name] = np.flatnonzero(mask).astype(np.int64)
    return result


def _resolved_forecast_policy(experiment: str, args, dataset: dict | None = None) -> str:
    requested_policy = str(args.forecast_val_policy)
    if requested_policy != "auto":
        return requested_policy
    if experiment == "joint_all_sources":
        if dataset is not None and _is_robust_v4_dataset(dataset):
            return "native"
        return "time_stratified"
    return "spatial_point"


def _is_robust_v3_dataset(dataset: dict) -> bool:
    protocol = str(dataset.get("dataset_protocol", "") or dataset.get("protocol_version", ""))
    protocol_lower = protocol.lower()
    dataset_protocol = str(dataset.get("dataset_protocol", "")).lower()
    return (
        "v3" in protocol_lower
        or "v4" in protocol_lower
        or "v6" in protocol_lower
        or "v8" in protocol_lower
        or _is_raw_dual_pool_dataset(dataset)
        or dataset_protocol in {"robust_v3_forecast", "robust_v4_forecast"}
    )


def _is_raw_dual_pool_dataset(dataset: dict) -> bool:
    capabilities = dataset.get("dataset_capabilities", {})
    protocol = str(dataset.get("dataset_protocol", ""))
    return bool(
        capabilities.get("causal_dual_spatial_pool", False)
        or protocol
        in {
            "raw_v6_dual_pool_forecast",
            "raw_v7_highspatial_3sources_forecast",
            "raw_v8_highspatial_4sources_forecast",
        }
    )


def _assert_raw_dual_pool_feature_contract(
    dataset: dict,
    datasets: tuple[RobustForecastWindowDataset, ...],
    spatial_context_radius: int,
) -> None:
    """Fail if a versioned raw dual-pool dataset is routed through legacy features."""

    if not _is_raw_dual_pool_dataset(dataset):
        return
    feature_counts = {int(item.input_features) for item in datasets}
    if len(feature_counts) != 1:
        raise RuntimeError(
            f"Raw dual-pool feature-count mismatch across splits: {sorted(feature_counts)}"
        )
    for item in datasets:
        if not bool(getattr(item, "is_raw_dual_pool", False)):
            raise RuntimeError(
                "Runtime version mismatch: the forecast adapter did not recognize the "
                f"raw dual-pool protocol {dataset.get('dataset_protocol')!r}. Sync "
                "landslide_sota/data/robust_v2_forecast.py before training."
            )
    if int(spatial_context_radius) != 0:
        return
    forbidden = set(SPATIAL_METADATA_FEATURES[3:])
    forbidden.update(name for name, _ in SAMPLE_METADATA_FEATURES)
    present = sorted(forbidden.intersection(datasets[0].input_feature_names))
    if present:
        raise RuntimeError(
            "Raw dual-pool radius=0 unexpectedly includes unverified point-position or "
            f"sample metadata features: {present}"
        )


def _is_robust_v4_dataset(dataset: dict) -> bool:
    protocol = str(dataset.get("dataset_protocol", "") or dataset.get("protocol_version", ""))
    protocol_lower = protocol.lower()
    dataset_protocol = str(dataset.get("dataset_protocol", "")).lower()
    return "v4" in protocol_lower or dataset_protocol == "robust_v4_forecast"


def _is_trainable_raw_forecast_dataset(dataset: dict) -> bool:
    protocol = str(dataset.get("dataset_protocol", "") or dataset.get("protocol_version", "") or dataset.get("protocol", ""))
    return "v4trainable" in protocol.lower() or "trainable" in protocol.lower()


def _resolved_target_row_policy(args, dataset: dict | None = None) -> str:
    requested_policy = str(getattr(args, "target_row_policy", "auto"))
    if requested_policy == "auto":
        if dataset is not None and _is_trainable_raw_forecast_dataset(dataset):
            return "span"
        if dataset is not None and _is_robust_v3_dataset(dataset):
            return "exact_origin_rows"
        return "span"
    return requested_policy


def forecast_split_indices(dataset: dict, experiment: str, args) -> dict[str, np.ndarray]:
    """Return train/val/test indices for forecasting.

    The Robust v2 warning split is chronological inside the training source.
    For forecasting, historical context may cross a split boundary; the leakage
    boundary is the future target timestamp.  The joint default therefore uses
    origin-based chronological blocks instead of the warning-task
    ``native_split`` labels, which require ``start`` and ``end`` to be in the
    same block and can delete all long-horizon validation targets for short
    sources.
    """

    samples = dataset["samples"]
    policy = _resolved_forecast_policy(experiment, args, dataset)

    if experiment == "joint_all_sources":
        if policy == "native" and "joint_all_sources" in dataset.get("splits", {}):
            return {
                key: np.asarray(value, dtype=np.int64)
                for key, value in dataset["splits"]["joint_all_sources"].items()
            }
        if policy == "forecast_origin":
            return _forecast_origin_split_indices(dataset)
        if policy in {"time_stratified", "stratified_time", "interleaved_time"}:
            return _time_stratified_origin_split_indices(
                dataset,
                train_fraction=max(1e-6, 1.0 - float(args.forecast_val_fraction) - float(args.forecast_test_fraction)),
                val_fraction=float(args.forecast_val_fraction),
                test_fraction=float(args.forecast_test_fraction),
                time_bins=int(args.forecast_time_bins),
                seed=int(args.seed),
            )
        if policy != "native":
            raise ValueError(
                "joint_all_sources only supports --forecast-val-policy "
                "auto/forecast_origin/time_stratified/native"
            )
        split_values = np.asarray(samples["native_split"])
        return {
            "train": np.where(split_values == "train")[0].astype(np.int64),
            "val": np.where(split_values == "val")[0].astype(np.int64),
            "test": np.where(split_values == "test")[0].astype(np.int64),
        }

    base = dataset["splits"][experiment]
    if policy == "v2":
        return {
            "train": np.asarray(base["train"], dtype=np.int64),
            "val": np.asarray(base["val"], dtype=np.int64),
            "test": np.asarray(base["test"], dtype=np.int64),
        }
    if policy != "spatial_point":
        raise ValueError(f"Unsupported --forecast-val-policy {args.forecast_val_policy!r} for {experiment}")

    pool = np.unique(np.concatenate([np.asarray(base["train"], dtype=np.int64), np.asarray(base["val"], dtype=np.int64)]))
    rng = np.random.default_rng(int(args.seed) + 7919)
    val_mask = np.zeros(len(pool), dtype=bool)
    for source_id in sorted(set(samples["source_id"][pool].tolist())):
        source_positions = np.where(samples["source_id"][pool] == source_id)[0]
        points = np.unique(samples["point_id"][pool[source_positions]].astype(np.int64))
        if len(points) < 2:
            continue
        val_count = max(1, int(round(float(args.forecast_val_fraction) * len(points))))
        val_points = set(rng.choice(points, size=min(val_count, len(points) - 1), replace=False).tolist())
        local_val = np.asarray([int(point) in val_points for point in samples["point_id"][pool[source_positions]]], dtype=bool)
        val_mask[source_positions] = local_val

    train = pool[~val_mask]
    val = pool[val_mask]
    if len(train) == 0 or len(val) == 0:
        print("forecast_val_policy=spatial_point produced an empty split; falling back to V2 train/val", flush=True)
        train = np.asarray(base["train"], dtype=np.int64)
        val = np.asarray(base["val"], dtype=np.int64)
    return {
        "train": np.sort(train.astype(np.int64)),
        "val": np.sort(val.astype(np.int64)),
        "test": np.asarray(base["test"], dtype=np.int64),
    }


def fit_joint_forecast_normalization(
    dataset: dict,
    experiment: str,
    train_indices: np.ndarray,
    horizons: np.ndarray,
    source_aware: bool = False,
) -> ForecastNormalization:
    extra_median, extra_scale, extra_count = fit_extra_feature_normalization(dataset, train_indices)
    train_indices = np.asarray(train_indices, dtype=np.int64)
    source_index = np.asarray(dataset["samples"]["source_index"], dtype=np.int64)
    source_to_domain: dict[int, int] | None = None
    if source_aware:
        train_sources = sorted(np.unique(source_index[train_indices]).astype(int).tolist())
        if len(train_sources) < 2:
            source_aware = False
        else:
            input_means = []
            input_stds = []
            target_means = []
            target_stds = []
            sample_count = target_count = 0
            source_to_domain = {int(source): int(domain) for domain, source in enumerate(train_sources)}
            for source in train_sources:
                local_indices = train_indices[source_index[train_indices] == int(source)]
                channel_norm = fit_forecast_normalization(
                    dataset,
                    experiment,
                    horizons,
                    train_indices=local_indices,
                )
                target_mean, target_std, local_target_count = fit_hybrid_target_normalization(
                    dataset,
                    local_indices,
                    input_mean=channel_norm.mean,
                    input_std=channel_norm.std,
                    horizons_minutes=horizons,
                )
                input_means.append(channel_norm.mean)
                input_stds.append(channel_norm.std)
                target_means.append(target_mean)
                target_stds.append(target_std)
                sample_count += int(channel_norm.sample_count)
                target_count += int(local_target_count)
            return ForecastNormalization(
                mean=np.stack(input_means).astype(np.float32),
                std=np.stack(input_stds).astype(np.float32),
                sample_count=int(sample_count),
                fitted_experiment=experiment,
                extra_median=extra_median,
                extra_scale=extra_scale,
                target_mean=np.stack(target_means).astype(np.float32),
                target_std=np.stack(target_stds).astype(np.float32),
                source_to_domain=source_to_domain,
                normalization_scope="source_train_only",
            )

    channel_norm = fit_forecast_normalization(
        dataset,
        experiment if experiment != "joint_all_sources" else "joint_all_sources",
        horizons,
        train_indices=train_indices,
    )
    target_mean, target_std, target_count = fit_hybrid_target_normalization(
        dataset,
        train_indices,
        input_mean=channel_norm.mean,
        input_std=channel_norm.std,
        horizons_minutes=horizons,
    )
    return ForecastNormalization(
        mean=channel_norm.mean,
        std=channel_norm.std,
        sample_count=channel_norm.sample_count,
        fitted_experiment=experiment,
        extra_median=extra_median,
        extra_scale=extra_scale,
        target_mean=target_mean,
        target_std=target_std,
        source_to_domain=None,
        normalization_scope="global_train_only",
    )


def train_global_context_point_support(
    dataset: dict,
    train_indices: np.ndarray,
) -> dict[int, np.ndarray]:
    """Return the train-only point support for same-frame field summaries."""

    samples = dataset["samples"]
    indices = np.asarray(train_indices, dtype=np.int64)
    source_index = np.asarray(samples["source_index"], dtype=np.int64)
    point_id = np.asarray(samples["point_id"], dtype=np.int64)
    support: dict[int, np.ndarray] = {}
    for source in np.unique(source_index[indices]).astype(np.int64).tolist():
        local = indices[source_index[indices] == int(source)]
        support[int(source)] = np.unique(point_id[local]).astype(np.int64)
    return support


def resolve_normalization_scope(
    dataset: dict,
    experiment: str,
    train_indices: np.ndarray,
    requested_scope: str,
) -> str:
    """Choose source-aware scaling only when every evaluation source is known.

    The joint protocol evaluates held-out *spatial points* from the same known
    radar sources, so source-wise statistics fitted on training points are
    leakage-safe and remove a large scale mismatch.  A strict held-out-source
    experiment must remain global because its source statistics are unknown at
    training time.
    """

    requested = str(requested_scope).strip().lower()
    if requested not in {"auto", "global", "source"}:
        raise ValueError("--normalization-scope must be auto, global, or source")
    source_count = len(np.unique(dataset["samples"]["source_index"][train_indices]))
    strict_cross_source = str(experiment).startswith("strict_")
    if requested == "global" or strict_cross_source or source_count < 2:
        return "global_train_only"
    if requested == "source" or (requested == "auto" and str(experiment) == "joint_all_sources"):
        return "source_train_only"
    return "global_train_only"


def make_eval_loader(
    ds: RobustForecastWindowDataset,
    batch_size: int,
    num_workers: int,
    max_samples: int,
    seed: int,
    window_policy: str = "canonical",
    preferred_window_minutes: float = 720.0,
    pin_memory: bool = False,
    prefetch_factor: int = 2,
    persistent_workers: bool = False,
):
    positions = eval_positions(
        ds,
        window_policy=window_policy,
        preferred_window_minutes=preferred_window_minutes,
    )
    if max_samples and len(positions) > max_samples:
        rng = np.random.default_rng(seed)
        positions = np.sort(rng.choice(positions, size=max_samples, replace=False))
    if len(positions) == len(ds) and np.array_equal(positions, np.arange(len(ds), dtype=np.int64)):
        eval_ds = ds
    else:
        eval_ds = Subset(ds, positions.tolist())
    worker_options = (
        {
            "prefetch_factor": max(1, int(prefetch_factor)),
            "persistent_workers": bool(persistent_workers),
        }
        if int(num_workers) > 0
        else {}
    )
    loader = DataLoader(
        eval_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=robust_forecast_collate,
        pin_memory=bool(pin_memory),
        **worker_options,
    )
    return loader, ds.indices[positions]


def eval_positions(
    ds: RobustForecastWindowDataset,
    window_policy: str = "canonical",
    preferred_window_minutes: float = 720.0,
) -> np.ndarray:
    """Return dataset-local positions for fair evaluation.

    ``all`` keeps every history-window variant.  ``canonical`` keeps one
    history window per ``(source, point, forecast_origin)`` so validation/test
    metrics are not inflated by repeatedly scoring the same future label.
    """

    policy = str(window_policy)
    positions = np.arange(len(ds), dtype=np.int64)
    if policy == "all":
        return positions
    if policy != "canonical":
        raise ValueError(f"Unsupported eval window policy {window_policy!r}")
    if len(positions) == 0:
        return positions
    samples = ds.samples
    preferred = max(float(preferred_window_minutes), 1.0)
    sample_indices = np.asarray(ds.indices, dtype=np.int64)
    source_indices = np.asarray(
        samples["source_index"][sample_indices], dtype=np.int64
    )
    point_ids = np.asarray(samples["point_id"][sample_indices], dtype=np.int64)
    end_indices = np.asarray(samples["end_index"][sample_indices], dtype=np.int64)
    durations = np.asarray(
        samples["window_duration_min"][sample_indices], dtype=np.float64
    )
    durations = np.where(
        np.isfinite(durations) & (durations > 0.0), durations, preferred
    )
    window_types = np.asarray(samples["window_type"][sample_indices], dtype=str)
    physical_penalty = (~np.char.startswith(window_types, "physical")).astype(
        np.int8
    )
    log_distance = np.abs(np.log(durations / preferred))
    order = np.lexsort(
        (
            sample_indices,
            -durations,
            physical_penalty,
            log_distance,
            end_indices,
            point_ids,
            source_indices,
        )
    )
    sorted_source = source_indices[order]
    sorted_point = point_ids[order]
    sorted_end = end_indices[order]
    first = np.ones(len(order), dtype=np.bool_)
    if len(order) > 1:
        first[1:] = (
            (sorted_source[1:] != sorted_source[:-1])
            | (sorted_point[1:] != sorted_point[:-1])
            | (sorted_end[1:] != sorted_end[:-1])
        )
    return np.sort(order[first].astype(np.int64))


def target_mask_coverage(ds: RobustForecastWindowDataset) -> dict:
    """Summarize valid-target coverage after split and target-row filtering.

    V3 uses exact target-row membership to avoid temporal leakage.  That is
    safe, but it can silently remove long-horizon labels when train/val/test
    blocks are too short.  Printing this coverage makes the 120 min failure
    mode visible instead of hiding it behind a large expanded sample count.
    """

    if len(ds) == 0:
        return {
            "samples": 0,
            "per_horizon_valid_count": [],
            "per_horizon_valid_fraction": [],
            "all_horizon_valid_count": 0,
            "all_horizon_valid_fraction": 0.0,
        }
    cached = getattr(ds, "target_validity_mask", None)
    if cached is not None and np.asarray(cached).shape == (
        len(ds),
        len(ds.horizons),
    ):
        masks = np.asarray(cached, dtype=np.bool_)
    else:
        masks = np.stack(
            [
                ds._target_mask_for_sample(int(sample_index))
                for sample_index in ds.indices
            ],
            axis=0,
        )
    per_horizon = masks.sum(axis=0).astype(np.int64)
    all_horizon = masks.all(axis=1)
    return {
        "samples": int(len(ds)),
        "per_horizon_valid_count": per_horizon.astype(int).tolist(),
        "per_horizon_valid_fraction": (per_horizon / max(len(ds), 1)).astype(float).tolist(),
        "all_horizon_valid_count": int(all_horizon.sum()),
        "all_horizon_valid_fraction": float(all_horizon.mean()) if len(ds) else 0.0,
    }


def format_horizon_coverage(coverage: dict, horizons: np.ndarray) -> str:
    fractions = coverage.get("per_horizon_valid_fraction", [])
    counts = coverage.get("per_horizon_valid_count", [])
    pieces: list[str] = []
    for horizon, fraction, count in zip(horizons, fractions, counts, strict=False):
        pieces.append(f"{float(horizon):.0f}m={int(count)}/{coverage.get('samples', 0)}({float(fraction):.2f})")
    return "[" + ",".join(pieces) + "]"


def _linear_slope(raw: np.ndarray, elapsed: np.ndarray, valid: np.ndarray, history_minutes: float = 120.0) -> np.ndarray:
    """Robust weighted slope in raw units per minute."""

    slopes = np.zeros((raw.shape[0], raw.shape[2]), dtype=np.float32)
    for row in range(raw.shape[0]):
        ok = valid[row]
        if ok.sum() < 2:
            continue
        recent = ok & (elapsed[row] >= -float(history_minutes))
        if recent.sum() < 2:
            recent = ok
        t = elapsed[row, recent].astype(np.float64)
        y = raw[row, recent].astype(np.float64)
        finite = np.isfinite(t) & np.all(np.isfinite(y), axis=1)
        if finite.sum() < 2:
            continue
        t = t[finite]
        y = y[finite]
        w = np.exp(t / max(float(history_minutes), 1.0))
        w = w / max(float(w.sum()), 1e-12)
        tm = float(np.sum(w * t))
        ym = np.sum(w[:, None] * y, axis=0)
        denom = float(np.sum(w * (t - tm) ** 2))
        if denom <= 1e-12:
            continue
        slopes[row] = (np.sum(w[:, None] * (t[:, None] - tm) * (y - ym[None]), axis=0) / denom).astype(np.float32)
    return slopes


def _robust_speed_summary(
    raw: np.ndarray,
    elapsed: np.ndarray,
    valid: np.ndarray,
    history_minutes: float = 120.0,
    clip: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Robust recent speed rate and scale in raw channel units.

    Prepared forecasting datasets store channel 1 as a per-minute deformation
    rate.  A single QiKe speed spike can still dominate long-horizon kinematic
    extrapolation, so use a recent mean clipped by the longer-window mean +/-
    ``clip`` std.  This keeps the baseline a meaningful physical reference
    instead of a spike amplifier.
    """

    speed = raw[..., 1]
    velocity = np.zeros(raw.shape[0], dtype=np.float32)
    scale = np.full(raw.shape[0], 1e-6, dtype=np.float32)
    for row in range(raw.shape[0]):
        ok = valid[row] & np.isfinite(speed[row])
        if not ok.any():
            continue
        full = ok & (elapsed[row] >= -float(history_minutes))
        if full.sum() < 2:
            full = ok
        recent = ok & (elapsed[row] >= -min(float(history_minutes), 45.0))
        if recent.sum() < 1:
            recent = full
        t = elapsed[row, full].astype(np.float64)
        y = speed[row, full].astype(np.float64)
        w = np.exp(t / max(float(history_minutes), 1.0))
        w = w / max(float(w.sum()), 1e-12)
        mean = float(np.sum(w * y))
        std = float(np.sqrt(np.sum(w * (y - mean) ** 2)))
        recent_mean = float(np.mean(speed[row, recent].astype(np.float64)))
        lo = mean - float(clip) * std
        hi = mean + float(clip) * std
        velocity[row] = float(np.clip(recent_mean, lo, hi))
        scale[row] = max(std, 1e-6)
    return velocity, scale


def _last_dt_from_elapsed(elapsed: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if elapsed.shape[1] < 2:
        return np.ones(elapsed.shape[0], dtype=np.float32)
    dt = elapsed[:, -1] - elapsed[:, -2]
    ok = valid[:, -1] & valid[:, -2] & np.isfinite(dt) & (dt > 1e-6)
    fallback = float(np.nanmedian(dt[ok])) if np.any(ok) else 1.0
    return np.where(ok, dt, fallback).astype(np.float32).clip(min=1e-3)


def baseline_predictions(
    x: torch.Tensor,
    elapsed: torch.Tensor,
    padding_mask: torch.Tensor,
    actual_horizons: torch.Tensor,
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
    domains: torch.Tensor,
    displacement_backtrack_tolerance: float = 0.35,
) -> dict[str, np.ndarray]:
    """Three non-learned baselines in raw scale."""

    x_np = x.detach().cpu().numpy()
    elapsed_np = elapsed.detach().cpu().numpy()
    valid_np = (~padding_mask.detach().cpu().numpy()).astype(bool)
    h = actual_horizons.detach().cpu().numpy().astype(np.float32)
    batch_mean, batch_std = _domain_batch_stats(norm_mean, norm_std, domains, x.device)
    raw = (
        x_np[:, :, : len(FORECAST_CHANNELS)]
        * batch_std.detach().cpu().numpy()
        + batch_mean.detach().cpu().numpy()
    )
    last = raw[:, -1, :]
    slopes = _linear_slope(raw, elapsed_np, valid_np, history_minutes=120.0)
    robust_speed_rate, speed_scale = _robust_speed_summary(raw, elapsed_np, valid_np, history_minutes=120.0)

    persistence = np.repeat(last[:, None, :], h.shape[1], axis=1)
    linear = last[:, None, :] + h[:, :, None] * slopes[:, None, :]
    linear[..., 0] = np.maximum(
        linear[..., 0],
        last[:, None, 0] - max(float(displacement_backtrack_tolerance), 0.0),
    )
    local_damping = 1.0 / (1.0 + h / 120.0)
    if linear.shape[-1] >= 2:
        linear[..., 1] = last[:, None, 1] + h * slopes[:, None, 1] * local_damping
    if linear.shape[-1] >= 3:
        linear[..., 2] = last[:, None, 2] + h * slopes[:, None, 2] * local_damping * 0.35
        linear[..., 2] = np.clip(linear[..., 2], 0.0, 1.0)

    physical = linear.copy()
    if physical.shape[-1] >= 2:
        accel = np.clip(slopes[:, 1], -2.0 * speed_scale / 120.0, 2.0 * speed_scale / 120.0)
        avg_speed_rate = robust_speed_rate[:, None] + 0.5 * h * accel[:, None] * local_damping
        physical[..., 0] = last[:, None, 0] + h * avg_speed_rate
        physical[..., 0] = np.maximum(
            physical[..., 0],
            last[:, None, 0] - max(float(displacement_backtrack_tolerance), 0.0),
        )
        physical[..., 1] = robust_speed_rate[:, None] + h * accel[:, None] * local_damping
    if physical.shape[-1] >= 3:
        physical[..., 2] = (
            last[:, None, 2]
            + h * slopes[:, None, 2] * local_damping * 0.15
        )
        physical[..., 2] = np.clip(physical[..., 2], 0.0, 1.0)

    return {
        "Persistence": persistence.astype(np.float32),
        "Physics-Kinematic": physical.astype(np.float32),
        "Physics-Linear-Trend": linear.astype(np.float32),
    }


def _domain_batch_stats(
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
    domains: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    mean_t = torch.as_tensor(norm_mean, device=device, dtype=torch.float32)
    std_t = torch.as_tensor(norm_std, device=device, dtype=torch.float32)
    if mean_t.ndim == 1:
        mean_t = mean_t[None]
        std_t = std_t[None]
    selected = domains.clamp(0, mean_t.shape[0] - 1)
    return mean_t[selected][:, None, :], std_t[selected][:, None, :].clamp_min(1e-6)


def _hybrid_to_raw(
    values: torch.Tensor,
    x: torch.Tensor,
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
    target_mean: np.ndarray | None,
    target_std: np.ndarray | None,
    domains: torch.Tensor,
) -> torch.Tensor:
    """Decode hybrid model/target tensors to raw future values.

    Channel 0 is normalized displacement increment from the current input
    anchor.  Channels 1..C are ordinary normalized future values.
    """

    batch_mean, batch_std = _domain_batch_stats(norm_mean, norm_std, domains, values.device)
    out_mean, out_std = _domain_batch_stats(
        norm_mean if target_mean is None else target_mean,
        norm_std if target_std is None else target_std,
        domains,
        values.device,
    )
    raw = values * out_std[..., : values.shape[-1]] + out_mean[..., : values.shape[-1]]
    if values.shape[-1] >= 1:
        last_state = x[:, -1, : values.shape[-1]]
        last_raw = last_state[:, None, :] * batch_std[..., : values.shape[-1]] + batch_mean[..., : values.shape[-1]]
        raw = raw.clone()
        raw[..., 0] = last_raw[..., 0] + values[..., 0] * out_std[..., 0] + out_mean[..., 0]
    return raw


def _hybrid_std_to_raw(
    std_values: torch.Tensor,
    target_std: np.ndarray,
    domains: torch.Tensor,
) -> torch.Tensor:
    """Raw-scale uncertainty for the hybrid target space."""

    _, batch_std = _domain_batch_stats(
        np.zeros_like(np.asarray(target_std, dtype=np.float32)),
        target_std,
        domains,
        std_values.device,
    )
    return std_values * batch_std[..., : std_values.shape[-1]]


@torch.no_grad()
def collect_predictions(
    learned_models: dict[str, torch.nn.Module],
    loader: DataLoader,
    device: torch.device,
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
    target_mean: np.ndarray | None = None,
    target_std: np.ndarray | None = None,
    displacement_backtrack_tolerance: float = 0.35,
) -> dict:
    """Collect single-pass predictions in raw units."""

    for model in learned_models.values():
        model.eval()
    y_chunks: list[np.ndarray] = []
    mask_chunks: list[np.ndarray] = []
    horizon_chunks: list[np.ndarray] = []
    pred_chunks: dict[str, list[np.ndarray]] = {name: [] for name in (*METHOD_ORDER, *learned_models)}
    std_chunks: dict[str, list[np.ndarray]] = {name: [] for name in learned_models}

    for batch in loader:
        x, elapsed, padding_mask, y, target_mask, actual_horizons, domains = tuple(
            item.to(device, non_blocking=device.type == "cuda") for item in batch
        )
        y_raw = _hybrid_to_raw(y, x, norm_mean, norm_std, target_mean, target_std, domains).detach().cpu().numpy()
        y_chunks.append(y_raw.astype(np.float32))
        mask_chunks.append(target_mask.detach().cpu().numpy().astype(bool))
        horizon_chunks.append(actual_horizons.detach().cpu().numpy().astype(np.float32))

        for name, pred in baseline_predictions(
            x,
            elapsed,
            padding_mask,
            actual_horizons,
            norm_mean,
            norm_std,
            domains,
            displacement_backtrack_tolerance=displacement_backtrack_tolerance,
        ).items():
            pred_chunks[name].append(pred)

        for name, model in learned_models.items():
            mean, log_var, *_ = model(x, elapsed, padding_mask, actual_horizons, domains)
            total_std = torch.exp(0.5 * log_var).clamp_max(20.0)
            raw_mean = _hybrid_to_raw(mean, x, norm_mean, norm_std, target_mean, target_std, domains).detach().cpu().numpy()
            raw_std = _hybrid_std_to_raw(
                total_std,
                norm_std if target_std is None else target_std,
                domains,
            ).detach().cpu().numpy()
            pred_chunks[name].append(raw_mean.astype(np.float32))
            std_chunks[name].append(raw_std.astype(np.float32))

    return {
        "target": np.concatenate(y_chunks, axis=0),
        "mask": np.concatenate(mask_chunks, axis=0),
        "actual_horizon": np.concatenate(horizon_chunks, axis=0),
        "predictions": {name: np.concatenate(chunks, axis=0) for name, chunks in pred_chunks.items() if chunks},
        "std": {name: np.concatenate(chunks, axis=0) for name, chunks in std_chunks.items() if chunks},
        "posterior_samples": {name: 1 for name in learned_models},
    }


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Return average ranks (one-indexed) while preserving tied observations."""
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1) + 1.0
        start = stop
    return ranks


def _spearman_correlation(y: np.ndarray, p: np.ndarray) -> float:
    """Tie-aware Spearman rank correlation without an optional SciPy dependency."""
    if len(y) < 3:
        return float("nan")
    y_rank = _average_ranks(y)
    p_rank = _average_ranks(p)
    if np.std(y_rank) <= 1e-12 or np.std(p_rank) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(y_rank, p_rank)[0, 1])


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    finite = np.isfinite(y_true) & np.isfinite(y_pred)
    if not finite.any():
        return {
            key: float("nan")
            for key in (
                "MAE", "RMSE", "R2", "CCC", "SpearmanR", "SMAPE", "MAPE", "WAPE",
                "Bias", "MedianAE", "P90AE", "P95AE", "MaxAE", "PearsonR", "NRMSE", "N",
            )
        }
    y = y_true[finite].astype(np.float64)
    p = y_pred[finite].astype(np.float64)
    err = p - y
    abs_err = np.abs(err)
    mae = float(np.mean(np.abs(err)))
    rmse = float(math.sqrt(np.mean(err**2)))
    denom = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - np.sum(err**2) / denom) if denom > 1e-12 else float("nan")
    smape = float(np.mean(2.0 * np.abs(err) / np.maximum(np.abs(y) + np.abs(p), 1e-8)) * 100.0)
    mape_mask = np.abs(y) > 1e-8
    mape = float(np.mean(abs_err[mape_mask] / np.abs(y[mape_mask])) * 100.0) if mape_mask.any() else float("nan")
    wape = float(abs_err.sum() / max(np.abs(y).sum(), 1e-8) * 100.0)
    bias = float(np.mean(err))
    median_ae = float(np.median(abs_err))
    p90_ae = float(np.percentile(abs_err, 90))
    p95_ae = float(np.percentile(abs_err, 95))
    max_ae = float(np.max(abs_err))
    if len(y) >= 3 and np.std(y) > 1e-12 and np.std(p) > 1e-12:
        pearson = float(np.corrcoef(y, p)[0, 1])
    else:
        pearson = float("nan")
    spearman = _spearman_correlation(y, p)
    ccc_denom = float(np.var(y) + np.var(p) + (np.mean(y) - np.mean(p)) ** 2)
    ccc = float(2.0 * np.mean((y - np.mean(y)) * (p - np.mean(p))) / ccc_denom) if ccc_denom > 1e-12 else float("nan")
    nrmse = float(rmse / max(np.percentile(y, 95) - np.percentile(y, 5), 1e-8))
    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "CCC": ccc,
        "SpearmanR": spearman,
        "SMAPE": smape,
        "MAPE": mape,
        "WAPE": wape,
        "Bias": bias,
        "MedianAE": median_ae,
        "P90AE": p90_ae,
        "P95AE": p95_ae,
        "MaxAE": max_ae,
        "PearsonR": pearson,
        "NRMSE": nrmse,
        "N": int(len(y)),
    }


def _fit_affine_calibration(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    min_count: int,
    shrinkage: float,
) -> tuple[float, float, int]:
    finite = np.isfinite(y_true) & np.isfinite(y_pred)
    n = int(finite.sum())
    if n < int(min_count):
        return 1.0, 0.0, n
    y = y_true[finite].astype(np.float64)
    p = y_pred[finite].astype(np.float64)
    var = float(np.var(p))
    if var <= 1e-12:
        return 1.0, float(np.mean(y - p)), n
    cov = float(np.mean((p - np.mean(p)) * (y - np.mean(y))))
    slope = cov / var
    intercept = float(np.mean(y) - slope * np.mean(p))
    strength = n / max(n + float(shrinkage), 1.0)
    slope = 1.0 + strength * (slope - 1.0)
    intercept = strength * intercept
    return float(np.clip(slope, 0.25, 2.50)), float(intercept), n


def fit_validation_calibration(
    result: dict,
    source_ids: np.ndarray,
    methods: list[str],
    min_count: int = 128,
    shrinkage: float = 512.0,
) -> tuple[dict[tuple[str, str, int, int], tuple[float, float]], list[dict]]:
    """Fit validation-only affine calibration for learned predictions."""

    params: dict[tuple[str, str, int, int], tuple[float, float]] = {}
    rows: list[dict] = []
    target = result["target"]
    mask = result["mask"]
    source_values = np.asarray(source_ids, dtype=str)
    if len(source_values) != int(target.shape[0]):
        raise ValueError(
            f"validation calibration length mismatch: source_ids={len(source_values)} "
            f"predictions={int(target.shape[0])}. Check eval window policy / DataLoader Subset wiring."
        )
    scopes = ["__global__"] + sorted(set(source_values.tolist()))
    for method in methods:
        if method not in result["predictions"]:
            continue
        pred = result["predictions"][method]
        for scope in scopes:
            source_mask = np.ones(len(source_values), dtype=bool) if scope == "__global__" else source_values == scope
            for hi in range(target.shape[1]):
                valid_h = source_mask & mask[:, hi].astype(bool)
                for ci, channel in enumerate(FORECAST_CHANNELS):
                    slope, intercept, n = _fit_affine_calibration(
                        target[valid_h, hi, ci],
                        pred[valid_h, hi, ci],
                        min_count=min_count,
                        shrinkage=shrinkage,
                    )
                    params[(method, scope, hi, ci)] = (slope, intercept)
                    rows.append(
                        {
                            "model": method,
                            "source_id": scope,
                            "horizon_index": hi,
                            "channel": channel,
                            "slope": slope,
                            "intercept": intercept,
                            "val_count": n,
                            "min_count": int(min_count),
                            "shrinkage": float(shrinkage),
                        }
                    )
    return params, rows


def apply_validation_calibration(
    result: dict,
    source_ids: np.ndarray,
    params: dict[tuple[str, str, int, int], tuple[float, float]],
    methods: list[str],
) -> dict:
    """Apply source-specific validation calibration with global fallback."""

    calibrated = {key: value for key, value in result.items() if key != "predictions"}
    calibrated_predictions: dict[str, np.ndarray] = {}
    source_values = np.asarray(source_ids, dtype=str)
    for method, values in result["predictions"].items():
        pred = values.copy()
        if method in methods:
            for row, source_id in enumerate(source_values.tolist()):
                for hi in range(pred.shape[1]):
                    for ci in range(pred.shape[2]):
                        slope, intercept = params.get(
                            (method, source_id, hi, ci),
                            params.get((method, "__global__", hi, ci), (1.0, 0.0)),
                        )
                        pred[row, hi, ci] = slope * pred[row, hi, ci] + intercept
            if pred.shape[-1] >= 3:
                pred[..., 2] = np.clip(pred[..., 2], 0.0, 1.0)
        calibrated_predictions[method] = pred.astype(np.float32)
    calibrated["predictions"] = calibrated_predictions
    return calibrated


def fit_uncertainty_scale(
    result: dict,
    source_ids: np.ndarray,
    methods: list[str],
    min_count: int = 128,
    shrinkage: float = 512.0,
) -> tuple[dict[tuple[str, str, int, int], float], list[dict]]:
    """Fit validation-only scale factors for learned predictive std."""

    params: dict[tuple[str, str, int, int], float] = {}
    rows: list[dict] = []
    target = result["target"]
    mask = result["mask"]
    source_values = np.asarray(source_ids, dtype=str)
    if len(source_values) != int(target.shape[0]):
        raise ValueError(
            f"uncertainty calibration length mismatch: source_ids={len(source_values)} "
            f"predictions={int(target.shape[0])}. Check eval window policy / DataLoader Subset wiring."
        )
    scopes = ["__global__"] + sorted(set(source_values.tolist()))
    for method in methods:
        if method not in result.get("predictions", {}) or method not in result.get("std", {}):
            continue
        pred = result["predictions"][method]
        std = np.maximum(result["std"][method], 1e-8)
        for scope in scopes:
            source_mask = np.ones(len(source_values), dtype=bool) if scope == "__global__" else source_values == scope
            for hi in range(target.shape[1]):
                valid_h = source_mask & mask[:, hi].astype(bool)
                for ci, channel in enumerate(FORECAST_CHANNELS):
                    finite = valid_h & np.isfinite(target[:, hi, ci]) & np.isfinite(pred[:, hi, ci]) & np.isfinite(std[:, hi, ci])
                    n = int(finite.sum())
                    if n < int(min_count):
                        scale = 1.0
                    else:
                        residual_rmse = math.sqrt(float(np.mean((pred[finite, hi, ci] - target[finite, hi, ci]) ** 2)))
                        predicted_rms_std = math.sqrt(float(np.mean(std[finite, hi, ci] ** 2)))
                        raw_scale = residual_rmse / max(predicted_rms_std, 1e-8)
                        strength = n / max(n + float(shrinkage), 1.0)
                        scale = 1.0 + strength * (raw_scale - 1.0)
                        scale = float(np.clip(scale, 0.03, 8.0))
                    params[(method, scope, hi, ci)] = float(scale)
                    rows.append(
                        {
                            "model": method,
                            "source_id": scope,
                            "horizon_index": hi,
                            "channel": channel,
                            "std_scale": float(scale),
                            "val_count": n,
                            "min_count": int(min_count),
                            "shrinkage": float(shrinkage),
                        }
                    )
    return params, rows


def apply_uncertainty_scale(
    result: dict,
    source_ids: np.ndarray,
    params: dict[tuple[str, str, int, int], float],
    methods: list[str],
) -> dict:
    uncertainty_keys = {"std", "epistemic_std", "aleatoric_std"}
    scaled = {key: value for key, value in result.items() if key not in uncertainty_keys}
    source_values = np.asarray(source_ids, dtype=str)
    for key in uncertainty_keys:
        scaled_values: dict[str, np.ndarray] = {}
        for method, values in result.get(key, {}).items():
            std = values.copy()
            if method in methods:
                for row, source_id in enumerate(source_values.tolist()):
                    for hi in range(std.shape[1]):
                        for ci in range(std.shape[2]):
                            scale = params.get(
                                (method, source_id, hi, ci),
                                params.get((method, "__global__", hi, ci), 1.0),
                            )
                            std[row, hi, ci] *= float(scale)
            scaled_values[method] = np.maximum(std, 1e-8).astype(np.float32)
        if scaled_values:
            scaled[key] = scaled_values
    return scaled


def metric_rows(
    result: dict,
    split_name: str,
    experiment: str,
    horizons: np.ndarray,
    source_id: str = "ALL",
) -> list[dict]:
    rows: list[dict] = []
    target = result["target"]
    mask = result["mask"]
    for method in _available_methods(result):
        pred = result["predictions"][method]
        for hi, horizon in enumerate(horizons):
            valid = mask[:, hi]
            for ci, channel in enumerate(CHANNELS[: len(FORECAST_CHANNELS)]):
                metrics = regression_metrics(target[valid, hi, ci], pred[valid, hi, ci])
                rows.append(
                    {
                        "experiment": experiment,
                        "split": split_name,
                        "source_id": source_id,
                        "model": method,
                        "horizon_minutes": float(horizon),
                        "channel": channel,
                        "is_primary_channel": channel == "displacement",
                        **metrics,
                    }
                )
    return rows


def pooled_rmse(result: dict, method: str, channel: str | None = None) -> float:
    target = result["target"]
    pred = result["predictions"][method]
    mask = result["mask"][:, :, None].repeat(target.shape[-1], axis=2)
    if channel is not None:
        ci = list(CHANNELS[: len(FORECAST_CHANNELS)]).index(channel)
        mask = mask[..., ci]
        target = target[..., ci]
        pred = pred[..., ci]
    finite = mask & np.isfinite(target) & np.isfinite(pred)
    if not finite.any():
        return float("nan")
    return float(math.sqrt(np.mean((pred[finite] - target[finite]) ** 2)))


def _channel_order() -> list[str]:
    channels = list(CHANNELS[: len(FORECAST_CHANNELS)])
    preferred = ("displacement", "coherence", "speed")
    return [channel for channel in preferred if channel in channels] + [
        channel for channel in channels if channel not in preferred
    ]


def _safe_filename(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(value)).strip("_") or "source"


def subset_result(result: dict, keep: np.ndarray) -> dict:
    keep = np.asarray(keep, dtype=bool)
    subset = {
        "target": result["target"][keep],
        "mask": result["mask"][keep],
        "actual_horizon": result["actual_horizon"][keep],
        "predictions": {name: value[keep] for name, value in result["predictions"].items()},
        "std": {name: value[keep] for name, value in result.get("std", {}).items()},
    }
    if "epistemic_std" in result:
        subset["epistemic_std"] = {name: value[keep] for name, value in result.get("epistemic_std", {}).items()}
    if "aleatoric_std" in result:
        subset["aleatoric_std"] = {name: value[keep] for name, value in result.get("aleatoric_std", {}).items()}
    if "posterior_samples" in result:
        subset["posterior_samples"] = dict(result["posterior_samples"])
    return subset


def source_ids_for_indices(dataset: dict, sample_indices: np.ndarray) -> np.ndarray:
    return np.asarray(dataset["samples"]["source_id"][sample_indices], dtype=str)


def per_source_metric_rows(
    result: dict,
    split_name: str,
    experiment: str,
    horizons: np.ndarray,
    source_ids: np.ndarray,
) -> list[dict]:
    rows: list[dict] = []
    for source_id in sorted(set(source_ids.tolist())):
        keep = source_ids == source_id
        rows.extend(metric_rows(subset_result(result, keep), split_name, experiment, horizons, source_id=source_id))
    return rows


def print_three_channel_test_summary(rows: list[dict], experiment: str) -> None:
    """Print compact formal six-method RMSE summaries for all target channels."""

    test_rows = [row for row in rows if row["split"] == "test"]
    source_ids = sorted({row.get("source_id", "ALL") for row in test_rows})
    for source_id in source_ids:
        scoped_rows = [row for row in test_rows if row.get("source_id", "ALL") == source_id]
        print(
            f"formal_test_summary experiment={experiment} source={source_id} "
            "primary_channel=displacement metric=RMSE raw_scale=true",
            flush=True,
        )
        for channel in _channel_order():
            channel_rows = [row for row in scoped_rows if row["channel"] == channel]
            for horizon in sorted({float(row["horizon_minutes"]) for row in channel_rows}):
                parts = []
                for method in [method for method in METHOD_ORDER if any(r["model"] == method for r in channel_rows)]:
                    row = next(
                        r for r in channel_rows
                        if float(r["horizon_minutes"]) == horizon and r["model"] == method
                    )
                    display_method = method
                    method_key = (
                        display_method.replace(" ", "_")
                        .replace("-", "_")
                        .replace("(", "")
                        .replace(")", "")
                    )
                    parts.append(f"{method_key}_RMSE={row['RMSE']:.6f}")
                role = "PRIMARY" if channel == "displacement" else "AUX"
                print(
                    f"{role} channel={channel} horizon_min={horizon:.0f} " + " ".join(parts),
                    flush=True,
                )


def write_compact_best_baseline_summary(
    out_dir: Path,
    rows: list[dict],
    experiment: str,
) -> list[dict[str, object]]:
    """Print and save the validation-selected methods' paired test ranking.

    Learned checkpoints are selected on validation data by their own training
    loops.  This function only reports the frozen test predictions and never
    uses test ranks to alter a checkpoint.
    """

    all_test_rows = [
        row
        for row in rows
        if row["split"] == "test"
    ]
    has_source_cells = any(
        row.get("source_id", "ALL") != "ALL" for row in all_test_rows
    )
    test_rows = [
        row
        for row in all_test_rows
        if (row.get("source_id", "ALL") != "ALL") == has_source_cells
    ]
    available = [
        method
        for method in METHOD_ORDER
        if any(row["model"] == method for row in test_rows)
    ]
    display_names = {
        "Patch-Transformer": "PatchTST-Fusion",
        UNISTK_METHOD_NAME: UNISTK_METHOD_NAME,
    }

    def mean_metric(method: str, channel: str, metric: str) -> float:
        values = [
            float(row[metric])
            for row in test_rows
            if row["model"] == method and row["channel"] == channel
            and np.isfinite(float(row[metric]))
        ]
        return float(np.mean(values)) if values else float("nan")

    ranked: list[dict[str, object]] = []
    for method in available:
        ranked.append(
            {
                "method": method,
                "display_name": display_names.get(method, method),
                "displacement_mean_RMSE": mean_metric(
                    method, "displacement", "RMSE"
                ),
                "displacement_mean_MAE": mean_metric(
                    method, "displacement", "MAE"
                ),
                "displacement_mean_R2": mean_metric(
                    method, "displacement", "R2"
                ),
                "displacement_mean_CCC": mean_metric(
                    method, "displacement", "CCC"
                ),
                "speed_mean_RMSE": mean_metric(method, "speed", "RMSE"),
                "coherence_mean_RMSE": mean_metric(
                    method, "coherence", "RMSE"
                ),
            }
        )
    ranked.sort(
        key=lambda row: (
            float(row["displacement_mean_RMSE"])
            if np.isfinite(float(row["displacement_mean_RMSE"]))
            else float("inf")
        )
    )
    for rank, row in enumerate(ranked, start=1):
        row["rank_by_displacement_mean_RMSE"] = rank
    ordered_rows = [
        {"rank_by_displacement_mean_RMSE": row.pop("rank_by_displacement_mean_RMSE"), **row}
        for row in ranked
    ]
    write_csv(out_dir / "BEST_BASELINE_RESULTS.csv", ordered_rows)
    markdown = [
        "# Best Baseline Results",
        "",
        f"- Protocol: `{experiment}`",
        "- Split: paired held-out test",
        "- Ranking metric: equal-source, equal-horizon displacement Mean RMSE (lower is better)",
        "- Learned checkpoints: selected using validation data only",
        "",
        "| Rank | Method | Mean RMSE ↓ | Mean MAE ↓ | Mean R2 ↑ | Mean CCC ↑ | Speed RMSE ↓ | Coherence RMSE ↓ |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ordered_rows:
        markdown.append(
            f"| {row['rank_by_displacement_mean_RMSE']} | "
            f"{row['display_name']} | "
            f"{row['displacement_mean_RMSE']:.6f} | "
            f"{row['displacement_mean_MAE']:.6f} | "
            f"{row['displacement_mean_R2']:.6f} | "
            f"{row['displacement_mean_CCC']:.6f} | "
            f"{row['speed_mean_RMSE']:.6f} | "
            f"{row['coherence_mean_RMSE']:.6f} |"
        )
    (out_dir / "BEST_BASELINE_RESULTS.md").write_text(
        "\n".join(markdown) + "\n",
        encoding="utf-8",
    )
    print(
        f"\n=== {len(ordered_rows)} BASELINES: BEST TEST RESULTS ===",
        flush=True,
    )
    print(
        "Each learned checkpoint was selected on validation only; "
        "ranking below uses paired test displacement Mean RMSE↓ with "
        "equal source-horizon cell weights.",
        flush=True,
    )
    for row in ordered_rows:
        print(
            f"#{row['rank_by_displacement_mean_RMSE']} "
            f"{row['display_name']}: Mean RMSE↓="
            f"{row['displacement_mean_RMSE']:.4f} | "
            f"MAE↓={row['displacement_mean_MAE']:.4f} | "
            f"R2↑={row['displacement_mean_R2']:.4f} | "
            f"CCC↑={row['displacement_mean_CCC']:.4f}",
            flush=True,
        )
    print(f"Saved: {(out_dir / 'BEST_BASELINE_RESULTS.md').resolve()}", flush=True)
    return ordered_rows


def make_config(args) -> Config:
    return Config(
        seed=args.seed,
        d_model=args.d_model,
        transformer_layers=args.layers,
        nhead=args.nhead,
        dropout=args.dropout,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        samples_per_epoch=args.samples_per_epoch,
        epochs=args.epochs,
        patience=args.patience,
        learning_rate=args.learning_rate,
        min_learning_rate=args.min_learning_rate,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        lambda_nll=args.lambda_nll,
        lambda_trend=args.lambda_trend,
        lambda_corr=args.lambda_corr,
        lambda_bias=args.lambda_bias,
        lambda_displacement_increment=args.lambda_displacement_increment,
        linear_residual=args.linear_residual,
        dual_anchor=args.dual_anchor,
        lambda_kinematic_consistency=args.lambda_kinematic_consistency,
        kinematic_consistency_min_coherence_weight=args.kinematic_consistency_min_coherence_weight,
        lambda_physics=args.lambda_physics,
        lambda_kl=args.lambda_kl,
        physics_warmup_epochs=args.physics_warmup_epochs,
        displacement_loss_weight=args.displacement_loss_weight,
        speed_loss_weight=args.speed_loss_weight,
        coherence_loss_weight=args.coherence_loss_weight,
        auxiliary_long_horizon_discount=args.auxiliary_long_horizon_discount,
        coherence_output_temperature=args.coherence_output_temperature,
        horizon_loss_max=args.horizon_loss_max,
        long_horizon_selection_boost=args.long_horizon_selection_boost,
        worst_group_selection_weight=args.worst_group_selection_weight,
        prior_history_minutes=args.prior_history_minutes,
        residual_scale=args.residual_scale,
        patch_residual_scale=args.patch_residual_scale,
        displacement_increment_temperature=args.displacement_increment_temperature,
        displacement_backtrack_tolerance=args.displacement_backtrack_tolerance,
        robust_velocity_clip=args.robust_velocity_clip,
        trend_anchor_strength=args.trend_anchor_strength,
        auxiliary_disp_fusion_scale=args.auxiliary_disp_fusion_scale,
        device=args.device,
    )


def apply_training_preset(args) -> None:
    """Apply reproducible high-level training presets after argparse parsing.

    ``v2_like`` intentionally makes the forecasting task closer to the older
    Robust V2 behavior that worked better on the current scarce two-source
    data: one compact canonical window, spatial-point/native split, permissive
    but causal target availability inside each point split, and displacement-
    first supervision.  It does not alter the raw data and does not use
    validation/test statistics for normalization.
    """

    explicit_cli_values = dict(
        getattr(args, "_explicit_cli_values", {}) or {}
    )
    preset = str(getattr(args, "training_preset", "none") or "none").lower().replace("-", "_")
    if preset in {"none", "off", "false", "0"}:
        args.training_preset = "none"
        return
    if preset not in {"v2_like", "v2_easy", "easy_prior"}:
        raise ValueError(
            f"Unknown --training-preset {args.training_preset!r}. "
            "Use none or v2_like."
        )
    args.training_preset = "v2_like"
    args.forecast_val_policy = "native"
    args.target_row_policy = "span"
    args.train_window_policy = "canonical"
    args.eval_window_policy = "canonical"
    if float(args.train_canonical_window_minutes) >= 719.0:
        args.train_canonical_window_minutes = 360.0
    if float(args.eval_canonical_window_minutes) >= 719.0:
        args.eval_canonical_window_minutes = 360.0
    args.feature_set = "physics"
    args.train_sampler = "forecast_balanced"
    if "batch_size" not in explicit_cli_values:
        args.batch_size = min(int(args.batch_size), 128)
    args.d_model = max(int(args.d_model), 96)
    args.layers = max(int(args.layers), 3)
    args.dropout = min(float(args.dropout), 0.08)
    args.weight_decay = min(float(args.weight_decay), 1e-4)
    args.displacement_loss_weight = max(float(args.displacement_loss_weight), 7.5)
    args.speed_loss_weight = min(float(args.speed_loss_weight), 0.30)
    args.coherence_loss_weight = min(float(args.coherence_loss_weight), 0.20)
    args.auxiliary_long_horizon_discount = min(
        float(args.auxiliary_long_horizon_discount), 0.35
    )
    args.lambda_kinematic_consistency = max(float(args.lambda_kinematic_consistency), 0.14)
    args.lambda_displacement_increment = max(float(args.lambda_displacement_increment), 0.34)
    args.auxiliary_disp_fusion_scale = min(max(float(args.auxiliary_disp_fusion_scale), 0.08), 0.16)
    args.residual_scale = min(float(args.residual_scale), 1.85)
    args.patch_residual_scale = min(float(args.patch_residual_scale), 1.75)
    args.horizon_loss_max = min(float(args.horizon_loss_max), 2.0)
    args.long_horizon_selection_boost = min(float(args.long_horizon_selection_boost), 1.55)

    for destination, value in explicit_cli_values.items():
        setattr(args, destination, value)


def train_one_experiment(dataset: dict, experiment: str, args, root_out: Path) -> Path:
    startup_total_started = time.perf_counter()
    startup_stage_started = startup_total_started

    def report_startup_stage(stage: str) -> None:
        nonlocal startup_stage_started
        now = time.perf_counter()
        print(
            f"startup_stage={stage} seconds={now - startup_stage_started:.2f} "
            f"total_seconds={now - startup_total_started:.2f}",
            flush=True,
        )
        startup_stage_started = now

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if args.require_cuda and device.type != "cuda":
        raise RuntimeError("--require-cuda was set but CUDA is unavailable")
    cuda_device_index = _resolved_cuda_device_index(device) if device.type == "cuda" else None
    if cuda_device_index is not None:
        torch.cuda.set_device(cuda_device_index)
    if device.type == "cuda" and float(args.cuda_memory_fraction) > 0.0:
        assert cuda_device_index is not None
        torch.cuda.set_per_process_memory_fraction(
            float(args.cuda_memory_fraction), device=cuda_device_index
        )
        total_mib = float(
            torch.cuda.get_device_properties(cuda_device_index).total_memory
        ) / float(1024**2)
        print(
            f"cuda_memory_fraction={float(args.cuda_memory_fraction):.3f} "
            f"cuda_device={cuda_device_index} "
            f"allocator_limit_est={total_mib * float(args.cuda_memory_fraction):.1f}MiB",
            flush=True,
        )

    horizons = np.asarray([float(item) for item in args.horizons_minutes.split(",") if item.strip()], dtype=np.float32)
    split_indices = forecast_split_indices(dataset, experiment, args)
    resolved_policy = _resolved_forecast_policy(experiment, args, dataset)
    target_row_policy = _resolved_target_row_policy(args, dataset)
    normalization_scope = resolve_normalization_scope(
        dataset,
        experiment,
        split_indices["train"],
        args.normalization_scope,
    )
    report_startup_stage("split_and_protocol_resolution")
    normalization = fit_joint_forecast_normalization(
        dataset,
        experiment,
        split_indices["train"],
        horizons,
        source_aware=normalization_scope == "source_train_only",
    )
    report_startup_stage("train_only_normalization")
    global_context_support = train_global_context_point_support(
        dataset, split_indices["train"]
    )
    report_startup_stage("train_only_global_context_support")
    train_set = RobustForecastWindowDataset(
        dataset,
        experiment,
        "train",
        normalization,
        horizons,
        indices=split_indices["train"],
        target_row_policy=target_row_policy,
        feature_set=args.feature_set,
        spatial_context_radius=args.spatial_context_radius,
        global_context_point_ids_by_source=global_context_support,
    )
    train_samples_before_window_filter = int(len(train_set))
    shared_source_spatial_metadata = train_set.source_spatial_metadata
    shared_global_spatial_context = train_set.global_spatial_context_by_source
    if str(args.train_window_policy) == "canonical":
        train_positions = eval_positions(
            train_set,
            window_policy="canonical",
            preferred_window_minutes=float(args.train_canonical_window_minutes),
        )
        train_indices_after_window_filter = train_set.indices[train_positions]
        train_set = RobustForecastWindowDataset(
            dataset,
            experiment,
            "train",
            normalization,
            horizons,
            indices=train_indices_after_window_filter,
            target_row_policy=target_row_policy,
            feature_set=args.feature_set,
            spatial_context_radius=args.spatial_context_radius,
            global_context_point_ids_by_source=global_context_support,
            precomputed_source_spatial_metadata=shared_source_spatial_metadata,
            precomputed_global_spatial_context_by_source=shared_global_spatial_context,
        )
    elif str(args.train_window_policy) != "all":
        raise ValueError(f"Unsupported --train-window-policy {args.train_window_policy!r}")
    train_samples_after_window_filter = int(len(train_set))
    val_set = RobustForecastWindowDataset(
        dataset,
        experiment,
        "val",
        normalization,
        horizons,
        indices=split_indices["val"],
        target_row_policy=target_row_policy,
        feature_set=args.feature_set,
        spatial_context_radius=args.spatial_context_radius,
        global_context_point_ids_by_source=global_context_support,
        precomputed_source_spatial_metadata=shared_source_spatial_metadata,
        precomputed_global_spatial_context_by_source=shared_global_spatial_context,
    )
    test_set = RobustForecastWindowDataset(
        dataset,
        experiment,
        "test",
        normalization,
        horizons,
        indices=split_indices["test"],
        target_row_policy=target_row_policy,
        feature_set=args.feature_set,
        spatial_context_radius=args.spatial_context_radius,
        global_context_point_ids_by_source=global_context_support,
        precomputed_source_spatial_metadata=shared_source_spatial_metadata,
        precomputed_global_spatial_context_by_source=shared_global_spatial_context,
    )
    if args.linear_residual:
        for view in (train_set, val_set, test_set):
            view.clip_normalized_inputs = False
    _assert_raw_dual_pool_feature_contract(
        dataset,
        (train_set, val_set, test_set),
        args.spatial_context_radius,
    )
    if not len(train_set) or not len(val_set) or not len(test_set):
        raise RuntimeError(
            f"Empty V2 forecast split for {experiment}: train={len(train_set)} val={len(val_set)} test={len(test_set)}"
        )
    report_startup_stage("dataset_views_and_canonical_filter")

    out_dir = root_out / experiment / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    train_target_coverage = target_mask_coverage(train_set)
    val_target_coverage = target_mask_coverage(val_set)
    test_target_coverage = target_mask_coverage(test_set)
    report_startup_stage("split_and_target_coverage")

    dynamic_config = dataset.get("dynamic_point_sampling") or dataset.get(
        "v6_dynamic_point_sampling", {}
    )
    dynamic_experiments = set(dynamic_config.get("formal_experiments", ()))
    use_v6_dynamic_sampler = bool(
        dynamic_config.get("enabled", False)
        and experiment in dynamic_experiments
        and args.train_sampler == "forecast_balanced"
    )
    if use_v6_dynamic_sampler:
        sampler = V6DualPoolSampler(
            train_set,
            num_samples=args.samples_per_epoch,
            seed=args.seed,
            time_bins=args.sampler_time_bins,
        )
    elif args.train_sampler == "forecast_balanced":
        sampler = ForecastBalancedSampler(
            train_set,
            num_samples=args.samples_per_epoch,
            seed=args.seed,
            time_bins=args.sampler_time_bins,
            max_windows_per_leaf=args.max_windows_per_point,
        )
    else:
        sampler = HierarchicalWindowSampler(
            train_set,
            num_samples=args.samples_per_epoch,
            seed=args.seed,
            max_windows_per_point=args.max_windows_per_point,
        )
    report_startup_stage("balanced_sampler_tree")
    worker_options = (
        {
            "prefetch_factor": max(1, int(args.prefetch_factor)),
            "persistent_workers": True,
        }
        if int(args.num_workers) > 0
        else {}
    )
    evaluation_seed = args.seed if args.eval_subset_seed is None else args.eval_subset_seed
    eval_batch_size = args.eval_batch_size or args.batch_size
    val_loader, val_train_indices = make_eval_loader(
        val_set,
        eval_batch_size,
        args.num_workers,
        args.max_val_samples,
        evaluation_seed + 1,
        window_policy=args.eval_window_policy,
        preferred_window_minutes=args.eval_canonical_window_minutes,
        pin_memory=device.type == "cuda",
        prefetch_factor=args.prefetch_factor,
        persistent_workers=True,
    )

    cfg = make_config(args)
    selected_learned = _parse_learned_models(args.learned_models)
    capacity = _resolve_baseline_capacity(args)
    lookback_minutes = float(np.nanmax(dataset["samples"]["window_duration_min"][train_set.indices]))
    norm_mean = normalization.mean.astype(np.float32)
    norm_std = normalization.std.astype(np.float32)
    target_mean = (
        normalization.target_mean.astype(np.float32)
        if normalization.target_mean is not None
        else norm_mean.copy()
    )
    target_std = (
        normalization.target_std.astype(np.float32)
        if normalization.target_std is not None
        else norm_std.copy()
    )
    num_domains = int(np.atleast_2d(norm_mean).shape[0])
    norm_mean_print = np.median(np.atleast_2d(norm_mean), axis=0)
    norm_std_print = np.median(np.atleast_2d(norm_std), axis=0)
    target_std_print = np.median(np.atleast_2d(target_std), axis=0)
    model_kwargs = dict(
        input_features=train_set.input_features,
        output_channels=len(FORECAST_CHANNELS),
        horizon_minutes=horizons,
    )
    spatial_context_indices = tuple(
        index
        for index, name in enumerate(train_set.input_feature_names)
        if name in SPATIAL_CONTEXT_FEATURES
    )
    sfv_feature_indices = tuple(
        index
        for index, name in enumerate(train_set.input_feature_names)
        if name in getattr(forecast_adapter, "GLOBAL_SPATIAL_CONTEXT_FEATURES", ())
    )
    if "unistk" in selected_learned and len(sfv_feature_indices) != 9:
        raise RuntimeError(
            "UniSTK-Net requires the nine causal global-field features used by "
            "SFV-LSTM; found "
            f"{len(sfv_feature_indices)}. Use --feature-set physics/full and a "
            "dataset built with causal global spatial context."
        )
    patch_cfg = replace(
        cfg,
        lambda_nll=min(cfg.lambda_nll, 0.03),
        lambda_physics=0.0,
        lambda_kl=0.0,
        lambda_bias=min(cfg.lambda_bias, 0.05),
        lambda_displacement_increment=max(cfg.lambda_displacement_increment, 0.30),
        lambda_kinematic_consistency=0.0,
        speed_loss_weight=min(cfg.speed_loss_weight, 0.30),
        coherence_loss_weight=min(cfg.coherence_loss_weight, 0.20),
    )
    tcn_cfg = replace(
        cfg,
        d_model=int(capacity["tcn_d_model"]),
        lambda_nll=min(cfg.lambda_nll, 0.03),
        lambda_physics=0.0,
        lambda_kl=0.0,
        lambda_bias=min(cfg.lambda_bias, 0.05),
        lambda_displacement_increment=max(cfg.lambda_displacement_increment, 0.34),
        lambda_kinematic_consistency=0.0,
        speed_loss_weight=min(cfg.speed_loss_weight, 0.30),
        coherence_loss_weight=min(cfg.coherence_loss_weight, 0.20),
    )
    unistk_cfg = replace(
        cfg,
        d_model=int(capacity["unistk_d_model"]),
        transformer_layers=int(capacity["unistk_layers"]),
        lambda_nll=min(cfg.lambda_nll, 0.04),
        lambda_physics=0.0,
        lambda_kl=0.0,
        lambda_kinematic_consistency=0.0,
        lambda_displacement_increment=max(cfg.lambda_displacement_increment, 0.42),
        ns_dropout_sigma=0.0,
        auxiliary_disp_fusion_scale=0.0,
        speed_loss_weight=min(cfg.speed_loss_weight, 0.24),
        coherence_loss_weight=min(cfg.coherence_loss_weight, 0.16),
        auxiliary_long_horizon_discount=min(cfg.auxiliary_long_horizon_discount, 0.30),
    )
    if getattr(args, "historical_config", None):
        from scripts.photo_historical_recipe import validate_training_config
        if "patch" in selected_learned:
            patch_cfg = validate_training_config("PatchTST-Fusion", patch_cfg, args.historical_config)
        if "tcn" in selected_learned:
            tcn_cfg = validate_training_config("Time-Aware TCN", tcn_cfg, args.historical_config)
        if "unistk" in selected_learned:
            unistk_cfg = validate_training_config("UniSTK-Net", unistk_cfg, args.historical_config)
    patch_model = TimeAwarePatchTransformerForecaster(
        **model_kwargs,
        cfg=patch_cfg,
        num_domains=num_domains,
        norm_mean=norm_mean,
        norm_std=norm_std,
        target_mean=target_mean,
        target_std=target_std,
    ).to(device) if "patch" in selected_learned else None
    tcn_model = TimeAwareTCNForecaster(
        **model_kwargs,
        cfg=tcn_cfg,
        num_domains=num_domains,
        norm_mean=norm_mean,
        norm_std=norm_std,
        target_mean=target_mean,
        target_std=target_std,
    ).to(device) if "tcn" in selected_learned else None
    unistk_model = SFVLSTMForecaster(
        **model_kwargs,
        cfg=unistk_cfg,
        norm_mean=norm_mean,
        norm_std=norm_std,
        target_mean=target_mean,
        target_std=target_std,
        lookback_minutes=lookback_minutes,
        num_domains=num_domains,
        sfv_feature_indices=sfv_feature_indices,
    ).to(device) if "unistk" in selected_learned else None
    if cfg.linear_residual:
        patch_model, tcn_model, unistk_model = (
            LinearTrendResidualForecaster(model, clip_input=train_set.is_v6_dual_pool, dual_anchor=cfg.dual_anchor)
            if model is not None else None
            for model in (patch_model, tcn_model, unistk_model)
        )
    if args.auto_batch:
        probe_model, probe_cfg = next(
            (m, c) for m, c in ((patch_model, patch_cfg), (tcn_model, tcn_cfg), (unistk_model, unistk_cfg))
            if m is not None
        )
        args.batch_size = tune_training_batch(
            args, probe_model, train_set, probe_cfg, device, normalization, horizons, out_dir
        )
        cfg = replace(cfg, batch_size=args.batch_size)
        patch_cfg = replace(patch_cfg, batch_size=args.batch_size)
        tcn_cfg = replace(tcn_cfg, batch_size=args.batch_size)
        unistk_cfg = replace(unistk_cfg, batch_size=args.batch_size)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        collate_fn=robust_forecast_collate,
        pin_memory=device.type == "cuda",
        **worker_options,
    )
    report_startup_stage("data_loaders_ready")
    if args.common_validation_rmse:
        for model in (patch_model, tcn_model, unistk_model):
            if model is not None:
                model.checkpoint_selection_mode = "raw_equal_horizon_displacement_rmse"
    print(
        f"experiment={experiment} device={device} train/val/test={len(train_set)}/{len(val_set)}/{len(test_set)} "
        f"val_eval={len(val_train_indices)} "
        f"training_preset={args.training_preset} "
        f"feature_set={args.feature_set} features={train_set.input_features} norm_count={normalization.sample_count} "
        f"normalization_scope={normalization_scope} domains={num_domains} "
        f"spatial_context_radius={args.spatial_context_radius} spatial_graph_features={len(spatial_context_indices)} "
        f"global_field_features={len(getattr(train_set, 'global_spatial_context_feature_names', ()))} "
        f"batch={cfg.batch_size} samples_per_epoch={cfg.samples_per_epoch} "
        f"optimizer_steps_per_epoch={math.ceil(cfg.samples_per_epoch / cfg.batch_size)} "
        f"workers={int(args.num_workers)} prefetch={int(args.prefetch_factor)} "
        f"d_model={cfg.d_model} layers={cfg.transformer_layers} dropout={cfg.dropout:.3g} wd={cfg.weight_decay:.2e} "
        f"capacity_profile={capacity['profile']} tcn_d_model={tcn_cfg.d_model} "
        f"unistk_d_model={unistk_cfg.d_model} unistk_layers={unistk_cfg.transformer_layers} "
        f"input_std_ch_median_domain=[disp={float(norm_std_print[0]):.4g},speed={float(norm_std_print[1]):.4g},coh={float(norm_std_print[2]):.4g}] "
        f"target_std_ch_median_domain=[disp_delta={float(target_std_print[0]):.4g},speed={float(target_std_print[1]):.4g},coh={float(target_std_print[2]):.4g}] "
        f"split_policy={resolved_policy} target_row_policy={target_row_policy} "
        f"train_window_policy={args.train_window_policy} train_window_filter={train_samples_before_window_filter}->{train_samples_after_window_filter} "
        f"train_target_coverage={format_horizon_coverage(train_target_coverage, horizons)} "
        f"val_target_coverage={format_horizon_coverage(val_target_coverage, horizons)} "
        f"train_sampler={args.train_sampler} dynamic_v6_points={use_v6_dynamic_sampler} "
        f"eval_window_policy={args.eval_window_policy} "
        f"learned_models={','.join(sorted(selected_learned))} "
        f"sources={','.join(sorted(set(dataset['samples']['source_id'][split_indices['train']].tolist())))}",
        flush=True,
    )
    if "patch" in selected_learned:
        assert patch_model is not None
        train_time_aware(
            patch_model,
            train_loader,
            val_loader,
            patch_cfg,
            device,
            out_dir,
            norm_mean,
            norm_std,
            horizons,
            model_label="patch_transformer",
            target_mean=target_mean,
            target_std=target_std,
        )
    if "tcn" in selected_learned:
        assert tcn_model is not None
        train_time_aware(
            tcn_model,
            train_loader,
            val_loader,
            tcn_cfg,
            device,
            out_dir,
            norm_mean,
            norm_std,
            horizons,
            model_label="time_aware_tcn",
            target_mean=target_mean,
            target_std=target_std,
        )
    if "unistk" in selected_learned:
        assert unistk_model is not None
        train_time_aware(
            unistk_model,
            train_loader,
            val_loader,
            unistk_cfg,
            device,
            out_dir,
            norm_mean,
            norm_std,
            horizons,
            model_label="unistk_net",
            target_mean=target_mean,
            target_std=target_std,
        )

    eval_max = args.max_eval_samples
    train_eval_loader, train_indices = make_eval_loader(
        train_set,
        eval_batch_size,
        args.num_workers,
        args.max_train_eval_samples,
        evaluation_seed + 2,
        window_policy=args.eval_window_policy,
        preferred_window_minutes=args.eval_canonical_window_minutes,
        pin_memory=device.type == "cuda",
        prefetch_factor=args.prefetch_factor,
    )
    val_eval_loader, val_indices = make_eval_loader(
        val_set,
        eval_batch_size,
        args.num_workers,
        args.max_val_samples,
        evaluation_seed + (3 if args.eval_subset_seed is None else 1),
        window_policy=args.eval_window_policy,
        preferred_window_minutes=args.eval_canonical_window_minutes,
        pin_memory=device.type == "cuda",
        prefetch_factor=args.prefetch_factor,
    )
    val_calibration_loader, val_calibration_indices = make_eval_loader(
        val_set,
        eval_batch_size,
        args.num_workers,
        args.max_calibration_samples,
        evaluation_seed + 33,
        window_policy=args.eval_window_policy,
        preferred_window_minutes=args.eval_canonical_window_minutes,
        pin_memory=device.type == "cuda",
        prefetch_factor=args.prefetch_factor,
    )
    test_loader, test_indices = make_eval_loader(
        test_set,
        eval_batch_size,
        args.num_workers,
        eval_max,
        evaluation_seed + 4,
        window_policy=args.eval_window_policy,
        preferred_window_minutes=args.eval_canonical_window_minutes,
        pin_memory=device.type == "cuda",
        prefetch_factor=args.prefetch_factor,
    )
    learned = {}
    if "patch" in selected_learned:
        assert patch_model is not None
        learned["Patch-Transformer"] = patch_model
    if "tcn" in selected_learned:
        assert tcn_model is not None
        learned["Time-Aware TCN"] = tcn_model
    if "unistk" in selected_learned:
        assert unistk_model is not None
        learned[UNISTK_METHOD_NAME] = unistk_model
    train_result = collect_predictions(
        learned,
        train_eval_loader,
        device,
        norm_mean,
        norm_std,
        target_mean=target_mean,
        target_std=target_std,
        displacement_backtrack_tolerance=args.displacement_backtrack_tolerance,
    )
    val_result = collect_predictions(
        learned,
        val_eval_loader,
        device,
        norm_mean,
        norm_std,
        target_mean=target_mean,
        target_std=target_std,
        displacement_backtrack_tolerance=args.displacement_backtrack_tolerance,
    )
    test_result = collect_predictions(
        learned,
        test_loader,
        device,
        norm_mean,
        norm_std,
        target_mean=target_mean,
        target_std=target_std,
        displacement_backtrack_tolerance=args.displacement_backtrack_tolerance,
    )
    val_source_ids = source_ids_for_indices(dataset, val_indices)
    val_calibration_source_ids = source_ids_for_indices(dataset, val_calibration_indices)
    test_source_ids = source_ids_for_indices(dataset, test_indices)
    calibration_methods: list[str] = []
    calibration_rows: list[dict] = []
    validation_calibration_enabled = bool(args.enable_validation_calibration and not args.disable_validation_calibration)
    uncertainty_calibration_enabled = not args.disable_uncertainty_calibration
    calibration_result = None
    if validation_calibration_enabled or uncertainty_calibration_enabled:
        calibration_result = collect_predictions(
            learned,
            val_calibration_loader,
            device,
            norm_mean,
            norm_std,
            target_mean=target_mean,
            target_std=target_std,
            displacement_backtrack_tolerance=args.displacement_backtrack_tolerance,
        )
    if validation_calibration_enabled:
        calibration_methods = [UNISTK_METHOD_NAME]
        if args.calibrate_patch_transformer:
            calibration_methods.append("Patch-Transformer")
        if args.calibrate_tcn:
            calibration_methods.append("Time-Aware TCN")
        calibration_params, calibration_rows = fit_validation_calibration(
            calibration_result,
            val_calibration_source_ids,
            calibration_methods,
            min_count=args.calibration_min_count,
            shrinkage=args.calibration_shrinkage,
        )
        write_csv(out_dir / "validation_calibration.csv", calibration_rows)
        val_result = apply_validation_calibration(val_result, val_source_ids, calibration_params, calibration_methods)
        test_result = apply_validation_calibration(test_result, test_source_ids, calibration_params, calibration_methods)
    uncertainty_calibration_rows: list[dict] = []
    if uncertainty_calibration_enabled and calibration_result is not None:
        uncertainty_methods = [UNISTK_METHOD_NAME, "Patch-Transformer", "Time-Aware TCN"]
        uncertainty_params, uncertainty_calibration_rows = fit_uncertainty_scale(
            calibration_result,
            val_calibration_source_ids,
            uncertainty_methods,
            min_count=args.calibration_min_count,
            shrinkage=args.calibration_shrinkage,
        )
        write_csv(out_dir / "validation_uncertainty_scale.csv", uncertainty_calibration_rows)
        val_result = apply_uncertainty_scale(val_result, val_source_ids, uncertainty_params, uncertainty_methods)
        test_result = apply_uncertainty_scale(test_result, test_source_ids, uncertainty_params, uncertainty_methods)
    metric_result_rows = []
    print("export_stage=quantitative_metrics", flush=True)
    metric_result_rows.extend(metric_rows(train_result, "train_eval_subset", experiment, horizons))
    metric_result_rows.extend(metric_rows(val_result, "val", experiment, horizons))
    metric_result_rows.extend(metric_rows(test_result, "test", experiment, horizons))
    write_csv(out_dir / "comparison_metrics.csv", metric_result_rows)
    print_three_channel_test_summary(metric_result_rows, experiment)
    source_metric_rows = per_source_metric_rows(
        test_result, "test", experiment, horizons, test_source_ids
    )
    write_csv(out_dir / "comparison_metrics_by_source.csv", source_metric_rows)
    print_three_channel_test_summary(source_metric_rows, experiment)
    best_baseline_rows = write_compact_best_baseline_summary(
        out_dir, [*metric_result_rows, *source_metric_rows], experiment
    )

    if args.eval_subset_seed is not None:
        if not np.array_equal(val_indices, val_train_indices):
            raise RuntimeError("Final and checkpoint-selection validation indices differ")
        np.save(out_dir / "selection_validation_indices.npy", val_train_indices)
    np.savez_compressed(
        out_dir / "test_predictions.npz",
        sample_index=test_indices.astype(np.int64),
        source_id=test_source_ids.astype(str),
        point_id=np.asarray(
            dataset["samples"]["point_id"][test_indices], dtype=np.int64
        ),
        forecast_origin_row=np.asarray(
            dataset["samples"]["end_index"][test_indices], dtype=np.int64
        ),
        forecast_origin_time_ns=np.asarray(
            dataset["samples"]["end_time"][test_indices], dtype="datetime64[ns]"
        ).astype(np.int64),
        target=test_result["target"].astype(np.float32),
        target_mask=test_result["mask"].astype(np.bool_),
        actual_horizon=test_result["actual_horizon"].astype(np.float32),
        **{f"pred_{name.replace(' ', '_').replace('-', '_').replace('(', '').replace(')', '')}": value.astype(np.float32)
           for name, value in test_result["predictions"].items()},
        **{f"std_{name.replace(' ', '_').replace('-', '_').replace('(', '').replace(')', '')}": value.astype(np.float32)
           for name, value in test_result.get("std", {}).items()},
    )
    requested_experiment = str(getattr(args, "requested_experiment", args.experiment))
    is_spatial_generalization = requested_experiment in {
        "spatial",
        "spatial_dense",
        "spatial_generalization",
    }
    summary = {
        "requested_experiment": requested_experiment,
        "experiment": experiment,
        "evaluation_protocol": {
            "name": "spatial_dense" if is_spatial_generalization else experiment,
            "test_points_unseen": bool(is_spatial_generalization),
            "temporal_coverage_shared": bool(is_spatial_generalization),
            "future_extrapolation_claim": not bool(is_spatial_generalization),
            "note": (
                "Spatial monitoring-point generalization within known sources; "
                "do not report as future-time extrapolation."
                if is_spatial_generalization
                else "Use the named experiment's documented evaluation boundary."
            ),
        },
        "training_preset": args.training_preset,
        "output_dir": str(out_dir.resolve()),
        "device": str(device),
        "horizons_minutes": horizons.tolist(),
        "training_budget": {
            "epochs": int(args.epochs),
            "samples_per_epoch": int(args.samples_per_epoch),
            "batch_size": int(args.batch_size),
            "optimizer_steps_per_epoch": int(
                math.ceil(args.samples_per_epoch / args.batch_size)
            ),
            "data_loader_num_workers": int(args.num_workers),
            "data_loader_prefetch_factor": int(args.prefetch_factor),
            "data_loader_persistent_training_workers": bool(
                int(args.num_workers) > 0
            ),
        },
        "methods": _available_methods(test_result),
        "method_count": len(_available_methods(test_result)),
        "canonical_supported_method_order": METHOD_ORDER,
        "learned_models_requested": sorted(selected_learned),
        "capacity_control": {
            "profile": str(capacity["profile"]),
            "target_effective_parameters": int(capacity["target_effective_parameters"]),
        },
        "methods_evaluated": _available_methods(test_result),
        "unistk_baseline_name": UNISTK_METHOD_NAME,
        "unistk_architecture_id": SFVLSTMForecaster.architecture_id,
        "primary_target": "displacement",
        "model_selection": {
            "primary_metric": (
                "raw_equal_horizon_displacement_rmse" if args.common_validation_rmse
                else "validation normalized RMSE on displacement"
            ),
            "horizon_weighting": (
                "equal weight for each horizon, pooled over valid validation rows per horizon"
                if args.common_validation_rmse else
                "long-horizon displacement is upweighted by horizon_loss_max and long_horizon_selection_boost"
            ),
            "min_delta": 1e-6,
            "first_eligible_epoch": 1,
            "auxiliary_channels": "speed and coherence are trained with weak auxiliary losses and logged, but do not decide early stopping",
        },
        "learned_model_output_design": {
            "backbone": "shared native-cadence temporal encoder",
            "heads": ["displacement_branch", "speed_branch", "coherence_branch"],
            "note": "Each target channel has an independent prediction branch for mean/log_var/gates. Displacement is the primary branch; speed/coherence are auxiliary physical branches.",
            "unistk_sfv_lstm": {
                "architecture_id": SFVLSTMForecaster.architecture_id,
                "nonlinear_branch": "grey-relation/Euclidean-deformation SFV -> LSTM",
                "linear_branch": "differentiable Holt double-exponential smoothing",
                "fusion": "raw-unit linear extrapolation plus nonlinear SFV-LSTM prediction",
                "sfv_feature_indices": [int(index) for index in sfv_feature_indices],
                "distance_semantics": SFVLSTMForecaster.spatial_distance_semantics,
                "uses_physical_coordinates": False,
                "uses_radar_column_adjacency": False,
                "future_rows_used": False,
            },
            "channel_constraints": {
                "displacement": "current-displacement anchored increment prediction with soft monotonic tolerance",
                "speed": "unbounded auxiliary regression with smoothness regularization",
                "coherence": "soft sigmoid transform in raw scale to enforce [0, 1]",
            },
            "validation_calibration": {
                "enabled": validation_calibration_enabled,
                "methods": calibration_methods,
                "fit_on": "validation predictions only; never uses test labels",
                "artifact": "validation_calibration.csv" if calibration_rows else "",
                "min_count": int(args.calibration_min_count),
                "shrinkage": float(args.calibration_shrinkage),
                "sample_count": int(len(val_calibration_indices)),
            },
            "uncertainty_std_calibration": {
                "enabled": uncertainty_calibration_enabled,
                "fit_on": "validation residuals only; never uses test labels",
                "artifact": "validation_uncertainty_scale.csv" if uncertainty_calibration_rows else "",
            },
        },
        "train_samples_after_target_filter": int(len(train_set)),
        "train_samples_before_window_filter": int(train_samples_before_window_filter),
        "train_samples_after_window_filter": int(train_samples_after_window_filter),
        "val_samples_after_target_filter": int(len(val_set)),
        "test_samples_after_target_filter": int(len(test_set)),
        "forecast_val_policy": args.forecast_val_policy,
        "resolved_forecast_split_policy": resolved_policy,
        "target_row_policy": target_row_policy,
        "forecast_val_fraction": float(args.forecast_val_fraction),
        "forecast_test_fraction": float(args.forecast_test_fraction),
        "forecast_time_bins": int(args.forecast_time_bins),
        "train_sampler": str(args.train_sampler),
        "sampler_time_bins": int(args.sampler_time_bins),
        "train_window_policy": str(args.train_window_policy),
        "train_canonical_window_minutes": float(args.train_canonical_window_minutes),
        "eval_window_policy": str(args.eval_window_policy),
        "eval_canonical_window_minutes": float(args.eval_canonical_window_minutes),
        "target_coverage_after_filter": {
            "train": train_target_coverage,
            "val": val_target_coverage,
            "test": test_target_coverage,
        },
        "base_v2_split_counts": (
            {
                split: int(len(dataset["splits"][experiment][split]))
                for split in ("train", "val", "test")
            }
            if experiment in dataset["splits"]
            else {}
        ),
        "forecast_split_counts_before_target_filter": {
            split: int(len(indices))
            for split, indices in split_indices.items()
        },
        "test_source_counts_after_eval_sampling": {
            str(source): int(np.sum(test_source_ids == source))
            for source in sorted(set(test_source_ids.tolist()))
        },
        "train_sources": sorted(set(dataset["samples"]["source_id"][split_indices["train"]].tolist())),
        "val_sources": sorted(set(dataset["samples"]["source_id"][split_indices["val"]].tolist())),
        "test_sources": sorted(set(dataset["samples"]["source_id"][split_indices["test"]].tolist())),
        "input_feature_count": int(train_set.input_features),
        "feature_set": str(args.feature_set),
        "same_frame_global_context": {
            "fit": "train_points_only",
            "future_rows_used": False,
            "point_support_count_by_source_index": {
                str(source_index): int(len(point_ids))
                for source_index, point_ids in sorted(global_context_support.items())
            },
        },
        "normalization_scope": normalization_scope,
        "source_to_normalization_domain": {
            str(source): int(domain)
            for source, domain in (normalization.source_to_domain or {}).items()
        },
        "input_feature_names": train_set.input_feature_names,
        "spatial_graph_context": {
            "radius_columns": int(args.spatial_context_radius),
            "feature_names": list(train_set.spatial_context_feature_names),
            "feature_indices": [int(index) for index in spatial_context_indices],
            "causal": True,
            "inter_source_resampling": False,
            "topology": "ordered one-hop/radius-k column chain",
        },
        "dropped_duplicate_robust_feature_indices": train_set.dropped_feature_indices,
        "forecast_normalization": {
            "input_mean": norm_mean.tolist(),
            "input_std": norm_std.tolist(),
            "target_mean": target_mean.tolist(),
            "target_std": target_std.tolist(),
            "target_semantics": {
                "displacement": "normalized future increment from the current input anchor",
                "speed": "normalized future per-minute deformation-rate value",
                "coherence": "normalized future interval quality value",
            },
            "mean": norm_mean.tolist(),
            "std": norm_std.tolist(),
            "fit_train_only": True,
            "sample_count": normalization.sample_count,
            "scope": normalization_scope,
        },
        "config": asdict(cfg),
        "evaluation_subset_seed": evaluation_seed,
        "evaluation_batch_size": eval_batch_size,
        "patch_config": asdict(patch_cfg),
        "unistk_sfv_lstm_config": asdict(unistk_cfg),
        "time_aware_tcn_config": asdict(tcn_cfg),
        "posterior_samples": test_result.get("posterior_samples", {}),
        "best_baseline_test_ranking": best_baseline_rows,
    }
    summary_text = json.dumps(summary, ensure_ascii=False, indent=2)
    (out_dir / "summary.json").write_text(summary_text, encoding="utf-8")
    (out_dir / "TRAINING_SUMMARY.json").write_text(summary_text, encoding="utf-8")
    artifact_manifest = {
        "completed_run": str(out_dir.resolve()),
        "quantitative": {
            "training_summary": str((out_dir / "TRAINING_SUMMARY.json").resolve()),
            "metrics": str((out_dir / "comparison_metrics.csv").resolve()),
            "metrics_by_source": str((out_dir / "comparison_metrics_by_source.csv").resolve()),
            "best_baseline_results_csv": str((out_dir / "BEST_BASELINE_RESULTS.csv").resolve()),
            "best_baseline_results_markdown": str((out_dir / "BEST_BASELINE_RESULTS.md").resolve()),
            "predictions": str((out_dir / "test_predictions.npz").resolve()),
        },
    }
    (out_dir / "ARTIFACTS.json").write_text(
        json.dumps(artifact_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"completed": str(out_dir.resolve()), "artifacts": str((out_dir / "ARTIFACTS.json").resolve())}, ensure_ascii=False), flush=True)
    return out_dir


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", default=str(PROJECT_ROOT / "data" / "processed" / "raw_v11_highspatial_8sources" / "processed_dataset.pt"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "outputs" / "photo_baselines"))
    parser.add_argument(
        "--training-preset",
        default="none",
        choices=["none", "v2_like", "v2_easy", "easy_prior"],
        help=(
            "High-level training preset. v2_like uses a single 360min canonical window, "
            "no default multi-scale fusion, native spatial-point split, span target "
            "availability, and displacement-first loss weights."
        ),
    )
    parser.add_argument(
        "--experiment",
        default="spatial_dense",
        help=(
            "joint/combined for all-source training; spatial_dense for the fixed "
            "unseen-monitoring-point test with dense curves; all/strict/support_event/"
            "specific split for diagnostics"
        ),
    )
    parser.add_argument(
        "--forecast-val-policy",
        default="auto",
        choices=[
            "auto",
            "forecast_origin",
            "time_stratified",
            "stratified_time",
            "interleaved_time",
            "native",
            "v2",
            "spatial_point",
        ],
        help=(
            "auto uses time-stratified origin splits for joint all-source training, "
            "so train/val/test all sample every time period. Use forecast_origin "
            "for strict chronological extrapolation."
        ),
    )
    parser.add_argument("--forecast-val-fraction", type=float, default=0.15)
    parser.add_argument("--forecast-test-fraction", type=float, default=0.15)
    parser.add_argument(
        "--forecast-time-bins",
        type=int,
        default=10,
        help="Number of chronological strata per source for --forecast-val-policy time_stratified.",
    )
    parser.add_argument(
        "--target-row-policy",
        default="auto",
        choices=["auto", "span", "exact_origin_rows"],
        help=(
            "span keeps the old horizon availability rule inside each split's source time span. "
            "exact_origin_rows requires future target rows to be forecast origins assigned to the same split; "
            "this is stricter but can remove many 120min samples on short sources."
        ),
    )
    parser.add_argument(
        "--learned-models",
        default="all",
        help="Learned models to train/evaluate: all, patch, tcn, unistk, or comma-separated values.",
    )
    parser.add_argument("--horizons-minutes", default="20,60,120")
    parser.add_argument(
        "--feature-set",
        choices=("lite", "physics", "full"),
        default="physics",
        help=(
            "Input feature recipe: lite=raw channels plus minimal semantics, "
            "physics=compact physical/statistical features, full=all 46 features."
        ),
    )
    parser.add_argument(
        "--normalization-scope",
        choices=("auto", "global", "source"),
        default="auto",
        help=(
            "auto uses train-only source domains for joint multi-source spatial-point evaluation, "
            "and global scaling for strict held-out-source experiments."
        ),
    )
    parser.add_argument(
        "--spatial-context-radius",
        type=int,
        default=1,
        help=(
            "One-hop radius on the ordered radar spatial grid.  The context uses only "
            "past/current rows and is resolution-aware; set 0 for the time-only ablation."
        ),
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--samples-per-epoch", type=int, default=30000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--historical-config", type=Path, help="Check effective per-method settings against the released recipe.")
    parser.add_argument("--eval-batch-size", type=int, default=0,
                        help="Evaluation batch size (0 inherits the training batch size).")
    parser.add_argument("--eval-subset-seed", type=int,
                        help="Fixed base seed for the validation and test cohorts across runs.")
    parser.add_argument("--common-validation-rmse", action="store_true",
                        help="Use the equal-horizon raw displacement RMSE to select every learned model.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=2,
        help=(
            "Batches prefetched by each DataLoader worker. Used only when "
            "--num-workers is positive; workers are then kept persistent."
        ),
    )
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--capacity-profile", choices=("full",), default="full")
    parser.add_argument(
        "--capacity-target-effective-parameters",
        type=int,
        default=274226,
        help="Parameter reference for the baseline capacity report.",
    )
    parser.add_argument("--tcn-d-model", type=int, default=0, help="0 uses the selected capacity profile.")
    parser.add_argument(
        "--unistk-d-model",
        type=int,
        default=0,
        help="SFV-LSTM hidden width; 0 uses the selected capacity profile.",
    )
    parser.add_argument(
        "--unistk-layers",
        type=int,
        default=0,
        help="Number of stacked SFV-LSTM layers; 0 uses the selected capacity profile.",
    )
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    add_batch_probe_options(parser)
    parser.add_argument("--min-learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--lambda-nll", type=float, default=0.10)
    parser.add_argument("--lambda-trend", type=float, default=0.16)
    parser.add_argument("--lambda-corr", type=float, default=0.03)
    parser.add_argument("--lambda-bias", type=float, default=0.12)
    parser.add_argument("--lambda-displacement-increment", type=float, default=0.30)
    parser.add_argument("--dual-anchor", action="store_true",
                        help="Use a hindcast-gated displacement correction and a persistence-anchored coherence correction.")
    parser.add_argument("--linear-residual", action="store_true",
                        help="Learn a displacement correction to the causal Linear-Trend forecast.")
    parser.add_argument("--lambda-kinematic-consistency", type=float, default=0.12)
    parser.add_argument("--kinematic-consistency-min-coherence-weight", type=float, default=0.25)
    parser.add_argument("--lambda-physics", type=float, default=0.04)
    parser.add_argument("--lambda-kl", type=float, default=1e-7)
    parser.add_argument(
        "--physics-warmup-epochs",
        type=int,
        default=6,
        help="Number of warmup epochs for the shared physics-loss schedule.",
    )
    parser.add_argument("--displacement-loss-weight", type=float, default=6.0)
    parser.add_argument("--speed-loss-weight", type=float, default=0.35)
    parser.add_argument("--coherence-loss-weight", type=float, default=0.25)
    parser.add_argument(
        "--auxiliary-long-horizon-discount",
        type=float,
        default=0.35,
        help=(
            "Multiplier for speed/coherence supervised losses at the final horizon; "
            "displacement is never discounted."
        ),
    )
    parser.add_argument("--coherence-output-temperature", type=float, default=0.25)
    parser.add_argument("--horizon-loss-max", type=float, default=2.20)
    parser.add_argument("--long-horizon-selection-boost", type=float, default=1.75)
    parser.add_argument("--worst-group-selection-weight", type=float, default=0.35)
    parser.add_argument("--prior-history-minutes", type=float, default=120.0)
    parser.add_argument("--residual-scale", type=float, default=2.2)
    parser.add_argument("--patch-residual-scale", type=float, default=2.0)
    parser.add_argument("--displacement-increment-temperature", type=float, default=0.08)
    parser.add_argument(
        "--displacement-backtrack-tolerance",
        type=float,
        default=0.35,
        help=(
            "Raw-unit soft allowance for short observed cumulative-displacement backtracks. "
            "0.35 matches the V5 raw-data audit; it is not a permission for unconstrained reversal."
        ),
    )
    parser.add_argument("--robust-velocity-clip", type=float, default=2.5)
    parser.add_argument("--trend-anchor-strength", type=float, default=0.0)
    parser.add_argument("--auxiliary-disp-fusion-scale", type=float, default=0.20)
    parser.add_argument("--enable-validation-calibration", action="store_true")
    parser.add_argument("--disable-validation-calibration", action="store_true")
    parser.add_argument("--disable-uncertainty-calibration", action="store_true")
    parser.add_argument("--calibrate-patch-transformer", action="store_true")
    parser.add_argument("--calibrate-tcn", action="store_true")
    parser.add_argument("--calibration-min-count", type=int, default=128)
    parser.add_argument("--calibration-shrinkage", type=float, default=512.0)
    parser.add_argument("--max-calibration-samples", type=int, default=0, help="0 uses the full validation split for validation-only calibration")
    parser.add_argument(
        "--train-sampler",
        default="forecast_balanced",
        choices=["forecast_balanced", "hierarchical"],
        help="forecast_balanced samples source/time-stage/horizon/point/window leaves uniformly.",
    )
    parser.add_argument(
        "--sampler-time-bins",
        type=int,
        default=10,
        help="Number of time strata used by the forecast-balanced training sampler.",
    )
    parser.add_argument(
        "--eval-window-policy",
        default="canonical",
        choices=["canonical", "all"],
        help="canonical evaluates one history window per source/point/forecast-origin; all keeps every window variant.",
    )
    parser.add_argument(
        "--train-window-policy",
        default="canonical",
        choices=["canonical", "all"],
        help=(
            "canonical trains one history window per source/point/forecast-origin; "
            "all keeps every history-window variant for backward-compatible ablations."
        ),
    )
    parser.add_argument(
        "--eval-canonical-window-minutes",
        type=float,
        default=720.0,
        help="Preferred history length for canonical validation/test windows.",
    )
    parser.add_argument(
        "--train-canonical-window-minutes",
        type=float,
        default=720.0,
        help="Preferred history length for canonical training windows.",
    )
    parser.add_argument("--max-windows-per-point", type=int, default=64)
    parser.add_argument("--max-val-samples", type=int, default=8192)
    parser.add_argument("--max-train-eval-samples", type=int, default=8192)
    parser.add_argument("--max-eval-samples", type=int, default=0, help="0 evaluates the full test split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument(
        "--cuda-memory-fraction",
        type=float,
        default=0.0,
        help=(
            "Optional per-process CUDA allocator cap as a fraction in (0, 1]; 0 disables the cap. "
            "Use --batch-size to control activation memory before lowering model capacity."
        ),
    )
    parser.add_argument("--quick", action="store_true")
    cli_tokens = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(cli_tokens)
    args.linear_residual = args.linear_residual or args.dual_anchor
    explicit_destinations: set[str] = set()
    for token in cli_tokens:
        if not str(token).startswith("--"):
            continue
        option = str(token).split("=", 1)[0]
        action = parser._option_string_actions.get(option)
        if action is not None:
            explicit_destinations.add(str(action.dest))
    args._explicit_cli_values = {
        destination: getattr(args, destination)
        for destination in explicit_destinations
    }
    return args


def main() -> None:
    args = parse_args()
    selected_learned = _parse_learned_models(args.learned_models)
    if args.auto_batch and (args.quick or len(selected_learned) != 1):
        raise ValueError("--auto-batch requires one learned method per process in a full CUDA run")
    if int(args.batch_size) <= 0 or int(args.samples_per_epoch) <= 0:
        raise ValueError("--batch-size and --samples-per-epoch must be positive")
    if int(args.eval_batch_size) < 0:
        raise ValueError("--eval-batch-size must be nonnegative")
    if int(args.num_workers) < 0:
        raise ValueError("--num-workers must be non-negative")
    if int(args.prefetch_factor) <= 0:
        raise ValueError("--prefetch-factor must be positive")
    if args.capacity_target_effective_parameters <= 0:
        raise ValueError("--capacity-target-effective-parameters must be positive")
    if not (0.0 <= float(args.cuda_memory_fraction) <= 1.0):
        raise ValueError("--cuda-memory-fraction must be 0 or a value in (0, 1]")
    for flag_name in (
        "tcn_d_model",
        "unistk_d_model",
        "unistk_layers",
    ):
        value = int(getattr(args, flag_name))
        if value < 0:
            raise ValueError(f"--{flag_name.replace('_', '-')} must be 0 or positive")
    args.requested_experiment = str(args.experiment)
    apply_training_preset(args)
    explicit_runtime_controls = dict(
        getattr(args, "_explicit_cli_values", {}) or {}
    )
    for destination in (
        "batch_size",
        "samples_per_epoch",
        "num_workers",
        "prefetch_factor",
    ):
        if destination not in explicit_runtime_controls:
            continue
        requested = explicit_runtime_controls[destination]
        effective = getattr(args, destination)
        if effective != requested:
            raise RuntimeError(
                "Training preset changed an explicit runtime control: "
                f"{destination} requested={requested!r}, effective={effective!r}"
            )
    print(
        "resolved_runtime_controls "
        f"preset={args.training_preset} "
        f"batch={int(args.batch_size)} "
        f"samples_per_epoch={int(args.samples_per_epoch)} "
        f"optimizer_steps_per_epoch="
        f"{math.ceil(int(args.samples_per_epoch) / int(args.batch_size))} "
        f"workers={int(args.num_workers)} "
        f"prefetch={int(args.prefetch_factor)}",
        flush=True,
    )
    assert_runtime_compatibility()
    if args.quick:
        args.epochs = 2
        args.samples_per_epoch = 512
        args.batch_size = 64
        args.d_model = min(args.d_model, 32)
        args.layers = 1
        args.max_val_samples = 512
        args.max_train_eval_samples = 512
        args.max_eval_samples = 1024
        args.patience = 2
    if os.environ.get("V11_REPRO_DETERMINISTIC") == "1":
        from scripts.v11_repro_determinism import enable_if_requested
        enable_if_requested()
    seed_all(args.seed)
    dataset_load_started = time.perf_counter()
    print(
        f"startup_stage=dataset_load status=starting path={args.dataset_path}",
        flush=True,
    )
    dataset = torch.load(args.dataset_path, map_location="cpu", weights_only=False)
    print(
        "startup_stage=dataset_load status=completed "
        f"seconds={time.perf_counter() - dataset_load_started:.2f}",
        flush=True,
    )
    if str(args.experiment) in {"spatial", "spatial_dense", "spatial_generalization"}:
        args.experiment = "joint_all_sources"
        args.forecast_val_policy = "native"
        args.target_row_policy = "exact_origin_rows"
        print(
            "evaluation_protocol=spatial_generalization "
            "test_points_unseen=true temporal_coverage_shared=true "
            "future_extrapolation_claim=false",
            flush=True,
        )
    if _is_raw_dual_pool_dataset(dataset):
        requested_experiment = str(args.experiment)
        if requested_experiment in {
            "joint_all_sources_walk_forward",
            "joint_all_sources_time_stratified",
        }:
            args.forecast_val_policy = "v2"
            args.target_row_policy = "exact_origin_rows"
    root_out = Path(args.output_dir)
    root_out.mkdir(parents=True, exist_ok=True)
    completed = []
    for experiment in selected_experiments(dataset, args.experiment):
        completed.append(str(train_one_experiment(dataset, experiment, args, root_out).resolve()))
    print(json.dumps({"completed_runs": completed}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
