#!/usr/bin/env python3
"""Train and evaluate the TCN-PINN benchmark on GBD-L8 V11.

The script reuses the audited V11 split, normalization, causal windows, target
matching, and raw-unit metrics from Data-PhyBench.  Only the model is changed.
Use ``--quick`` for a CPU pipeline check; omit it for a formal GPU run.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib"))

from landslide_sota.data.robust_v2_forecast import (  # noqa: E402
    FORECAST_CHANNELS,
    ForecastBalancedSampler,
    RobustForecastWindowDataset,
    V6DualPoolSampler,
    robust_forecast_collate,
)
from landslide_sota.models.time_pinn import TimeAwareTCNPINNForecaster  # noqa: E402
from landslide_sota.models.linear_residual import LinearTrendResidualForecaster  # noqa: E402
from landslide_sota.training.gpu_batch_tuning import add_batch_probe_options, tune_training_batch  # noqa: E402
from landslide_sota.training.time_training import (  # noqa: E402
    eval_time_aware,
    train_time_aware,
)
from scripts import train_robust_v2_forecast as benchmark  # noqa: E402
from scripts.export_tcn_pinn_table_v11 import (  # noqa: E402
    write_table_artifacts,
)


PINN_NAME = "TCN-PINN"
CHANNEL_NAMES = ("displacement", "speed", "coherence")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_benchmark_args(args: argparse.Namespace):
    shared = benchmark.parse_args([])
    shared.dataset_path = str(args.dataset_path)
    shared.experiment = "joint_all_sources"
    shared.forecast_val_policy = "native"
    shared.target_row_policy = "exact_origin_rows"
    shared.feature_set = "physics"
    shared.normalization_scope = "source"
    shared.spatial_context_radius = 0
    shared.train_window_policy = "canonical"
    shared.train_canonical_window_minutes = 360.0
    shared.eval_window_policy = "canonical"
    shared.eval_canonical_window_minutes = 360.0
    shared.train_sampler = "forecast_balanced"
    shared.epochs = int(args.epochs)
    shared.samples_per_epoch = int(args.samples_per_epoch)
    shared.batch_size = int(args.batch_size)
    shared.num_workers = int(args.num_workers)
    shared.prefetch_factor = 2
    shared.d_model = int(args.d_model)
    shared.layers = int(args.layers)
    shared.dropout = float(args.dropout)
    shared.learning_rate = float(args.learning_rate)
    shared.weight_decay = float(args.weight_decay)
    shared.patience = int(args.patience)
    shared.seed = int(args.seed)
    shared.device = str(args.device)
    shared.lambda_nll = 0.0
    shared.lambda_kl = 0.0
    shared.lambda_physics = float(args.lambda_physics)
    shared.physics_warmup_epochs = int(args.physics_warmup_epochs)
    shared.lambda_kinematic_consistency = float(args.lambda_kinematic_consistency)
    shared.lambda_displacement_increment = 0.42
    shared.dual_anchor = getattr(args, "dual_anchor", False)
    shared.linear_residual = getattr(args, "linear_residual", False) or shared.dual_anchor
    shared.displacement_loss_weight = 7.5
    shared.speed_loss_weight = 0.25
    shared.coherence_loss_weight = 0.16
    shared.auxiliary_long_horizon_discount = 0.35
    shared.prior_history_minutes = float(args.prior_history_minutes)
    return shared


def build_model_config(args, shared):
    return replace(
        benchmark.make_config(shared),
        lambda_nll=0.0,
        lambda_kl=0.0,
        ns_dropout_sigma=0.0,
        lambda_physics=float(args.lambda_physics),
        physics_warmup_epochs=int(args.physics_warmup_epochs),
        physics_speed_weight=0.25,
        physics_coherence_weight=0.15,
        lambda_kinematic_consistency=float(args.lambda_kinematic_consistency),
        use_deep_physics_conditioning=False,
        use_dynamic_physics_constraint=False,
        use_spatial_graph_adapter=False,
        use_causal_posterior_innovation=False,
        auxiliary_disp_fusion_scale=0.0,
    )


def build_views(dataset: dict, shared, horizons: np.ndarray, *, source_aware=True):
    split_indices = benchmark.forecast_split_indices(
        dataset, "joint_all_sources", shared
    )
    normalization = benchmark.fit_joint_forecast_normalization(
        dataset,
        "joint_all_sources",
        split_indices["train"],
        horizons,
        source_aware=source_aware,
    )
    support = benchmark.train_global_context_point_support(
        dataset, split_indices["train"]
    )
    common = {
        "dataset": dataset,
        "experiment": "joint_all_sources",
        "normalization": normalization,
        "horizons_minutes": horizons,
        "target_row_policy": "exact_origin_rows",
        "feature_set": "physics",
        "spatial_context_radius": 0,
        "global_context_point_ids_by_source": support,
    }
    train = RobustForecastWindowDataset(
        split="train", indices=split_indices["train"], **common
    )
    source_metadata = train.source_spatial_metadata
    global_context = train.global_spatial_context_by_source
    train_positions = benchmark.eval_positions(
        train, window_policy="canonical", preferred_window_minutes=360.0
    )
    train = RobustForecastWindowDataset(
        split="train",
        indices=train.indices[train_positions],
        precomputed_source_spatial_metadata=source_metadata,
        precomputed_global_spatial_context_by_source=global_context,
        **common,
    )
    validation = RobustForecastWindowDataset(
        split="val",
        indices=split_indices["val"],
        precomputed_source_spatial_metadata=source_metadata,
        precomputed_global_spatial_context_by_source=global_context,
        **common,
    )
    test = RobustForecastWindowDataset(
        split="test",
        indices=split_indices["test"],
        precomputed_source_spatial_metadata=source_metadata,
        precomputed_global_spatial_context_by_source=global_context,
        **common,
    )
    if shared.linear_residual:
        for view in (train, validation, test):
            view.clip_normalized_inputs = False
    return train, validation, test, normalization, split_indices


def build_loaders(
    dataset: dict,
    train: RobustForecastWindowDataset,
    validation: RobustForecastWindowDataset,
    test: RobustForecastWindowDataset,
    shared,
    args: argparse.Namespace,
    device: torch.device,
    evaluation_batch_size: int | None = None,
):
    dynamic = dataset.get("dynamic_point_sampling") or dataset.get(
        "v6_dynamic_point_sampling", {}
    )
    if bool(dynamic.get("enabled", False)) and "joint_all_sources" in set(
        dynamic.get("formal_experiments", ())
    ):
        sampler = V6DualPoolSampler(
            train,
            num_samples=int(args.samples_per_epoch),
            seed=int(args.seed),
            time_bins=int(shared.sampler_time_bins),
        )
    else:
        sampler = ForecastBalancedSampler(
            train,
            num_samples=int(args.samples_per_epoch),
            seed=int(args.seed),
            time_bins=int(shared.sampler_time_bins),
            max_windows_per_leaf=int(shared.max_windows_per_point),
        )
    pin_memory = device.type == "cuda"
    worker_options = (
        {
            "prefetch_factor": max(1, int(shared.prefetch_factor)),
            "persistent_workers": True,
        }
        if int(args.num_workers) > 0
        else {}
    )
    train_loader = DataLoader(
        train,
        batch_size=int(args.batch_size),
        sampler=sampler,
        num_workers=int(args.num_workers),
        collate_fn=robust_forecast_collate,
        pin_memory=pin_memory,
        **worker_options,
    )
    eval_batch_size = evaluation_batch_size or int(args.batch_size)
    val_loader, val_indices = benchmark.make_eval_loader(
        validation,
        eval_batch_size,
        int(args.num_workers),
        int(args.max_val_samples),
        int(args.seed) + 1,
        window_policy="canonical",
        preferred_window_minutes=360.0,
        pin_memory=pin_memory,
        prefetch_factor=int(shared.prefetch_factor),
        persistent_workers=int(args.num_workers) > 0,
    )
    test_loader, test_indices = benchmark.make_eval_loader(
        test,
        eval_batch_size,
        int(args.num_workers),
        int(args.max_test_samples),
        int(args.seed) + 2,
        window_policy="canonical",
        preferred_window_minutes=360.0,
        pin_memory=pin_memory,
        prefetch_factor=int(shared.prefetch_factor),
        persistent_workers=int(args.num_workers) > 0,
    )
    return train_loader, val_loader, test_loader, val_indices, test_indices


@torch.no_grad()
def collect_test_predictions(
    model: TimeAwareTCNPINNForecaster,
    loader: DataLoader,
    device: torch.device,
    normalization,
    displacement_backtrack_tolerance: float,
) -> dict[str, object]:
    model.eval()
    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    horizons: list[np.ndarray] = []
    pinn_predictions: list[np.ndarray] = []
    baseline_chunks: dict[str, list[np.ndarray]] = {
        "Persistence": [],
        "Physics-Kinematic": [],
        "Physics-Linear-Trend": [],
    }
    for batch in loader:
        x, elapsed, padding_mask, y, target_mask, actual_horizons, domains = tuple(
            value.to(device) for value in batch
        )
        prediction, _, *_ = model(
            x, elapsed, padding_mask, actual_horizons, domains
        )
        target_raw = benchmark._hybrid_to_raw(
            y,
            x,
            normalization.mean,
            normalization.std,
            normalization.target_mean,
            normalization.target_std,
            domains,
        )
        prediction_raw = benchmark._hybrid_to_raw(
            prediction,
            x,
            normalization.mean,
            normalization.std,
            normalization.target_mean,
            normalization.target_std,
            domains,
        )
        baselines = benchmark.baseline_predictions(
            x,
            elapsed,
            padding_mask,
            actual_horizons,
            normalization.mean,
            normalization.std,
            domains,
            displacement_backtrack_tolerance=displacement_backtrack_tolerance,
        )
        targets.append(target_raw.cpu().numpy().astype(np.float32))
        pinn_predictions.append(prediction_raw.cpu().numpy().astype(np.float32))
        masks.append(target_mask.cpu().numpy().astype(bool))
        horizons.append(actual_horizons.cpu().numpy().astype(np.float32))
        for method in baseline_chunks:
            baseline_chunks[method].append(np.asarray(baselines[method], dtype=np.float32))

    predictions = {
        PINN_NAME: np.concatenate(pinn_predictions, axis=0),
        **{
            method: np.concatenate(chunks, axis=0)
            for method, chunks in baseline_chunks.items()
        },
    }
    return {
        "target": np.concatenate(targets, axis=0),
        "mask": np.concatenate(masks, axis=0),
        "actual_horizon": np.concatenate(horizons, axis=0),
        "predictions": predictions,
    }


def metric_rows(
    result: dict[str, object],
    requested_horizons: np.ndarray,
    source_ids: np.ndarray,
) -> list[dict]:
    target = np.asarray(result["target"])
    mask = np.asarray(result["mask"], dtype=bool)
    predictions = result["predictions"]
    rows: list[dict] = []
    scopes = [("ALL", np.ones(len(target), dtype=bool))]
    scopes.extend(
        (source, source_ids == source) for source in sorted(set(source_ids.tolist()))
    )
    for source, source_mask in scopes:
        for method, prediction in predictions.items():
            prediction = np.asarray(prediction)
            for horizon_index, horizon in enumerate(requested_horizons):
                valid = source_mask & mask[:, horizon_index]
                for channel_index, channel in enumerate(
                    CHANNEL_NAMES[: target.shape[-1]]
                ):
                    metrics = benchmark.regression_metrics(
                        target[valid, horizon_index, channel_index],
                        prediction[valid, horizon_index, channel_index],
                    )
                    rows.append(
                        {
                            "split": "test",
                            "source_id": source,
                            "model": method,
                            "horizon_minutes": float(horizon),
                            "channel": channel,
                            **metrics,
                        }
                    )
    return rows


def performance_summary(rows: list[dict]) -> list[dict]:
    source_rows = [row for row in rows if row["source_id"] != "ALL"]
    summary: list[dict] = []
    methods = list(dict.fromkeys(row["model"] for row in source_rows))
    for method in methods:
        local = [row for row in source_rows if row["model"] == method]
        disp = [row for row in local if row["channel"] == "displacement"]
        speed = [row for row in local if row["channel"] == "speed"]
        coherence = [row for row in local if row["channel"] == "coherence"]
        summary.append(
            {
                "model": method,
                "aggregation": "equal_source_horizon",
                "source_horizon_cells_per_channel": len(disp),
                "displacement_mean_RMSE_equal_source_horizon": float(
                    np.mean([float(row["RMSE"]) for row in disp])
                ),
                "displacement_mean_MAE_equal_source_horizon": float(
                    np.mean([float(row["MAE"]) for row in disp])
                ),
                "speed_mean_RMSE_equal_source_horizon": float(
                    np.mean([float(row["RMSE"]) for row in speed])
                ),
                "coherence_mean_RMSE_equal_source_horizon": float(
                    np.mean([float(row["RMSE"]) for row in coherence])
                ),
            }
        )
    summary.sort(
        key=lambda row: float(
            row["displacement_mean_RMSE_equal_source_horizon"]
        )
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train the formal TCN-PINN benchmark and export all Table-II "
            "accuracy/robustness metrics. Omit --quick/--pilot for paper results."
        )
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "processed"
        / "raw_v11_highspatial_8sources"
        / "processed_dataset.pt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "tcn_pinn_v11",
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--historical-config", type=Path, help="Check effective training settings against the released recipe.")
    parser.add_argument("--samples-per-epoch", type=int, default=640000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--dual-anchor", action="store_true",
                        help="Use a hindcast-gated displacement correction and a persistence-anchored coherence correction.")
    parser.add_argument("--linear-residual", action="store_true",
                        help="Learn a displacement correction to the causal Linear-Trend forecast.")
    add_batch_probe_options(parser)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.08)
    parser.add_argument("--learning-rate", type=float, default=2.0e-4)
    parser.add_argument("--weight-decay", type=float, default=5.0e-4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--lambda-physics", type=float, default=0.008)
    parser.add_argument("--physics-warmup-epochs", type=int, default=5)
    parser.add_argument("--lambda-kinematic-consistency", type=float, default=0.04)
    parser.add_argument("--prior-history-minutes", type=float, default=120.0)
    parser.add_argument("--max-val-samples", type=int, default=8192)
    parser.add_argument(
        "--max-test-samples",
        type=int,
        default=0,
        help="0 evaluates the complete canonical test split.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="CPU-friendly subset run: more informative than --quick, not a formal paper result.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Two-epoch pipeline check; its metrics are not paper results.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick and args.pilot:
        raise ValueError("Choose either --quick or --pilot, not both")
    if args.auto_batch and (args.quick or args.pilot):
        raise ValueError("--auto-batch requires a full CUDA run")
    if args.quick:
        args.epochs = 2
        args.samples_per_epoch = 512
        args.batch_size = 64
        args.num_workers = 0
        args.d_model = 32
        args.layers = 1
        args.patience = 2
        args.physics_warmup_epochs = 1
        args.max_val_samples = 512
        args.max_test_samples = 1024
    elif args.pilot:
        args.epochs = 20
        args.samples_per_epoch = 4096
        args.batch_size = 128
        args.num_workers = 0
        args.d_model = 64
        args.layers = 2
        args.patience = 8
        args.physics_warmup_epochs = 2
        args.max_val_samples = 2048
        args.max_test_samples = 4096

    benchmark.assert_runtime_compatibility()
    benchmark.seed_all(int(args.seed))
    if str(args.device) == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(str(args.device))
    if args.require_cuda and (
        device.type != "cuda" or not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "--require-cuda was set but this PyTorch runtime cannot access CUDA"
        )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested with --device, but torch.cuda.is_available() is false"
        )
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device.index)

    print(
        "run_profile="
        + ("quick" if args.quick else "pilot" if args.pilot else "formal")
        + f" device={device} epochs={args.epochs} "
        + f"samples_per_epoch={args.samples_per_epoch} "
        + (
            "test_split=complete"
            if args.max_test_samples == 0
            else f"test_sample_cap={args.max_test_samples}"
        ),
        flush=True,
    )

    run_dir = (
        args.output_dir
        / "spatial_dense"
        / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    print(f"loading_dataset={args.dataset_path}", flush=True)
    dataset = torch.load(args.dataset_path, map_location="cpu", weights_only=False)
    print(f"dataset_loaded_seconds={time.perf_counter() - started:.2f}", flush=True)

    shared = build_benchmark_args(args)
    horizons = np.asarray([20.0, 60.0, 120.0], dtype=np.float32)
    train, validation, test, normalization, split_indices = build_views(
        dataset, shared, horizons
    )
    cfg = build_model_config(args, shared)
    if args.historical_config:
        from scripts.photo_historical_recipe import validate_training_config
        cfg = validate_training_config("TCN-PINN", cfg, args.historical_config)
    lookback = float(
        np.nanmax(dataset["samples"]["window_duration_min"][train.indices])
    )
    model = TimeAwareTCNPINNForecaster(
        input_features=train.input_features,
        output_channels=len(FORECAST_CHANNELS),
        horizon_minutes=horizons,
        cfg=cfg,
        norm_mean=normalization.mean,
        norm_std=normalization.std,
        target_mean=normalization.target_mean,
        target_std=normalization.target_std,
        lookback_minutes=lookback,
        num_domains=int(np.atleast_2d(normalization.mean).shape[0]),
    ).to(device)
    if cfg.linear_residual:
        model = LinearTrendResidualForecaster(model, clip_input=train.is_v6_dual_pool, dual_anchor=cfg.dual_anchor)
    evaluation_batch_size = args.batch_size
    if args.auto_batch:
        args.batch_size = tune_training_batch(
            args, model, train, cfg, device, normalization, horizons, run_dir
        )
        cfg = replace(cfg, batch_size=args.batch_size)
    train_loader, val_loader, test_loader, val_indices, test_indices = build_loaders(
        dataset, train, validation, test, shared, args, device,
        evaluation_batch_size=evaluation_batch_size,
    )
    parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
    print(
        f"model={PINN_NAME} architecture={model.architecture_id} device={device} "
        f"parameters={parameter_count:,} train/val/test={len(train)}/{len(validation)}/{len(test)}",
        flush=True,
    )

    train_time_aware(
        model,
        train_loader,
        val_loader,
        cfg,
        device,
        run_dir,
        normalization.mean,
        normalization.std,
        horizons,
        model_label="tcn_pinn",
        target_mean=normalization.target_mean,
        target_std=normalization.target_std,
    )
    test_eval = eval_time_aware(
        model,
        test_loader,
        cfg,
        device,
        normalization.mean,
        normalization.std,
        horizons,
        target_mean=normalization.target_mean,
        target_std=normalization.target_std,
    )
    result = collect_test_predictions(
        model,
        test_loader,
        device,
        normalization,
        displacement_backtrack_tolerance=float(
            shared.displacement_backtrack_tolerance
        ),
    )
    source_ids = benchmark.source_ids_for_indices(dataset, test_indices)
    rows = metric_rows(result, horizons, source_ids)
    summary = performance_summary(rows)
    metrics_csv = run_dir / "test_metrics.csv"
    write_csv(metrics_csv, rows)
    write_csv(run_dir / "performance_summary.csv", summary)
    canonical_test_count = len(
        benchmark.eval_positions(
            test,
            window_policy="canonical",
            preferred_window_minutes=360.0,
        )
    )
    formal_prechecks = {
        "not_quick_or_pilot": not (args.quick or args.pilot),
        "original_displacement_decoder": not cfg.linear_residual,
        "minimum_training_epochs_met": int(cfg.epochs)
        >= int(model.minimum_training_epochs),
        "complete_canonical_test_split": int(len(test_indices))
        == int(canonical_test_count),
        "all_eight_sources_present": len(set(source_ids.tolist())) == 8,
        "expected_dataset_protocol": str(dataset.get("dataset_protocol"))
        == "raw_v11_highspatial_8sources_forecast",
    }
    table_summary, table_complete, table_paths = write_table_artifacts(
        rows,
        run_dir,
        strict=not (args.quick or args.pilot),
        formal_claim_allowed=all(formal_prechecks.values()),
    )
    np.savez_compressed(
        run_dir / "test_predictions.npz",
        sample_index=np.asarray(test_indices, dtype=np.int64),
        point_id=np.asarray(
            dataset["samples"]["point_id"][test_indices], dtype=np.int64
        ),
        forecast_origin_row=np.asarray(
            dataset["samples"]["end_index"][test_indices], dtype=np.int64
        ),
        forecast_origin_time_ns=np.asarray(
            dataset["samples"]["end_time"][test_indices], dtype="datetime64[ns]"
        ).astype(np.int64),
        target=np.asarray(result["target"], dtype=np.float32),
        mask=np.asarray(result["mask"], dtype=bool),
        target_mask=np.asarray(result["mask"], dtype=bool),
        actual_horizon=np.asarray(result["actual_horizon"], dtype=np.float32),
        source_id=source_ids,
        **{
            "pred_" + method.replace(" ", "_").replace("-", "_"): np.asarray(
                values, dtype=np.float32
            )
            for method, values in result["predictions"].items()
        },
    )
    formal_checks = {
        **formal_prechecks,
        "all_table_cells_and_metrics_finite": table_complete,
    }
    formal_claim_allowed = all(formal_checks.values())
    report = {
        "status": (
            "formal_training_run"
            if formal_claim_allowed
            else "dual_anchor_training_run"
            if cfg.dual_anchor and not args.quick and not args.pilot
            else "linear_residual_training_run"
            if cfg.linear_residual and not args.quick and not args.pilot
            else "quick_pipeline_check"
            if args.quick
            else "pilot_subset_run"
            if args.pilot
            else "nonformal_custom_run"
        ),
        "formal_claim_allowed": formal_claim_allowed,
        "formal_protocol_checks": formal_checks,
        "dataset": str(args.dataset_path.resolve()),
        "dataset_protocol": dataset.get("dataset_protocol"),
        "evaluation_protocol": "spatial_dense_unseen_monitoring_points",
        "model": PINN_NAME,
        "architecture_id": model.architecture_id,
        "architecture_components": [
            "feature-wise history gating",
            "dual state-and-first-derivative input streams",
            "multi-scale causal dilated convolutions at 1/2/4/8 scales",
            "stacked time-aware GRU",
            "causal self-attention",
            "learned damped displacement-velocity dynamics",
            "bounded coherence relaxation dynamics",
            "cross-horizon Transformer interaction",
            "channel-decoupled gated physics residuals",
        ],
        "architecture_exclusions": [
            "Bayesian posterior sampling",
            "DPC or FiLM conditioning",
            "physics-expert fusion",
            "source adapters",
            "spatial graph modules",
        ],
        "physical_constraint": (
            "history-only learned damped kinematics for displacement and velocity, "
            "plus bounded coherence relaxation"
        ),
        "checkpoint_selection": model.checkpoint_selection_mode,
        "parameter_count": parameter_count,
        "device": str(device),
        "training_budget": {
            "epochs": int(cfg.epochs),
            "samples_per_epoch": int(cfg.samples_per_epoch),
            "batch_size": int(cfg.batch_size),
            "lambda_physics": float(cfg.lambda_physics),
            "physics_warmup_epochs": int(cfg.physics_warmup_epochs),
            "lambda_kinematic_consistency": float(
                cfg.lambda_kinematic_consistency
            ),
            "model_required_minimum_training_epochs": int(
                model.minimum_training_epochs
            ),
            "enforced_minimum_training_epochs": min(
                int(model.minimum_training_epochs), int(cfg.epochs)
            ),
            "seed": int(cfg.seed),
        },
        "test_samples": int(len(source_ids)),
        "validation_samples": int(len(val_indices)),
        "canonical_test_samples": int(canonical_test_count),
        "test_sample_index_sha256": hashlib.sha256(
            np.asarray(test_indices, dtype=np.int64).tobytes()
        ).hexdigest(),
        "test_eval": {
            "displacement_rmse_by_horizon": np.asarray(
                test_eval["rmse_raw_by_horizon_channel"]
            )[:, 0].tolist(),
            "speed_rmse_by_horizon": np.asarray(
                test_eval["rmse_raw_by_horizon_channel"]
            )[:, 1].tolist(),
            "coherence_rmse_by_horizon": np.asarray(
                test_eval["rmse_raw_by_horizon_channel"]
            )[:, 2].tolist(),
        },
        "ranking": summary,
        "table02_metrics": table_summary,
        "table02_artifacts": table_paths,
        "elapsed_seconds": float(time.perf_counter() - started),
        "config": asdict(cfg),
    }
    (run_dir / "run_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "completed": str(run_dir),
                "formal_claim_allowed": formal_claim_allowed,
                "ranking": summary,
                "table02_metrics": table_summary,
                "table02_artifacts": table_paths,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
