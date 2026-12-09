"""Training loop for padded, native-cadence time-aware batches."""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, replace

import numpy as np
import torch
from torch import nn

from .losses import error_sums, loss_fn
from ..evaluation.metrics import finalize_raw_metrics, merge_metric_summary, raw_metric_summary
from ..utils import has_tqdm, progress


CHANNEL_PRINT_NAMES = ("disp", "speed", "coh")


def _to_device(batch, device):
    return tuple(
        item.to(device, non_blocking=device.type == "cuda") for item in batch
    )


def _channel_mean(values_hc: np.ndarray, counts_hc: np.ndarray) -> np.ndarray:
    return values_hc.sum(axis=0) / np.maximum(counts_hc.sum(axis=0), 1.0)


def _format_channel_values(prefix: str, values: np.ndarray) -> str:
    names = CHANNEL_PRINT_NAMES[: len(values)]
    return prefix + "[" + ",".join(f"{name}={float(value):.4f}" for name, value in zip(names, values)) + "]"


def _finite_mean(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(array)
    return float(np.mean(array[finite])) if finite.any() else float("nan")


def _equal_horizon_displacement_rmse(validation: dict) -> float:
    """Raw-unit displacement RMSE averaged equally across horizons.

    This is the paper-facing primary metric shared with FBM3-Net.  It is kept
    separate from the normalized, long-horizon-weighted validation score used
    to select checkpoints.
    """

    return _finite_mean(
        np.asarray(validation["rmse_raw_by_horizon_channel"], dtype=np.float64)[
            :, 0
        ]
    )


def _format_displacement_horizons(
    horizons: np.ndarray,
    validation: dict,
) -> str:
    values = np.asarray(
        validation["rmse_raw_by_horizon_channel"], dtype=np.float64
    )[:, 0]
    return "/".join(
        f"{int(round(float(horizon)))}m={float(value):.4f}"
        for horizon, value in zip(horizons, values)
    )


def _display_model_name(model_label: str) -> str:
    return {
        "patch_transformer": "PatchTST-Fusion",
        "time_aware_tcn": "Time-Aware TCN",
        "tcn_pinn": "TCN-PINN",
        "standalone_pinn": "Standalone PINN",
        "unistk_net": "UniSTK-Net",
        "adaptive_method": "Data-Phy Fusion Method",
        "adaptive_dpc_bpinn": "Adaptive DPC-BPINN",
    }.get(str(model_label), str(model_label))


def _domain_stat_tensor(stat, device):
    stat_t = torch.as_tensor(stat, device=device, dtype=torch.float32)
    if stat_t.ndim == 1:
        stat_t = stat_t[None]
    return stat_t


def _last_observed_dt_minutes(elapsed: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
    """Return the last native sampling interval for each padded sequence."""

    if elapsed.shape[1] < 2:
        return torch.ones(elapsed.shape[0], device=elapsed.device, dtype=elapsed.dtype)
    dt = elapsed[:, -1] - elapsed[:, -2]
    valid = (~padding_mask[:, -1]) & (~padding_mask[:, -2]) & torch.isfinite(dt) & (dt > 1e-6)
    fallback = torch.ones_like(dt)
    positive = dt[valid]
    if int(positive.numel()) > 0:
        fallback = torch.full_like(dt, float(torch.median(positive).detach()))
    return torch.where(valid, dt, fallback).clamp_min(1e-3)


@torch.no_grad()
def eval_time_aware(model, loader, cfg, device, norm_mean, norm_std, horizons, target_mean=None, target_std=None):
    model.eval()
    total = count = 0
    abs_sum = sq_sum = denom = 0.0
    raw_summary = None
    blend_sum = physics_sum = None
    innovation_sum = physics_agreement_sum = None
    sq_hc = raw_sq_hc = count_hc = None
    gate_count = 0
    mean_t = torch.as_tensor(norm_mean, device=device, dtype=torch.float32)
    std_t = torch.as_tensor(norm_std, device=device, dtype=torch.float32)
    if mean_t.ndim == 1:
        mean_t = mean_t[None]
        std_t = std_t[None]
    target_mean_t = torch.as_tensor(
        norm_mean if target_mean is None else target_mean,
        device=device,
        dtype=torch.float32,
    )
    target_std_t = torch.as_tensor(
        norm_std if target_std is None else target_std,
        device=device,
        dtype=torch.float32,
    )
    if target_mean_t.ndim == 1:
        target_mean_t = target_mean_t[None]
        target_std_t = target_std_t[None]
    dual_abs = dual_count = None
    if getattr(cfg, "dual_anchor", False):
        shape = (target_std_t.shape[0], len(horizons))
        dual_abs = torch.zeros((*shape, 2), dtype=torch.float64, device=device)
        dual_count = torch.zeros(shape, dtype=torch.float64, device=device)
    for batch in loader:
        x, elapsed, padding_mask, y, target_mask, actual_horizons, domains = _to_device(batch, device)
        mean, log_var, _, _, blend, physics_gate, _, physics = model(
            x, elapsed, padding_mask, actual_horizons, domains
        )
        innovation_gate = getattr(model, "last_causal_innovation_gate", None)
        physics_agreement = getattr(model, "last_physics_agreement", None)
        physics = physics.detach()
        last_state = x[:, -1, : mean.shape[-1]]
        value = loss_fn(
            mean,
            log_var,
            y,
            target_mask,
            cfg,
            physics,
            (
                model.bayesian_kl()
                if float(getattr(cfg, "lambda_kl", 0.0)) > 0.0
                else None
            ),
            last_state=last_state,
            physics_constraint_weight=physics_gate,
            horizon_minutes=actual_horizons,
            norm_mean=mean_t,
            norm_std=std_t,
            target_mean=target_mean_t,
            target_std=target_std_t,
            domain_ids=domains,
            last_dt_minutes=_last_observed_dt_minutes(elapsed, padding_mask),
        )
        batch_count = len(x)
        count += batch_count
        valid_hc = target_mask[:, :, None].to(mean.dtype).expand_as(mean)
        if sq_hc is None:
            sq_hc = np.zeros((mean.shape[1], mean.shape[2]), dtype=np.float64)
            raw_sq_hc = np.zeros_like(sq_hc)
            count_hc = np.zeros_like(sq_hc)
        if blend_sum is None:
            blend_sum = np.zeros((blend.shape[1], blend.shape[2]), dtype=np.float64)
            physics_sum = np.zeros_like(blend_sum)
        err_norm = mean - y
        if dual_abs is not None:
            # Targets are scaled using training rows of the corresponding donor.
            # Each represented site and lead contributes equally to checkpoint selection.
            abs_dc = err_norm[..., [0, 2]].abs().masked_fill(~target_mask.bool()[..., None], 0)
            dual_abs.index_add_(0, domains, abs_dc.to(dual_abs.dtype))
            dual_count.index_add_(0, domains, target_mask.to(dual_count.dtype))
        batch_std_hc = target_std_t[domains.clamp(0, target_std_t.shape[0] - 1)][:, None, :]
        masked_error = err_norm * valid_hc
        batch_sq_hc = (err_norm.square() * valid_hc).sum(dim=0)
        batch_raw_sq_hc = (
            (err_norm * batch_std_hc).square() * valid_hc
        ).sum(dim=0)
        batch_count_hc = valid_hc.sum(dim=0)
        has_dynamic_gates = (
            innovation_gate is not None and physics_agreement is not None
        )
        payload_tensors = [
            torch.stack(
                (
                    value.detach() * batch_count,
                    masked_error.abs().sum(),
                    masked_error.square().sum(),
                    valid_hc.sum(),
                )
            ),
            batch_sq_hc.flatten(),
            batch_raw_sq_hc.flatten(),
            batch_count_hc.flatten(),
            blend.sum(dim=0).flatten(),
            physics_gate.sum(dim=0).flatten(),
        ]
        if has_dynamic_gates:
            payload_tensors.extend(
                (
                    innovation_gate.sum(dim=0).flatten(),
                    physics_agreement.sum(dim=0).flatten(),
                )
            )
        metric_payload = torch.cat(payload_tensors).to(
            dtype=torch.float64
        ).cpu().numpy()
        total += float(metric_payload[0])
        abs_sum += float(metric_payload[1])
        sq_sum += float(metric_payload[2])
        denom += float(metric_payload[3])
        cursor = 4
        horizon_channel_count = int(batch_sq_hc.numel())
        sq_hc += metric_payload[
            cursor : cursor + horizon_channel_count
        ].reshape(sq_hc.shape)
        cursor += horizon_channel_count
        raw_sq_hc += metric_payload[
            cursor : cursor + horizon_channel_count
        ].reshape(raw_sq_hc.shape)
        cursor += horizon_channel_count
        count_hc += metric_payload[
            cursor : cursor + horizon_channel_count
        ].reshape(count_hc.shape)
        cursor += horizon_channel_count
        gate_elements = int(blend_sum.size)
        blend_sum += metric_payload[cursor : cursor + gate_elements].reshape(
            blend_sum.shape
        )
        cursor += gate_elements
        physics_sum += metric_payload[
            cursor : cursor + gate_elements
        ].reshape(physics_sum.shape)
        cursor += gate_elements
        if has_dynamic_gates:
            if innovation_sum is None:
                innovation_sum = np.zeros_like(blend_sum)
                physics_agreement_sum = np.zeros_like(blend_sum)
            innovation_sum += metric_payload[
                cursor : cursor + gate_elements
            ].reshape(innovation_sum.shape)
            cursor += gate_elements
            physics_agreement_sum += metric_payload[
                cursor : cursor + gate_elements
            ].reshape(physics_agreement_sum.shape)
        batch_mean = mean_t[domains.clamp(0, mean_t.shape[0] - 1)][:, None, :]
        batch_std = std_t[domains.clamp(0, std_t.shape[0] - 1)][:, None, :]
        batch_target_mean = target_mean_t[domains.clamp(0, target_mean_t.shape[0] - 1)][:, None, :]
        batch_target_std = target_std_t[domains.clamp(0, target_std_t.shape[0] - 1)][:, None, :]
        raw_summary = merge_metric_summary(
            raw_summary,
            raw_metric_summary(
                mean,
                y,
                target_mask,
                batch_mean,
                batch_std,
                target_mean=batch_target_mean,
                target_std=batch_target_std,
                last_state=last_state,
            ),
        )
        gate_count += len(x)
    mse_hc = sq_hc / np.maximum(count_hc, 1.0)
    rmse_hc = np.sqrt(mse_hc)
    mse_channel = _channel_mean(sq_hc, count_hc)
    rmse_channel = np.sqrt(mse_channel)
    raw_mse_hc = raw_sq_hc / np.maximum(count_hc, 1.0)
    raw_rmse_hc = np.sqrt(raw_mse_hc)
    raw_mse_channel = _channel_mean(raw_sq_hc, count_hc)
    raw_rmse_channel = np.sqrt(raw_mse_channel)
    dual_scores = {}
    if dual_abs is not None:
        valid_cells = dual_count > 0
        if not valid_cells.any():
            raise ValueError("No valid validation targets for joint displacement and coherence selection")
        per_cell = dual_abs[valid_cells] / dual_count[valid_cells].unsqueeze(1)
        dual_scores["dual_anchor_site_horizon_mae"] = float(per_cell.mean().item())
    return {
        **dual_scores,
        "objective": total / max(count, 1),
        "mae_norm": abs_sum / max(denom, 1.0),
        "rmse_norm": math.sqrt(sq_sum / max(denom, 1.0)),
        "raw_metrics": finalize_raw_metrics(raw_summary, horizons),
        "blend_gate": blend_sum / max(gate_count, 1),
        "physics_gate": physics_sum / max(gate_count, 1),
        "causal_innovation_gate": (
            innovation_sum / max(gate_count, 1)
            if innovation_sum is not None
            else np.full_like(blend_sum, np.nan)
        ),
        "physics_agreement": (
            physics_agreement_sum / max(gate_count, 1)
            if physics_agreement_sum is not None
            else np.full_like(blend_sum, np.nan)
        ),
        "mse_norm_by_horizon_channel": mse_hc,
        "rmse_norm_by_horizon_channel": rmse_hc,
        "mse_norm_by_channel": mse_channel,
        "rmse_norm_by_channel": rmse_channel,
        "mse_raw_by_horizon_channel": raw_mse_hc,
        "rmse_raw_by_horizon_channel": raw_rmse_hc,
        "mse_raw_by_channel": raw_mse_channel,
        "rmse_raw_by_channel": raw_rmse_channel,
    }


def train_time_aware(
    model, train_loader, val_loader, cfg, device, out, norm_mean, norm_std, horizons,
    model_label="adaptive_dpc_bpinn",
    target_mean=None,
    target_std=None,
):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler_patience = max(1, min(3, cfg.patience // 4))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=scheduler_patience,
        min_lr=cfg.min_learning_rate,
    )
    best = math.inf
    bad_epochs = 0
    history = []
    best_history_row = None
    checkpoint = out / f"best_{model_label}.pt"
    checkpoint_selection_mode = str(
        getattr(model, "checkpoint_selection_mode", "normalized_worst_horizon")
    )
    minimum_training_epochs = max(
        0, min(int(getattr(model, "minimum_training_epochs", 0)), int(cfg.epochs))
    )
    mean_t_train = _domain_stat_tensor(norm_mean, device)
    std_t_train = _domain_stat_tensor(norm_std, device)
    target_mean_t_train = _domain_stat_tensor(norm_mean if target_mean is None else target_mean, device)
    target_std_t_train = _domain_stat_tensor(norm_std if target_std is None else target_std, device)

    # Epoch 0 diagnostic: before any gradient update, report the random /
    # prior-initialized model quality.  This makes it obvious whether later
    # improvements come from learning, from a strong physics prior, or from
    # accidentally over-constrained initialization.
    initial_validation_started = time.perf_counter()
    print(
        f"startup_stage=initial_validation model={_display_model_name(model_label)} "
        "status=starting",
        flush=True,
    )
    initial_validation = eval_time_aware(
        model,
        val_loader,
        cfg,
        device,
        norm_mean,
        norm_std,
        horizons,
        target_mean=target_mean,
        target_std=target_std,
    )
    print(
        f"startup_stage=initial_validation model={_display_model_name(model_label)} "
        f"status=completed seconds={time.perf_counter() - initial_validation_started:.2f}",
        flush=True,
    )
    initial_horizon_weight = np.linspace(1.0, cfg.horizon_loss_max, len(horizons), dtype=np.float64)
    if len(horizons) > 1:
        initial_horizon_weight *= np.linspace(1.0, float(cfg.long_horizon_selection_boost), len(horizons))
    initial_disp_rmse_by_horizon = initial_validation["rmse_norm_by_horizon_channel"][:, 0]
    initial_average_selection = float(
        np.sum(initial_disp_rmse_by_horizon * initial_horizon_weight)
        / np.sum(initial_horizon_weight)
    )
    initial_worst_group_selection = float(np.max(initial_disp_rmse_by_horizon))
    initial_worst_weight = float(np.clip(cfg.worst_group_selection_weight, 0.0, 1.0))
    initial_selection_score = (
        (1.0 - initial_worst_weight) * initial_average_selection
        + initial_worst_weight * initial_worst_group_selection
    )
    initial_auxiliary_mean_selection = (
        float(np.nanmean(initial_validation["rmse_norm_by_horizon_channel"][:, 1:]))
        if initial_validation["rmse_norm_by_horizon_channel"].shape[1] > 1
        else float("nan")
    )
    initial_mean_rmse = _equal_horizon_displacement_rmse(initial_validation)
    if checkpoint_selection_mode == "raw_equal_horizon_displacement_rmse":
        initial_selection_score = initial_mean_rmse
    initial_displacement_score = initial_selection_score
    if checkpoint_selection_mode == "dual_anchor_site_horizon_mae":
        initial_selection_score = initial_validation[checkpoint_selection_mode]
    initial_row = {
        "epoch": 0,
        "initial_random_or_prior_state": True,
        "train_objective": float("nan"),
        "train_mae_norm": float("nan"),
        "train_rmse_norm": float("nan"),
        "val_objective": initial_validation["objective"],
        "val_mae_norm": initial_validation["mae_norm"],
        "val_rmse_norm": initial_validation["rmse_norm"],
        "val_mse_norm_displacement": float(initial_validation["mse_norm_by_channel"][0]),
        "val_mse_norm_speed": (
            float(initial_validation["mse_norm_by_channel"][1])
            if len(initial_validation["mse_norm_by_channel"]) > 1
            else float("nan")
        ),
        "val_mse_norm_coherence": (
            float(initial_validation["mse_norm_by_channel"][2])
            if len(initial_validation["mse_norm_by_channel"]) > 2
            else float("nan")
        ),
        "val_rmse_norm_displacement": float(initial_validation["rmse_norm_by_channel"][0]),
        "val_rmse_norm_speed": (
            float(initial_validation["rmse_norm_by_channel"][1])
            if len(initial_validation["rmse_norm_by_channel"]) > 1
            else float("nan")
        ),
        "val_rmse_norm_coherence": (
            float(initial_validation["rmse_norm_by_channel"][2])
            if len(initial_validation["rmse_norm_by_channel"]) > 2
            else float("nan")
        ),
        "val_rmse_raw_displacement": float(initial_validation["rmse_raw_by_channel"][0]),
        "val_rmse_raw_speed": (
            float(initial_validation["rmse_raw_by_channel"][1])
            if len(initial_validation["rmse_raw_by_channel"]) > 1
            else float("nan")
        ),
        "val_rmse_raw_coherence": (
            float(initial_validation["rmse_raw_by_channel"][2])
            if len(initial_validation["rmse_raw_by_channel"]) > 2
            else float("nan")
        ),
        "val_average_selection_score": initial_average_selection,
        "val_worst_group_selection_score": initial_worst_group_selection,
        "val_selection_score": initial_selection_score,
        "val_displacement_selection_score": initial_displacement_score,
        "val_displacement_worst_horizon_rmse_norm": initial_worst_group_selection,
        "val_auxiliary_rmse_norm_mean": initial_auxiliary_mean_selection,
        "val_mean_rmse_raw_displacement_equal_horizon": initial_mean_rmse,
        "checkpoint_selection_mode": checkpoint_selection_mode,
        "lr": optimizer.param_groups[0]["lr"],
    }
    for horizon_index, horizon in enumerate(horizons):
        initial_row[
            f"val_rmse_raw_displacement_h{int(round(float(horizon)))}"
        ] = float(
            initial_validation["rmse_raw_by_horizon_channel"][horizon_index, 0]
        )
    history.append(initial_row)
    print(
        f"Model {_display_model_name(model_label)} | Epoch 000/{cfg.epochs:03d} | "
        f"Val Mean RMSE↓={initial_mean_rmse:.4f} | "
        f"Disp {_format_displacement_horizons(horizons, initial_validation)} | "
        f"Speed/Coh RMSE↓="
        f"{initial_validation['rmse_raw_by_channel'][1]:.4f}/"
        f"{initial_validation['rmse_raw_by_channel'][2]:.4f} | "
        f"Select↓={initial_selection_score:.4f} | initialization",
        flush=True,
    )

    for epoch in range(1, cfg.epochs + 1):
        if hasattr(train_loader.dataset, "set_epoch"):
            train_loader.dataset.set_epoch(epoch - 1)
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch - 1)
        model.train()
        # Only the proposed BPINN owns a non-zero physics likelihood.  The
        # Patch-Transformer and Adaptive baseline share this loop but must not
        # be labelled as being in a physics warmup phase in the training log.
        uses_physics_likelihood = float(getattr(cfg, "lambda_physics", 0.0)) > 0.0 or float(
            getattr(cfg, "lambda_kinematic_consistency", 0.0)
        ) > 0.0
        physics_warmup_active = uses_physics_likelihood and int(epoch) <= max(
            int(getattr(cfg, "physics_warmup_epochs", 0)), 0
        )
        loss_cfg = (
            replace(cfg, lambda_physics=0.0, lambda_kinematic_consistency=0.0)
            if physics_warmup_active
            else cfg
        )
        total = count = 0
        epoch_started = time.time()
        abs_sum = sq_sum = denom = 0.0
        sq_hc = raw_sq_hc = count_hc = None
        batches = progress(train_loader, desc=f"epoch {epoch:03d}", leave=False, dynamic_ncols=True)
        for batch in batches:
            x, elapsed, padding_mask, y, target_mask, actual_horizons, domains = _to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            mean, log_var, _, _, _, physics_gate, _, physics = model(
                x, elapsed, padding_mask, actual_horizons, domains
            )
            physics = physics.detach()
            last_state = x[:, -1, : mean.shape[-1]]
            loss = loss_fn(
                mean,
                log_var,
                y,
                target_mask,
                loss_cfg,
                physics,
                (
                    model.bayesian_kl()
                    if float(getattr(loss_cfg, "lambda_kl", 0.0)) > 0.0
                    else None
                ),
                last_state=last_state,
                physics_constraint_weight=physics_gate,
                horizon_minutes=actual_horizons,
                norm_mean=mean_t_train,
                norm_std=std_t_train,
                target_mean=target_mean_t_train,
                target_std=target_std_t_train,
                domain_ids=domains,
                last_dt_minutes=_last_observed_dt_minutes(elapsed, padding_mask),
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            batch_count = len(x)
            count += batch_count
            valid_hc = target_mask[:, :, None].to(mean.dtype).expand_as(mean)
            if sq_hc is None:
                sq_hc = np.zeros((mean.shape[1], mean.shape[2]), dtype=np.float64)
                raw_sq_hc = np.zeros_like(sq_hc)
                count_hc = np.zeros_like(sq_hc)
            err_norm = mean.detach() - y
            batch_std_hc = target_std_t_train[domains.clamp(0, target_std_t_train.shape[0] - 1)][:, None, :]
            masked_error = err_norm * valid_hc
            batch_sq_hc = (err_norm.square() * valid_hc).sum(dim=0)
            batch_raw_sq_hc = (
                (err_norm * batch_std_hc).square() * valid_hc
            ).sum(dim=0)
            batch_count_hc = valid_hc.sum(dim=0)
            # One host transfer replaces the former loss.item(), three
            # error_sums().item() calls and three cpu().numpy() calls. The
            # loss, gradients, optimizer updates and metric definitions are
            # unchanged; only logging/statistics synchronization is fused.
            scalar_count = 4
            metric_payload = torch.cat(
                (
                    torch.stack(
                        (
                            loss.detach() * batch_count,
                            masked_error.abs().sum(),
                            masked_error.square().sum(),
                            valid_hc.sum(),
                        )
                    ),
                    batch_sq_hc.flatten(),
                    batch_raw_sq_hc.flatten(),
                    batch_count_hc.flatten(),
                )
            ).to(dtype=torch.float64).cpu().numpy()
            total += float(metric_payload[0])
            abs_sum += float(metric_payload[1])
            sq_sum += float(metric_payload[2])
            denom += float(metric_payload[3])
            horizon_channel_count = int(batch_sq_hc.numel())
            sq_start = scalar_count
            raw_start = sq_start + horizon_channel_count
            count_start = raw_start + horizon_channel_count
            sq_hc += metric_payload[sq_start:raw_start].reshape(sq_hc.shape)
            raw_sq_hc += metric_payload[raw_start:count_start].reshape(
                raw_sq_hc.shape
            )
            count_hc += metric_payload[
                count_start : count_start + horizon_channel_count
            ].reshape(count_hc.shape)
            if has_tqdm():
                batches.set_postfix(obj=f"{total / max(count, 1):.4f}", rmse=f"{math.sqrt(sq_sum / max(denom, 1.0)):.4f}")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds = float(time.time() - epoch_started)
        train_samples_per_second = float(count / max(train_seconds, 1e-9))
        validation = eval_time_aware(
            model,
            val_loader,
            cfg,
            device,
            norm_mean,
            norm_std,
            horizons,
            target_mean=target_mean,
            target_std=target_std,
        )
        train_mse_channel = _channel_mean(sq_hc, count_hc)
        train_rmse_channel = np.sqrt(train_mse_channel)
        train_raw_mse_channel = _channel_mean(raw_sq_hc, count_hc)
        train_raw_rmse_channel = np.sqrt(train_raw_mse_channel)
        horizon_weight = np.linspace(1.0, cfg.horizon_loss_max, len(horizons), dtype=np.float64)
        if len(horizons) > 1:
            horizon_weight *= np.linspace(1.0, float(cfg.long_horizon_selection_boost), len(horizons))
        # Model selection is intentionally displacement-first.  Speed and
        # coherence are auxiliary physical signals; their normalized losses are
        # still logged, but they should not decide early stopping for a
        # displacement forecasting paper.
        disp_rmse_by_horizon = validation["rmse_norm_by_horizon_channel"][:, 0]
        average_selection = float(
            np.sum(disp_rmse_by_horizon * horizon_weight)
            / np.sum(horizon_weight)
        )
        worst_group_selection = float(np.max(disp_rmse_by_horizon))
        worst_weight = float(np.clip(cfg.worst_group_selection_weight, 0.0, 1.0))
        selection_score = (1.0 - worst_weight) * average_selection + worst_weight * worst_group_selection
        auxiliary_mean_selection = (
            float(np.nanmean(validation["rmse_norm_by_horizon_channel"][:, 1:]))
            if validation["rmse_norm_by_horizon_channel"].shape[1] > 1
            else float("nan")
        )
        val_mean_rmse = _equal_horizon_displacement_rmse(validation)
        if checkpoint_selection_mode == "raw_equal_horizon_displacement_rmse":
            # The standalone PINN is a displacement-forecasting benchmark.
            # Select exactly the raw, equal-horizon metric reported in the
            # paper so a genuinely better late epoch cannot be replaced by an
            # earlier checkpoint due to source-specific normalization scales.
            selection_score = val_mean_rmse
        displacement_score = selection_score
        if checkpoint_selection_mode == "dual_anchor_site_horizon_mae":
            selection_score = validation[checkpoint_selection_mode]
        innovation_values = validation.get("causal_innovation_gate")
        agreement_values = validation.get("physics_agreement")
        causal_innovation_mean = (
            float(np.nanmean(innovation_values))
            if innovation_values is not None and np.isfinite(innovation_values).any()
            else float("nan")
        )
        physics_agreement_mean = (
            float(np.nanmean(agreement_values))
            if agreement_values is not None and np.isfinite(agreement_values).any()
            else float("nan")
        )
        scheduler.step(selection_score)
        row = {
            "epoch": epoch,
            "physics_warmup_active": bool(physics_warmup_active),
            "train_objective": total / max(count, 1),
            "train_mae_norm": abs_sum / max(denom, 1.0),
            "train_rmse_norm": math.sqrt(sq_sum / max(denom, 1.0)),
            "val_objective": validation["objective"],
            "val_mae_norm": validation["mae_norm"],
            "val_rmse_norm": validation["rmse_norm"],
            "train_mse_norm_displacement": float(train_mse_channel[0]),
            "train_mse_norm_speed": float(train_mse_channel[1]) if len(train_mse_channel) > 1 else float("nan"),
            "train_mse_norm_coherence": float(train_mse_channel[2]) if len(train_mse_channel) > 2 else float("nan"),
            "train_rmse_norm_displacement": float(train_rmse_channel[0]),
            "train_rmse_norm_speed": float(train_rmse_channel[1]) if len(train_rmse_channel) > 1 else float("nan"),
            "train_rmse_norm_coherence": float(train_rmse_channel[2]) if len(train_rmse_channel) > 2 else float("nan"),
            "val_mse_norm_displacement": float(validation["mse_norm_by_channel"][0]),
            "val_mse_norm_speed": float(validation["mse_norm_by_channel"][1]) if len(validation["mse_norm_by_channel"]) > 1 else float("nan"),
            "val_mse_norm_coherence": float(validation["mse_norm_by_channel"][2]) if len(validation["mse_norm_by_channel"]) > 2 else float("nan"),
            "val_rmse_norm_displacement": float(validation["rmse_norm_by_channel"][0]),
            "val_rmse_norm_speed": float(validation["rmse_norm_by_channel"][1]) if len(validation["rmse_norm_by_channel"]) > 1 else float("nan"),
            "val_rmse_norm_coherence": float(validation["rmse_norm_by_channel"][2]) if len(validation["rmse_norm_by_channel"]) > 2 else float("nan"),
            "train_rmse_raw_displacement": float(train_raw_rmse_channel[0]),
            "train_rmse_raw_speed": float(train_raw_rmse_channel[1]) if len(train_raw_rmse_channel) > 1 else float("nan"),
            "train_rmse_raw_coherence": float(train_raw_rmse_channel[2]) if len(train_raw_rmse_channel) > 2 else float("nan"),
            "val_rmse_raw_displacement": float(validation["rmse_raw_by_channel"][0]),
            "val_rmse_raw_speed": float(validation["rmse_raw_by_channel"][1]) if len(validation["rmse_raw_by_channel"]) > 1 else float("nan"),
            "val_rmse_raw_coherence": float(validation["rmse_raw_by_channel"][2]) if len(validation["rmse_raw_by_channel"]) > 2 else float("nan"),
            "val_average_selection_score": average_selection,
            "val_worst_group_selection_score": worst_group_selection,
            "val_selection_score": selection_score,
            "val_displacement_selection_score": displacement_score,
            "val_displacement_worst_horizon_rmse_norm": worst_group_selection,
            "val_auxiliary_rmse_norm_mean": auxiliary_mean_selection,
            "val_mean_rmse_raw_displacement_equal_horizon": val_mean_rmse,
            "checkpoint_selection_mode": checkpoint_selection_mode,
            "val_causal_innovation_gate_mean": causal_innovation_mean,
            "val_physics_agreement_mean": physics_agreement_mean,
            "train_seconds": train_seconds,
            "train_samples_per_second": train_samples_per_second,
            "lr": optimizer.param_groups[0]["lr"],
        }
        for horizon_index, horizon in enumerate(horizons):
            row[
                f"val_rmse_raw_displacement_h{int(round(float(horizon)))}"
            ] = float(
                validation["rmse_raw_by_horizon_channel"][horizon_index, 0]
            )
        history.append(row)
        improved = selection_score < best - 1e-6
        next_bad_epochs = 0 if improved else bad_epochs + 1
        if improved:
            status = "BEST"
        elif next_bad_epochs >= cfg.patience and epoch < minimum_training_epochs:
            status = f"minimum_epoch={minimum_training_epochs}"
        else:
            status = f"wait={next_bad_epochs}/{cfg.patience}"
        print(
            f"Model {_display_model_name(model_label)} | "
            f"Epoch {epoch:03d}/{cfg.epochs:03d} | "
            f"Val Mean RMSE↓={val_mean_rmse:.4f} | "
            f"Disp {_format_displacement_horizons(horizons, validation)} | "
            f"Speed/Coh RMSE↓={validation['rmse_raw_by_channel'][1]:.4f}/"
            f"{validation['rmse_raw_by_channel'][2]:.4f} | "
            f"Select↓={selection_score:.4f} | {status} | "
            f"{train_samples_per_second:,.0f} sample/s",
            flush=True,
        )
        if improved:
            best = selection_score
            best_history_row = row
            bad_epochs = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": asdict(cfg),
                    "model_label": str(model_label),
                    "public_model_name": _display_model_name(model_label),
                    "model_class": model.__class__.__name__,
                    "architecture_id": str(
                        getattr(model, "architecture_id", model.__class__.__name__)
                    ),
                    "best_val_selection_score": best,
                    "checkpoint_selection_mode": checkpoint_selection_mode,
                    "minimum_training_epochs": minimum_training_epochs,
                    "best_epoch": epoch,
                    "best_history_row": row,
                },
                checkpoint,
            )
        else:
            bad_epochs += 1
            if (
                bad_epochs >= cfg.patience
                and epoch >= minimum_training_epochs
            ):
                print(f"early_stop epoch={epoch}, best_val_selection_score={best:.6f}", flush=True)
                break
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    best_history_row = state.get("best_history_row", best_history_row)
    if best_history_row is None and history:
        best_history_row = min(history, key=lambda item: item["val_selection_score"])
    if best_history_row is not None:
        best_raw = np.asarray(
            [
                best_history_row.get("val_rmse_raw_displacement", float("nan")),
                best_history_row.get("val_rmse_raw_speed", float("nan")),
                best_history_row.get("val_rmse_raw_coherence", float("nan")),
            ],
            dtype=np.float64,
        )
        best_mean_rmse = float(
            best_history_row.get(
                "val_mean_rmse_raw_displacement_equal_horizon",
                float("nan"),
            )
        )
        best_horizon_text = "/".join(
            f"{int(round(float(horizon)))}m="
            f"{float(best_history_row.get(f'val_rmse_raw_displacement_h{int(round(float(horizon)))}', float('nan'))):.4f}"
            for horizon in horizons
        )
        print(
            f"Selected {_display_model_name(model_label)} | "
            f"epoch={int(best_history_row.get('epoch', -1)):03d} | "
            f"Val Mean RMSE↓={best_mean_rmse:.4f} | Disp {best_horizon_text} | "
            f"Speed/Coh RMSE↓={best_raw[1]:.4f}/{best_raw[2]:.4f} | "
            f"Select↓={float(best_history_row.get('val_selection_score', float('nan'))):.4f}",
            flush=True,
        )
    (out / f"training_history_{model_label}.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    return history
