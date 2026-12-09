from __future__ import annotations

import torch
import torch.nn.functional as F

from ..config import Config


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def _select_domain_stats(
    stat: torch.Tensor | None,
    domain_ids: torch.Tensor | None,
    reference: torch.Tensor,
) -> torch.Tensor | None:
    """Return per-sample normalization stats with shape ``[B, 1, C]``."""

    if stat is None:
        return None
    stat_t = torch.as_tensor(stat, dtype=reference.dtype, device=reference.device)
    if stat_t.ndim == 1:
        stat_t = stat_t[None]
    if domain_ids is None:
        selected = stat_t[:1].expand(reference.shape[0], -1)
    else:
        selected = stat_t[domain_ids.clamp(0, stat_t.shape[0] - 1)]
    return selected[:, None, : reference.shape[-1]]


def hybrid_prediction_to_raw(
    values: torch.Tensor,
    last_state: torch.Tensor,
    norm_mean: torch.Tensor,
    norm_std: torch.Tensor,
    target_mean: torch.Tensor | None,
    target_std: torch.Tensor | None,
    domain_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode hybrid forecast tensors to raw physical values.

    Channel 0 is a normalized anchor-relative displacement increment.  Other
    channels remain ordinary normalized future values.  The returned tensors
    are raw-scale future values and raw-scale last input states.
    """

    input_mean = _select_domain_stats(norm_mean, domain_ids, values)
    input_std = _select_domain_stats(norm_std, domain_ids, values)
    target_mean = norm_mean if target_mean is None else target_mean
    target_std = norm_std if target_std is None else target_std
    out_mean = _select_domain_stats(target_mean, domain_ids, values)
    out_std = _select_domain_stats(target_std, domain_ids, values)
    if input_mean is None or input_std is None or out_mean is None or out_std is None:
        raise ValueError("norm_mean and norm_std are required for hybrid raw decoding")
    input_std = input_std.clamp_min(1e-6)
    out_std = out_std.clamp_min(1e-6)
    raw = values * out_std + out_mean
    last_raw = last_state[:, None, : values.shape[-1]] * input_std + input_mean
    if values.shape[-1] >= 1:
        raw = raw.clone()
        raw[..., 0] = last_raw[..., 0] + values[..., 0] * out_std[..., 0] + out_mean[..., 0]
    return raw, last_raw


def correlation_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    channel_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    losses = []
    weights = []
    valid = mask[:, :, None].expand_as(pred)
    for channel in range(pred.shape[-1]):
        ok = valid[..., channel]
        if int(ok.sum()) < 3:
            continue
        p = pred[..., channel][ok]
        y = target[..., channel][ok]
        p = p - p.mean()
        y = y - y.mean()
        denom = torch.sqrt((p.square().sum() * y.square().sum()).clamp_min(1e-8))
        losses.append(1.0 - (p * y).sum() / denom)
        if channel_weight is None:
            weights.append(pred.new_tensor(1.0))
        else:
            weights.append(channel_weight[channel].to(dtype=pred.dtype, device=pred.device))
    if not losses:
        return pred.new_tensor(0.0)
    stacked = torch.stack(losses)
    weight = torch.stack(weights).clamp_min(1e-8)
    return (stacked * weight).sum() / weight.sum()


def loss_fn(
    mean: torch.Tensor,
    log_var: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    cfg: Config,
    physics_reference: torch.Tensor | None = None,
    kl_term: torch.Tensor | None = None,
    last_state: torch.Tensor | None = None,
    physics_constraint_weight: torch.Tensor | None = None,
    horizon_minutes: torch.Tensor | None = None,
    norm_mean: torch.Tensor | None = None,
    norm_std: torch.Tensor | None = None,
    target_mean: torch.Tensor | None = None,
    target_std: torch.Tensor | None = None,
    domain_ids: torch.Tensor | None = None,
    last_dt_minutes: torch.Tensor | None = None,
):
    """Bayesian PINN objective with adaptive DPC-weighted physics likelihood.

    The supervised terms fit the forecast targets, the heteroscedastic NLL and
    KL term form the BPINN evidence-lower-bound surrogate, and the physical
    likelihood is weighted by the Dynamic Physics Constraint gate produced by
    the model.  The gate is detached so the network cannot win by simply
    turning the physical constraint off.
    """

    w = mask[:, :, None].to(mean.dtype)
    horizon_weight = torch.linspace(
        1.0, float(cfg.horizon_loss_max), mean.shape[1], device=mean.device, dtype=mean.dtype
    )[None, :, None]
    channel_weight = mean.new_tensor(
        [cfg.displacement_loss_weight, cfg.speed_loss_weight, cfg.coherence_loss_weight][
            : mean.shape[-1]
        ]
    )[None, None, :]
    # Cumulative displacement is the primary forecast target and remains
    # fully weighted at every horizon.  Speed/coherence are interval-quality
    # auxiliaries: reducing their *long-horizon* weight prevents noisy QiKe
    # 60/120-min labels from dominating the shared temporal encoder while
    # retaining short-horizon physical context for all learned models.
    horizon_channel_factor = torch.ones(
        (1, mean.shape[1], mean.shape[-1]), device=mean.device, dtype=mean.dtype
    )
    if mean.shape[-1] > 1:
        aux_end = float(max(0.0, min(1.0, cfg.auxiliary_long_horizon_discount)))
        auxiliary_decay = torch.linspace(
            1.0, aux_end, mean.shape[1], device=mean.device, dtype=mean.dtype
        )[None, :, None]
        horizon_channel_factor[..., 1:] = auxiliary_decay
    supervised_weight = w * horizon_weight * channel_weight * horizon_channel_factor
    huber = F.smooth_l1_loss(mean, target, beta=cfg.huber_delta, reduction="none")
    loss = masked_mean(huber, supervised_weight)

    # Proper heteroscedastic Gaussian NLL. Using softplus(log_var) here would
    # bias the variance term and produce unnecessarily broad intervals.
    nll = 0.5 * (torch.exp(-log_var) * (target - mean).square() + log_var)
    loss = loss + cfg.lambda_nll * masked_mean(nll, supervised_weight)

    # Penalize systematic horizon/channel under- or over-prediction. This is
    # computed on training/validation batches only and directly addresses the
    # long-horizon negative bias seen in the formal JinBao results.
    count_hc = w.sum(dim=0).clamp_min(1.0)
    bias_hc = ((mean - target) * w).sum(dim=0) / count_hc
    loss = loss + cfg.lambda_bias * torch.mean(
        bias_hc.square() * channel_weight.squeeze(0) * horizon_channel_factor.squeeze(0)
    )

    if mean.shape[1] > 1:
        pair_mask = (mask[:, 1:] & mask[:, :-1])[:, :, None].to(mean.dtype)
        pred_trend = mean[:, 1:] - mean[:, :-1]
        true_trend = target[:, 1:] - target[:, :-1]
        trend_channel_weight = channel_weight / channel_weight[:, :, :1].clamp_min(1e-8)
        loss = loss + cfg.lambda_trend * masked_mean(
            F.smooth_l1_loss(pred_trend, true_trend, reduction="none"),
            pair_mask
            * horizon_weight[:, 1:]
            * trend_channel_weight
            * horizon_channel_factor[:, 1:],
        )

    if last_state is not None and mean.shape[-1] >= 1 and cfg.lambda_displacement_increment > 0:
        disp_weight = mask.to(mean.dtype) * horizon_weight.squeeze(-1)
        # In the robust V3 forecast protocol the displacement channel is
        # already the current-anchor increment.  Speed/coherence remain future
        # value targets.
        pred_increment = mean[..., 0]
        true_increment = target[..., 0]
        increment_loss = F.smooth_l1_loss(pred_increment, true_increment, reduction="none")
        loss = loss + cfg.lambda_displacement_increment * masked_mean(increment_loss, disp_weight)

    if (
        last_state is not None
        and horizon_minutes is not None
        and norm_mean is not None
        and norm_std is not None
        and mean.shape[-1] >= 2
        and cfg.lambda_kinematic_consistency > 0
    ):
        # Raw-domain DPC auxiliary constraint:
        #   d(t+h) - d(t) ~= integral speed dt.
        # With only horizon targets available, approximate the integral using
        # the trapezoidal average of observed last speed and predicted future
        # speed.  Coherence acts as a reliability gate; when coherence is low,
        # the constraint is softened so noisy speed/coh targets do not damage
        # the displacement objective.
        stat_mean = _select_domain_stats(norm_mean, domain_ids, mean)
        stat_std = _select_domain_stats(norm_std, domain_ids, mean)
        if stat_mean is not None and stat_std is not None:
            stat_std = stat_std.clamp_min(1e-6)
            pred_raw, last_raw = hybrid_prediction_to_raw(
                mean,
                last_state,
                norm_mean,
                norm_std,
                target_mean,
                target_std,
                domain_ids,
            )
            horizon_raw = horizon_minutes.to(dtype=mean.dtype, device=mean.device).clamp_min(1e-3)
            if horizon_raw.ndim == 1:
                horizon_raw = horizon_raw[None].expand(mean.shape[0], -1)
            elif horizon_raw.ndim == 3:
                horizon_raw = horizon_raw.squeeze(-1)
            disp_delta = pred_raw[..., 0] - last_raw[..., 0]
            predicted_speed_for_constraint = pred_raw[..., 1]
            if bool(getattr(cfg, "kinematic_consistency_detach_speed", False)):
                # This constraint represents displacement conservation.  A
                # future interval speed label is not an integral measurement,
                # so it may inform the displacement branch without receiving
                # an artificial gradient from cumulative displacement.
                predicted_speed_for_constraint = predicted_speed_for_constraint.detach()
            avg_speed_rate = 0.5 * (last_raw[..., 1] + predicted_speed_for_constraint)
            reliability = torch.ones_like(disp_delta)
            if mean.shape[-1] >= 3:
                min_reliability = float(cfg.kinematic_consistency_min_coherence_weight)
                min_reliability = max(0.0, min(1.0, min_reliability))
                raw_coh = 0.5 * (last_raw[..., 2] + pred_raw[..., 2])
                reliability = min_reliability + (1.0 - min_reliability) * raw_coh.clamp(0.0, 1.0)
            kinematic_weight = mask.to(mean.dtype) * horizon_weight.squeeze(-1) * reliability
            # The forecasting dataset contract stores channel 1 as a
            # per-minute deformation rate.  Raw Excel speed values are
            # interval increments, but they are converted to rate during
            # preprocessing.  Therefore the kinematic displacement increment
            # over an h-minute horizon is speed_rate * h, independent of the
            # source cadence.
            expected_delta = avg_speed_rate * horizon_raw
            target_stat_std = _select_domain_stats(
                target_std if target_std is not None else norm_std,
                domain_ids,
                mean,
            )
            disp_scale = (
                target_stat_std[..., 0].clamp_min(1e-6)
                if target_stat_std is not None
                else stat_std[..., 0].clamp_min(1e-6)
            )
            kinematic_residual = (disp_delta - expected_delta) / disp_scale
            kinematic_loss = F.smooth_l1_loss(
                kinematic_residual,
                torch.zeros_like(kinematic_residual),
                beta=cfg.huber_delta,
                reduction="none",
            )
            loss = loss + cfg.lambda_kinematic_consistency * masked_mean(
                kinematic_loss,
                kinematic_weight,
            )

    if mean.shape[1] > 1 and mean.shape[-1] >= 1 and cfg.lambda_monotonic_displacement > 0:
        pair_mask_2d = (mask[:, 1:] & mask[:, :-1]).to(mean.dtype)
        # Landslide displacement is cumulative.  Keep this weak because sensor
        # noise can create tiny apparent reversals, but prevent long-horizon
        # collapse into decreasing trajectories.
        backward = F.relu(mean[:, :-1, 0] - mean[:, 1:, 0])
        loss = loss + cfg.lambda_monotonic_displacement * masked_mean(
            backward.square(),
            pair_mask_2d * horizon_weight.squeeze(-1)[:, 1:],
        )

    if mean.shape[1] > 1 and mean.shape[-1] >= 2 and cfg.lambda_speed_smoothness > 0:
        pair_mask_2d = (mask[:, 1:] & mask[:, :-1]).to(mean.dtype)
        pred_speed_delta = mean[:, 1:, 1] - mean[:, :-1, 1]
        true_speed_delta = target[:, 1:, 1] - target[:, :-1, 1]
        loss = loss + cfg.lambda_speed_smoothness * masked_mean(
            F.smooth_l1_loss(pred_speed_delta, true_speed_delta, reduction="none"),
            pair_mask_2d * horizon_channel_factor[:, 1:, 1],
        )

    correlation_channel_weight = (
        channel_weight * horizon_channel_factor.mean(dim=1, keepdim=True)
    ).squeeze(0).squeeze(0)
    loss = loss + cfg.lambda_corr * correlation_loss(mean, target, mask, correlation_channel_weight)

    if mean.shape[-1] >= 3:
        coh = mean[..., 2]
        loss = loss + cfg.lambda_coherence * torch.mean(F.relu(torch.abs(coh) - 4.0).square())

    # Physics-informed likelihood term from the Bayesian PINN ELBO.  The
    # displacement channel receives the strongest constraint; speed and
    # coherence retain enough freedom to correct an imperfect prior.
    if physics_reference is not None and cfg.lambda_physics > 0:
        physics_channel_weight = mean.new_ones(mean.shape[-1])
        if mean.shape[-1] >= 2:
            physics_channel_weight[1] = max(float(getattr(cfg, "physics_speed_weight", 0.05)), 0.0)
        if mean.shape[-1] >= 3:
            physics_channel_weight[2] = max(float(getattr(cfg, "physics_coherence_weight", 0.03)), 0.0)
        sigma = max(float(cfg.physics_noise_std), 1e-4)
        residual = (mean - physics_reference) / sigma
        if physics_constraint_weight is None:
            dynamic_constraint = torch.ones_like(mean)
        else:
            dynamic_constraint = physics_constraint_weight.detach().clamp(0.02, 1.0)
        # Gaussian physics likelihood from Damper-B-PINN Eq. 13-14, with an
        # adaptive constraint regulator.  The regulator is detached here so the
        # network cannot reduce the objective by trivially switching physics
        # off; it is still dynamically computed from residual reliance and
        # physics-expert agreement in the forward pass.
        phy_nll = 0.5 * residual.square() * physics_channel_weight * horizon_weight * dynamic_constraint
        loss = loss + cfg.lambda_physics * masked_mean(phy_nll, w)
    if kl_term is not None and cfg.lambda_kl > 0:
        loss = loss + cfg.lambda_kl * kl_term
    return loss


def error_sums(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> tuple[float, float, float]:
    w = mask[:, :, None].to(pred.dtype)
    err = (pred - target) * w
    values = torch.stack(
        (
            err.abs().sum(),
            err.square().sum(),
            w.sum() * pred.shape[-1],
        )
    ).detach().cpu().tolist()
    return float(values[0]), float(values[1]), float(values[2])
