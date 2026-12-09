"""Shared causal Linear-Trend displacement anchor for the four forecasters."""
from __future__ import annotations

import torch
from torch import nn


def _lead_matrix(horizon_minutes, batch_size):
    if horizon_minutes.ndim == 1:
        return horizon_minutes[None, :].expand(batch_size, -1)
    if horizon_minutes.ndim == 3:
        return horizon_minutes.squeeze(-1)
    return horizon_minutes


def _row_median(values, valid):
    if values.shape[1] == 0:
        return values.new_zeros(values.shape[0])
    ordered = values.masked_fill(~valid, torch.inf).sort(dim=1).values
    count = valid.sum(dim=1, keepdim=True)
    low = ordered.gather(1, ((count - 1).clamp_min(0) // 2))
    high = ordered.gather(1, count // 2)
    return torch.where(count > 0, 0.5 * (low + high), 0.).squeeze(1)


def _recent_median_absolute_rate(displacement, elapsed, valid):
    gaps = elapsed[:, 1:] - elapsed[:, :-1]
    rate_is_valid = (valid[:, :-1] & valid[:, 1:] & (gaps > 0) & (elapsed[:, 1:] >= -120.))
    differences = (displacement[:, 1:] - displacement[:, :-1]).abs()
    rates = differences / torch.where(rate_is_valid, gaps, 1.)
    return _row_median(rates, rate_is_valid)


def _weighted_slope(displacement, elapsed, support):
    # The last dimension is time. The hindcast call also has a horizon axis.
    time = torch.where(support, elapsed, 0.).to(torch.float64)
    values = torch.where(support, displacement, 0.).to(torch.float64)
    weights = torch.where(support, torch.exp(time / 120.), 0.)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
    time_centered = time - (time * weights).sum(dim=-1, keepdim=True)
    values_centered = values - (values * weights).sum(dim=-1, keepdim=True)
    numerator = (weights * time_centered * values_centered).sum(dim=-1)
    denominator = (weights * time_centered.square()).sum(dim=-1)
    supported = denominator > 1.0e-12
    slope = torch.where(supported, numerator / denominator.clamp_min(1.0e-12), 0.)
    return slope.to(displacement.dtype), supported


@torch.no_grad()
def linear_trend_geometry(raw, elapsed, padding_mask, horizon_minutes, backtrack_tolerance=0.35):
    """Return raw trend increments and history-derived correction scales in mm.

    The reference fits a time-weighted slope to real samples in the last
    120 minutes, falls back to the available history if fewer than two rows
    are in that interval, and applies the benchmark's displacement floor.
    """
    horizon = _lead_matrix(horizon_minutes, raw.shape[0]).to(dtype=raw.dtype, device=raw.device)
    observed = ~padding_mask
    recent = observed & (elapsed >= -120.)
    selected = torch.where(recent.sum(dim=1, keepdim=True) >= 2, recent, observed)
    finite = torch.isfinite(raw).all(dim=-1) & torch.isfinite(elapsed)
    fit_support = selected & finite
    displacement = raw[:, :, 0]
    slope, _ = _weighted_slope(displacement, elapsed, fit_support)
    last = displacement[:, -1, None]
    trend = torch.maximum(last + horizon * slope[:, None], last - backtrack_tolerance) - last
    rate = _recent_median_absolute_rate(displacement, elapsed, observed & finite).to(raw.dtype)
    scale = torch.maximum(trend.abs(), horizon.abs() * rate[:, None]).clamp_min(0.15)
    return trend, scale


@torch.no_grad()
def historical_trend_gate(raw, elapsed, padding_mask, horizon, scale, backtrack_tolerance):
    """Test the same WLS extrapolation from a past acquisition to the current origin."""
    valid = ~padding_mask & torch.isfinite(elapsed) & raw.isfinite().all(dim=-1)
    age = elapsed - elapsed[:, -1:]
    gaps = age[:, 1:] - age[:, :-1]
    cadence = _row_median(gaps, valid[:, :-1] & valid[:, 1:] & (gaps > 0))
    mismatch = (age[:, None, :] + horizon[:, :, None]).abs()
    mismatch = mismatch.masked_fill(~(valid & (age < 0))[:, None, :], torch.inf)
    distance, index = mismatch.min(dim=-1)
    past_time = age.gather(1, index)
    relative_time = age[:, None, :] - past_time[:, :, None]
    past = valid[:, None, :] & (relative_time <= 0.)
    recent = past & (relative_time >= -120.)
    support = torch.where(recent.sum(dim=-1, keepdim=True) >= 2, recent, past)
    displacement = raw[..., 0]
    slope, supported = _weighted_slope(displacement[:, None, :], relative_time, support)
    predicted = displacement.gather(1, index) + (-past_time * slope).clamp_min(-backtrack_tolerance)
    error = (displacement[:, -1:] - predicted).abs()
    matched = distance <= (0.5 * cadence[:, None]).clamp_min(2.)
    return torch.where(matched & supported & (horizon > 0.), error / (error + scale), 0.)


@torch.no_grad()
def coherence_history_anchor(raw_coherence, elapsed, padding_mask):
    """Physical coherence median per cell over the preceding 120 min, including the origin."""
    age = elapsed - elapsed[:, -1:]
    recent = ~padding_mask & torch.isfinite(raw_coherence) & (age >= -120.) & (age <= 0.)
    return _row_median(raw_coherence, recent).clamp(0., 1.)


def _coherence_forecast(raw, elapsed, padding_mask, score):
    coherence = raw[..., 2]
    anchor = coherence_history_anchor(coherence, elapsed, padding_mask)[:, None]
    last = coherence[:, -1:].clamp(0., 1.)
    age = elapsed - elapsed[:, -1:]
    recent = ~padding_mask & torch.isfinite(coherence) & (age >= -120.) & (age < 0.)
    scale = _row_median((coherence - last).abs(), recent)[:, None]
    # At zero choose an inward derivative, including when the anchor is 0 or 1.
    upward = (score > 0.) | ((score == 0.) & (anchor <= .5))
    room = torch.where(upward, 1. - anchor, anchor)
    return anchor + torch.minimum(room, scale) * torch.tanh(score)


class LinearTrendResidualForecaster(nn.Module):
    """Decode a backbone's signed displacement correction in physical units.

    The optional dual-anchor decoder also corrects the local coherence median and
    weights the displacement correction by a causal trend hindcast error.
    Keeping reconstruction on the prediction side lets existing losses and
    scorers consume the usual normalized displacement-increment prediction.
    """

    def __init__(self, backbone, clip_input=False, dual_anchor=False):
        super().__init__()
        self.backbone = backbone
        self.backbone.linear_residual_mode = True
        self.clip_input = bool(clip_input)
        self.dual_anchor = bool(dual_anchor)
        if self.dual_anchor:
            self.backbone.coherence_residual_mode = True
            readout, rows = self.backbone.coherence_residual_readout()
            with torch.no_grad():
                readout.weight[rows].zero_()
                readout.bias[rows].zero_()

    @property
    def architecture_id(self):
        model_id = getattr(self.backbone, "architecture_id", type(self.backbone).__name__)
        suffix = "dual_anchor" if self.dual_anchor else "linear_trend_residual"
        return f"{model_id}_{suffix}"

    @property
    def checkpoint_selection_mode(self):
        if self.dual_anchor:
            return "dual_anchor_site_horizon_mae"
        return getattr(self.backbone, "checkpoint_selection_mode", "normalized_worst_horizon")

    @checkpoint_selection_mode.setter
    def checkpoint_selection_mode(self, value):
        self.backbone.checkpoint_selection_mode = value

    @property
    def minimum_training_epochs(self):
        return getattr(self.backbone, "minimum_training_epochs", 0)

    @minimum_training_epochs.setter
    def minimum_training_epochs(self, value):
        self.backbone.minimum_training_epochs = value

    @property
    def last_causal_innovation_gate(self):
        return getattr(self.backbone, "last_causal_innovation_gate", None)

    @property
    def last_physics_agreement(self):
        return getattr(self.backbone, "last_physics_agreement", None)

    def bayesian_kl(self):
        return self.backbone.bayesian_kl()

    def forward(self, x, elapsed, padding_mask, horizon_minutes, domain_ids):
        backbone = self.backbone
        input_ids = domain_ids.clamp(0, backbone.domain_norm_mean.shape[0] - 1)
        input_mean = backbone.domain_norm_mean[input_ids, None, :3]
        input_std = backbone.domain_norm_std[input_ids, None, :3].clamp_min(1.0e-6)
        horizon = _lead_matrix(horizon_minutes, x.shape[0])
        raw = x[:, :, :3] * input_std + input_mean
        trend, scale = linear_trend_geometry(
            raw, elapsed, padding_mask, horizon,
            backbone.displacement_backtrack_tolerance,
        )
        backbone_input = x.clamp(-8., 8.) if self.clip_input else x
        mean, *details = backbone(backbone_input, elapsed, padding_mask, horizon, domain_ids)
        target_ids = domain_ids.clamp(0, backbone.target_norm_mean.shape[0] - 1)
        target_mean = backbone.target_norm_mean[target_ids, 0, None]
        target_std = backbone.target_norm_std[target_ids, 0, None].clamp_min(1.0e-6)
        raw_correction = mean[:, :, 0] * target_std
        limit = 1.5 * scale
        bounded = limit * torch.tanh(raw_correction / limit)
        other_channels = mean[:, :, 1:]
        if self.dual_anchor:
            bounded = bounded * historical_trend_gate(
                raw, elapsed, padding_mask, horizon, scale, backbone.displacement_backtrack_tolerance,
            )
            coherence = _coherence_forecast(raw, elapsed, padding_mask, mean[..., 2])
            coh_mean = backbone.target_norm_mean[target_ids, 2, None]
            coh_std = backbone.target_norm_std[target_ids, 2, None].clamp_min(1.0e-6)
            other_channels = torch.stack((mean[..., 1], (coherence - coh_mean) / coh_std), dim=-1)
        displacement = (trend + bounded - target_mean) / target_std
        prediction = torch.cat((displacement.unsqueeze(-1), other_channels), dim=-1)
        return (prediction, *details)
