"""Causal SFV-LSTM forecaster for GB-DInSAR deformation sequences.

The implementation follows the two-branch architecture requested for
``UniSTK-Net``:

1. causal grey-relation and Euclidean-deformation features are encoded by an
   LSTM to forecast the non-linear displacement component;
2. a differentiable Holt double-exponential smoother extrapolates the linear
   displacement component;
3. the two displacement components are recombined in raw physical units.

The project has no surveyed point coordinates.  Consequently, "Euclidean
distance" here is explicitly a distance in the observed deformation-feature
space between a point and causal field summaries.  It never uses radar column
indices as physical coordinates or as a neighbourhood graph.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ..config import Config


class SFVLSTMForecaster(nn.Module):
    """Spatial-deformation-feature LSTM plus double-exponential smoothing.

    ``sfv_feature_indices`` must refer to the nine causal field features in
    this order: global median (disp/speed/coherence), global IQR (three
    channels), and local-minus-global (three channels).  Those features are
    computed at each observed history row using training-approved point
    support; no future target row is consumed.
    """

    architecture_id = "unistk_sfv_lstm_des_v1"
    public_name = "UniSTK-Net"
    spatial_distance_semantics = "causal_deformation_feature_space_not_coordinates"
    linear_residual_mode = False
    coherence_residual_mode = False

    def coherence_residual_readout(self):
        return self.forecast_head[-1], 4  # Coherence mean in (channel, mean/log variance) order.

    def __init__(
        self,
        input_features: int,
        output_channels: int,
        horizon_minutes: np.ndarray,
        cfg: Config,
        norm_mean: np.ndarray,
        norm_std: np.ndarray,
        lookback_minutes: float,
        num_domains: int,
        sfv_feature_indices: tuple[int, ...],
        target_mean: np.ndarray | None = None,
        target_std: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        if output_channels < 1:
            raise ValueError("SFV-LSTM requires at least the displacement channel")
        if len(sfv_feature_indices) not in {0, 9}:
            raise ValueError(
                "sfv_feature_indices must be empty or contain the nine ordered "
                "causal global-field features"
            )

        self.input_features = int(input_features)
        self.output_channels = int(output_channels)
        self.horizons = int(len(horizon_minutes))
        self.lookback_minutes = max(float(lookback_minutes), 1.0)
        self.d_model = int(cfg.d_model)
        self.layers = max(1, int(cfg.transformer_layers))
        self.residual_scale = max(float(cfg.residual_scale), 0.1)
        self.displacement_increment_temperature = max(
            float(cfg.displacement_increment_temperature), 1e-4
        )
        self.displacement_backtrack_tolerance = max(
            float(cfg.displacement_backtrack_tolerance), 0.0
        )
        self.coherence_output_temperature = max(
            min(float(cfg.coherence_output_temperature), 0.02), 1e-4
        )
        self.sfv_feature_indices = tuple(int(index) for index in sfv_feature_indices)
        self.sfv_available = len(self.sfv_feature_indices) == 9

        mean = np.atleast_2d(np.asarray(norm_mean, dtype=np.float32))
        std = np.atleast_2d(np.asarray(norm_std, dtype=np.float32))
        target_mean_array = (
            mean
            if target_mean is None
            else np.atleast_2d(np.asarray(target_mean, dtype=np.float32))
        )
        target_std_array = (
            std
            if target_std is None
            else np.atleast_2d(np.asarray(target_std, dtype=np.float32))
        )
        self.register_buffer("domain_norm_mean", torch.as_tensor(mean))
        self.register_buffer("domain_norm_std", torch.as_tensor(std))
        self.register_buffer("target_norm_mean", torch.as_tensor(target_mean_array))
        self.register_buffer("target_norm_std", torch.as_tensor(target_std_array))
        self.register_buffer(
            "requested_horizon_minutes",
            torch.as_tensor(horizon_minutes, dtype=torch.float32).view(1, -1),
        )

        # Trainable smoothing coefficients remain bounded in (0, 1).  They are
        # fitted only through training batches together with the network.
        self.holt_level_logit = nn.Parameter(torch.logit(torch.tensor(0.35)))
        self.holt_trend_logit = nn.Parameter(torch.logit(torch.tensor(0.15)))

        gate_hidden = max(24, 2 * self.input_features)
        self.feature_gate = nn.Sequential(
            nn.Linear(self.input_features, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, self.input_features),
            nn.Sigmoid(),
        )
        # 9 supplied field features + 3 grey coefficients + 1 Euclidean norm.
        self.sfv_proj = nn.Sequential(
            nn.Linear(13, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
        )
        self.time_proj = nn.Sequential(
            nn.Linear(4, self.d_model), nn.GELU(), nn.Linear(self.d_model, self.d_model)
        )
        self.domain_embedding = nn.Embedding(max(1, int(num_domains)), self.d_model)
        self.input_proj = nn.Sequential(
            nn.Linear(self.input_features, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(
            input_size=self.d_model,
            hidden_size=self.d_model,
            num_layers=self.layers,
            dropout=float(cfg.dropout) if self.layers > 1 else 0.0,
            batch_first=True,
        )
        self.temporal_score = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, max(16, self.d_model // 2)),
            nn.Tanh(),
            nn.Linear(max(16, self.d_model // 2), 1),
        )
        self.horizon_proj = nn.Sequential(
            nn.Linear(4, self.d_model), nn.GELU(), nn.Linear(self.d_model, self.d_model)
        )
        forecast_dim = 3 * self.d_model
        self.forecast_head = nn.Sequential(
            nn.LayerNorm(forecast_dim),
            nn.Linear(forecast_dim, 2 * self.d_model),
            nn.GELU(),
            nn.Dropout(float(cfg.dropout)),
            nn.Linear(2 * self.d_model, 2 * self.output_channels),
        )
        self.nonlinear_gain_head = nn.Sequential(
            nn.LayerNorm(forecast_dim), nn.Linear(forecast_dim, 1)
        )
        nn.init.zeros_(self.nonlinear_gain_head[-1].weight)
        nn.init.zeros_(self.nonlinear_gain_head[-1].bias)

    def _domain_stats(self, domain_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        indices = domain_ids.clamp(0, self.domain_norm_mean.shape[0] - 1)
        return (
            self.domain_norm_mean[indices][:, None, :],
            self.domain_norm_std[indices][:, None, :].clamp_min(1e-6),
        )

    def _target_stats(self, domain_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        indices = domain_ids.clamp(0, self.target_norm_mean.shape[0] - 1)
        return (
            self.target_norm_mean[indices][:, None, :],
            self.target_norm_std[indices][:, None, :].clamp_min(1e-6),
        )

    def _time_features(
        self, elapsed: torch.Tensor, padding_mask: torch.Tensor
    ) -> torch.Tensor:
        age = (elapsed / self.lookback_minutes).clamp(-2.0, 0.0)
        dt = torch.zeros_like(elapsed)
        dt[:, 1:] = elapsed[:, 1:] - elapsed[:, :-1]
        dt = torch.where(padding_mask, torch.zeros_like(dt), dt)
        dt_scaled = torch.log1p(dt.clamp_min(0.0)) / math.log1p(self.lookback_minutes)
        return torch.stack(
            [age, dt_scaled, torch.sin(math.pi * age), torch.cos(math.pi * age)],
            dim=-1,
        )

    def _holt_components(
        self,
        displacement_raw: torch.Tensor,
        elapsed: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return causal level path, final level, and per-minute trend."""

        alpha = torch.sigmoid(self.holt_level_logit)
        beta = torch.sigmoid(self.holt_trend_logit)
        batch, steps = displacement_raw.shape
        level = displacement_raw.new_zeros(batch)
        trend = displacement_raw.new_zeros(batch)
        seen = torch.zeros(batch, dtype=torch.bool, device=displacement_raw.device)
        level_path: list[torch.Tensor] = []

        for index in range(steps):
            valid = ~padding_mask[:, index]
            value = displacement_raw[:, index]
            first = valid & (~seen)
            if index == 0:
                dt = torch.ones_like(value)
            else:
                dt = (elapsed[:, index] - elapsed[:, index - 1]).clamp_min(1e-3)
            predicted = level + trend * dt
            updated_level = alpha * value + (1.0 - alpha) * predicted
            updated_trend = beta * ((updated_level - level) / dt) + (1.0 - beta) * trend
            level = torch.where(first, value, torch.where(valid, updated_level, level))
            trend = torch.where(first, torch.zeros_like(trend), torch.where(valid, updated_trend, trend))
            seen = seen | valid
            level_path.append(level)

        if not bool(torch.all(seen)):
            raise ValueError("Every SFV-LSTM sample must contain at least one observed row")
        return torch.stack(level_path, dim=1), level, trend

    def _spatial_feature_vector(
        self, x: torch.Tensor, padding_mask: torch.Tensor
    ) -> torch.Tensor:
        if not self.sfv_available:
            return x.new_zeros((*x.shape[:2], 13))
        field = x[:, :, list(self.sfv_feature_indices)]
        global_median = field[..., 0:3]
        local_channels = x[..., :3]
        delta = torch.abs(local_channels - global_median)
        valid = (~padding_mask)[..., None]
        positive_inf = torch.full_like(delta, float("inf"))
        valid_delta = torch.where(valid, delta, positive_inf)
        minimum = valid_delta.amin(dim=1, keepdim=True)
        maximum = torch.where(valid, delta, torch.zeros_like(delta)).amax(dim=1, keepdim=True)
        rho = 0.5
        grey = (minimum + rho * maximum) / (delta + rho * maximum + 1e-6)
        grey = torch.where(valid, grey, torch.zeros_like(grey))
        euclidean = torch.sqrt(delta.square().mean(dim=-1, keepdim=True).clamp_min(1e-12))
        sfv = torch.cat([field, grey, euclidean], dim=-1)
        return sfv.masked_fill(padding_mask[..., None], 0.0)

    def _horizon_features(self, horizon_minutes: torch.Tensor) -> torch.Tensor:
        scaled = (horizon_minutes / self.lookback_minutes).clamp_min(0.0)
        return torch.stack(
            [
                scaled,
                torch.log1p(horizon_minutes.clamp_min(0.0))
                / math.log1p(self.lookback_minutes),
                torch.sin(math.pi * scaled),
                torch.cos(math.pi * scaled),
            ],
            dim=-1,
        )

    def _apply_output_constraints(
        self,
        mean: torch.Tensor,
        log_var: torch.Tensor,
        domain_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        target_mean, target_std = self._target_stats(domain_ids)
        constrained = mean.clone()
        if not self.linear_residual_mode:
            raw_delta = constrained[..., 0] * target_std[..., 0] + target_mean[..., 0]
            temperature = self.displacement_increment_temperature
            tolerance = self.displacement_backtrack_tolerance
            raw_delta = (
                F.softplus((raw_delta + tolerance) / temperature) * temperature - tolerance
            )
            constrained[..., 0] = (raw_delta - target_mean[..., 0]) / target_std[..., 0]
        if self.output_channels >= 3 and not self.coherence_residual_mode:
            raw_coherence = (
                constrained[..., 2] * target_std[..., 2] + target_mean[..., 2]
            )
            bound_temperature = self.coherence_output_temperature
            raw_coherence = bound_temperature * (
                F.softplus(raw_coherence / bound_temperature)
                - F.softplus((raw_coherence - 1.0) / bound_temperature)
            )
            constrained[..., 2] = (
                raw_coherence.clamp(0.0, 1.0) - target_mean[..., 2]
            ) / target_std[..., 2]
        return constrained, log_var.clamp(-6.0, 3.0)

    def bayesian_kl(self) -> torch.Tensor:
        # UniSTK-Net is a deterministic comparison model.
        return self.domain_norm_mean.new_zeros(())

    def forward(
        self,
        x: torch.Tensor,
        elapsed: torch.Tensor,
        padding_mask: torch.Tensor,
        horizon_minutes: torch.Tensor,
        domain_ids: torch.Tensor,
    ):
        norm_mean, norm_std = self._domain_stats(domain_ids)
        target_mean, target_std = self._target_stats(domain_ids)
        displacement_raw = x[..., 0] * norm_std[..., 0] + norm_mean[..., 0]
        level_path, final_level, final_trend = self._holt_components(
            displacement_raw, elapsed, padding_mask
        )
        nonlinear_disp = (displacement_raw - level_path) / norm_std[..., 0]

        valid = (~padding_mask).to(x.dtype)
        masked_mean = (x * valid[..., None]).sum(dim=1) / valid.sum(
            dim=1, keepdim=True
        ).clamp_min(1.0)
        feature_gate = self.feature_gate(masked_mean)
        nonlinear_input = x.clone()
        nonlinear_input[..., 0] = nonlinear_disp
        encoded = self.input_proj(nonlinear_input * feature_gate[:, None, :])
        encoded = encoded + self.time_proj(self._time_features(elapsed, padding_mask))
        encoded = encoded + self.sfv_proj(
            self._spatial_feature_vector(x, padding_mask)
        )
        encoded = encoded + self.domain_embedding(domain_ids)[:, None, :]
        encoded = encoded.masked_fill(padding_mask[..., None], 0.0)
        recurrent, _ = self.lstm(encoded)
        recurrent = recurrent.masked_fill(padding_mask[..., None], 0.0)

        scores = self.temporal_score(recurrent).squeeze(-1)
        scores = scores.masked_fill(padding_mask, float("-inf"))
        attention = torch.softmax(scores, dim=1)
        context = torch.sum(recurrent * attention[..., None], dim=1)
        last = recurrent[:, -1]
        pooled = torch.cat([context, last], dim=-1)
        horizon_embedding = self.horizon_proj(self._horizon_features(horizon_minutes))
        forecast_context = torch.cat(
            [pooled[:, None, :].expand(-1, self.horizons, -1), horizon_embedding],
            dim=-1,
        )
        posterior = self.forecast_head(forecast_context).view(
            -1, self.horizons, self.output_channels, 2
        )
        predicted = posterior[..., 0]
        log_var = posterior[..., 1]

        last_raw = x[:, -1, : self.output_channels] * norm_std[..., : self.output_channels].squeeze(1) + norm_mean[..., : self.output_channels].squeeze(1)
        linear_future_disp = final_level[:, None] + final_trend[:, None] * horizon_minutes
        linear_increment_raw = linear_future_disp - last_raw[:, None, 0]
        nonlinear_gain = 2.0 * torch.sigmoid(self.nonlinear_gain_head(forecast_context))
        nonlinear_future_raw = (
            torch.tanh(predicted[..., 0])
            * self.residual_scale
            * target_std[..., 0]
            * nonlinear_gain[..., 0]
        )
        mean = predicted.clone()
        if self.linear_residual_mode:
            mean[..., 0] = nonlinear_future_raw / target_std[..., 0]
        else:
            displacement_increment_raw = linear_increment_raw + nonlinear_future_raw
            mean[..., 0] = (
                displacement_increment_raw - target_mean[..., 0]
            ) / target_std[..., 0]

        linear_prior = mean.new_zeros(mean.shape)
        linear_prior[..., 0] = (
            linear_increment_raw - target_mean[..., 0]
        ) / target_std[..., 0]
        for channel in range(1, self.output_channels):
            linear_prior[..., channel] = (
                last_raw[:, None, channel] - target_mean[..., channel]
            ) / target_std[..., channel]

        mean, log_var = self._apply_output_constraints(mean, log_var, domain_ids)
        nonlinear_share = torch.sigmoid(self.nonlinear_gain_head(forecast_context))
        blend = nonlinear_share.expand(-1, -1, self.output_channels)
        physics_gate = torch.zeros_like(blend)
        expert_weights = torch.stack([1.0 - blend, blend], dim=-1)
        return (
            mean,
            log_var,
            attention,
            feature_gate,
            blend,
            physics_gate,
            expert_weights,
            linear_prior,
        )


__all__ = ["SFVLSTMForecaster"]
