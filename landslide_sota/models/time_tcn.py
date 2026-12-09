"""Pure time-aware Temporal Convolutional Network forecasting baseline.

The model deliberately contains no physical expert, motion integration,
physics loss, or Bayesian posterior sampling.  It is designed for the current
radar setting where the number of unique temporal origins is modest but local
deformation-rate and coherence patterns are informative.  Causal dilated
convolutions give a stronger local temporal inductive bias than a pure
attention model while respecting irregular observation times through explicit
elapsed-time features.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..config import Config


class _CausalTCNBlock(nn.Module):
    """Residual causal dilated convolution block for left-padded sequences."""

    def __init__(self, channels: int, dilation: int, dropout: float):
        super().__init__()
        self.left_padding = 2 * int(dilation)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation)
        self.norm1 = nn.GroupNorm(1, channels)
        self.norm2 = nn.GroupNorm(1, channels)
        self.dropout = nn.Dropout(float(dropout))

    def _causal_conv(self, values: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        return conv(F.pad(values, (self.left_padding, 0)))

    def forward(self, values: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        hidden = self._causal_conv(values, self.conv1)
        hidden = self.norm1(hidden)
        hidden = F.gelu(hidden)
        hidden = self.dropout(hidden)
        hidden = self._causal_conv(hidden, self.conv2)
        hidden = self.norm2(hidden)
        hidden = self.dropout(F.gelu(hidden))
        output = F.gelu(values + hidden)
        return output.masked_fill(padding_mask[:, None, :], 0.0)


class TimeAwareTCNForecaster(nn.Module):
    """Pure deep-learning causal TCN for multi-horizon radar forecasting."""

    short_name = "Time-Aware TCN"
    linear_residual_mode = False
    coherence_residual_mode = False

    def coherence_residual_readout(self):
        return self.channel_heads[2][-1], slice(0, None, 2)

    def __init__(
        self,
        input_features: int,
        output_channels: int,
        horizon_minutes: np.ndarray,
        cfg: Config,
        num_domains: int,
        norm_mean: np.ndarray | None = None,
        norm_std: np.ndarray | None = None,
        target_mean: np.ndarray | None = None,
        target_std: np.ndarray | None = None,
    ):
        super().__init__()
        self.horizons = int(len(horizon_minutes))
        self.output_channels = int(output_channels)
        self.lookback_minutes = float(max(cfg.prior_history_minutes * 2.0, 1.0))
        self.coherence_output_temperature = max(float(cfg.coherence_output_temperature), 1e-3)
        self.displacement_increment_temperature = max(float(cfg.displacement_increment_temperature), 1e-4)
        self.displacement_backtrack_tolerance = max(float(cfg.displacement_backtrack_tolerance), 0.0)
        self.has_output_constraints = norm_mean is not None and norm_std is not None

        if self.has_output_constraints:
            input_mean = np.atleast_2d(np.asarray(norm_mean, dtype=np.float32))
            input_std = np.atleast_2d(np.asarray(norm_std, dtype=np.float32))
        else:
            input_mean = np.zeros((1, output_channels), dtype=np.float32)
            input_std = np.ones((1, output_channels), dtype=np.float32)
        target_mean_array = input_mean if target_mean is None else np.atleast_2d(
            np.asarray(target_mean, dtype=np.float32)
        )
        target_std_array = input_std if target_std is None else np.atleast_2d(
            np.asarray(target_std, dtype=np.float32)
        )
        self.register_buffer("domain_norm_mean", torch.as_tensor(input_mean, dtype=torch.float32), persistent=False)
        self.register_buffer("domain_norm_std", torch.as_tensor(input_std, dtype=torch.float32), persistent=False)
        self.register_buffer("target_norm_mean", torch.as_tensor(target_mean_array, dtype=torch.float32))
        self.register_buffer("target_norm_std", torch.as_tensor(target_std_array, dtype=torch.float32))

        model_dim = int(cfg.d_model)
        self.feature_gate = nn.Sequential(
            nn.Linear(input_features, max(24, 2 * input_features)),
            nn.GELU(),
            nn.Linear(max(24, 2 * input_features), input_features),
            nn.Sigmoid(),
        )
        self.time_encoder = nn.Sequential(
            nn.Linear(4, model_dim), nn.GELU(), nn.Linear(model_dim, model_dim)
        )
        self.domain_embedding = nn.Embedding(max(1, int(num_domains)), model_dim)
        self.input_proj = nn.Sequential(
            nn.Linear(2 * input_features, model_dim), nn.LayerNorm(model_dim), nn.GELU()
        )
        dilations = (1, 2, 4, 8)
        self.tcn_blocks = nn.ModuleList(
            [_CausalTCNBlock(model_dim, dilation, cfg.dropout) for dilation in dilations]
        )
        self.temporal_score = nn.Sequential(
            nn.Linear(model_dim, max(16, model_dim // 2)),
            nn.Tanh(),
            nn.Linear(max(16, model_dim // 2), 1),
        )
        pooled_dim = 2 * model_dim
        self.channel_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(pooled_dim),
                    nn.Linear(pooled_dim, 2 * model_dim),
                    nn.GELU(),
                    nn.Dropout(float(cfg.dropout)),
                    nn.Linear(2 * model_dim, self.horizons * 2),
                )
                for _ in range(output_channels)
            ]
        )

    @staticmethod
    def _rate(values: torch.Tensor, elapsed: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        rate = torch.zeros_like(values)
        dt = elapsed[:, 1:] - elapsed[:, :-1]
        valid = (~padding_mask[:, 1:]) & (~padding_mask[:, :-1]) & (dt > 1e-6)
        delta = (values[:, 1:] - values[:, :-1]) / dt.clamp_min(1e-6)[:, :, None]
        rate[:, 1:] = torch.where(valid[:, :, None], delta, torch.zeros_like(delta))
        return rate

    def _time_features(self, elapsed: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        age = (elapsed / self.lookback_minutes).clamp(-2.0, 0.0)
        dt = torch.zeros_like(elapsed)
        dt[:, 1:] = elapsed[:, 1:] - elapsed[:, :-1]
        dt = torch.where(padding_mask, torch.zeros_like(dt), dt)
        return torch.stack(
            [
                age,
                torch.log1p(dt.clamp_min(0.0)) / np.log1p(self.lookback_minutes),
                torch.sin(np.pi * age),
                torch.cos(np.pi * age),
            ],
            dim=-1,
        )

    def _target_stats(self, domain_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        indices = domain_ids.clamp(0, self.target_norm_mean.shape[0] - 1)
        mean = self.target_norm_mean[indices][:, None, : self.output_channels]
        std = self.target_norm_std[indices][:, None, : self.output_channels].clamp_min(1e-6)
        return mean, std

    def _apply_output_constraints(
        self,
        mean: torch.Tensor,
        log_var: torch.Tensor,
        domain_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.has_output_constraints:
            return mean, log_var
        target_mean, target_std = self._target_stats(domain_ids)
        constrained = mean.clone()
        if self.output_channels >= 1 and not self.linear_residual_mode:
            # Cumulative displacement is predicted in anchor-relative
            # increment space.  It has a soft lower bound only; unlike the
            # Patch baseline there is no upper tanh saturation.
            raw_delta = mean[..., 0] * target_std[..., 0]
            temperature = self.displacement_increment_temperature
            bounded_delta = F.softplus(
                (raw_delta + self.displacement_backtrack_tolerance) / temperature
            ) * temperature - self.displacement_backtrack_tolerance
            constrained[..., 0] = bounded_delta / target_std[..., 0]
        if self.output_channels >= 3 and not self.coherence_residual_mode:
            raw_coherence = mean[..., 2] * target_std[..., 2] + target_mean[..., 2]
            temperature = min(self.coherence_output_temperature, 0.02)
            bounded_coherence = temperature * (
                F.softplus(raw_coherence / temperature)
                - F.softplus((raw_coherence - 1.0) / temperature)
            )
            constrained[..., 2] = (
                bounded_coherence.clamp(0.0, 1.0) - target_mean[..., 2]
            ) / target_std[..., 2]
        return constrained, log_var

    def bayesian_kl(self) -> torch.Tensor:
        return next(self.parameters()).new_tensor(0.0)

    def forward(
        self,
        x: torch.Tensor,
        elapsed: torch.Tensor,
        padding_mask: torch.Tensor,
        horizon_minutes: torch.Tensor,
        domain_ids: torch.Tensor,
    ):
        valid = (~padding_mask).to(x.dtype)
        summary = (x * valid[:, :, None]).sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        gated = x * self.feature_gate(summary)[:, None, :]
        hidden = self.input_proj(torch.cat([gated, self._rate(gated, elapsed, padding_mask)], dim=-1))
        hidden = hidden + self.time_encoder(self._time_features(elapsed, padding_mask))
        hidden = hidden + self.domain_embedding(domain_ids)[:, None, :]
        hidden = hidden.masked_fill(padding_mask[:, :, None], 0.0).transpose(1, 2)
        for block in self.tcn_blocks:
            hidden = block(hidden, padding_mask)
        hidden = hidden.transpose(1, 2).masked_fill(padding_mask[:, :, None], 0.0)
        score = self.temporal_score(hidden).squeeze(-1).masked_fill(padding_mask, float("-inf"))
        attention = torch.softmax(score, dim=1)
        context = torch.sum(hidden * attention[:, :, None], dim=1)
        pooled = torch.cat([context, hidden[:, -1]], dim=-1)
        output = torch.stack(
            [head(pooled).view(-1, self.horizons, 2) for head in self.channel_heads], dim=2
        )
        mean = output[..., 0]
        log_var = output[..., 1].clamp(-6.0, 3.0)
        mean, log_var = self._apply_output_constraints(mean, log_var, domain_ids)
        residual_gate = torch.ones_like(mean)
        physics_gate = torch.zeros_like(mean)
        expert_weights = torch.ones((*mean.shape, 1), device=mean.device, dtype=mean.dtype)
        pure_data_prior = torch.zeros_like(mean)
        return mean, log_var, attention, torch.ones_like(summary), residual_gate, physics_gate, expert_weights, pure_data_prior
