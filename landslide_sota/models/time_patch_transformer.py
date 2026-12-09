"""Strong time-aware Patch-Transformer baseline without physics conditioning."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ..config import Config


class TimeAwarePatchTransformerForecaster(nn.Module):
    """Purely data-driven multi-scale Transformer used as a fair baseline.

    It consumes the same native-cadence windows, features, domains, training
    samples, and horizons as Adaptive DPC-BPINN, but has no physical expert or
    physics loss. Predictions are learned residuals around persistence.
    """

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
        self.horizons = len(horizon_minutes)
        self.output_channels = output_channels
        self.lookback_minutes = float(cfg.prior_history_minutes * 2.0)
        self.residual_scale = float(cfg.patch_residual_scale)
        self.coherence_output_temperature = max(float(cfg.coherence_output_temperature), 1e-3)
        self.displacement_increment_temperature = max(float(cfg.displacement_increment_temperature), 1e-4)
        self.displacement_backtrack_tolerance = max(float(cfg.displacement_backtrack_tolerance), 0.0)
        self.has_output_constraints = norm_mean is not None and norm_std is not None
        if self.has_output_constraints:
            mean_array = np.atleast_2d(np.asarray(norm_mean, dtype=np.float32))
            std_array = np.atleast_2d(np.asarray(norm_std, dtype=np.float32))
        else:
            mean_array = np.zeros((1, output_channels), dtype=np.float32)
            std_array = np.ones((1, output_channels), dtype=np.float32)
        self.register_buffer("domain_norm_mean", torch.as_tensor(mean_array, dtype=torch.float32))
        self.register_buffer("domain_norm_std", torch.as_tensor(std_array, dtype=torch.float32))
        target_mean_array = (
            mean_array
            if target_mean is None
            else np.atleast_2d(np.asarray(target_mean, dtype=np.float32))
        )
        target_std_array = (
            std_array
            if target_std is None
            else np.atleast_2d(np.asarray(target_std, dtype=np.float32))
        )
        self.register_buffer("target_norm_mean", torch.as_tensor(target_mean_array, dtype=torch.float32))
        self.register_buffer("target_norm_std", torch.as_tensor(target_std_array, dtype=torch.float32))
        self.feature_gate = nn.Sequential(
            nn.Linear(input_features, 2 * input_features),
            nn.GELU(),
            nn.Linear(2 * input_features, input_features),
            nn.Sigmoid(),
        )
        self.time_encoder = nn.Sequential(
            nn.Linear(4, cfg.d_model), nn.GELU(), nn.Linear(cfg.d_model, cfg.d_model)
        )
        self.domain_embedding = nn.Embedding(max(1, int(num_domains)), cfg.d_model)
        self.input_proj = nn.Sequential(
            nn.Linear(2 * input_features, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
        )
        self.multi_scale = nn.ModuleList(
            [
                nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=3, padding=1),
                nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=5, padding=2),
                nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=3, padding=2, dilation=2),
            ]
        )
        self.scale_mix = nn.Sequential(
            nn.Conv1d(3 * cfg.d_model, cfg.d_model, kernel_size=1), nn.GELU()
        )
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=4 * cfg.d_model,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        try:
            self.transformer = nn.TransformerEncoder(
                layer,
                num_layers=cfg.transformer_layers,
                enable_nested_tensor=False,
            )
        except TypeError:
            # Older PyTorch versions do not expose enable_nested_tensor.
            self.transformer = nn.TransformerEncoder(layer, num_layers=cfg.transformer_layers)
        self.temporal_score = nn.Sequential(
            nn.LayerNorm(cfg.d_model), nn.Linear(cfg.d_model, cfg.d_model // 2), nn.Tanh(), nn.Linear(cfg.d_model // 2, 1)
        )
        self.channel_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(2 * cfg.d_model),
                    nn.Linear(2 * cfg.d_model, 2 * cfg.d_model),
                    nn.GELU(),
                    nn.Dropout(cfg.dropout),
                    nn.Linear(2 * cfg.d_model, self.horizons * 2),
                )
                for _ in range(output_channels)
            ]
        )

    @staticmethod
    def _rate(x: torch.Tensor, elapsed: torch.Tensor, padding_mask: torch.Tensor):
        rate = torch.zeros_like(x)
        dt = elapsed[:, 1:] - elapsed[:, :-1]
        valid = (~padding_mask[:, 1:]) & (~padding_mask[:, :-1]) & (dt > 1e-6)
        diff = (x[:, 1:] - x[:, :-1]) / dt.clamp_min(1e-6)[:, :, None]
        rate[:, 1:] = torch.where(valid[:, :, None], diff, torch.zeros_like(diff))
        return rate

    def _time_features(self, elapsed, padding_mask):
        scale = max(self.lookback_minutes, 1.0)
        age = (elapsed / scale).clamp(-2.0, 0.0)
        dt = torch.zeros_like(elapsed)
        dt[:, 1:] = elapsed[:, 1:] - elapsed[:, :-1]
        dt = torch.where(padding_mask, torch.zeros_like(dt), dt)
        return torch.stack(
            [age, torch.log1p(dt.clamp_min(0.0)) / np.log1p(scale), torch.sin(np.pi * age), torch.cos(np.pi * age)],
            dim=-1,
        )

    def bayesian_kl(self):
        return next(self.parameters()).new_tensor(0.0)

    def _domain_stats(self, domain_ids: torch.Tensor):
        indices = domain_ids.clamp(0, self.domain_norm_mean.shape[0] - 1)
        mean = self.domain_norm_mean[indices][:, None, : self.output_channels]
        std = self.domain_norm_std[indices][:, None, : self.output_channels].clamp_min(1e-6)
        return mean, std

    def _target_stats(self, domain_ids: torch.Tensor):
        indices = domain_ids.clamp(0, self.target_norm_mean.shape[0] - 1)
        mean = self.target_norm_mean[indices][:, None, : self.output_channels]
        std = self.target_norm_std[indices][:, None, : self.output_channels].clamp_min(1e-6)
        return mean, std

    def _apply_output_constraints(
        self,
        mean: torch.Tensor,
        log_var: torch.Tensor,
        domain_ids: torch.Tensor,
        last_state: torch.Tensor | None = None,
    ):
        if not self.has_output_constraints:
            return mean, log_var
        norm_mean, norm_std = self._target_stats(domain_ids)
        constrained_norm = mean.clone()
        if self.output_channels >= 1 and not self.linear_residual_mode:
            # Channel 0 is an anchor-relative displacement increment, not an
            # absolute displacement z-score.
            delta_raw = mean[..., 0] * norm_std[..., 0]
            temperature = self.displacement_increment_temperature
            tolerance = self.displacement_backtrack_tolerance
            constrained_delta = F.softplus((delta_raw + tolerance) / temperature) * temperature - tolerance
            constrained_norm[..., 0] = constrained_delta / norm_std[..., 0]
        if self.output_channels >= 3 and not self.coherence_residual_mode:
            raw_coherence = mean[..., 2] * norm_std[..., 2] + norm_mean[..., 2]
            # Target coherence is already in physical [0, 1] units.  Preserve
            # valid interior values and softly contract only excursions beyond
            # the bounds; a second sigmoid would bias high coherence down.
            bound_temperature = min(self.coherence_output_temperature, 0.02)
            constrained_coherence = bound_temperature * (
                F.softplus(raw_coherence / bound_temperature)
                - F.softplus((raw_coherence - 1.0) / bound_temperature)
            )
            constrained_coherence = constrained_coherence.clamp(0.0, 1.0)
            constrained_norm[..., 2] = (constrained_coherence - norm_mean[..., 2]) / norm_std[..., 2]
        return constrained_norm, log_var

    def physics_prior(self, x, elapsed, padding_mask, horizon_minutes, domain_ids):
        input_mean, input_std = self._domain_stats(domain_ids)
        target_mean, target_std = self._target_stats(domain_ids)
        last_state = x[:, -1, None, : self.output_channels]
        last_raw = last_state * input_std + input_mean
        prior = (last_raw - target_mean) / target_std
        prior = prior.expand(-1, self.horizons, -1).clone()
        if self.output_channels >= 1:
            # Persistence for cumulative displacement means zero future
            # increment in the hybrid target space.
            prior[..., 0] = (0.0 - target_mean[..., 0]) / target_std[..., 0]
        return prior

    def forward(self, x, elapsed, padding_mask, horizon_minutes, domain_ids):
        valid = (~padding_mask).to(x.dtype)
        summary = (x * valid[:, :, None]).sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        gate = self.feature_gate(summary)
        xg = x * gate[:, None, :]
        z = self.input_proj(torch.cat([xg, self._rate(xg, elapsed, padding_mask)], dim=-1))
        z = z + self.time_encoder(self._time_features(elapsed, padding_mask))
        z = z + self.domain_embedding(domain_ids)[:, None, :]
        conv_input = z.masked_fill(padding_mask[:, :, None], 0.0).transpose(1, 2)
        z = z + self.scale_mix(torch.cat([conv(conv_input) for conv in self.multi_scale], dim=1)).transpose(1, 2)
        z = self.transformer(z, src_key_padding_mask=padding_mask)
        z = z.masked_fill(padding_mask[:, :, None], 0.0)
        score = self.temporal_score(z).squeeze(-1).masked_fill(padding_mask, float("-inf"))
        attention = torch.softmax(score, dim=1)
        context = torch.sum(z * attention[:, :, None], dim=1)
        pooled = torch.cat([context, z[:, -1]], dim=-1)
        output = torch.stack(
            [head(pooled).view(-1, self.horizons, 2) for head in self.channel_heads],
            dim=2,
        )
        delta = torch.tanh(output[..., 0]) * self.residual_scale
        log_var = output[..., 1].clamp(-6.0, 3.0)
        persistence = self.physics_prior(x, elapsed, padding_mask, horizon_minutes, domain_ids)
        mean = persistence + delta
        if self.linear_residual_mode:
            mean[..., 0] = delta[..., 0]
        if self.coherence_residual_mode:
            mean[..., 2] = delta[..., 2]
        mean, log_var = self._apply_output_constraints(
            mean,
            log_var,
            domain_ids,
            last_state=x[:, -1, : self.output_channels],
        )
        residual_gate = torch.ones_like(mean)
        physics_gate = torch.zeros_like(mean)
        expert_weights = torch.ones((*mean.shape, 1), device=mean.device, dtype=mean.dtype)
        return mean, log_var, attention, gate, residual_gate, physics_gate, expert_weights, persistence
