"""Standalone physics-informed forecaster for GB-DInSAR time series."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..config import Config


class _CausalConv1d(nn.Module):
    """One-dimensional convolution that never observes a future token."""

    def __init__(self, channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.left_padding = (int(kernel_size) - 1) * int(dilation)
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=int(kernel_size),
            dilation=int(dilation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.left_padding, 0)))


class _MultiScaleCausalBlock(nn.Module):
    """Fuse short-, medium-, and long-memory causal temporal patterns."""

    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        self.branches = nn.ModuleList(
            [
                _CausalConv1d(channels, kernel_size=3, dilation=d)
                for d in (1, 2, 4, 8)
            ]
        )
        self.mix = nn.Conv1d(4 * channels, channels, kernel_size=1)
        self.dropout = nn.Dropout(float(dropout))
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        channel_first = x.transpose(1, 2)
        update = torch.cat(
            [F.gelu(branch(channel_first)) for branch in self.branches], dim=1
        )
        update = self.mix(update).transpose(1, 2)
        output = self.norm(x + self.dropout(update))
        return output.masked_fill(padding_mask[..., None], 0.0)


class TimeAwareTCNPINNForecaster(nn.Module):
    """TCN-PINN benchmark without proposed-method components.

    The model remains a strict standalone deterministic PINN: it contains no
    Bayesian posterior, DPC/FiLM conditioning, expert fusion, source adapter,
    spatial graph, or information from future observations. It combines:

    * dual state/first-derivative streams and 1/2/4/8-scale causal convolutions;
    * a stacked GRU and causal self-attention for irregular long-range history;
    * a learned damped kinematic system for displacement and velocity;
    * a bounded relaxation equation for temporal coherence; and
    * cross-horizon attention and channel-decoupled gated physics residuals.

    This is deliberately more expressive than the former single-GRU baseline,
    while preserving a clean single-model PINN ablation for the paper.
    """

    architecture_id = "time_aware_multiscale_tcn_pinn_v1"
    short_name = "TCN-PINN"
    checkpoint_selection_mode = "raw_equal_horizon_displacement_rmse"
    minimum_training_epochs = 40
    linear_residual_mode = False
    coherence_residual_mode = False

    def coherence_residual_readout(self):
        return self.channel_residual_heads[2][-1], slice(None)

    def __init__(
        self,
        input_features: int,
        output_channels: int,
        horizon_minutes: np.ndarray,
        cfg: Config,
        norm_mean: np.ndarray,
        norm_std: np.ndarray,
        target_mean: np.ndarray,
        target_std: np.ndarray,
        lookback_minutes: float,
        num_domains: int,
    ) -> None:
        super().__init__()
        self.input_features = int(input_features)
        self.output_channels = int(output_channels)
        self.horizons = int(len(horizon_minutes))
        self.lookback_minutes = max(float(lookback_minutes), 1.0)
        self.prior_history_minutes = max(float(cfg.prior_history_minutes), 1.0)
        self.d_model = int(cfg.d_model)
        self.displacement_increment_temperature = max(
            float(cfg.displacement_increment_temperature), 1.0e-4
        )
        self.displacement_backtrack_tolerance = max(
            float(cfg.displacement_backtrack_tolerance), 0.0
        )

        input_mean = np.atleast_2d(np.asarray(norm_mean, dtype=np.float32))
        input_std = np.atleast_2d(np.asarray(norm_std, dtype=np.float32))
        output_mean = np.atleast_2d(np.asarray(target_mean, dtype=np.float32))
        output_std = np.atleast_2d(np.asarray(target_std, dtype=np.float32))
        self.register_buffer("domain_norm_mean", torch.from_numpy(input_mean))
        self.register_buffer("domain_norm_std", torch.from_numpy(input_std))
        self.register_buffer("target_norm_mean", torch.from_numpy(output_mean))
        self.register_buffer("target_norm_std", torch.from_numpy(output_std))

        hidden_gate = max(16, self.d_model // 2)
        self.feature_gate = nn.Sequential(
            nn.Linear(self.input_features, hidden_gate),
            nn.GELU(),
            nn.Linear(hidden_gate, self.input_features),
            nn.Sigmoid(),
        )
        self.input_projection = nn.Sequential(
            nn.Linear(2 * self.input_features, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
        )
        self.time_encoder = nn.Sequential(
            nn.Linear(6, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.domain_embedding = nn.Embedding(max(1, int(num_domains)), self.d_model)
        self.local_encoder = nn.ModuleList(
            [_MultiScaleCausalBlock(self.d_model, float(cfg.dropout)) for _ in range(3)]
        )

        recurrent_layers = max(1, int(cfg.transformer_layers))
        self.temporal_encoder = nn.GRU(
            input_size=self.d_model,
            hidden_size=self.d_model,
            num_layers=recurrent_layers,
            batch_first=True,
            dropout=float(cfg.dropout) if recurrent_layers > 1 else 0.0,
        )
        attention_heads = self._valid_attention_heads(self.d_model, int(cfg.nhead))
        attention_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=attention_heads,
            dim_feedforward=4 * self.d_model,
            dropout=float(cfg.dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.global_encoder = nn.TransformerEncoder(
            attention_layer,
            num_layers=max(2, recurrent_layers // 2),
            enable_nested_tensor=False,
        )
        self.temporal_score = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, max(16, self.d_model // 2)),
            nn.Tanh(),
            nn.Linear(max(16, self.d_model // 2), 1),
        )

        pooled_features = 4 * self.d_model
        self.state_fusion = nn.Sequential(
            nn.LayerNorm(pooled_features),
            nn.Linear(pooled_features, 2 * self.d_model),
            nn.GELU(),
            nn.Dropout(float(cfg.dropout)),
            nn.Linear(2 * self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
        )
        # Learned parameters of the damped physical system: acceleration,
        # damping, coherence relaxation rate/equilibrium, and velocity blend.
        self.physics_parameter_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 5),
        )
        nn.init.zeros_(self.physics_parameter_head[-1].weight)
        nn.init.zeros_(self.physics_parameter_head[-1].bias)

        self.horizon_encoder = nn.Sequential(
            nn.Linear(4, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        decoder_input = 2 * self.d_model + self.output_channels
        self.horizon_token_projection = nn.Sequential(
            nn.LayerNorm(decoder_input),
            nn.Linear(decoder_input, self.d_model),
            nn.GELU(),
        )
        horizon_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=attention_heads,
            dim_feedforward=4 * self.d_model,
            dropout=float(cfg.dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.horizon_interaction = nn.TransformerEncoder(
            horizon_layer,
            num_layers=2,
            enable_nested_tensor=False,
        )
        # Separate heads prevent the high-dynamic-range displacement target
        # from suppressing the velocity and coherence gradients.
        self.channel_residual_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(self.d_model),
                    nn.Linear(self.d_model, 2 * self.d_model),
                    nn.SiLU(),
                    nn.Dropout(float(cfg.dropout)),
                    nn.Linear(2 * self.d_model, 1),
                )
                for _ in range(self.output_channels)
            ]
        )
        self.correction_gate_heads = nn.ModuleList(
            [nn.Linear(self.d_model, 1) for _ in range(self.output_channels)]
        )
        for residual_head, gate_head in zip(
            self.channel_residual_heads, self.correction_gate_heads
        ):
            nn.init.zeros_(residual_head[-1].weight)
            nn.init.zeros_(residual_head[-1].bias)
            nn.init.zeros_(gate_head.weight)
            nn.init.constant_(gate_head.bias, 1.5)
        self.residual_scale = nn.Parameter(torch.zeros(self.output_channels))

    @staticmethod
    def _valid_attention_heads(d_model: int, requested: int) -> int:
        for heads in range(min(max(1, requested), d_model), 0, -1):
            if d_model % heads == 0:
                return heads
        return 1

    def _domain_stats(
        self, domain_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        domains = domain_ids.clamp(0, self.domain_norm_mean.shape[0] - 1)
        input_mean = self.domain_norm_mean[domains]
        input_std = self.domain_norm_std[domains].clamp_min(1.0e-6)
        target_domains = domain_ids.clamp(0, self.target_norm_mean.shape[0] - 1)
        target_mean = self.target_norm_mean[target_domains]
        target_std = self.target_norm_std[target_domains].clamp_min(1.0e-6)
        return input_mean, input_std, target_mean, target_std

    def _time_features(
        self, elapsed: torch.Tensor, padding_mask: torch.Tensor
    ) -> torch.Tensor:
        valid = ~padding_mask
        scaled = (elapsed / self.lookback_minutes).clamp(-2.0, 0.0)
        dt = torch.zeros_like(elapsed)
        if elapsed.shape[1] > 1:
            dt[:, 1:] = (elapsed[:, 1:] - elapsed[:, :-1]) / self.lookback_minutes
        dt = dt.clamp(0.0, 1.0)
        age = (-elapsed).clamp_min(0.0)
        log_age = torch.log1p(age) / math.log1p(self.lookback_minutes)
        phase = 2.0 * math.pi * elapsed / self.lookback_minutes
        features = torch.stack(
            [scaled, dt, log_age, torch.sin(phase), torch.cos(phase), valid.to(elapsed.dtype)],
            dim=-1,
        )
        return features.masked_fill(padding_mask[..., None], 0.0)

    @staticmethod
    def _normalized_rate(
        values: torch.Tensor,
        elapsed: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Causal first derivative of every normalized input feature."""
        rate = torch.zeros_like(values)
        if values.shape[1] <= 1:
            return rate
        dt = elapsed[:, 1:] - elapsed[:, :-1]
        valid_pair = (
            (~padding_mask[:, 1:])
            & (~padding_mask[:, :-1])
            & (dt > 1.0e-6)
        )
        difference = (values[:, 1:] - values[:, :-1]) / dt.clamp_min(1.0e-6)[
            ..., None
        ]
        rate[:, 1:] = torch.where(
            valid_pair[..., None], difference, torch.zeros_like(difference)
        )
        return rate

    @staticmethod
    def _weighted_slope(
        values: torch.Tensor,
        elapsed: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        count = weights.sum(dim=1, keepdim=True).clamp_min(2.0)
        time_mean = (elapsed * weights).sum(dim=1, keepdim=True) / count
        value_mean = (values * weights[..., None]).sum(dim=1) / count
        centered_time = (elapsed - time_mean) * weights
        denominator = centered_time.square().sum(dim=1, keepdim=True).clamp_min(1.0e-6)
        return (
            centered_time[..., None] * (values - value_mean[:, None])
        ).sum(dim=1) / denominator

    def _raw_history_state(
        self,
        x: torch.Tensor,
        elapsed: torch.Tensor,
        padding_mask: torch.Tensor,
        domain_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_mean, input_std, _, _ = self._domain_stats(domain_ids)
        raw_state = (
            x[..., : self.output_channels]
            * input_std[:, None, : self.output_channels]
            + input_mean[:, None, : self.output_channels]
        )
        recent = (~padding_mask) & (elapsed >= -self.prior_history_minutes)
        recency = torch.exp(elapsed / self.prior_history_minutes)
        weights = recent.to(x.dtype) * recency
        slope = self._weighted_slope(raw_state, elapsed, weights)
        return raw_state[:, -1], slope

    def physics_reference(
        self,
        x: torch.Tensor,
        elapsed: torch.Tensor,
        padding_mask: torch.Tensor,
        horizon_minutes: torch.Tensor,
        domain_ids: torch.Tensor,
        latent_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Solve a leakage-safe learned damped kinematic forecast."""
        _, _, target_mean, target_std = self._domain_stats(domain_ids)
        base, slope = self._raw_history_state(x, elapsed, padding_mask, domain_ids)
        horizons = horizon_minutes.to(dtype=x.dtype, device=x.device)
        if horizons.ndim == 1:
            horizons = horizons[None].expand(x.shape[0], -1)
        elif horizons.ndim == 3:
            horizons = horizons.squeeze(-1)

        if latent_state is None:
            physical_parameters = x.new_zeros((x.shape[0], 5))
        else:
            physical_parameters = self.physics_parameter_head(latent_state)
        (
            acceleration_control,
            damping_control,
            coherence_control,
            equilibrium_control,
            blend_control,
        ) = physical_parameters.unbind(dim=-1)

        displacement_slope = slope[:, 0]
        if self.output_channels >= 2:
            measured_velocity = base[:, 1]
            velocity_blend = torch.sigmoid(blend_control)
            initial_velocity = (
                velocity_blend * measured_velocity
                + (1.0 - velocity_blend) * displacement_slope
            )
            observed_acceleration = slope[:, 1]
        else:
            initial_velocity = displacement_slope
            observed_acceleration = torch.zeros_like(initial_velocity)

        damping = (F.softplus(damping_control) + 0.05) / self.prior_history_minutes
        acceleration_scale = (
            initial_velocity.abs() / self.prior_history_minutes
            + observed_acceleration.abs()
            + 1.0e-4
        )
        acceleration = observed_acceleration + torch.tanh(acceleration_control) * acceleration_scale
        decay = torch.exp(-damping[:, None] * horizons)
        safe_damping = damping[:, None].clamp_min(1.0e-6)
        integrated_decay = (1.0 - decay) / safe_damping
        displacement_increment = (
            initial_velocity[:, None] * integrated_decay
            + (acceleration[:, None] / safe_damping) * (horizons - integrated_decay)
        )

        prior = x.new_zeros((x.shape[0], self.horizons, self.output_channels))
        prior[..., 0] = (
            displacement_increment - target_mean[:, None, 0]
        ) / target_std[:, None, 0]
        if self.output_channels >= 2:
            velocity_raw = (
                initial_velocity[:, None] * decay
                + (acceleration[:, None] / safe_damping) * (1.0 - decay)
            )
            prior[..., 1] = (
                velocity_raw - target_mean[:, None, 1]
            ) / target_std[:, None, 1]
        if self.output_channels >= 3:
            coherence_rate = (
                F.softplus(coherence_control) + 0.05
            ) / self.prior_history_minutes
            coherence_equilibrium = torch.sigmoid(equilibrium_control)
            coherence_raw = (
                coherence_equilibrium[:, None]
                + (base[:, None, 2] - coherence_equilibrium[:, None])
                * torch.exp(-coherence_rate[:, None] * horizons)
            ).clamp(0.0, 1.0)
            prior[..., 2] = (
                coherence_raw - target_mean[:, None, 2]
            ) / target_std[:, None, 2]
        return prior

    def _horizon_features(self, horizons: torch.Tensor) -> torch.Tensor:
        scaled = horizons / max(float(self.prior_history_minutes), 1.0)
        log_scaled = torch.log1p(horizons.clamp_min(0.0)) / math.log1p(
            max(float(self.prior_history_minutes), 1.0)
        )
        return torch.stack(
            [scaled, log_scaled, 1.0 / (1.0 + scaled), torch.sqrt(scaled.clamp_min(0.0))],
            dim=-1,
        )

    def bayesian_kl(self) -> torch.Tensor:
        return self.domain_norm_mean.new_tensor(0.0)

    def forward(
        self,
        x: torch.Tensor,
        elapsed: torch.Tensor,
        padding_mask: torch.Tensor,
        horizon_minutes: torch.Tensor,
        domain_ids: torch.Tensor,
    ):
        valid = ~padding_mask
        valid_float = valid.to(x.dtype)
        denominator = valid_float.sum(dim=1, keepdim=True).clamp_min(1.0)
        history_summary = (x * valid_float[..., None]).sum(dim=1) / denominator
        learned_feature_gate = self.feature_gate(history_summary)

        gated_state = x * (0.5 + learned_feature_gate[:, None])
        gated_rate = self._normalized_rate(gated_state, elapsed, padding_mask)
        features = self.input_projection(torch.cat([gated_state, gated_rate], dim=-1))
        features = features + self.time_encoder(self._time_features(elapsed, padding_mask))
        features = features + self.domain_embedding(domain_ids)[:, None]
        features = features.masked_fill(padding_mask[..., None], 0.0)
        for block in self.local_encoder:
            features = block(features, padding_mask)
        local_last_state = features[:, -1]

        recurrent, _ = self.temporal_encoder(features)
        sequence_length = recurrent.shape[1]
        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=recurrent.device,
            ),
            diagonal=1,
        )
        # Apply the causal stack one layer at a time.  A left-padded query can
        # have no admissible key under a causal mask, producing NaN inside an
        # attention layer.  Clearing padded states after every layer prevents
        # those unused query values from contaminating the next layer's K/V.
        encoded = recurrent
        for layer in self.global_encoder.layers:
            encoded = layer(
                encoded,
                src_mask=causal_mask,
                src_key_padding_mask=padding_mask,
            )
            encoded = encoded.masked_fill(padding_mask[..., None], 0.0)
        if self.global_encoder.norm is not None:
            encoded = self.global_encoder.norm(encoded)
            encoded = encoded.masked_fill(padding_mask[..., None], 0.0)

        score = self.temporal_score(encoded).squeeze(-1)
        score = score.masked_fill(padding_mask, torch.finfo(score.dtype).min)
        attention = torch.softmax(score, dim=1)
        context = (encoded * attention[..., None]).sum(dim=1)
        masked_mean = (encoded * valid_float[..., None]).sum(dim=1) / denominator
        last_state = encoded[:, -1]
        latent_state = self.state_fusion(
            torch.cat(
                [context, masked_mean, last_state, local_last_state], dim=-1
            )
        )

        horizons = horizon_minutes.to(dtype=x.dtype, device=x.device)
        if horizons.ndim == 1:
            horizons = horizons[None].expand(x.shape[0], -1)
        elif horizons.ndim == 3:
            horizons = horizons.squeeze(-1)
        physics = self.physics_reference(
            x,
            elapsed,
            padding_mask,
            horizons,
            domain_ids,
            latent_state=latent_state,
        )
        horizon_embedding = self.horizon_encoder(self._horizon_features(horizons))
        repeated_state = latent_state[:, None].expand(-1, self.horizons, -1)
        residual_input = torch.cat([repeated_state, horizon_embedding, physics], dim=-1)
        horizon_tokens = self.horizon_interaction(
            self.horizon_token_projection(residual_input)
        )
        residual = torch.cat(
            [head(horizon_tokens) for head in self.channel_residual_heads], dim=-1
        )
        residual = residual * F.softplus(self.residual_scale)[None, None]
        correction_gate = torch.cat(
            [torch.sigmoid(head(horizon_tokens)) for head in self.correction_gate_heads],
            dim=-1,
        )
        correction = correction_gate * residual
        prediction = physics + correction

        # The displacement target is an anchor-relative cumulative increment.
        # Retain a small measured backtracking tolerance, but smoothly exclude
        # physically implausible large negative increments.
        _, _, target_mean, target_std = self._domain_stats(domain_ids)
        if self.linear_residual_mode:
            prediction[..., 0] = correction[..., 0]
        else:
            raw_displacement = prediction[..., 0] * target_std[:, None, 0]
            temperature = self.displacement_increment_temperature
            bounded_displacement = F.softplus(
                (raw_displacement + self.displacement_backtrack_tolerance)
                / temperature
            ) * temperature - self.displacement_backtrack_tolerance
            prediction = prediction.clone()
            prediction[..., 0] = bounded_displacement / target_std[:, None, 0]

        # Coherence is decoded in logit space, guaranteeing the physical
        # interval without clipping away its gradients.
        if self.coherence_residual_mode:
            prediction[..., 2] = correction[..., 2]
        elif self.output_channels >= 3:
            physics_coherence = (
                physics[..., 2] * target_std[:, None, 2]
                + target_mean[:, None, 2]
            ).clamp(1.0e-5, 1.0 - 1.0e-5)
            coherence_raw = torch.sigmoid(
                torch.logit(physics_coherence) + correction[..., 2]
            )
            prediction = prediction.clone()
            prediction[..., 2] = (
                coherence_raw - target_mean[:, None, 2]
            ) / target_std[:, None, 2]

        log_var = torch.zeros_like(prediction)
        fixed_physics_gate = torch.ones_like(prediction)
        residual_gate = correction_gate
        expert_weights = prediction.new_ones((*prediction.shape, 1))
        return (
            prediction,
            log_var,
            attention,
            learned_feature_gate,
            residual_gate,
            fixed_physics_gate,
            expert_weights,
            physics,
        )


# Backward-compatible import for completed pilot artifacts and external code.
TimeAwarePINNForecaster = TimeAwareTCNPINNForecaster
